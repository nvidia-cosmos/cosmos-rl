# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiered checkpoint retention (train.ckpt.retention_tiers).

Most tests replay a run: append one step dir per save and delete what
select_tiered_deletions returns after every save, as the manager does, then
check which steps survive. The last tests drive a real CheckpointMananger.
"""

from pathlib import Path

import pytest
import toml
from pydantic import ValidationError

from cosmos_rl.policy.config import CheckpointConfig, Config
from cosmos_rl.utils.checkpoint import CheckpointMananger, select_tiered_deletions


def step_dir(step):
    return f"/run/checkpoints/step_{step}"


def step_of(path):
    return int(path.rsplit("_", 1)[1])


def tiers(*pairs):
    return sorted(pairs)


def replay(saved_steps, tier_pairs, best_step=None):
    """Save each step in order, pruning after each; return sorted (kept, deleted)."""
    step_dirs, deleted = [], []
    for step in saved_steps:
        step_dirs.append(step_dir(step))
        for path in select_tiered_deletions(
            step_dirs, tier_pairs, lambda d: step_of(d) == best_step
        ):
            step_dirs.remove(path)
            deleted.append(path)
    kept = sorted(map(step_of, step_dirs))
    assert sorted(kept + [step_of(d) for d in deleted]) == sorted(saved_steps)
    return kept, sorted(map(step_of, deleted))


def test_single_tier_keeps_only_the_newest():
    kept, deleted = replay(range(100, 601, 100), tiers((100, 2)))
    assert kept == [500, 600]
    assert deleted == [100, 200, 300, 400]


def test_step_on_a_larger_tier_counts_only_toward_that_tier():
    # 1000-tier keeps 2000, 3000; 100-tier keeps 2800, 2900 (3000 is not its).
    kept, _ = replay(range(100, 3001, 100), tiers((100, 2), (1000, 2)))
    assert kept == [2000, 2800, 2900, 3000]


def test_step_divisible_by_no_tier_falls_into_the_smallest_tier():
    kept, _ = replay([100, 200, 300, 350], tiers((100, 2), (1000, 2)))
    assert kept == [300, 350]


def test_tier_keep_minus_one_retains_the_whole_tier():
    kept, _ = replay(range(100, 3001, 100), tiers((100, 1), (1000, -1)))
    assert kept == [1000, 2000, 2900, 3000]


def test_all_tiers_keep_minus_one_never_delete():
    kept, deleted = replay(range(100, 2001, 100), tiers((100, -1), (1000, -1)))
    assert kept == list(range(100, 2001, 100))
    assert deleted == []


def test_best_checkpoint_survives_and_takes_an_extra_slot_once_old():
    kept, deleted = replay(range(100, 601, 100), tiers((100, 2)), best_step=300)
    assert kept == [300, 500, 600]
    assert deleted == [100, 200, 400]


def test_best_checkpoint_inside_the_window_takes_a_normal_slot():
    kept, _ = replay(range(100, 601, 100), tiers((100, 2)), best_step=600)
    assert kept == [500, 600]


def test_cap_takes_the_smallest_tier_oldest_first_and_spares_protected():
    step_dirs = [step_dir(s) for s in range(100, 3001, 100)]
    calls = []
    while due := select_tiered_deletions(
        step_dirs,
        tiers((100, 2), (1000, 2)),
        lambda d: step_of(d) == 200,
        max_deletions=3,
    ):
        calls.append(list(map(step_of, due)))
        for path in due:
            step_dirs.remove(path)
    assert calls[0] == [100, 300, 400]
    assert calls[-1] == [1000]
    assert len(calls) == 9
    assert sorted(map(step_of, step_dirs)) == [200, 2000, 2800, 2900, 3000]


def test_pruning_a_whole_run_at_once_matches_pruning_after_every_save():
    """A restarted manager prunes the rediscovered list in one call."""
    saved = list(range(100, 3001, 100))
    incremental, _ = replay(saved, tiers((100, 2), (1000, 2)))
    on_disk = [step_dir(s) for s in reversed(saved)]
    due = select_tiered_deletions(on_disk, tiers((100, 2), (1000, 2)), lambda d: False)
    assert sorted(step_of(d) for d in on_disk if d not in due) == incremental


def test_select_tiered_deletions_handles_unsorted_tiers():
    on_disk = [step_dir(s) for s in range(100, 3001, 100)]
    sorted_due = select_tiered_deletions(
        on_disk, [(100, 2), (1000, 2)], lambda d: False
    )
    unsorted_due = select_tiered_deletions(
        on_disk, [(1000, 2), (100, 2)], lambda d: False
    )
    assert unsorted_due == sorted_due


def test_config_sorts_tiers_and_keeps_each_keep_with_its_interval():
    config = CheckpointConfig(
        save_freq=100,
        retention_tiers=[{"interval": 1000, "keep": 3}, {"interval": 100, "keep": 1}],
    )
    assert [(t.interval, t.keep) for t in config.retention_tiers] == [
        (100, 1),
        (1000, 3),
    ]


@pytest.mark.parametrize(
    "tier_list",
    [
        pytest.param([{"interval": 0, "keep": 2}], id="zero-interval"),
        pytest.param([{"interval": -100, "keep": 2}], id="negative-interval"),
        pytest.param([{"interval": 100, "keep": 0}], id="zero-keep"),
        pytest.param([{"interval": 100, "keep": -2}], id="keep-below-minus-one"),
        pytest.param(
            [{"interval": 100, "keep": 1}, {"interval": 100, "keep": 2}],
            id="duplicate-interval",
        ),
        pytest.param([{"interval": 150, "keep": 1}], id="off-save-cadence"),
    ],
)
def test_config_rejects_invalid_tiers(tier_list):
    with pytest.raises(ValidationError):
        CheckpointConfig(save_freq=100, retention_tiers=tier_list)


def test_config_skips_cadence_check_when_epochs_set_the_cadence():
    config = CheckpointConfig(
        save_freq=100,
        save_freq_in_epoch=1,
        retention_tiers=[{"interval": 150, "keep": 1}],
    )
    assert config.retention_tiers[0].interval == 150


def test_config_round_trips_through_toml(tmp_path):
    config = Config.from_dict(
        {
            "train": {
                "output_dir": str(tmp_path),
                "timestamp": "run",
                "ckpt": {
                    "save_freq": 100,
                    "retention_tiers": [
                        {"interval": 100, "keep": 2},
                        {"interval": 1000, "keep": -1},
                    ],
                },
            }
        }
    )
    reloaded = Config.from_dict(toml.loads(toml.dumps(config.model_dump())))
    assert reloaded.train.ckpt.retention_tiers == config.train.ckpt.retention_tiers
    assert Config().train.ckpt.retention_tiers == []


def manager_for(tmp_path, save_mode, retention_tiers, max_keep=5):
    config = Config.from_dict(
        {
            "train": {
                "output_dir": str(tmp_path / "outputs" / "run"),
                "timestamp": "run",
                "resume": True,
                "ckpt": {
                    "enable_checkpoint": True,
                    "save_mode": save_mode,
                    "save_freq": 50,
                    "max_keep": max_keep,
                    "retention_tiers": retention_tiers,
                },
            }
        }
    )
    return CheckpointMananger(config)


def commit(manager, step, **kwargs):
    policy = Path(manager.ckpt_output_dir) / f"step_{step}" / "policy"
    policy.mkdir(parents=True)
    (policy / "cosmos_config").write_text("{}")
    (policy / ".rank_0_complete").touch()
    manager.save_check(step, **kwargs)


@pytest.mark.parametrize("save_mode", ["sync", "async"])
def test_manager_rotates_step_dirs_on_disk_by_tier(tmp_path, save_mode):
    """Save every 100 steps to 4000, then a final save at 4050.

    Tiers 100:2, 500:2, 2000:all; step 700 is linked as best. The 2000-tier
    keeps 2000 and 4000, the 500-tier 3000 and 3500, the 100-tier 3900 and
    4050 (divisible by no tier). Best 700 is exempt; 34 of 41 dirs go.
    """
    manager = manager_for(
        tmp_path,
        save_mode,
        [
            {"interval": 100, "keep": 2},
            {"interval": 500, "keep": 2},
            {"interval": 2000, "keep": -1},
        ],
    )
    for step in [*range(100, 4001, 100), 4050]:
        commit(manager, step, val_score=0.5 if step == 700 else None)
    if save_mode == "async":
        assert len(manager.pre_save_futures) == 34
        manager.finalize()
    checkpoints = Path(manager.ckpt_output_dir)
    on_disk = sorted(int(p.name.split("_")[1]) for p in checkpoints.iterdir())
    assert on_disk == [700, 2000, 3000, 3500, 3900, 4000, 4050]
    best_link = tmp_path / "outputs" / "best" / "checkpoints"
    assert best_link.resolve() == (checkpoints / "step_700").resolve()


def test_manager_caps_deletions_per_save_check(tmp_path):
    """Enabling tiers on a resumed run drains the backlog 8 dirs per save."""
    manager = manager_for(tmp_path, "sync", [], max_keep=-1)
    for step in range(100, 2001, 100):
        commit(manager, step)
    resumed = manager_for(tmp_path, "sync", [{"interval": 100, "keep": 1}])
    assert len(resumed.saved_ckpt_step_dirs) == 20
    counts = []
    for step in (2100, 2200, 2300):
        commit(resumed, step)
        counts.append(len(list(Path(resumed.ckpt_output_dir).iterdir())))
    assert counts == [13, 6, 1]
