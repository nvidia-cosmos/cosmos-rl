# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Auto P2R receive grouping (``train.p2r_sync_groups_per_round = -1``)."""

from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from cosmos_rl.policy.config import Config
from cosmos_rl.rollout.worker.rollout_control import DisaggregatedRolloutControlWorker
from cosmos_rl.utils import constant
from cosmos_rl.utils.dim_slice_info import DimSliceInfo
from cosmos_rl.utils.parallelism_map import (
    WeightSyncInstruction,
    WeightSyncInstructionsGroup,
    WeightSyncInstructionsPerParam,
    iter_p2r_sync_rounds,
)

ROWS = {0: DimSliceInfo(offset=0, total_size=2)}  # first half of the rows
COLUMNS = {1: DimSliceInfo(offset=0, total_size=2)}  # first half of the columns


def _rollout(groups_per_round, *params):
    """A rollout that receives each ``(dtype, slice_strategy)`` param from one rank."""
    worker = object.__new__(DisaggregatedRolloutControlWorker)
    worker.config = SimpleNamespace(
        train=SimpleNamespace(
            p2r_sync_groups_per_round=groups_per_round, transfer_dtype="bfloat16"
        )
    )
    worker.device = torch.device("cpu")
    worker.weight_inplace_view_map = {}
    worker.policy_to_rollout_recv_insts = []
    for index, (dtype, strategy) in enumerate(params):
        name = f"p{index}"
        worker.weight_inplace_view_map[name] = torch.zeros(4, 4, dtype=dtype)
        worker.policy_to_rollout_recv_insts.append(
            WeightSyncInstructionsGroup(
                [
                    WeightSyncInstructionsPerParam(
                        name, [WeightSyncInstruction(0, 0, strategy)]
                    )
                ],
                sync_group_index=index,
            )
        )
    return worker


@pytest.fixture(autouse=True)
def _no_env_override(monkeypatch):
    monkeypatch.delenv("COSMOS_P2R_NCCL_GROUP_SIZE", raising=False)


def test_config_accepts_auto_and_keeps_the_ungrouped_default() -> None:
    assert Config().train.p2r_sync_groups_per_round == 0
    assert (
        Config(train={"p2r_sync_groups_per_round": -1}).train.p2r_sync_groups_per_round
        == -1
    )
    with pytest.raises(ValidationError):
        Config(train={"p2r_sync_groups_per_round": -2})


def test_auto_passes_through_config_and_env(monkeypatch) -> None:
    config = SimpleNamespace(train=SimpleNamespace(p2r_sync_groups_per_round=-1))
    assert constant.get_p2r_nccl_group_size(config) == constant.P2R_SYNC_GROUPS_AUTO

    monkeypatch.setenv("COSMOS_P2R_NCCL_GROUP_SIZE", "-1")
    config.train.p2r_sync_groups_per_round = 0
    assert constant.get_p2r_nccl_group_size(config) == constant.P2R_SYNC_GROUPS_AUTO

    monkeypatch.setenv("COSMOS_P2R_NCCL_GROUP_SIZE", "-2")
    with pytest.raises(ValueError):
        constant.get_p2r_nccl_group_size(config)


def test_auto_groups_receives_that_land_in_place() -> None:
    worker = _rollout(-1, (torch.bfloat16, {}), (torch.bfloat16, ROWS))
    assert worker._p2r_recv_groups_per_round() == constant.P2R_AUTO_GROUPS_PER_ROUND


def test_auto_receives_one_group_per_round_when_a_receive_converts_dtype() -> None:
    worker = _rollout(-1, (torch.bfloat16, {}), (torch.float32, {}))
    assert worker._p2r_recv_groups_per_round() == 0


def test_auto_receives_one_group_per_round_for_a_non_contiguous_shard() -> None:
    # Every parameter has transfer_dtype, but a column shard of a row-major
    # matrix is not contiguous, so its receive needs a temporary too.
    worker = _rollout(-1, (torch.bfloat16, ROWS), (torch.bfloat16, COLUMNS))
    assert worker._p2r_recv_groups_per_round() == 0


def test_auto_resolves_once() -> None:
    worker = _rollout(-1, (torch.bfloat16, {}))
    assert worker._p2r_recv_groups_per_round() == constant.P2R_AUTO_GROUPS_PER_ROUND
    worker.weight_inplace_view_map["p0"] = torch.zeros(4, 4, dtype=torch.float32)
    assert worker._p2r_recv_groups_per_round() == constant.P2R_AUTO_GROUPS_PER_ROUND


def test_auto_resolves_full_and_trainable_only_independently() -> None:
    # Frozen p0 is float32 (needs a temporary on bootstrap), while trainable p1
    # lands in place. Trainable-only syncs should still group receives.
    worker = _rollout(-1, (torch.float32, {}), (torch.bfloat16, ROWS))
    worker.trainable_params = {"p1"}
    assert worker._p2r_recv_groups_per_round(trainable_only=False) == 0
    assert (
        worker._p2r_recv_groups_per_round(trainable_only=True)
        == constant.P2R_AUTO_GROUPS_PER_ROUND
    )
    # Each mode caches its own decision once resolved.
    worker.weight_inplace_view_map["p1"] = torch.zeros(4, 4, dtype=torch.float32)
    assert (
        worker._p2r_recv_groups_per_round(trainable_only=True)
        == constant.P2R_AUTO_GROUPS_PER_ROUND
    )


@pytest.mark.parametrize("configured", [0, 4])
def test_explicit_sizes_ignore_the_receive_views(configured) -> None:
    worker = _rollout(configured, (torch.float32, COLUMNS))
    assert worker._p2r_recv_groups_per_round() == configured


def test_unresolved_auto_is_ungrouped_for_the_policy() -> None:
    # The policy sender and other readers get -1 unresolved; it must keep
    # sending one group per round, as for zero.
    instructions = [
        WeightSyncInstructionsGroup([], sync_group_index=0),
        WeightSyncInstructionsGroup([], sync_group_index=1),
    ]
    rounds = list(iter_p2r_sync_rounds(instructions, constant.P2R_SYNC_GROUPS_AUTO))
    assert rounds == [[instructions[0]], [instructions[1]]]
