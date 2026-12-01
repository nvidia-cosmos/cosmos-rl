# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""The in-flight ceiling is independent of the staleness tolerance.

``allowed_outdated_steps = -1`` turns off every staleness check (controller
admission, prompt window, rollout-side version gates), and an explicit
``max_inflight_steps`` is kept as set, so it alone bounds dispatch.
"""

import asyncio
import threading
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from cosmos_rl.dispatcher.data.schema import RLPayload, Rollout
from cosmos_rl.policy.config import Config, outdated_steps_limit
from cosmos_rl.rollout import State
from cosmos_rl.rollout.worker.rollout_control import (
    DisaggregatedRolloutControlWorker as Worker,
)
import test_terminal_drain_protocol as drain_fixture
from test_prompt_dispatch_liveness import controller, fetch
from test_zero_staleness_refill_deadlock import _config, _controller


def config(mode="disaggregated", sync_weight_interval=1, **train_policy):
    return Config.model_validate(
        {
            "mode": mode,
            "train": {
                "sync_weight_interval": sync_weight_interval,
                "train_policy": {"type": "grpo", **train_policy},
            },
            "policy": {"model_name_or_path": "policy"},
        }
    )


# Config validation.


def test_defaults_are_unchanged():
    policy = config().train.train_policy
    assert policy.allowed_outdated_steps == 4
    assert policy.max_inflight_steps is None
    assert outdated_steps_limit(policy) == 4


def test_explicit_inflight_ceiling_below_staleness_tolerance_is_kept():
    policy = config(allowed_outdated_steps=4, max_inflight_steps=2).train.train_policy
    assert policy.max_inflight_steps == 2


def test_inflight_ceiling_survives_the_sync_interval_adjustment():
    policy = config(
        sync_weight_interval=4, allowed_outdated_steps=0, max_inflight_steps=2
    ).train.train_policy
    # The tolerance still follows the sync interval; the ceiling does not.
    assert policy.allowed_outdated_steps == 3
    assert policy.max_inflight_steps == 2


def test_unbounded_staleness_is_not_raised_by_the_sync_interval():
    policy = config(
        sync_weight_interval=8, allowed_outdated_steps=-1, max_inflight_steps=3
    ).train.train_policy
    assert policy.allowed_outdated_steps == -1
    assert outdated_steps_limit(policy) is None
    assert policy.max_inflight_steps == 3


def test_unbounded_staleness_keeps_weight_sync_coalescing():
    cfg = Config.model_validate(
        {
            "train": {
                "coalesce_weight_sync": True,
                "train_policy": {
                    "type": "grpo",
                    "allowed_outdated_steps": -1,
                    "max_inflight_steps": 3,
                },
            },
            "policy": {"model_name_or_path": "policy"},
        }
    )
    assert cfg.train.coalesce_weight_sync


def test_unbounded_staleness_without_a_ceiling_warns(caplog):
    with caplog.at_level("WARNING"):
        config(allowed_outdated_steps=-1)
    assert "nothing bounds how many rollouts" in caplog.text


@pytest.mark.parametrize("value", [-2, -100])
def test_only_minus_one_means_unbounded(value):
    with pytest.raises(ValidationError):
        config(allowed_outdated_steps=value)


def test_inflight_ceiling_must_admit_a_prompt():
    with pytest.raises(ValidationError, match="max_inflight_steps must be at least 1"):
        config(max_inflight_steps=0)


# Controller: prompt window and throttles.


def test_unbounded_window_is_bounded_only_by_the_inflight_ceiling():
    item = controller(lag=1)
    policy = item.config.train.train_policy
    policy.allowed_outdated_steps = -1
    policy.max_inflight_steps = 5
    issued = []
    while payloads := fetch(item, 2):
        issued.extend(payloads)
    # No version ceiling: one prompt per version until five global batches are
    # in flight, far past what allowed_outdated_steps = 1 would allow.
    assert [p.weight_version for p in issued] == list(range(5))
    assert item.policy_status_manager.samples_on_the_fly == 5


def test_bounded_window_still_stops_at_the_staleness_tolerance():
    item = controller(lag=1)
    item.config.train.train_policy.max_inflight_steps = 5
    issued = []
    while payloads := fetch(item, 2):
        issued.extend(payloads)
    assert [p.weight_version for p in issued] == [0, 1]


def test_unbounded_staleness_disables_the_soft_throttle_but_keeps_the_hard_one():
    cfg = _config(on_policy=False, allowed_outdated_steps=-1)
    cfg.train.train_policy.max_inflight_steps = 3
    # 2 global batches in flight: the soft throttle at (-1 + 1) batches would
    # refuse everything, but it is off.
    item = _controller(cfg, samples_on_the_fly=48, pending_rollouts=0)
    item.weight_version_to_prompt_num = {}
    item._limit_prompt_fetch_to_window = lambda n, **_: n
    payloads, _ = asyncio.run(item._get_batched_prompt_impl(1))
    assert len(payloads) == 1
    assert item._soft_throttle_engaged_since is None
    # 3 global batches in flight reach the hard ceiling.
    item.policy_status_manager.samples_on_the_fly = 72
    assert asyncio.run(item._get_batched_prompt_impl(1)) == ([], False)


# Controller: admission-time and dispatch-time staleness filters.


def test_unbounded_staleness_admits_every_rollout():
    status, _ = drain_fixture.TestTerminalMatrix._manager(0)
    status.config.train.train_policy.allowed_outdated_steps = -1
    status.config.train.sync_weight_interval = 1
    status.current_step = 50
    rollouts = [Rollout(prompt_idx=i, weight_version=0) for i in range(4)]
    assert status.filter_outdated_rollouts(rollouts) == rollouts


def test_bounded_staleness_still_filters_old_rollouts():
    status, _ = drain_fixture.TestTerminalMatrix._manager(0)
    status.config.train.train_policy.allowed_outdated_steps = 1
    status.config.train.sync_weight_interval = 1
    status.current_step = 50
    status.samples_on_the_fly = 4
    rollouts = [Rollout(prompt_idx=i, weight_version=0) for i in range(4)]
    assert status.filter_outdated_rollouts(rollouts) == []


def test_unbounded_staleness_skips_the_dispatch_time_recheck():
    status, _ = drain_fixture.TestTerminalMatrix._manager(0)
    status.config.train.train_policy.allowed_outdated_steps = -1
    status.current_step = 50
    old = Rollout(prompt_idx=0, weight_version=0)
    status.rollout_buffer.put(old)
    status._revalidate_rollouts_before_dispatch()
    assert status.rollout_buffer.qsize() == 1


# Rollout workers: the prompt version gates.


def worker(allowed_outdated_steps, current_weight_version=0):
    item = object.__new__(Worker)
    item.config = SimpleNamespace(
        train=SimpleNamespace(
            train_policy=SimpleNamespace(allowed_outdated_steps=allowed_outdated_steps)
        ),
        rollout=SimpleNamespace(n_generation=1),
    )
    item.current_weight_version = current_weight_version
    item._prompt_queue = Queue(maxsize=2)
    item.scheduler = SimpleNamespace(
        is_busy=lambda: False,
        max_concurrent_requests=8,
        pending_tasks=lambda: 0,
        active_tasks=lambda: 0,
        put_rollout_batch=Mock(),
    )
    item.request_new_prompts = Mock(return_value=False)
    item.rank_in_rollout_repicas = 0
    return item


@pytest.mark.parametrize("allowed, fed", [(-1, 1), (0, 0), (9, 1)])
def test_stream_feed_gate_follows_the_staleness_tolerance(allowed, fed):
    item = worker(allowed)
    item._prompt_queue.put([RLPayload(prompt_idx=3, weight_version=9)])
    count, end = item._stream_generation_feed_prompts(1, item._prompt_queue)
    assert (count, end) == (fed, False)
    assert item._prompt_queue.qsize() == 1 - fed


@pytest.mark.parametrize("allowed, generated", [(-1, True), (0, False)])
def test_main_loop_gate_follows_the_staleness_tolerance(allowed, generated):
    item = worker(allowed)
    item.global_rank = 0
    item.replica_name = "inflight-test"
    item._prompt_fetch_lock = threading.Lock()
    item._prompt_queue.put([RLPayload(prompt_idx=3, weight_version=9)])
    item.config.train.local_dataset = False
    item.config.train.train_policy.data_dispatch_as_rank_in_mesh = False
    item.config.rollout.prefetch_rollout = False
    item.config.rollout.async_r2r_sync = "disabled"
    item.api_client = SimpleNamespace(get_next_prompt=Mock(return_value=([], False)))
    item.state = State()
    item.state.set_weight_synced()
    item.shutdown_signal = threading.Event()
    item.validation_flag = threading.Event()
    item._is_async_rollout = False
    item.batch_size = 1
    item.should_report = False
    item.report_rollouts = Mock(return_value=(None, False, None, True))
    item._bind_prefetch_context_once = Mock()
    item._maybe_emit_mainloop_summary = Mock()
    item.one_step_generation = Mock(side_effect=item._prompt_queue.get_nowait)
    turns = []

    def consume(**kwargs):
        turns.append(1)
        if len(turns) == 3:
            item.shutdown_signal.set()

    item.consume_command = consume
    item._main_loop_impl()
    assert item.one_step_generation.called is generated
    assert (item._mainloop_branch_counts["version_fail"] > 0) is not generated
