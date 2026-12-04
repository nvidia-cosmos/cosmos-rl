# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Controller and rollout application hooks fire at their documented points."""

import asyncio
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from cosmos_rl.dispatcher.controller import Controller
from cosmos_rl.dispatcher.data.schema import Rollout
from cosmos_rl.dispatcher.status import controller_application_callbacks
from cosmos_rl.rollout.rollout_base import RolloutBase
from cosmos_rl.rollout.worker import weight_sync as ws
from cosmos_rl.rollout.worker.colocated.rollout_control import (
    ColocatedRolloutControlWorker,
)
from cosmos_rl.rollout.worker.rollout_control import DisaggregatedRolloutControlWorker
from cosmos_rl.utils.application_callbacks import CallbackRegistration
import test_terminal_drain_protocol as fixture
from test_weight_adoption import device, make_worker  # noqa: F401


def _telemetry(events):
    return CallbackRegistration(
        lambda **values: events.append(values), policy="best_effort"
    )


def _drained(callbacks, events):
    # Closing joins each best-effort worker after it drains its queue.
    callbacks.close()
    return events


def _status(accepted_count, hooks):
    status, _ = fixture.TestTerminalMatrix._manager(accepted_count)
    status.application_callbacks = controller_application_callbacks(hooks)
    return status


def test_registration_policies_are_checked_at_setup():
    with pytest.raises(ValueError, match="best_effort"):
        controller_application_callbacks({"trainer_rollout_wait": Mock()})
    controller_application_callbacks({"trainer_rollout_wait": _telemetry([])}).close()


def test_trainer_short_of_rollouts_reports_waiting():
    events = []
    status = _status(1, {"trainer_rollout_wait": _telemetry(events)})
    status.try_trigger_data_fetch_and_training()
    assert status.current_step == 0
    assert _drained(status.application_callbacks, events) == [
        {"waiting": True, "pending_rollouts": 1, "required_rollouts": 2}
    ]


def test_dispatching_or_busy_trainer_reports_not_waiting():
    events = []
    status = _status(2, {"trainer_rollout_wait": _telemetry(events)})
    status.try_trigger_data_fetch_and_training()
    assert status.current_step == 1
    # Training is in flight and the buffer is empty: busy, not waiting.
    status.try_trigger_data_fetch_and_training()
    assert (
        _drained(status.application_callbacks, events)
        == [{"waiting": False, "pending_rollouts": 0, "required_rollouts": 2}] * 2
    )


def test_stale_buffer_short_after_recheck_reports_waiting():
    events = []
    status = _status(0, {"trainer_rollout_wait": _telemetry(events)})
    status.current_step = 1
    status.config.train.train_policy.allowed_outdated_steps = 0
    status.samples_on_the_fly = 2
    status.rollout_buffer.put(Rollout(prompt_idx=0, weight_version=0))
    status.rollout_buffer.put(Rollout(prompt_idx=1, weight_version=1))
    status.try_trigger_data_fetch_and_training()
    assert status.current_step == 1
    assert _drained(status.application_callbacks, events) == [
        {"waiting": True, "pending_rollouts": 1, "required_rollouts": 2}
    ]


def test_colocated_trainer_reports_no_rollout_wait():
    events = []
    status = _status(1, {"trainer_rollout_wait": _telemetry(events)})
    status.config.mode = "colocated"
    status.try_trigger_data_fetch_and_training()
    assert _drained(status.application_callbacks, events) == []


def test_outdated_filtering_reports_ingest_and_dispatch_drops():
    events = []
    status = _status(0, {"outdated_rollouts_filtered": _telemetry(events)})
    status.current_step = 1
    status.config.train.train_policy.allowed_outdated_steps = 0
    status.config.train.sync_weight_interval = 1
    status.samples_on_the_fly = 4
    accepted = status.filter_outdated_rollouts(
        [Rollout(prompt_idx=index, weight_version=1) for index in range(2)]
        + [Rollout(prompt_idx=2, weight_version=0)]
    )
    assert len(accepted) == 2
    status.rollout_buffer.put(Rollout(prompt_idx=3, weight_version=0))
    status.rollout_buffer.put(accepted[0])
    status.try_trigger_data_fetch_and_training()
    assert _drained(status.application_callbacks, events) == [
        {"stage": "ingest", "accepted": 2, "dropped": 1},
        {"stage": "dispatch", "accepted": 1, "dropped": 1},
    ]


def _controller(
    events,
    mode="disaggregated",
    max_inflight_steps=3,
    allowed_outdated_steps=-1,
    outdated_rollout_fetch_batch_size=0,
):
    status = _status(0, {"rollout_dispatch_inflight": _telemetry(events)})
    status.samples_on_the_fly = 5
    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(
        mode=mode,
        rollout=SimpleNamespace(rollout_only=False),
        train=SimpleNamespace(
            train_batch_per_replica=4,
            train_policy=SimpleNamespace(
                type="grpo",
                max_inflight_steps=max_inflight_steps,
                allowed_outdated_steps=allowed_outdated_steps,
                outdated_rollout_fetch_batch_size=outdated_rollout_fetch_batch_size,
            ),
        ),
    )
    controller.policy_status_manager = status
    controller._get_batched_prompt_impl = AsyncMock(return_value=(["prompt"], False))
    return controller


@pytest.mark.parametrize(
    "max_inflight_steps,allowed_outdated_steps,fetch_batch_size,ceiling",
    [
        (3, -1, 0, 12),
        (None, -1, 0, None),
        # The prompt window caps the steps at allowed_outdated_steps + 1.
        (3, 1, 0, 8),
        (None, 1, 0, 8),
        # A soft-throttle overflow batch lifts that cap.
        (3, 1, 16, 12),
    ],
)
def test_training_dispatch_reports_the_window_inflight_ceiling(
    max_inflight_steps, allowed_outdated_steps, fetch_batch_size, ceiling
):
    events = []
    controller = _controller(
        events,
        max_inflight_steps=max_inflight_steps,
        allowed_outdated_steps=allowed_outdated_steps,
        outdated_rollout_fetch_batch_size=fetch_batch_size,
    )
    assert asyncio.run(controller.get_batched_prompt(2)) == (["prompt"], False)
    asyncio.run(controller.get_batched_prompt(2, validation_step=1))
    assert _drained(controller.policy_status_manager.application_callbacks, events) == [
        {"inflight_rollouts": 5, "inflight_ceiling": ceiling}
    ]


def test_a_closed_telemetry_registry_does_not_fail_dispatch():
    # invoke raises once the registry is closed, as during shutdown.
    controller = _controller([])
    controller.policy_status_manager.application_callbacks.close()
    assert asyncio.run(controller.get_batched_prompt(2)) == (["prompt"], False)


def test_colocated_dispatch_reports_no_inflight_rollouts():
    events = []
    controller = _controller(events, mode="colocated")
    asyncio.run(controller.get_batched_prompt(2))
    assert (
        _drained(controller.policy_status_manager.application_callbacks, events) == []
    )


def test_checkpoint_actor_dispatch_reports_its_own_inflight_ceiling():
    events = []
    controller = _controller(
        events,
        max_inflight_steps=4,
        allowed_outdated_steps=1,
        outdated_rollout_fetch_batch_size=0,
    )
    controller.config.execution = SimpleNamespace(
        actor=SimpleNamespace(weight_source="checkpoint")
    )
    assert asyncio.run(controller.get_batched_prompt(2)) == (["prompt"], False)
    assert _drained(controller.policy_status_manager.application_callbacks, events) == [
        {"inflight_rollouts": 5, "inflight_ceiling": 16}
    ]


def test_status_shutdown_and_controller_lifespan_close_telemetry_callbacks(monkeypatch):
    from cosmos_rl.dispatcher import run_web_panel

    events = []
    status = _status(1, {"trainer_rollout_wait": _telemetry(events)})
    status.try_trigger_data_fetch_and_training()
    status.shutdown()
    assert status.application_callbacks._closed
    assert events == [{"waiting": True, "pending_rollouts": 1, "required_rollouts": 2}]

    lifespan_events = []
    lifespan_status = _status(1, {"trainer_rollout_wait": _telemetry(lifespan_events)})
    lifespan_status.try_trigger_data_fetch_and_training()
    fake_controller = SimpleNamespace(
        policy_status_manager=lifespan_status,
        rollout_status_manager=SimpleNamespace(
            maintain_life_status=lambda _p: None,
            rollout_replicas={},
        ),
        redis_controller=None,
        completion_admission=None,
    )
    monkeypatch.setattr(run_web_panel, "controller", fake_controller)

    async def run_lifespan():
        async with run_web_panel.lifespan(run_web_panel.app):
            pass

    asyncio.run(run_lifespan())
    assert lifespan_status.application_callbacks._closed
    assert lifespan_events == [
        {"waiting": True, "pending_rollouts": 1, "required_rollouts": 2}
    ]


def _rollout_worker(cls):
    from cosmos_rl.rollout import State

    worker = object.__new__(cls)
    worker.rollout = Mock(spec=RolloutBase)
    worker.replica_name = "rollout-0"
    worker.current_weight_version = 0
    worker.state = State()
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(async_r2r_sync="disabled", broadcast_all_params=False),
        validation=SimpleNamespace(enable=False, val_before_train=False, freq=1),
    )
    worker._paused_async_live_weights = nullcontext
    worker.inference_stream = None
    worker.validation_flag = threading.Event()
    worker.shutdown_signal = threading.Event()
    return worker


def _applied(worker):
    return [call.args[0] for call in worker.rollout.on_weights_applied.call_args_list]


def test_base_rollout_ignores_applied_weights():
    assert RolloutBase.on_weights_applied(Mock(), 3) is None


def test_disaggregated_r2r_reports_applied_weights_inside_pause_before_ready():
    # The P2R report is covered in test_p2r_weight_version.py.
    from contextlib import contextmanager

    worker = _rollout_worker(DisaggregatedRolloutControlWorker)
    events = []

    @contextmanager
    def paused():
        events.append("pause")
        yield
        events.append("resume")

    worker._paused_async_live_weights = paused
    original_set_ready = worker.state.set_weight_synced

    def record_ready():
        events.append(("ready", worker.current_weight_version))
        original_set_ready()

    worker.state.set_weight_synced = record_ready
    worker.rollout.on_weights_applied.side_effect = lambda version: events.append(
        (
            "applied",
            version,
            worker.current_weight_version,
            worker.state.weight_synced(),
        )
    )
    worker.broadcast_to_all_rollout_replica(
        SimpleNamespace(
            src_replica_name="rollout-0",
            dst_replica_names=["rollout-0"],
            trainable_only=False,
            weight_step=4,
            total_steps=10,
            replica_should_stop=lambda: False,
        )
    )
    worker.broadcast_to_all_rollout_replica(
        SimpleNamespace(
            src_replica_name="rollout-0",
            dst_replica_names=["rollout-0"],
            trainable_only=True,
            weight_step=None,
            total_steps=10,
            replica_should_stop=lambda: False,
        )
    )
    assert events == [
        "pause",
        ("applied", 4, 4, False),
        ("ready", 4),
        "resume",
        "pause",
        "resume",
    ]


def test_disaggregated_r2r_hook_failure_latches_async_pause_and_withholds_readiness():
    from contextlib import contextmanager

    worker = _rollout_worker(DisaggregatedRolloutControlWorker)
    paused_calls = []

    @contextmanager
    def scheduler_paused(**_kwargs):
        paused_calls.append("enter")
        yield
        paused_calls.append("exit")

    worker.scheduler = SimpleNamespace(
        paused=scheduler_paused,
        pause=lambda: paused_calls.append("latched_pause"),
    )
    worker.rollout.synchronize_generation = Mock()
    worker.rollout.on_weights_applied.side_effect = RuntimeError("hook failed")
    worker._paused_async_live_weights = (
        DisaggregatedRolloutControlWorker._paused_async_live_weights.__get__(worker)
    )
    with pytest.raises(RuntimeError, match="hook failed"):
        worker.broadcast_to_all_rollout_replica(
            SimpleNamespace(
                src_replica_name="rollout-0",
                dst_replica_names=["rollout-0"],
                trainable_only=False,
                weight_step=4,
                total_steps=10,
                replica_should_stop=lambda: False,
            )
        )
    assert worker._async_weight_write_failed is True
    assert "latched_pause" in paused_calls
    assert not worker.state.weight_synced()


def test_async_r2r_reports_at_buffer_adoption_not_at_enqueue(device):  # noqa: F811
    worker, _ = make_worker(device, tied=False)
    worker._execute_rollout_broadcast = Mock()
    worker._paused_async_live_weights = nullcontext
    worker.broadcast_to_all_rollout_replica(
        SimpleNamespace(src_replica_name=worker.replica_name, weight_step=7)
    )
    worker.rollout.on_weights_applied.assert_not_called()
    worker._weight_sync_thread._execute_p2r(SimpleNamespace(weight_step=7))
    ws.sync_buffer_to_live(worker)
    worker.rollout.on_weights_applied.assert_called_once_with(7)


def test_colocated_p2r_and_r2r_report_applied_weights():
    worker = _rollout_worker(ColocatedRolloutControlWorker)
    worker.lazy_initialize_rollout_engine = Mock()
    worker.api_client = SimpleNamespace(get_policy_model=Mock())
    worker.state = Mock()
    worker.policy_to_rollout_unicast(
        SimpleNamespace(
            dst_replica_name="rollout-0", src_replica_name="p", weight_step=2
        )
    )
    worker.broadcast_to_all_rollout_replica(
        SimpleNamespace(
            src_replica_name="rollout-0",
            weight_step=3,
            total_steps=10,
            replica_should_stop=lambda: False,
        )
    )
    assert _applied(worker) == [2, 3]
