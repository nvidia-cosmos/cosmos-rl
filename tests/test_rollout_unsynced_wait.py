# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""The rollout main loop pauses while it waits for its first weights."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

from cosmos_rl.rollout import State
from cosmos_rl.rollout.worker.rollout_control import DisaggregatedRolloutControlWorker
from cosmos_rl.utils import constant


class _RecordingEvent(threading.Event):
    def __init__(self) -> None:
        super().__init__()
        self.timeouts = []

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        return super().wait(timeout)


def test_unsynced_main_loop_waits_between_polls() -> None:
    polls = 5
    worker = object.__new__(DisaggregatedRolloutControlWorker)
    worker.replica_name = "rollout-0"
    worker.api_client = SimpleNamespace(training_fetch_failed=False)
    worker.state = State()
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(async_r2r_sync="disabled", prefetch_rollout=False)
    )
    worker.validation_flag = threading.Event()
    worker.shutdown_signal = _RecordingEvent()
    worker.report_rollouts = Mock()
    worker._maybe_emit_mainloop_summary = Mock()

    def consume_command(cmd_pred=None):
        if worker.consume_command.call_count > polls:
            worker.shutdown_signal.set()

    worker.consume_command = Mock(side_effect=consume_command)

    worker._main_loop_impl()

    assert worker._mainloop_branch_counts["weight_unsynced"] == polls
    assert (
        worker.shutdown_signal.timeouts
        == [constant.COSMOS_ROLLOUT_CMD_WAIT_INTERVAL] * polls
    )
    assert all(timeout > 0 for timeout in worker.shutdown_signal.timeouts)
    worker.report_rollouts.assert_not_called()
