# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failed rollout work: log before teardown and the opt-in exit watchdog."""

import threading
from types import SimpleNamespace

import pydantic
import pytest

from cosmos_rl.policy.config import Config, RolloutConfig
from cosmos_rl.rollout.worker import rollout_control


class WorkFailure(RuntimeError):
    pass


def make_worker(events, *, fail, exit_timeout_s=None, shutdown=None):
    worker = rollout_control.DisaggregatedRolloutControlWorker.__new__(
        rollout_control.DisaggregatedRolloutControlWorker
    )
    worker.replica_name = "test"
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(failure_exit_timeout_s=exit_timeout_s)
    )

    def work_impl():
        events.append("work")
        if fail:
            raise WorkFailure("work failed")

    worker._work_impl = work_impl
    worker.handle_shutdown = shutdown or (lambda: events.append("teardown"))
    return worker


@pytest.fixture
def recorded(monkeypatch):
    events = []
    monkeypatch.setattr(
        rollout_control.logger,
        "exception",
        lambda message, *args: events.append(("logged", message % args)),
    )
    monkeypatch.setattr(
        rollout_control,
        "_arm_failure_exit_watchdog",
        lambda timeout_s, name: events.append(("watchdog", timeout_s, name)),
    )
    return events


def test_failure_is_logged_before_teardown_and_reraised(recorded):
    worker = make_worker(recorded, fail=True)
    with pytest.raises(WorkFailure, match="work failed"):
        worker.work()
    assert recorded[0] == "work"
    assert recorded[1][0] == "logged" and "test work() failed" in recorded[1][1]
    assert recorded[2:] == ["teardown"]


def test_watchdog_is_armed_before_teardown_only_when_configured(recorded):
    worker = make_worker(recorded, fail=True, exit_timeout_s=120.0)
    with pytest.raises(WorkFailure):
        worker.work()
    assert recorded[2:] == [("watchdog", 120.0, "test"), "teardown"]


def test_success_path_neither_logs_nor_arms_watchdog(recorded):
    worker = make_worker(recorded, fail=False, exit_timeout_s=120.0)
    worker.work()
    assert recorded == ["work", "teardown"]


def test_watchdog_exits_when_teardown_blocks(monkeypatch):
    exited = threading.Event()
    codes = []

    def fake_exit(code):
        codes.append(code)
        exited.set()

    monkeypatch.setattr(rollout_control.os, "_exit", fake_exit)
    release = threading.Event()
    worker = make_worker(
        [],
        fail=True,
        exit_timeout_s=0.05,
        shutdown=lambda: release.wait(5),
    )

    result = []
    runner = threading.Thread(target=lambda: result.append(_run(worker)))
    runner.start()
    try:
        assert exited.wait(2), "watchdog did not fire while teardown blocked"
        assert codes == [1]
    finally:
        release.set()
        runner.join(5)
    assert result == [WorkFailure]


def test_watchdog_is_a_daemon_timer(monkeypatch):
    monkeypatch.setattr(rollout_control.os, "_exit", lambda code: None)
    timer = rollout_control._arm_failure_exit_watchdog(60.0, "test")
    try:
        assert timer.daemon and timer.is_alive()
    finally:
        timer.cancel()


def test_watchdog_flushes_logs_and_stdio_before_exit(monkeypatch):
    import logging

    events = []
    exited = threading.Event()

    class RecordingHandler(logging.Handler):
        def emit(self, record):
            events.append("emit")

        def flush(self):
            events.append("handler")

    class RecordingStream:
        def __init__(self, name):
            self.name = name

        def flush(self):
            events.append(self.name)

    def fake_exit(code):
        events.append(("exit", code))
        exited.set()

    monkeypatch.setattr(rollout_control.logger, "handlers", [RecordingHandler()])
    monkeypatch.setattr(rollout_control.sys, "stdout", RecordingStream("stdout"))
    monkeypatch.setattr(rollout_control.sys, "stderr", RecordingStream("stderr"))
    monkeypatch.setattr(rollout_control.os, "_exit", fake_exit)

    rollout_control._arm_failure_exit_watchdog(0.02, "test")
    assert exited.wait(2), "watchdog did not fire"
    assert events == ["emit", "handler", "stdout", "stderr", ("exit", 1)]


@pytest.mark.parametrize("bad_value", [0, -1, float("inf"), float("nan")])
def test_config_default_disables_exit_and_rejects_invalid_values(bad_value):
    assert Config().rollout.failure_exit_timeout_s is None
    assert RolloutConfig(failure_exit_timeout_s=120).failure_exit_timeout_s == 120.0
    with pytest.raises(pydantic.ValidationError):
        RolloutConfig(failure_exit_timeout_s=bad_value)


def _run(worker):
    try:
        worker.work()
    except WorkFailure:
        return WorkFailure
    return None
