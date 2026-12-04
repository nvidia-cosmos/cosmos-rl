# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``train.initial_weight_sync_check`` decides the first P2R's weight check."""

from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import pytest

from cosmos_rl.dispatcher.command import PolicyToRolloutUnicastCommand
from cosmos_rl.dispatcher.data.data_fetcher import ControllerDataFetcher
from cosmos_rl.dispatcher.status import PolicyStatusManager
from cosmos_rl.policy.config import TrainingConfig


@pytest.fixture(autouse=True)
def no_dataset(monkeypatch):
    monkeypatch.setattr(ControllerDataFetcher, "load_dataset", lambda self: None)
    monkeypatch.setattr(PolicyStatusManager, "recompute_total_steps", lambda self: None)


def controller(enabled):
    """The status manager of one controller, set up as the controller does."""
    config = SimpleNamespace(
        train=SimpleNamespace(
            initial_weight_sync_check=enabled,
            resume=False,
            train_policy=SimpleNamespace(type="grpo"),
        )
    )
    status = PolicyStatusManager()
    status.setup(
        config,
        redis_handler=Mock(),
        data_fetcher=ControllerDataFetcher(config),
        remain_samples_num=0,
        samples_per_epoch=0,
    )
    return status


def published_checks(status, count):
    """Trigger ``count`` P2R transfers and return each one's check flag."""
    redis = Mock()
    for _ in range(count):
        PolicyToRolloutUnicastCommand.trigger(
            src_replica=SimpleNamespace(name="policy"),
            dst_replica=SimpleNamespace(
                name="rollout", weights_loaded_in_view_of_command=False
            ),
            src_replica_size=1,
            dst_replica_size=1,
            weight_step=0,
            total_steps=None,
            redis_handler=redis,
            do_weight_sync_check=status.take_weight_sync_check(),
        )
    # Each transfer is published to its source and its destination.
    packed = [call.args[0] for call in redis.publish_command.call_args_list[::2]]
    return [msgpack.unpackb(p)["do_weight_sync_check"] for p in packed]


def test_default_keeps_the_check():
    assert TrainingConfig().initial_weight_sync_check is True


def test_enabled_checks_only_the_first_transfer():
    assert published_checks(controller(enabled=True), 2) == [True, False]


def test_disabled_skips_the_first_transfer_check():
    assert published_checks(controller(enabled=False), 2) == [False, False]


def test_each_controller_owns_its_check():
    # A controller that opts out must not switch the check off for another
    # controller in the same process, whichever is built first.
    disabled = controller(enabled=False)
    enabled = controller(enabled=True)
    assert published_checks(disabled, 1) == [False]
    assert published_checks(enabled, 1) == [True]


def test_setup_falls_back_to_config_when_data_fetcher_omits_flag():
    config = SimpleNamespace(
        train=SimpleNamespace(
            initial_weight_sync_check=False,
            resume=False,
            train_policy=SimpleNamespace(type="grpo"),
        )
    )
    status = PolicyStatusManager()
    status.setup(
        config,
        redis_handler=Mock(),
        data_fetcher=SimpleNamespace(),
        remain_samples_num=0,
        samples_per_epoch=0,
    )
    assert published_checks(status, 1) == [False]
