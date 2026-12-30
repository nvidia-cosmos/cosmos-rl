# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Grouped trainable-aware R2R broadcast (``rollout.r2r_sync_group_tensors``)."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from cosmos_rl.policy.config import Config
from cosmos_rl.rollout.worker import rollout_control as control
from cosmos_rl.rollout.worker import weight_sync
from cosmos_rl.rollout.worker.rollout_control import DisaggregatedRolloutControlWorker
from test_r2r_command_selection import command, worker


def test_group_option_defaults_off() -> None:
    assert Config().rollout.r2r_sync_group_tensors is False


@pytest.mark.parametrize("trainable_only", [False, True])
@pytest.mark.parametrize("group", [False, True])
def test_trainable_path_groups_only_when_enabled(monkeypatch, trainable_only, group):
    instance, parameters = worker(synced=True, frozen_received=True)
    instance.config.rollout.r2r_sync_group_tensors = group
    native = Mock(return_value=(1, 8))
    monkeypatch.setattr(control, "do_nccl_broadcast_tensors", native)

    instance._execute_rollout_broadcast(command(trainable_only=trainable_only))

    native.assert_called_once()
    selected = native.call_args.args[1]
    expected = [parameters["trainable"]]
    if not trainable_only:
        expected.append(parameters["frozen"])
    assert len(selected) == len(expected)
    assert all(a is b for a, b in zip(selected, expected))
    assert native.call_args.kwargs["group_unpacked"] is group


def test_transfer_selection_names_each_tensor_in_broadcast_order() -> None:
    instance, parameters = worker(synced=True, frozen_received=True)

    assert instance.r2r_transfer_tensors(trainable_only=False) == [
        ("trainable", parameters["trainable"]),
        ("frozen", parameters["frozen"]),
    ]
    assert instance.r2r_transfer_tensors(trainable_only=True) == [
        ("trainable", parameters["trainable"]),
    ]
    instance.prepare_trainable_params.assert_called()


def test_override_replaces_the_broadcast_and_sees_the_command(monkeypatch) -> None:
    received = []

    class StagingWorker(DisaggregatedRolloutControlWorker):
        def broadcast_r2r_tensors(self, broadcast_command, named_tensors, src_rank):
            received.append((broadcast_command, named_tensors, src_rank))
            return len(named_tensors), 0

    instance, parameters = worker(synced=True, frozen_received=True)
    instance.__class__ = StagingWorker
    native = Mock(side_effect=AssertionError("default broadcast must not run"))
    monkeypatch.setattr(control, "do_nccl_broadcast_tensors", native)
    round_command = command(trainable_only=True)

    instance._execute_rollout_broadcast(round_command)

    [(seen_command, named_tensors, src_rank)] = received
    assert seen_command is round_command
    [(name, tensor)] = named_tensors
    assert name == "trainable" and tensor is parameters["trainable"]
    assert src_rank == 0
    assert instance.current_weight_version == 1


def test_grouped_broadcast_copies_back_only_after_the_group_closes() -> None:
    backing = torch.zeros(3, 2)
    noncontiguous = backing.t()
    contiguous = torch.zeros(4)
    events = []

    @contextmanager
    def fake_group(_comm_idx):
        events.append("open")
        yield
        events.append("close")
        # The receives complete when the group closes, so nothing may have
        # been copied into the served parameter yet.
        assert torch.all(backing == 0)

    def fake_broadcast(tensor, _src_rank, _comm_idx):
        events.append("broadcast")
        tensor.fill_(7)

    instance = SimpleNamespace(
        config=SimpleNamespace(rollout=SimpleNamespace(r2r_sync_pack_tensors=False))
    )
    with (
        patch.object(torch.cuda, "stream", side_effect=lambda _stream: nullcontext()),
        patch.object(weight_sync, "nccl_group", side_effect=fake_group),
        patch.object(weight_sync, "nccl_broadcast", side_effect=fake_broadcast),
    ):
        count, nbytes = weight_sync.do_nccl_broadcast_tensors(
            instance,
            [noncontiguous, contiguous],
            src_rank=0,
            comm_idx=3,
            stream=None,
            group_unpacked=True,
        )

    assert events == ["open", "broadcast", "broadcast", "close"]
    assert torch.all(noncontiguous == 7)
    assert torch.all(contiguous == 7)
    assert (count, nbytes) == (2, noncontiguous.nbytes + contiguous.nbytes)
