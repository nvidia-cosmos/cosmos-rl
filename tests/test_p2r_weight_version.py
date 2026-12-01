# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A live P2R versions the rollout weights before it admits generation."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_p2r_temporary_queue import make_worker


def receive(monkeypatch, weight_step, *, current=0, buffered=False):
    worker = make_worker(monkeypatch)
    worker.p2r_collective_manager.setup_manager = Mock()
    worker.p2r_collective_manager.query_nccl_comm_index = Mock(return_value=7)
    worker.rl_mode = "disaggregated"
    # First transfer: the receive plan comes from the controller.
    worker.global_rank = 0
    worker.api_client = SimpleNamespace(post_rollout_shard_recv_insts=lambda rank: [])
    worker.prepare_trainable_params = Mock()
    worker.recv_param_key_n_rank_list = []
    worker.non_trainable_params_received = False
    worker._buffer_writing = buffered
    worker.current_weight_version = current
    # Record the version that generation would see once readiness is published,
    # and the versions reported to the rollout backend before that.
    versions_at_ready = []
    worker.applied_before_ready = []
    worker.state = SimpleNamespace(
        set_weight_synced=lambda: versions_at_ready.append(
            worker.current_weight_version
        )
    )
    worker.rollout = SimpleNamespace(
        on_weights_applied=lambda version: worker.applied_before_ready.append(
            (version, list(versions_at_ready))
        )
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", Mock)
    command = SimpleNamespace(
        src_replica_name="policy",
        dst_replica_name="rollout",
        trainable_only=False,
        weight_step=weight_step,
    )
    worker._execute_p2r_recv(command, Mock())
    return worker, versions_at_ready


@pytest.mark.parametrize("step", [0, 8])
def test_bootstrap_transfer_versions_weights_before_readiness(monkeypatch, step):
    # A resumed bootstrap carries the restored step; generation must never
    # see the default version 0 with the restored weights.
    worker, versions_at_ready = receive(monkeypatch, step)
    assert versions_at_ready == [step]
    assert worker.current_weight_version == step
    # The backend learns the version before the replica admits generation.
    assert worker.applied_before_ready == [(step, [])]


def test_unversioned_transfer_keeps_the_current_version(monkeypatch):
    worker, versions_at_ready = receive(monkeypatch, None, current=3)
    assert versions_at_ready == [3]
    assert worker.applied_before_ready == []
    assert worker.current_weight_version == 3


def test_buffered_transfer_leaves_the_live_version_to_adoption(monkeypatch):
    worker, versions_at_ready = receive(monkeypatch, 8, buffered=True)
    assert versions_at_ready == []
    assert worker.applied_before_ready == []
    assert worker.current_weight_version == 0


def test_older_transfer_is_rejected(monkeypatch):
    with pytest.raises(AssertionError, match="precedes current_weight_version"):
        receive(monkeypatch, 4, current=8)
