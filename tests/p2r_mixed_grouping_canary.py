# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Four-GPU P2R transfer with a different NCCL grouping on every rank.

Ranks 0-1 send as policy ranks, ranks 2-3 receive as rollout ranks, over one
communicator. Each rank walks ``iter_p2r_sync_rounds`` with its own groups per
round and groups a round with ``nccl_group`` as the production loops do. The
transfer plan is the random one from ``test_p2r_round_schedule.py``: groups
with several shards and groups a rank holds no shard of. Every received tensor
is checked. Run with Python on a node with four GPUs:

    python tests/p2r_mixed_grouping_canary.py --case auto
"""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.distributed as dist

from cosmos_rl.utils import pynccl
from test_p2r_round_schedule import build_transfer_plan, rank_rounds

POLICY_RANKS = 2
ROLLOUT_RANKS = 2
#: Groups per round of (policy 0, policy 1, rollout 0, rollout 1).
CASES = {
    # train.p2r_sync_groups_per_round = -1: the policy never groups; one
    # rollout rank grouped all receives, the other found a temporary.
    "auto": (0, 0, 64, 0),
    # Uneven explicit sizes on every rank.
    "uneven": (3, 0, 8, 1),
}


def shard_tensor(group_index, shard_index, device):
    numel = 1024 * (1 + group_index % 3)
    return torch.full(
        (numel,),
        float(group_index * 10 + shard_index),
        dtype=torch.bfloat16,
        device=device,
    )


def worker(case):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    rank = dist.get_rank()
    assert dist.get_world_size() == POLICY_RANKS + ROLLOUT_RANKS
    uid = [pynccl.create_nccl_uid() if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = pynccl.create_nccl_comm(
        uid[0], rank, POLICY_RANKS + ROLLOUT_RANKS, timeout_ms=30_000
    )
    role, local = (
        ("policy", rank) if rank < POLICY_RANKS else ("rollout", rank - POLICY_RANKS)
    )
    groups_per_round = CASES[case][rank]
    plan = build_transfer_plan(
        seed=7, policy_ranks=POLICY_RANKS, rollout_ranks=ROLLOUT_RANKS, groups=96
    )
    stream = torch.cuda.Stream()
    received = []
    ops = 0
    for sync_round in rank_rounds(plan, role, local, groups_per_round):
        with torch.cuda.stream(stream):
            with (
                pynccl.nccl_group(comm, timeout_ms=30_000)
                if groups_per_round > 0
                else nullcontext()
            ):
                for kind, policy, rollout, _, group_index, shard_index in sync_round:
                    expected = shard_tensor(group_index, shard_index, "cuda")
                    if kind == "send":
                        pynccl.nccl_send(
                            expected, POLICY_RANKS + rollout, comm, stream=stream
                        )
                    else:
                        tensor = torch.zeros_like(expected)
                        pynccl.nccl_recv(tensor, policy, comm, stream=stream)
                        received.append((tensor, expected))
                    ops += 1
    stream.synchronize()
    for tensor, expected in received:
        torch.testing.assert_close(tensor, expected)
    print(
        f"P2R_MIXED_GROUPING_PASS rank={rank} groups_per_round={groups_per_round} "
        f"ops={ops} verified={len(received)}",
        flush=True,
    )
    dist.barrier()
    pynccl.nccl_abort(comm)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.case)
        return
    world_size = POLICY_RANKS + ROLLOUT_RANKS
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world_size}",
            str(Path(__file__).resolve()),
            "--worker",
            "--case",
            args.case,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                p
                for p in (
                    str(Path(__file__).resolve().parent),
                    os.environ.get("PYTHONPATH", ""),
                )
                if p
            ),
        },
    )
    output = result.stdout + result.stderr
    print(output, end="", flush=True)
    assert result.returncode == 0, result.returncode
    for rank in range(world_size):
        assert f"P2R_MIXED_GROUPING_PASS rank={rank} " in output, rank
    print(f"P2R_MIXED_GROUPING_GATE_PASS case={args.case}", flush=True)


if __name__ == "__main__":
    main()
