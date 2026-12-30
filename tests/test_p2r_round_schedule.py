# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""P2R rounds make progress when ranks group a different number of groups.

With ``train.p2r_sync_groups_per_round = -1`` the policy sends one group per
round, and each rollout rank picks its own receive grouping. This module models
NCCL point-to-point progress on the rounds that ``iter_p2r_sync_rounds`` yields
and checks that every mix of per-rank grouping completes. An ungrouped
operation blocks its rank until its peer posts the matching operation; a
grouped round posts all its operations at once. ``p2r_mixed_grouping_canary.py``
runs the same transfer plans with real NCCL on four GPUs.
"""

import random
from typing import Dict, List, Tuple

import pytest

from cosmos_rl.utils.parallelism_map import (
    WeightSyncInstructionsGroup,
    iter_p2r_sync_rounds,
)

#: One shard of a parameter group: (policy rank, rollout rank).
Shard = Tuple[int, int]
#: (kind, policy rank, rollout rank, n-th transfer between these two ranks,
#: group index, shard index within the group).
Op = Tuple[str, int, int, int, int, int]


def build_transfer_plan(
    seed: int, policy_ranks: int, rollout_ranks: int, groups: int
) -> List[List[Shard]]:
    """Random parameter groups; a rank may hold no shard of some groups."""
    rng = random.Random(seed)
    return [
        [
            (rng.randrange(policy_ranks), rng.randrange(rollout_ranks))
            for _ in range(rng.randint(1, 3))
        ]
        for _ in range(groups)
    ]


def rank_rounds(
    plan: List[List[Shard]], role: str, rank: int, groups_per_round: int
) -> List[List[Op]]:
    """The NCCL calls one rank issues, as the production send/receive loops do.

    A grouped round is one list of operations posted together. Without
    grouping, every operation is its own round, including the several shards
    of one parameter group.
    """
    pair_counts: Dict[Shard, int] = {}
    ops_by_group: Dict[int, List[Op]] = {}
    for group_index, shards in enumerate(plan):
        for shard_index, (policy, rollout) in enumerate(shards):
            seq = pair_counts.get((policy, rollout), 0)
            pair_counts[(policy, rollout)] = seq + 1
            if (role == "policy" and policy == rank) or (
                role == "rollout" and rollout == rank
            ):
                kind = "send" if role == "policy" else "recv"
                ops_by_group.setdefault(group_index, []).append(
                    (kind, policy, rollout, seq, group_index, shard_index)
                )
    instructions = [
        WeightSyncInstructionsGroup([], sync_group_index=group_index)
        for group_index in sorted(ops_by_group)
    ]
    rounds = []
    for sync_round in iter_p2r_sync_rounds(instructions, groups_per_round):
        ops = [op for inst in sync_round for op in ops_by_group[inst.sync_group_index]]
        if groups_per_round > 0:
            rounds.append(ops)
        else:
            rounds.extend([op] for op in ops)
    return rounds


def completes(rounds_by_rank: Dict[Tuple[str, int], List[List[Op]]]) -> bool:
    """True when every operation completes; False on a deadlock."""
    queues = {rank: [set(r) for r in rounds] for rank, rounds in rounds_by_rank.items()}
    while any(queues.values()):
        posted = [op for rounds in queues.values() if rounds for op in rounds[0]]
        sends = {op[1:4] for op in posted if op[0] == "send"}
        recvs = {op[1:4] for op in posted if op[0] == "recv"}
        matched = sends & recvs
        if not matched:
            return False
        for rounds in queues.values():
            if rounds:
                rounds[0] = {op for op in rounds[0] if op[1:4] not in matched}
                while rounds and not rounds[0]:
                    rounds.pop(0)
    return True


def schedule(plan, policy_sizes, rollout_sizes):
    rounds = {
        ("policy", rank): rank_rounds(plan, "policy", rank, size)
        for rank, size in enumerate(policy_sizes)
    }
    rounds.update(
        {
            ("rollout", rank): rank_rounds(plan, "rollout", rank, size)
            for rank, size in enumerate(rollout_sizes)
        }
    )
    return rounds


SIZES = (0, 1, 2, 3, 64)


@pytest.mark.parametrize("senders_group", [False, True])
def test_any_mix_of_per_rank_grouping_completes(senders_group) -> None:
    for seed in range(400):
        rng = random.Random(seed)
        policy_ranks, rollout_ranks = rng.randint(1, 3), rng.randint(1, 3)
        plan = build_transfer_plan(
            seed, policy_ranks, rollout_ranks, rng.randint(1, 24)
        )
        policy_sizes = [
            rng.choice(SIZES) if senders_group else 0 for _ in range(policy_ranks)
        ]
        rollout_sizes = [rng.choice(SIZES) for _ in range(rollout_ranks)]
        assert completes(schedule(plan, policy_sizes, rollout_sizes)), (
            seed,
            plan,
            policy_sizes,
            rollout_sizes,
        )


def test_the_model_detects_a_crossed_order() -> None:
    # Negative control: two senders that serve the two receivers in opposite
    # orders deadlock when both receivers are ungrouped, and complete once one
    # receiver posts its receives together.
    def crossed(grouped_first_receiver):
        first = [("recv", 1, 0, 0, 0, 0), ("recv", 0, 0, 0, 1, 0)]
        return {
            ("policy", 0): [[("send", 0, 0, 0, 0, 0)], [("send", 0, 1, 0, 1, 0)]],
            ("policy", 1): [[("send", 1, 1, 0, 0, 0)], [("send", 1, 0, 0, 1, 0)]],
            ("rollout", 0): [first]
            if grouped_first_receiver
            else [[op] for op in first],
            ("rollout", 1): [[("recv", 0, 1, 0, 0, 0)], [("recv", 1, 1, 0, 1, 0)]],
        }

    assert not completes(crossed(grouped_first_receiver=False))
    assert completes(crossed(grouped_first_receiver=True))
