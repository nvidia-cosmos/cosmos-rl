# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import sys
import subprocess
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from cosmos_rl.utils.parallelism_map import build_p2r_sync_group_index
from cosmos_rl.utils.weight_sync import rollout_sync_state_dict


class TestRolloutSyncState(unittest.TestCase):
    def test_missing_trainable_target_is_a_plan_error(self):
        from cosmos_rl.utils.parallelism_map import ParallelizedShardMapper

        mapper = ParallelizedShardMapper(None)
        mapper.trainable_params = ["head.weight"]
        mapper.policy_all_rank_shard_infos = [{"head.weight": {}}]
        mapper.sorted_params_all_rank_policy = [["head.weight"]]
        mapper.pp_rank_map_policy = [0]
        mapper.sync_group_index_by_param = build_p2r_sync_group_index(
            mapper.sorted_params_all_rank_policy, [], []
        )
        mapper.rollout_all_rank_shard_infos = [{"embedding.weight": {}}]
        with self.assertRaisesRegex(ValueError, "head.weight"):
            mapper.generate_parallelized_shard_send_insts_for_policy(0)

        # The receiver can live on another pipeline stage.
        mapper.rollout_all_rank_shard_infos.append({"head.weight": {}})
        import msgpack

        plan = msgpack.unpackb(
            mapper.generate_parallelized_shard_send_insts_for_policy(0)
        )
        self.assertEqual(
            plan[0]["param_instructions"][0]["instructions"][0]["rollout_rank"], 1
        )

    def _lora_plan(self, receive_names):
        from cosmos_rl.policy.lora.plugin import LoraInjectedLinear
        from cosmos_rl.policy.model.hf_models import HFModel
        from cosmos_rl.utils.parallelism_map import ParallelizedShardMapper

        # Use the HF wrapper: its named_parameters() omits the wrapper prefix.
        config = SimpleNamespace(
            model_type="qwen2",
            num_attention_heads=2,
            num_key_value_heads=2,
            hidden_size=4,
        )
        block = nn.Module()
        block.q_proj = LoraInjectedLinear(4, 4, bias=False, r=2)
        block.q_proj.weight.requires_grad_(False)
        policy = HFModel(config, block, type(block))
        mapper = ParallelizedShardMapper(None)
        mapper.trainable_params = policy.trainable_params
        transforms = dict(policy.weight_sync_transforms)
        mapper.policy_all_rank_shard_infos = [dict.fromkeys(transforms, {})]
        mapper.sorted_params_all_rank_policy = [sorted(transforms)]
        mapper.pp_rank_map_policy = [0]
        mapper.sync_group_index_by_param = build_p2r_sync_group_index(
            mapper.sorted_params_all_rank_policy, [], []
        )
        mapper.rollout_all_rank_shard_infos = [dict.fromkeys(receive_names, {})]
        plan = mapper.generate_parallelized_shard_send_insts_for_policy(0)
        return policy, transforms, plan

    def test_merged_lora_only_requires_projection(self):
        import msgpack
        from cosmos_rl.policy.lora.plugin import merge_lora_weights_

        name = "model.q_proj.weight"
        policy, transforms, plan = self._lora_plan([name])
        self.assertEqual(policy.trainable_params, [name])
        self.assertEqual(list(transforms), [name])
        self.assertEqual(
            [
                p["param_name"]
                for group in msgpack.unpackb(plan)
                for p in group["param_instructions"]
            ],
            [name],
        )

        layer = policy.model.q_proj
        with torch.no_grad():
            layer.lora_A.weight.fill_(1)
            layer.lora_B.weight.fill_(1)
            inputs = torch.eye(4)
            expected = layer(inputs)
            merge_lora_weights_(policy)
            torch.testing.assert_close(
                nn.functional.linear(inputs, transforms[name]), expected
            )

    def test_missing_merged_lora_projection_is_a_plan_error(self):
        with self.assertRaisesRegex(ValueError, r"model\.q_proj\.weight"):
            self._lora_plan(["model.other.weight"])

    def test_shared_parameter_and_reused_module(self):
        model = nn.Module()
        model.input = nn.Embedding(8, 4)
        model.output = nn.Linear(4, 8)
        model.output.weight = model.input.weight
        model.reused = model.output

        state = rollout_sync_state_dict(model)
        self.assertEqual(list(state), ["input.weight", "output.bias"])
        state["input.weight"].fill_(7)
        self.assertTrue(torch.all(model.reused.weight == 7))
        self.assertIn("output.weight", model.state_dict())

    def test_distinct_parameters_and_buffers_survive(self):
        model = nn.Module()
        backing = torch.ones(4, 4)
        model.left = nn.Parameter(backing[:2])
        model.right = nn.Parameter(backing[2:])
        model.frozen = nn.Parameter(backing[:2].clone(), requires_grad=False)
        model.register_buffer("weight_scale", torch.ones(1))
        model.register_buffer("scratch", torch.empty(1), persistent=False)

        state = rollout_sync_state_dict(model)
        self.assertEqual(list(state), ["left", "right", "frozen", "weight_scale"])
        state["left"].zero_()
        self.assertTrue(torch.all(model.right == 1))

    def test_distinct_parameters_with_identical_storage(self):
        model = nn.Module()
        model.a = nn.Parameter(torch.ones(3))
        model.b = nn.Parameter(model.a.detach())
        self.assertEqual(list(rollout_sync_state_dict(model)), ["a", "b"])

    def test_broadcast_matches_receive_groups(self):
        from cosmos_rl.policy.model.gpt.weight_mapper import GPTWeightMapper
        from cosmos_rl.rollout.example_custom_rollout.example_custom_rollout import (
            ExampleHFRollout,
        )

        model = nn.Module()
        model.qkv_proj = nn.Linear(4, 12, bias=False)
        model.shared = model.qkv_proj
        model.projection = nn.Linear(4, 4, bias=False)
        model.register_buffer("weight_scale", torch.ones(1))
        config = SimpleNamespace(
            num_attention_heads=2, num_key_value_heads=2, hidden_size=4
        )
        mapper = GPTWeightMapper(config)
        recv, groups = mapper.cosmos_rollout_prepare_recv(model)
        self.assertEqual(len(recv), 4)  # Three QKV views and the projection.
        self.assertEqual(len(groups), 2)

        rollout = ExampleHFRollout(
            SimpleNamespace(rollout=None, validation=None), None, torch.device("cpu")
        )
        rollout.set_underlying_model(model)
        rollout._engine_initialized = True
        broadcast = rollout.model_param_map(mapper)
        expected = {mapper.get_unsplited_weight_name(key) for key in recv}
        self.assertEqual(set(broadcast), expected | {"model.weight_scale"})


from subprocess_helpers import wait_all_or_fail


class TestParallelMap(unittest.TestCase):
    def test_parallel_topo_mapper(self):
        """Test ParallelTopoMapper with a mock ParallelismConfig."""
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        # Create the Python command for torchrun
        cmd = [
            "torchrun",
            "--nproc_per_node=1",  # Use 4 GPUs
            "--role=rank",
            "--tee=3",
            "--rdzv_backend=c10d",
            "--rdzv_endpoint=localhost:0",
            os.path.join(cur_dir, "launch_test_worker.py"),
            "--shm_name",
            "-1",  # Use -1 to indicate no need for shared memory
            "--shm_size",
            "-1",  # Use -1 to indicate no need for shared memory size
            "--mode",
            "parallel_map_check",
        ]

        env = dict(os.environ)
        # Start the process
        policy_process = subprocess.Popen(
            cmd,
            stdout=sys.stderr,
            stderr=sys.stderr,
            env=env,
        )
        # stdout/stderr are piped straight to sys.stderr above, so the
        # subprocess output is already on the console; the helper only needs to
        # bound the wait and check the exit code.
        wait_all_or_fail(
            self,
            [policy_process],
            timeout_s=600,
            context="test_parallel_map_check",
        )

    def test_policy_parallelism_extract(self):
        """Test policy parallelism extraction using torchrun."""
        cur_dir = os.path.dirname(os.path.abspath(__file__))

        cases = [
            [2, 1, 2],  # fsdp: 2, tp: 1, pp: 2
            [2, 2, 1],  # fsdp: 2, tp: 2, pp: 1
            [1, 1, 1],  # fsdp: 1, tp: 1, pp: 1
        ]

        for case in cases:
            fsdp = case[0]
            tp = case[1]
            pp = case[2]

            world_size = fsdp * tp * pp  # Total number of processes

            # Create the Python command for torchrun
            cmd = [
                "torchrun",
                f"--nproc_per_node={world_size}",  # Use 4 GPUs
                "--role=rank",
                "--tee=3",
                "--rdzv_backend=c10d",
                "--rdzv_endpoint=localhost:0",
                os.path.join(cur_dir, "launch_test_worker.py"),
                "--shm_name",
                "-1",  # Use -1 to indicate no need for shared memory
                "--shm_size",
                "-1",  # Use -1 to indicate no need for shared memory size
                "--mode",
                "policy_parallelism_extract",
                "--parallel_config",
                f"fsdp:{fsdp};tp:{tp};pp:{pp}",
            ]

            env = dict(os.environ)
            # Start the process
            policy_process = subprocess.Popen(
                cmd,
                stdout=sys.stderr,
                stderr=sys.stderr,
                env=env,
            )
            wait_all_or_fail(
                self,
                [policy_process],
                timeout_s=600,
                context=f"test_policy_parallelism_extract fsdp={fsdp} tp={tp} pp={pp}",
            )

    def test_rollout_parallelism_extract(self):
        """Test rollout parallelism extraction using torchrun."""
        cur_dir = os.path.dirname(os.path.abspath(__file__))

        cases = [[4, 1], [1, 1]]

        for case in cases:
            fsdp = 1  # always FSDP to be 1 for rollout parallelism.
            tp = case[0]
            pp = case[1]
            world_size = fsdp * tp * pp  # Total number of processes

            # Create the Python command for torchrun
            cmd = [
                "torchrun",
                f"--nproc_per_node={world_size}",  # Use 4 GPUs
                "--role=rank",
                "--tee=3",
                "--rdzv_backend=c10d",
                "--rdzv_endpoint=localhost:0",
                os.path.join(cur_dir, "launch_test_worker.py"),
                "--shm_name",
                "-1",  # Use -1 to indicate no need for shared memory
                "--shm_size",
                "-1",  # Use -1 to indicate no need for shared memory size
                "--mode",
                "rollout_parallelism_extract",
                "--parallel_config",
                f"fsdp:{fsdp};tp:{tp};pp:{pp}",
            ]

            env = dict(os.environ)
            # Start the process
            policy_process = subprocess.Popen(
                cmd,
                stdout=sys.stderr,
                stderr=sys.stderr,
                env=env,
            )
            wait_all_or_fail(
                self,
                [policy_process],
                timeout_s=600,
                context=f"test_rollout_parallelism_extract fsdp={fsdp} tp={tp} pp={pp}",
            )


if __name__ == "__main__":
    unittest.main()
