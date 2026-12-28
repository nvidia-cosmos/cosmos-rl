# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Two-rank Gloo/FSDP2 parity test with a tiny offline HF model."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from transformers import Qwen2Config, Qwen2ForCausalLM

from cosmos_rl.policy.config import LoraConfig
from cosmos_rl.policy.lora.plugin import LoraInjectedLinear, inject_lora_adapters
from cosmos_rl.policy.model.base import ModelRegistry
from cosmos_rl.policy.model.hf_models import HFModel
from cosmos_rl.policy.model.hf_models.parallelize import (
    apply_fsdp,
    apply_tp,
    parallelize,
)


def _build_policy(config, **overrides):
    with tempfile.TemporaryDirectory() as path:
        config.save_pretrained(path)
        args = SimpleNamespace(
            train=SimpleNamespace(
                force_use_hf=True, master_dtype=None, param_dtype="bfloat16"
            ),
            policy=SimpleNamespace(
                model_name_or_path=path,
                model_max_length=128,
                model_revision=None,
                aux_loss_coeff=0.0,
                trainable_pattern=None,
                freeze_pattern=None,
                lora=None,
                trainable_map=None,
                enable_liger_kernel=False,
            ),
        )
        for key, value in overrides.items():
            setattr(args.policy, key, value)
        # Override only the GPU attention selection for the offline CPU test.
        with patch(
            "cosmos_rl.policy.model.hf_models.pre_hf_models_patch",
            side_effect=lambda cfg: setattr(cfg, "_attn_implementation", "eager"),
        ):
            return ModelRegistry.build_hf_model(args), args


def _check_parity(tie_word_embeddings):
    torch.manual_seed(17)
    dtype = torch.bfloat16
    config = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    rollout = Qwen2ForCausalLM(config).to(dtype).eval()
    policy, args = _build_policy(config)
    model = policy.model
    model.set_attn_implementation("eager")

    def tied():
        return (
            model.get_input_embeddings().weight is model.get_output_embeddings().weight
        )

    assert tied() == tie_word_embeddings
    mesh = init_device_mesh(
        "cpu", (dist.get_world_size(),), mesh_dim_names=("dp_shard_cp",)
    )
    dims = SimpleNamespace(mesh=mesh, dp_replicate_enabled=False, tp_enabled=False)
    apply_fsdp(policy, dims, dtype, torch.float32, pp_enabled=False)
    assert tied() == tie_word_embeddings
    policy._apply(lambda t: torch.empty_like(t, device="cpu") if t.is_meta else t)
    policy.post_to_empty_hook(args)
    assert tied() == tie_word_embeddings
    reference = rollout.state_dict()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.to_local().copy_(
                reference[name].chunk(dist.get_world_size(), dim=0)[dist.get_rank()]
            )
    model.eval()
    ids = torch.tensor([[4, 2, 83, 14, 6, 95]])
    recv, _ = policy.weight_mapper.cosmos_rollout_prepare_recv(rollout)

    assert set(policy.trainable_params) == set(recv)

    def compare():
        with torch.no_grad():
            for name, p in model.named_parameters():
                recv[name].copy_(p.full_tensor())
            logits = model(ids).logits
            other = rollout(ids).logits
            torch.testing.assert_close(logits, other, atol=0, rtol=0)

    compare()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.get_output_embeddings().weight.to_local().detach().clone()
    model(ids, labels=ids).loss.backward()
    opt.step()
    assert not torch.equal(before, model.get_output_embeddings().weight.to_local())
    compare()
    assert tied() == tie_word_embeddings


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        tp_mesh = init_device_mesh(
            "cpu", (dist.get_world_size(),), mesh_dim_names=("tp",)
        )
        tp_policy = _tiny_policy()
        apply_tp(tp_policy, tp_mesh, False, False)
        assert (
            tp_policy.model.get_input_embeddings().weight
            is tp_policy.model.lm_head.weight
        )
        assert tp_policy.model.lm_head.weight.to_local().shape == (16, 16)
        for tied in (True, False):
            _check_parity(tied)
    finally:
        dist.destroy_process_group()


def _tiny_policy(*, tied=True, separate=False):
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
    )
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config)
    if separate:
        # Model the separate registrations left by meta initialization.
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    return HFModel(config, model, type(model))


class TestEmbeddingConfiguration(unittest.TestCase):
    def test_trainability_is_applied_after_meta_tie_restoration(self):
        for key in ("lm_head", "embed_tokens"):
            with self.subTest(key=key):
                policy, _ = _build_policy(
                    _tiny_policy().hf_config, trainable_pattern=[key]
                )
                embedding = policy.model.get_input_embeddings().weight
                self.assertIs(embedding, policy.model.lm_head.weight)
                self.assertTrue(embedding.requires_grad)
                self.assertFalse(
                    policy.model.model.layers[0].self_attn.q_proj.weight.requires_grad
                )

        policy, _ = _build_policy(
            _tiny_policy().hf_config,
            lora=LoraConfig(
                target_modules=["q_proj"], modules_to_save=["embed_tokens"], r=2
            ),
        )
        self.assertTrue(policy.model.lm_head.weight.requires_grad)
        self.assertIs(
            policy.model.lm_head.weight, policy.model.get_input_embeddings().weight
        )
        self.assertTrue(
            policy.model.model.layers[0].self_attn.q_proj.lora_A.weight.is_meta
        )
        policy.apply_trainable({"lm_head.weight": False})
        self.assertFalse(policy.model.get_input_embeddings().weight.requires_grad)

    def test_composite_config_uses_top_level_embedding_contract(self):
        from transformers import LlavaConfig, LlavaForConditionalGeneration

        for tied in (False, True):
            config = LlavaConfig(
                tie_word_embeddings=tied,
                text_config=dict(
                    model_type="llama",
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    tie_word_embeddings=not tied,
                ),
                vision_config=dict(
                    model_type="clip_vision_model",
                    hidden_size=16,
                    intermediate_size=32,
                    num_attention_heads=2,
                    num_hidden_layers=1,
                    image_size=16,
                    patch_size=8,
                ),
            )
            config._attn_implementation = "eager"
            with (
                patch("cosmos_rl.policy.model.hf_models.pre_hf_models_patch"),
                patch(
                    "cosmos_rl.policy.model.hf_models.load_model_class_by_config",
                    return_value=LlavaForConditionalGeneration,
                ),
            ):
                policy = HFModel.from_model_args(config)
            self.assertEqual(policy.text_config.tie_word_embeddings, tied)
            self.assertEqual(policy.restore_tied_embeddings(), tied)
            self.assertEqual(
                policy.model.get_input_embeddings().weight
                is policy.model.get_output_embeddings().weight,
                tied,
            )

    def test_ddp_registration_sees_the_shared_parameter(self):
        policy = _tiny_policy(separate=True)
        dims = SimpleNamespace(
            mesh=SimpleNamespace(ndim=1),
            pp_coord=(0, 1),
            cp_enabled=False,
            tp_enabled=False,
            dp_shard_enabled=False,
            dp_replicate_enabled=True,
        )

        def check(model, *args, **kwargs):
            self.assertIs(
                model.model.get_input_embeddings().weight, model.model.lm_head.weight
            )

        with patch(
            "cosmos_rl.policy.model.hf_models.parallelize.apply_ddp", side_effect=check
        ) as wrap:
            parallelize(
                policy, dims, SimpleNamespace(train=SimpleNamespace(compile=False))
            )
        wrap.assert_called_once()

    def test_tied_output_adapter_is_rejected_before_injection(self):
        for separate in (False, True):
            with self.subTest(separate=separate):
                policy = _tiny_policy(separate=separate)
                config = LoraConfig(target_modules=["q_proj", "lm_head"], r=2)
                with self.assertRaisesRegex(ValueError, "lm_head"):
                    inject_lora_adapters(policy, config)
                self.assertFalse(
                    any("lora_" in n for n, _ in policy.named_parameters())
                )

    def test_output_head_without_tying_and_all_linear_are_supported(self):
        untied, replaced = inject_lora_adapters(
            _tiny_policy(tied=False), LoraConfig(target_modules=["lm_head"], r=2)
        )
        self.assertIn("lm_head", replaced)
        self.assertIsInstance(untied.model.get_output_embeddings(), LoraInjectedLinear)
        tied, replaced = inject_lora_adapters(
            _tiny_policy(), LoraConfig(target_modules="all-linear", r=2)
        )
        self.assertNotIn("lm_head", replaced)
        self.assertTrue(any(name.endswith("q_proj") for name in replaced))
        self.assertIsInstance(
            tied.model.model.layers[0].self_attn.q_proj, LoraInjectedLinear
        )

    def test_single_projection_name_does_not_target_the_head(self):
        _, replaced = inject_lora_adapters(
            _tiny_policy(), LoraConfig(target_modules=["q_proj"], r=2)
        )
        self.assertEqual(replaced, ["model.layers.0.self_attn.q_proj"])

    def test_one_sided_freeze_is_rejected_for_both_initialization_layouts(self):
        for separate in (False, True):
            for name in ("lm_head", "embed_tokens"):
                with self.subTest(separate=separate, name=name):
                    policy = _tiny_policy(separate=separate)
                    with self.assertRaisesRegex(ValueError, "freeze_pattern"):
                        policy.apply_freeze_pattern([name])
            policy = _tiny_policy(separate=separate)
            policy.apply_freeze_pattern(["lm_head", "embed_tokens"])
            policy.restore_tied_embeddings()
            self.assertFalse(policy.model.get_input_embeddings().weight.requires_grad)
            self.assertIs(
                policy.model.get_input_embeddings().weight, policy.model.lm_head.weight
            )


class TestTiedPolicySync(unittest.TestCase):
    def test_nonzero_update_matches_rollout_logits(self):
        with tempfile.TemporaryDirectory() as folder:
            rendezvous = (Path(folder) / "store").as_uri()
            torch.multiprocessing.spawn(_worker, args=(rendezvous,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
