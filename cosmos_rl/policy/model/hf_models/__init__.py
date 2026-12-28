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
import re
import torch
import inspect
from torch import nn
from transformers.utils import quantization_config as transformers_quantization_config
from functools import partial, cached_property
from typing import Tuple, List, Optional, Callable

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from cosmos_rl.utils.util import (
    clear_weight_name,
    safe_deep_getattr,
    load_model_class_by_config,
    reverse_hf_checkpoint_mapping,
    resolve_model_path,
)
from cosmos_rl.utils.transformers_utils import is_transformers_v5
from cosmos_rl.utils.constant import COSMOS_HF_MODEL_TYPES
from cosmos_rl.policy.model.base import BaseModel, ModelRegistry
from cosmos_rl.utils.logging import logger
from cosmos_rl.policy.model.hf_models.weight_converter import convert_weight_from_hf
from cosmos_rl.policy.model.hf_models.weight_mapper import HFModelWeightMapper
from cosmos_rl.utils.parallelism import ParallelDims
from cosmos_rl.policy.config import Config as CosmosConfig
from cosmos_rl.utils.multi_rank_weight_loader import MultiRankWeightLoader
from cosmos_rl.policy.model.hf_models.patch import (
    pre_hf_models_patch,
    post_hf_models_patch,
    sequence_packing_forward_patch,
)


@ModelRegistry.register(HFModelWeightMapper)
class HFModel(BaseModel):
    """
    HFModel Module

    Args:
        hf_config : Model configuration arguments.
        model: model loaded from hf.

    Attributes:
        hf_config : Model configuration arguments.
        model: model loaded from hf.
    """

    @staticmethod
    def supported_model_types():
        return [COSMOS_HF_MODEL_TYPES]

    @staticmethod
    def check_dependency(model_type):
        dependencies = {
            "NemotronH_Nano_VL_V2": ["causal_conv1d", "mamba_ssm", "timm"],
            "nemotron_h": ["causal_conv1d", "mamba_ssm"],
        }
        if model_type in dependencies:
            missing = []
            for dep in dependencies[model_type]:
                try:
                    __import__(dep)
                except ImportError:
                    missing.append(dep)
            if missing:
                raise ImportError(
                    f"Missing dependencies: {', '.join(missing)}. "
                    f"Please install them with `pip install {' '.join(missing)}`."
                )

    def __init__(
        self, hf_config, model, model_class, is_vlm=False, need_dequantization=False
    ):
        super().__init__(hf_config)
        self.hf_config = hf_config
        self.model = model
        # The whole init function in run inside context:
        # with util.cosmos_default_dtype(cosmos_default_dtype)
        # cosmos_default_dtype is config.train.master_dtype
        # Change model to torch.get_default_dtype() will change it precision to config.train.master_dtype
        self.model = self.model.to(dtype=torch.get_default_dtype())
        attn_implementation = getattr(
            self.hf_config, "_attn_implementation", "flash_attention_2"
        )
        try:
            self.model.set_attn_implementation(attn_implementation)
            logger.info(f"Set attn_implementation to {attn_implementation}")
        except Exception as e:
            logger.warning(
                f"Set attn_implementation to {attn_implementation} failed with error: {e}"
            )
        self.model_class = model_class
        self.is_vlm = is_vlm
        self.need_dequantization = need_dequantization
        self.tp_slice_dim_map = None
        self.sequence_packing_forward_patched = None
        if getattr(model, "_checkpoint_conversion_mapping", None):
            if hf_config.model_type in ["R"]:
                logger.warning(
                    f"{hf_config.model_type}'s checkpoint_conversion_mapping do not take effect, "
                    "skip reverse_hf_conversion_mapping"
                )
            else:
                # Reverse HuggingFace checkpoint conversion mapping to align with VLLM weight naming convention
                self.weight_mapper.reverse_hf_conversion_mapping = (
                    reverse_hf_checkpoint_mapping(model._checkpoint_conversion_mapping)
                )
                logger.info(
                    f"reverse_hf_conversion_mapping={self.weight_mapper.reverse_hf_conversion_mapping}"
                )

    def set_gradient_checkpointing_enabled(self, enabled: bool):
        """
        Set the gradient checkpointing enabled flag.
        This is used to enable or disable the gradient checkpointing for the model.
        """
        super().set_gradient_checkpointing_enabled(enabled)
        # Configure gradient checkpointing if enabled
        if self._gradient_checkpointing_enabled:
            self.model.gradient_checkpointing_enable()
            assert self.model.is_gradient_checkpointing, (
                "Gradient checkpointing is not enabled"
            )
            logger.info("Enabled gradient checkpointing for HFModel")

    @cached_property
    def model_forward_valid_kwargs(self):
        if self.hf_config.model_type == "NemotronH_Nano_VL_V2":
            sig = inspect.signature(self.model.generate)
        else:
            sig = inspect.signature(self.model.forward)
        return sig.parameters.keys()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor = None,
        *args,
        **kwargs,
    ):
        kwargs_filtered = {
            k: v for k, v in kwargs.items() if k in self.model_forward_valid_kwargs
        }

        if "valid_input_len" in kwargs:
            kwargs_filtered["valid_input_len"] = kwargs["valid_input_len"]

        out = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            *args,
            **kwargs_filtered,
        )
        return out

    @property
    def image_token_id(self):
        # Retrieve image token ID from either image_token_id or image_token_index attribute
        image_token_id = None
        if self.is_vlm:
            image_token_id = getattr(self.hf_config, "image_token_id", None) or getattr(
                self.vision_config, "image_token_id", None
            )
            if image_token_id is None:
                image_token_id = getattr(
                    self.hf_config, "image_token_index", None
                ) or getattr(self.vision_config, "image_token_index", None)
            if image_token_id is None:
                raise ValueError(f"Can not get image token id from {self.hf_config}")
        return image_token_id

    @property
    def video_token_id(self):
        video_token_id = None
        if self.is_vlm:
            video_token_id = getattr(self.hf_config, "video_token_id", None) or getattr(
                self.vision_config, "video_token_id", None
            )
            if video_token_id is None:
                video_token_id = getattr(
                    self.hf_config, "video_token_index", None
                ) or getattr(self.vision_config, "video_token_index", None)
        return video_token_id

    @property
    def lm_layers(self):
        lm_layers = None
        for path in [
            "layers",
            "model.layers",
            "backbone.layers",  # NemotronH_Nano_VL_V2
            "language_model.layers",  # Qwen3-5
        ]:
            lm_layers = safe_deep_getattr(self.language_model, path, None)
            if lm_layers is not None:
                break
        assert lm_layers is not None, (
            f"Can not get lm layers from {self.language_model}."
        )
        return lm_layers

    @property
    def vision_layers(self):
        vision_layers = None
        if self.vision_model is not None:
            for path in [
                "blocks",  # ClipVisionModel(Llava)
                "vision_model.encoder.layers",  # SiglipVisionModel(Gemma)
                "transformer.layers",  # PixtralVisionModel（Mistral）
                "model.layers",  # Llama4VisionModel
                "encoder.layer",  # InternVLVisionModel(qwen)
                "encoder.layers",  # InternVLVisionModel(gpt-oss)
                "model.blocks",  # NemotronH_Nano_VL_V2
            ]:
                vision_layers = safe_deep_getattr(self.vision_model, path, None)
                if vision_layers is not None:
                    break
            assert vision_layers is not None, (
                f"Can not get vision layers from {self.vision_model}."
            )
        return vision_layers

    @property
    def n_lm_layers(self):
        n_lm_layers = 0
        if hasattr(self.text_config, "num_hidden_layers"):
            n_lm_layers = self.text_config.num_hidden_layers
        else:
            logger.warning(f"Can not get num of llm layers from {self.text_config}.")
        return n_lm_layers

    @property
    def n_vision_layers(self):
        n_vision_layers = 0
        if hasattr(self.vision_config, "num_hidden_layers"):
            n_vision_layers = self.vision_config.num_hidden_layers
        # qwen2.5-vl
        elif hasattr(self.vision_config, "depth"):
            n_vision_layers = self.vision_config.depth
        else:
            logger.warning(
                f"Can not get num of vision model layers from {self.vision_config}."
            )
        return n_vision_layers

    @property
    def text_config(self):
        text_config = None
        if self.is_vlm:
            if hasattr(self.hf_config, "text_config"):
                text_config = self.hf_config.text_config
            elif hasattr(self.hf_config, "llm_config"):
                text_config = self.hf_config.llm_config
            else:
                logger.warning(f"Can not get text config from {self.hf_config}.")
                text_config = self.hf_config
        else:
            text_config = self.hf_config
        return text_config

    @property
    def vision_config(self):
        return self.hf_config.vision_config if self.is_vlm else None

    @property
    def language_model(self):
        language_model = None
        if self.is_vlm:
            if hasattr(self.model, "language_model"):
                language_model = self.model.language_model
            elif hasattr(self.model, "model"):
                language_model = self.model.model
            else:
                raise ValueError(f"Can not get language model from {self.model}.")
        else:
            language_model = self.model
        return language_model

    @property
    def embed_tokens(self):
        embed_tokens = None
        for path in [
            "embed_tokens",
            "model.embed_tokens",
            "embeddings",
            "backbone.embeddings",  # NemotronH_Nano_VL_V2
            "model.embeddings",
            "language_model.embed_tokens",  # Qwen3-5
        ]:
            embed_tokens = safe_deep_getattr(self.language_model, path, None)
            if embed_tokens is not None:
                break
        if embed_tokens is None:
            raise ValueError(f"Can not get embed tokens from {self.language_model}")
        return embed_tokens

    @property
    def vision_model(self):
        vision_model = None
        if self.is_vlm:
            # Extract vision model from various possible attribute names
            for path in [
                "vision_tower",
                "vision_model",
                "visual",
                "model.visual",
            ]:
                vision_model = safe_deep_getattr(self.model, path, None)
                if vision_model is not None:
                    break
            assert vision_model is not None, (
                f"Can not get vision model from {self.model}"
            )
        return vision_model

    @property
    def lm_head(self):
        if getattr(self.language_model, "lm_head", None) is not None:
            return self.language_model.lm_head
        elif getattr(self.model, "lm_head", None) is not None:
            return self.model.lm_head
        else:
            return None

    @property
    def multi_modal_projector(self):
        multi_modal_projector = None
        if self.is_vlm:
            if hasattr(self.model, "multi_modal_projector"):
                multi_modal_projector = self.model.multi_modal_projector
            elif hasattr(self.model, "mlp1"):
                # Handle InternVL architecture's multi-modal projector naming
                multi_modal_projector = self.model.mlp1
            elif hasattr(self.vision_model, "merger"):
                # Handle Qwen-VL architecture where the multi-modal projector is named "merger" and is a submodule of the vision model
                multi_modal_projector = self.vision_model.merger

        return multi_modal_projector

    @property
    def tensor_names_to_skip(self):
        filter_list = []
        if self.hf_config.model_type == "NemotronH_Nano_VL_V2":
            filter_list = [
                "vision_model.radio_model.summary_idxs",
                "vision_model.radio_model.input_conditioner.norm_mean",
                "vision_model.radio_model.input_conditioner.norm_std",
            ]
        elif self.hf_config.model_type in ["qwen3_5", "qwen3_5_moe"]:
            # Skip loading multi token prediction layer for Qwen3-5
            filter_list = [
                "mtp.*",
            ]
        return filter_list

    def _should_skip_tensor(self, name: str) -> bool:
        """Check if tensor name matches any pattern in tensor_names_to_skip (supports regex)."""
        for pattern in self.tensor_names_to_skip:
            # Treat as regex if pattern contains regex metacharacters
            if re.search(r"[*+?\[\](){}|^$\\]", pattern):
                if re.fullmatch(pattern, name):
                    return True
            else:
                if re.fullmatch(re.escape(pattern), name):
                    return True
        return False

    @property
    def delay_cp_slice_inputs(self):
        return self.is_vlm

    @property
    def uses_tied_embeddings(self) -> bool:
        # TorchScript deliberately clones the output weight.
        if getattr(self.hf_config, "torchscript", False):
            return False
        # Composite models can override the text model's default at the top level.
        declared = getattr(self.hf_config, "tie_word_embeddings", None)
        if declared is None:
            declared = getattr(self.text_config, "tie_word_embeddings", False)
        return bool(declared)

    def apply_freeze_pattern(self, freeze_pattern: List[str]) -> dict:
        if self.uses_tied_embeddings and freeze_pattern:
            # Inspect module paths because named_parameters() hides tied aliases.
            inputs = self.model.get_input_embeddings()
            output = self.model.get_output_embeddings()
            if inputs is not None and output is not None:
                names = [
                    f"{name}.weight"
                    for name, module in self.named_modules()
                    if module is inputs or module is output
                ]
                matches = [
                    any(p and re.search(p, name) for p in freeze_pattern)
                    for name in names
                ]
                if any(matches) and not all(matches):
                    raise ValueError(
                        f"freeze_pattern must match both tied embedding weights or neither: {names}"
                    )
        return super().apply_freeze_pattern(freeze_pattern)

    def restore_tied_embeddings(self) -> bool:
        """Restore a declared HF input/output weight tie before optimization."""
        if not self.uses_tied_embeddings:
            return False
        output = self.model.get_output_embeddings()
        inputs = self.model.get_input_embeddings()
        if output is None or inputs is None:
            return False
        source = inputs.weight
        target = output.weight
        if source is not target:
            if (
                source.shape != target.shape
                or source.requires_grad != target.requires_grad
                or source.dtype != target.dtype
                or getattr(source, "placements", None)
                != getattr(target, "placements", None)
            ):
                raise ValueError(
                    "Cannot tie embeddings with incompatible layouts or trainability"
                )
            output.weight = source
        return True

    def post_to_empty_hook(self, cosmos_config: CosmosConfig):
        self.cosmos_config = cosmos_config
        # Materializing meta tensors may replace each registration independently.
        self.restore_tied_embeddings()

    @property
    def parallelize_fn(self):
        from cosmos_rl.policy.model.hf_models.parallelize import parallelize

        return parallelize, self

    def apply_pipeline_split(self, pp_rank, pp_size):
        """
        Apply pipeline split to the model.
        This typically involves splitting the model into multiple stages,
        and moving each stage to a different device.
        """
        assert False, "Pipeline split is not supported for HFModel"

    def load_hf_weights_from_safetensors(
        self,
        model_name_or_path: str,
        parallel_dims: ParallelDims,
        device: torch.device,
        revision: Optional[str] = None,
    ):
        # Initialize multi-rank weight loader
        loader = MultiRankWeightLoader(parallel_dims)

        model_type = self.hf_config.model_type
        model_path = resolve_model_path(model_name_or_path, revision=revision)
        safetensors_files = sorted(
            [f for f in os.listdir(model_path) if f.endswith(".safetensors")]
        )

        self_state_dict = self.model.state_dict()
        self_state_dict = {clear_weight_name(k): v for k, v in self_state_dict.items()}
        lm_head_weight_key = None
        embed_tokens_weight_key = None
        # Find the lm_head and embed_tokens weight keys in the state dict
        for k in self_state_dict.keys():
            if "embed_tokens" in k or "embeddings" in k:
                embed_tokens_weight_key = k
                if lm_head_weight_key is not None:
                    break
            if "lm_head" in k:
                lm_head_weight_key = k
                if embed_tokens_weight_key is not None:
                    break
        assert lm_head_weight_key is not None and embed_tokens_weight_key is not None, (
            "lm_head and embed_tokens weight keys not found in the state dict"
        )
        hf_checkpoint_conversion_mapping = getattr(
            self.model, "_checkpoint_conversion_mapping", None
        )

        # In transformers v5, _checkpoint_conversion_mapping is empty {} and
        # get_model_conversion_mapping() returns WeightRenaming objects whose
        # direction is inconsistent across models.  Instead of relying on
        # those patterns we build a suffix-based lookup table from the model
        # state dict so that checkpoint keys can be matched regardless of any
        # prefix differences introduced by the v5 modular refactoring.
        use_v5_suffix_lookup = (
            is_transformers_v5() and not hf_checkpoint_conversion_mapping
        )
        model_key_by_tail: dict[str, str] = {}
        if use_v5_suffix_lookup:
            # Order matters: longest prefix first so we get the shortest tail.
            _prefixes = (
                "model.language_model.model.",
                "model.language_model.",
                "language_model.model.",
                "language_model.",
                "model.",
                "",
            )
            for model_key in self_state_dict:
                for pfx in _prefixes:
                    if model_key.startswith(pfx):
                        tail = model_key[len(pfx) :]
                        if tail and tail not in model_key_by_tail:
                            model_key_by_tail[tail] = model_key
                            break

        # Name converter function for checkpoint conversion mapping
        def name_converter(name: str) -> str:
            if hf_checkpoint_conversion_mapping:
                for pattern, replacement in hf_checkpoint_conversion_mapping.items():
                    if re.search(pattern, name):
                        return re.sub(pattern, replacement, name)
            elif use_v5_suffix_lookup:
                # Direct match – checkpoint key already matches model key
                if name in self_state_dict:
                    return name
                # Suffix-based lookup – strip common prefixes from the
                # checkpoint key and find the corresponding model key.
                for pfx in _prefixes:
                    if name.startswith(pfx):
                        tail = name[len(pfx) :]
                        if tail and tail in model_key_by_tail:
                            return model_key_by_tail[tail]
                return name
            return name

        # Step 1: Load files in parallel
        rank_tensors, rank_tensor_metadata, weights_of_ckpt_names = (
            loader.load_files_parallel(
                model_path,
                device,
                safetensors_files,
                name_converter=name_converter,
            )
        )

        # Step 2: Gather tensor names and build mapping
        all_tensor_names, tensor_to_rank_map = (
            loader.gather_tensor_names_and_build_mapping(
                weights_of_ckpt_names, rank_tensors
            )
        )

        # Step 3: Process each tensor
        reserved = {}
        for name, tensor in loader.iterate_tensors(
            all_tensor_names,
            tensor_to_rank_map,
            rank_tensors,
            rank_tensor_metadata,
            device,
        ):
            # Skip tensors in the skip list
            if self._should_skip_tensor(name):
                logger.info(f"Skipping {name} because it is in the skip list")
                continue

            # Save embed_tokens tensor for weight tying if needed
            if name == embed_tokens_weight_key:
                reserved[name] = tensor.clone()

            tp_slice_dim = None
            if self.tp_slice_dim_map is not None:
                tp_slice_dim = self.tp_slice_dim_map.get(name, None)
            dest_name, sharded_weight = convert_weight_from_hf(
                tensor,
                name,
                model_type,
                parallel_dims,
                tp_slice_dim=tp_slice_dim,
                hf_config=self.model.config,
            )
            if dest_name is None and sharded_weight is None:
                # Only skip weights that are not loaded, like expert weight not belonging to the current GPU process
                continue
            elif isinstance(dest_name, Callable):
                # For expert weight, `experts.$ID.gate_and_up_projs` -> `experts.gate_and_up_projs[$ID]`
                target_tensor = dest_name(self_state_dict)
            else:
                target_tensor = self_state_dict[dest_name]

            is_dist_tensor = isinstance(target_tensor, torch.distributed.tensor.DTensor)
            local_view = target_tensor.to_local() if is_dist_tensor else target_tensor
            assert local_view.shape == sharded_weight.shape, (
                f"Shape mismatch: {local_view.shape} != {sharded_weight.shape} for {dest_name}"
            )
            with torch.no_grad():
                local_view.data.copy_(sharded_weight)

        # Handle weight tying: lm_head shares weights with embed_tokens
        if (
            lm_head_weight_key not in all_tensor_names
            and embed_tokens_weight_key in all_tensor_names
        ):
            name = lm_head_weight_key
            # All ranks should have embed_tokens_weight_key tensor from Step 3
            assert embed_tokens_weight_key in reserved, (
                f"embed_tokens_weight_key {embed_tokens_weight_key} not found in reserved. "
                f"This should have been saved during Step 3 processing."
            )
            tensor = reserved[embed_tokens_weight_key]

            tp_slice_dim = None
            if self.tp_slice_dim_map is not None:
                tp_slice_dim = self.tp_slice_dim_map.get(name, None)
            dest_name, sharded_weight = convert_weight_from_hf(
                tensor,
                name,
                model_type,
                parallel_dims,
                tp_slice_dim=tp_slice_dim,
                hf_config=self.model.config,
            )
            if dest_name in self_state_dict:
                target_tensor = self_state_dict[dest_name]
                is_dist_tensor = isinstance(
                    target_tensor, torch.distributed.tensor.DTensor
                )
                local_view = (
                    target_tensor.to_local() if is_dist_tensor else target_tensor
                )
                assert local_view.shape == sharded_weight.shape, (
                    f"Shape mismatch: {local_view.shape} != {sharded_weight.shape} for {dest_name}"
                )
                with torch.no_grad():
                    local_view.data.copy_(sharded_weight.to(device))

    def load_hf_weights(
        self,
        model_name_or_path: str,
        parallel_dims: ParallelDims,
        device: torch.device,
        revision: Optional[str] = None,
    ):
        """
        Load weights from a HuggingFace model.

        Args:
            model_path (str): Path to the HuggingFace model.
            parallel_dims (ParallelDims): Parallel dimensions definition.
        """
        model_type = self.hf_config.model_type
        dtype = self.hf_config.torch_dtype
        kwargs = {
            "config": self.hf_config,
            "revision": revision,
            "trust_remote_code": True,
        }
        if self.need_dequantization:
            quantization_config = self.hf_config.quantization_config
            mxfp4_quantization_config = transformers_quantization_config.Mxfp4Config(
                dequantize=True,
                modules_to_not_convert=quantization_config["modules_to_not_convert"],
            )
            kwargs["quantization_config"] = mxfp4_quantization_config

        # Use from_pretrained loading in two scenarios:
        # 1. Model requires dequantization (e.g., gpt-oss)
        # 2. Named buffer reinitialization failed
        load_hf_weights_from_pretrained = self.need_dequantization

        if not load_hf_weights_from_pretrained:
            return self.load_hf_weights_from_safetensors(
                model_name_or_path,
                parallel_dims,
                device,
                revision,
            )

        logger.warning(
            "Loading weights via from_pretrained method - this may take considerable time."
        )

        hf_model = self.model_class.from_pretrained(
            model_name_or_path,
            **kwargs,
        ).to(device="cpu", dtype=dtype)

        hf_state_dict = hf_model.state_dict()

        self_state_dict = self.model.state_dict()
        self_state_dict = {clear_weight_name(k): v for k, v in self_state_dict.items()}

        for name, tensor in hf_state_dict.items():
            if self._should_skip_tensor(name):
                logger.info(f"Skipping {name} because it is in the skip list")
                continue
            tp_slice_dim = None
            if self.tp_slice_dim_map is not None:
                tp_slice_dim = self.tp_slice_dim_map.get(name, None)
            dest_name, sharded_weight = convert_weight_from_hf(
                tensor,
                name,
                model_type,
                parallel_dims,
                tp_slice_dim=tp_slice_dim,
                hf_config=self.model.config,
            )

            target_tensor = self_state_dict[dest_name]
            is_dist_tensor = isinstance(target_tensor, torch.distributed.tensor.DTensor)
            local_view = target_tensor.to_local() if is_dist_tensor else target_tensor
            assert local_view.shape == sharded_weight.shape, (
                f"Shape mismatch: {local_view.shape} != {sharded_weight.shape} for {dest_name}"
            )
            with torch.no_grad():
                local_view.data.copy_(sharded_weight.to(device))

        del hf_model

    def get_position_ids(self, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, int]:
        position_ids = kwargs.get("position_ids", None)
        inputs = kwargs["input_ids"]
        seq_dim_idx = 1 if not self.is_vlm else 2
        return position_ids, inputs, seq_dim_idx

    def separate_model_parts(self) -> List[nn.Module]:
        if not self.is_vlm:
            return [self.model]

        # Optimizer Order:
        # 1. language_model
        # 2. multi_modal_projector (if exists)
        # 3. vision_model
        # 4. other modules that are not included in above 3 parts, e.g., lm_head in some models like Qwen/Qwen3-VL-2B-Instruct, which is not a submodule of language_model.
        parts: List[nn.Module] = (
            [self.language_model, self.vision_model]
            if self.multi_modal_projector is None
            else [self.language_model, self.multi_modal_projector, self.vision_model]
        )
        all_params = set()
        for part in parts:
            all_params.update(set(part.parameters()))

        # Ensure there is not any modules that are ignored in the above two parts
        modules_to_check = list(self.model.children())
        while modules_to_check:
            module = modules_to_check.pop(0)
            # 1. if module === any part, skip
            if any(module is part for part in parts):
                continue
            # 2. if no part is submodule of module, add this module to parts
            elif not any(part in module.modules() for part in parts):
                # in case of some tied that have already been added to parts, e.g., lm_head in `Qwen/Qwen3-VL-2B-Instruct`
                module_params = set(module.parameters())
                if module_params & all_params == module_params:
                    logger.warning(
                        f"All parameters of {module} are shared with other parts, skip adding it to parts to avoid duplication."
                    )
                else:
                    all_params.update(module_params)
                    parts.append(module)
            # 3. else, this module is a parent module of some part, check its children
            else:
                modules_to_check.extend(module.children())
        return parts

    @cached_property
    def _get_nparams_and_flops_fn(
        self, is_vision_model: bool
    ) -> Callable[[int], tuple[int, int]]:
        if is_vision_model:
            nparams = sum(p.numel() for p in self.parameters())
            nparams_embedding = sum(
                sum(p.numel() for p in m.parameters())
                for m in self.children()
                if isinstance(m, nn.Embedding)
            )

            # Reasoning behind the factor of 12 for the self-attention part of the formula:
            # 1. each self-attention has 2 matmul in the forward and 4 in the backward (6)
            # 2. the flash attention does 1 more matmul recomputation in the backward
            #    but recomputation should not be counted in calculating MFU           (+0)
            # 3. each matmul performs 1 multiplication and 1 addition                 (*2)
            # 4. we follow the convention and do not account for sparsity in causal attention
            num_heads = 0
            if hasattr(self.vision_config, "num_attention_heads"):
                num_heads = self.vision_config.num_attention_heads
            elif hasattr(self.vision_config, "num_heads"):
                num_heads = self.vision_config.num_heads
            else:
                logger.warning(f"Can not get num of heads from {self.vision_config}.")
            layers, heads, head_dim = (
                self.n_vision_layers,
                num_heads,
                self.vision_config.hidden_size // num_heads,
            )
            return lambda seq_len: (
                nparams,
                6 * (nparams - nparams_embedding)
                + 12 * layers * heads * head_dim * seq_len,
            )
        else:
            nparams = sum(p.numel() for p in self.parameters())
            nparams_embedding = sum(
                sum(p.numel() for p in m.parameters())
                for m in self.children()
                if isinstance(m, nn.Embedding)
            )
            # Reasoning behind the factor of 12 for the self-attention part of the formula:
            # 1. each self-attention has 2 matmul in the forward and 4 in the backward (6)
            # 2. the flash attention does 1 more matmul recomputation in the backward
            #    but recomputation should not be counted in calculating MFU           (+0)
            # 3. each matmul performs 1 multiplication and 1 addition                 (*2)
            # 4. we follow the convention and do not account for sparsity in causal attention
            layers, heads, head_dim = (
                self.n_lm_layers,
                self.text_config.num_attention_heads,
                self.text_config.hidden_size // self.text_config.num_attention_heads,
            )
            return lambda seq_len: (
                nparams,
                6 * (nparams - nparams_embedding)
                + 12 * layers * heads * head_dim * seq_len,
            )

    def get_nparams_and_flops(self, seq_len: int) -> tuple[int, int]:
        n_params = 0
        n_flops = 0
        if self.vision_model is not None:
            n_params, n_flops = self._get_nparams_and_flops_fn(is_vision_model=True)(
                seq_len
            )

        lm_n_params, lm_n_flops = self._get_nparams_and_flops_fn(is_vision_model=False)(
            seq_len
        )
        n_params += lm_n_params
        n_flops += lm_n_flops
        return n_params, n_flops

    @classmethod
    def from_model_args(cls, hf_config) -> "HFModel":
        """
        Initialize a HFModel model from a HFModelArgs object.

        Args:
            hf_config : hf model config.

        Returns:
            HFModel: HFModel model.

        """
        is_vlm = getattr(hf_config, "vision_config", None) is not None
        model_class = None
        quantization_config = getattr(hf_config, "quantization_config", None)
        need_dequantization = False
        if quantization_config is not None:
            if quantization_config["quant_method"] in ["mxfp4"]:
                assert hasattr(transformers_quantization_config, "Mxfp4Config"), (
                    "Mxfp4Config is not supported in this version of transformers. Please upgrade transformers to version 4.45.0 or higher."
                )
                logger.warning(
                    "We don't support mxfp4 training for HFModel currently, will default to dequantizing the model to bf16/fp16."
                )
                need_dequantization = True
            hf_config.quantization_config["dequantize"] = need_dequantization

        # Some composite models initialize the head from the nested text config.
        # Match the checkpoint's top-level declaration before constructing either weight.
        if is_vlm and getattr(hf_config, "tie_word_embeddings", None) is not None:
            text = getattr(hf_config, "text_config", None) or getattr(
                hf_config, "llm_config", None
            )
            if text is not None and hasattr(text, "tie_word_embeddings"):
                text.tie_word_embeddings = hf_config.tie_word_embeddings

        pre_hf_models_patch(hf_config)

        try:
            model_class = load_model_class_by_config(hf_config)
            model = model_class(hf_config)
        except Exception as e:
            model_class = AutoModelForCausalLM if not is_vlm else AutoModel
            logger.warning(
                f"Got error({e}) when loading {hf_config.model_type}, Using {model_class} instead."
            )
            model = model_class.from_config(hf_config, trust_remote_code=True)

        post_hf_models_patch(hf_config, model)

        return cls(
            hf_config,
            model,
            model_class,
            is_vlm=is_vlm,
            need_dequantization=need_dequantization,
        )

    @classmethod
    def from_pretrained(
        cls,
        hf_config: AutoConfig,
        model_name_or_path: str,
        max_position_embeddings: Optional[int] = None,
    ) -> "HFModel":
        """
        Initialize a HFModel model from a pretrained model.

        Args:
            hf_config (AutoConfig): HuggingFace config.
            model_name_or_path (str): Model name or path to the pretrained model.
            max_position_embeddings (int): Maximum position embeddings.

        Returns:
            HFModel: HFModel model.

        """

        cls.check_dependency(hf_config.model_type)

        if max_position_embeddings is not None:
            hf_config.max_position_embeddings = max_position_embeddings
            if hasattr(hf_config, "text_config") and hasattr(
                hf_config.text_config, "max_position_embeddings"
            ):
                hf_config.text_config.max_position_embeddings = max_position_embeddings
            elif hasattr(hf_config, "llm_config") and hasattr(
                hf_config.llm_config, "max_position_embeddings"
            ):
                hf_config.llm_config.max_position_embeddings = max_position_embeddings

        return cls.from_model_args(hf_config)

    def named_parameters(self, *args, **kwargs):
        return self.model.named_parameters(*args, **kwargs)

    def named_modules(self, *args, **kwargs):
        return self.model.named_modules(*args, **kwargs)

    def parameters(self, *args, **kwargs):
        return self.model.parameters(*args, **kwargs)

    def modules(self, *args, **kwargs):
        return self.model.modules(*args, **kwargs)

    def children(self, *args, **kwargs):
        return self.model.children(*args, **kwargs)

    def named_children(self, *args, **kwargs):
        return self.model.named_children(*args, **kwargs)

    def buffers(self, *args, **kwargs):
        return self.model.buffers(*args, **kwargs)

    def named_buffers(self, *args, **kwargs):
        return self.model.named_buffers(*args, **kwargs)

    @classmethod
    def fqn_filter_for_quantization(cls) -> List[str]:
        llm = [
            "lm_head",
        ]
        visual = [
            "visual",
            "vision_tower",
        ]  # Filter Linear in visual out, they will corrupt the FP8/FP4 Linear.
        return llm + visual

    def check_cp_compatible(self, cp_size: int, tp_size: int):
        assert cp_size == 1, "cp is not supported for HFModel"

    def check_tp_compatible(self, tp_size: int):
        num_attention_heads = self.text_config.num_attention_heads
        num_key_value_heads = self.text_config.num_key_value_heads
        assert num_attention_heads % tp_size == 0, (
            f"{num_attention_heads=} must be divisible by TP size ({tp_size})"
        )
        assert num_key_value_heads % tp_size == 0, (
            f"{num_key_value_heads=} must be divisible by TP size ({tp_size})"
        )

    def check_sequence_packing_compatible(self):
        if self.sequence_packing_forward_patched is None:
            # called only once if patch is successful
            force_sequence_packing = int(os.environ.get("FORCE_SEQUENCE_PACKING", 0))
            patch_success = sequence_packing_forward_patch(self.hf_config, self)
            self.sequence_packing_forward_patched = (
                patch_success or force_sequence_packing == 1
            )
            if (not patch_success) and force_sequence_packing == 1:
                logger.info("force packing without patch")
        return self.sequence_packing_forward_patched

    def post_transform_of_local_view(self, local_view: torch.Tensor, name: str):
        if "gpt_oss" in self.hf_config.model_type:
            if "bias" not in name:  # Bias parameters do not require transposition
                if "gate_up_proj" in name or "down_proj" in name:

                    def transform(view):
                        return view.transpose(-2, -1).contiguous()

                    return partial(transform, local_view)

        return local_view
