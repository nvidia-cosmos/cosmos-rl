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

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import core_schema
from datetime import datetime
from typing import Any, Dict, Union, Optional, List, Literal
import os
import json
import hashlib
from cosmos_rl.execution.config import (
    ExecutionConfig,
    normalize_execution,
    resolve_execution,
)

# For building sphinx documentation, the doc-build environment does not have cosmos_rl installed
# so we need to import the utils.modelscope and utils.logging from the cosmos_rl package.
try:
    from cosmos_rl.utils.modelscope import update_config_if_modelscope
    from cosmos_rl.utils.logging import configure_logging, logger
except ImportError:
    pass


def config_hash(config: BaseModel) -> str:
    """
    Compute the hash of a config object
    """
    if isinstance(config, BaseModel):
        return hashlib.md5(json.dumps(config.model_dump()).encode()).hexdigest()
    else:
        return "unhashable"


class CustomJsonSchemaGenerator(GenerateJsonSchema):
    def generate(
        self, schema: core_schema.CoreSchema, mode="serialization"
    ) -> dict[str, Any]:
        json_schema = super().generate(schema, mode)

        if "properties" in json_schema:
            properties = json_schema["properties"]
            filtered_properties = {
                k: v
                for k, v in properties.items()
                if not (isinstance(v, dict) and v.get("hide_in_doc") is True)
            }
            json_schema["properties"] = filtered_properties

        # Remove 'hide_in_doc' from all the sub-models
        if "$defs" in json_schema:
            defs = json_schema["$defs"]
            for model_def in defs:
                filtered_sub_properties = {
                    k: v
                    for k, v in defs[model_def].get("properties", {}).items()
                    if not (isinstance(v, dict) and v.get("hide_in_doc") is True)
                }
                json_schema["$defs"][model_def]["properties"] = filtered_sub_properties

        return json_schema


class DatasetConfig(BaseModel):
    name: str = Field(
        default="",
        description="Huggingface dataset name or local path to parquet file",
    )

    subset: Optional[str] = Field(
        default="",
        description="Dataset subset if exists",
    )

    revision: Optional[str] = Field(
        default="",
        description={
            "help": "Dataset git revision if exist, can be a branch name, a tag, or a commit hash."
        },
    )

    split: Union[str, List[str]] = Field(
        default="",
        description="A list of dataset splits to train",
    )

    test_size: Optional[Union[float, int]] = Field(
        default=None,
        description="Size of the test set. If float, it is the ratio (between 0.0 and 1.0) of the dataset; if int, it is the absolute size of the test set.",
    )
    local_dir: str = Field(
        default="",
        description="Local path to load dataset",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if isinstance(self.split, str):
            self.split = [self.split]
        return self


class SFTDataConfig(BaseModel):
    type: Literal["sft"]

    trainer_type: str = Field(
        default="sft",
        description="Type of the trainer for SFT.",
    )

    dataset: DatasetConfig = Field(
        default_factory=DatasetConfig,
        description="Dataset configuration for SFT training. It includes dataset name, subset, revision, train split, and test split.",
    )

    mini_batch: int = Field(
        default=2,
        description="mini-batch size for training.",
    )

    dataloader_shuffle: bool = Field(
        default=True,
        description="Shuffle the dataloader. If False, the dataloader will be used in the order it is loaded.",
    )

    dataloader_seed: int = Field(
        default=0, description="random seed for dataloader shuffling"
    )

    dataloader_batch_size: Optional[int] = Field(
        default=1,
        description="Batch size for each iteration of the dataloader for when fetch data from controller. This is only the setting of the dataloader iterator on the controller side.",
    )

    enable_dataset_cache: bool = Field(
        default=False,
        description="Enable dataset cache process results, maybe accelerate the dataset loading",
    )
    dataloader_num_workers: int = Field(
        default=0, description="Number of subprocess to use for data loading"
    )
    dataloader_prefetch_factor: Optional[int] = Field(
        default=None,
        description="Number of batches loaded in advance by each worker.",
    )
    dataloader_drop_last: bool = Field(
        default=True,
        description="Whether to drop the last batch of the dataloader if it is not complete.",
    )
    data_dispatch_as_rank_in_mesh: bool = Field(
        default=False,
        description="Whether to dispatch data according to rank in global mesh. If True, each rank will get its specific data shard based on its rank in the global mesh.",
    )

    conversation_column_name: str = Field(
        default="conversations",  # "conversation",
        description="Column name for formated conversation json",
    )
    system_prompt: str = Field(
        default="",
        description="System prompt for the model, which will be prepended to the prompt",
    )

    balance_dp_token: bool = Field(
        default=True,
        description="Whether to balance the number of tokens in each data parallel replica when calculating the loss.",
    )

    enable_dp_load_balancing: bool = Field(
        default=False,
        description="Enable load-balanced dynamic batching to balance tokens across DP ranks.",
    )

    load_balanced_pool_size: int = Field(
        default=32,
        description="Size of the sample pool maintained by each DP rank for load-balanced batching.",
    )

    load_balanced_max_tokens_for_batch: Optional[int] = Field(
        default=None,
        description="Maximum tokens per batch for load-balanced batching. ",
    )

    load_balanced_batching_strategy: str = Field(
        default="prefer_closest",
        description="Batching strategy: 'prefer_first' (FIFO) or 'prefer_closest' (minimize padding).",
    )

    load_balanced_batches_per_optimizer_step: int = Field(
        default=1,
        description=(
            "Number of batches to accumulate per optimizer step for gradient accumulation. "
            "Each DataLoader iteration will return this many batches, which are processed "
            "before calling optimizer.step(). "
            "The total number of batches processed = max_num_steps * load_balanced_batches_per_optimizer_step."
        ),
    )

    dataloader_broadcast: bool = Field(
        default=False,
        description="Whether to broadcast the dataloader batch from rank 0 to other ranks in pp/cp/tp mesh. If True, the dataloader batch will be generated by rank 0 and broadcasted to other ranks, which can ensure the consistency of the dataloader batch across ranks. This is only used when parallelism is enabled.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if self.dataloader_num_workers <= 0:
            self.dataloader_prefetch_factor = None
            self.dataloader_num_workers = 0
        if self.enable_dp_load_balancing:
            if self.load_balanced_batching_strategy not in [
                "prefer_first",
                "prefer_closest",
            ]:
                raise ValueError(
                    f"load_balanced_batching_strategy must be 'prefer_first' or 'prefer_closest', "
                    f"got {self.load_balanced_batching_strategy}"
                )
            if self.load_balanced_batches_per_optimizer_step <= 0:
                raise ValueError(
                    f"load_balanced_batches_per_optimizer_step must be greater than 0, got {self.load_balanced_batches_per_optimizer_step}"
                )
        return self


class CheckpointRetentionTier(BaseModel):
    interval: int = Field(
        gt=0,
        description="Step interval of this tier. A checkpoint belongs to the tier with the largest interval that divides its step, or to the smallest-interval tier when none does.",
    )
    keep: int = Field(
        description="Number of newest checkpoints this tier keeps. -1 keeps all of them.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if self.keep < 1 and self.keep != -1:
            raise ValueError(f"keep must be positive or -1, got {self.keep}")
        return self


class CheckpointConfig(BaseModel):
    enable_checkpoint: bool = Field(
        default=False,
        description="Enable checkpointing for training. If set to False, no checkpoint will be saved.",
    )

    save_freq: int = Field(
        default=20, description="Checkpoint save frequency for training steps"
    )
    save_freq_in_epoch: int = Field(
        default=0,
        description="Checkpoint save frequency for training epochs. Default to 0 (disabled).",
    )
    save_mode: str = Field(
        default="async",
        description="Checkpoint save mode for training steps",
        choices=["async", "sync"],
    )
    max_keep: int = Field(
        default=5,
        description="Maximum number of completed checkpoints to keep in the current run's output directory. Checkpoints discovered in other runs are not deleted. If set to -1, all checkpoints will be kept.",
    )
    retention_tiers: List[CheckpointRetentionTier] = Field(
        default_factory=list,
        description="Tiered checkpoint retention, e.g. [{interval = 500, keep = 3}, {interval = 10000, keep = -1}] keeps every 10000-step checkpoint plus the newest three others. Each tier keeps its newest `keep` checkpoints; the best checkpoint is never deleted. When set, `max_keep` is ignored. Each interval must be a multiple of `save_freq` unless `save_freq_in_epoch` sets the cadence. Empty (default) uses `max_keep`.",
    )
    export_safetensors: bool = Field(
        default=True,
        description="Whether to export a safetensors weight for huggingface usage, include related config files. If True, the safetensors weight will be exported every `save_freq` steps. If False, the safetensors weight will be exported only when the training is finished.",
    )
    upload_hf: bool = Field(
        default=False,
        description="Whether to upload the safetensors weight to huggingface.",
    )
    hf_repo_name: str = Field(
        default="Comos-Reason1",
        description="The huggingface repo name to upload the safetensors weight.",
    )
    upload_s3: Union[bool, str] = Field(
        default=False,
        description="Whether to upload the checkpoint and safetensors to S3. Default to False, set `final` will upload the final checkpoint, `all` will upload all checkpoints.",
    )
    s3_bucket: Optional[str] = Field(
        default=None,
        description="The S3 bucket name to upload the checkpoint and safetensors weight.",
    )
    s3_prefix: str = Field(
        default="outputs",
        description="The S3 prefix to upload the checkpoint and safetensors weight.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if self.upload_s3:
            if self.upload_s3 not in ["final", "all"]:
                raise ValueError(
                    "upload_s3 must be one of ['final', 'all'] or False, got {}".format(
                        self.upload_s3
                    )
                )
            if self.s3_bucket is None:
                raise ValueError(
                    "s3_bucket must be specified when upload_s3 is True, got None"
                )
        if self.save_mode not in ["async", "sync"]:
            raise ValueError(
                f"Invalid save_mode: {self.save_mode}. Must be one of ['async', 'sync']"
            )
        if self.save_freq_in_epoch <= 0 and self.save_freq <= 0:
            raise ValueError(
                f"save_freq must be greater than 0 when save_freq_in_epoch disabled, got {self.save_freq}"
            )
        if self.retention_tiers:
            self.retention_tiers = sorted(
                self.retention_tiers, key=lambda t: t.interval
            )
            intervals = [tier.interval for tier in self.retention_tiers]
            if len(set(intervals)) != len(intervals):
                raise ValueError(
                    f"retention_tiers intervals must be unique, got {intervals}"
                )
            if self.save_freq_in_epoch <= 0:
                # Off-cadence tiers would only ever hold common multiples.
                off_cadence = [i for i in intervals if i % self.save_freq]
                if off_cadence:
                    raise ValueError(
                        f"retention_tiers intervals {off_cadence} must be multiples of save_freq={self.save_freq}"
                    )
        return self


class OverlongRewardConfig(BaseModel):
    enable_overlong_penalty: bool = Field(
        default=False,
        description="Enable overlong penalty for the model. If set to True, the output will be penalized for responses that are too long.",
    )
    buffer_length: int = Field(
        default=4096,
        description="Length of the buffer for overlong penalty. If the response length exceeds this value, the output will be penalized.",
    )
    penalty_factor: float = Field(
        default=1.0,
        description="Penalty factor for overlong penalty. The penalty increases linearly with the length of the response exceeding the buffer length from 0 to the penalty_factor.",
    )


class RewardFunctionConfig(BaseModel):
    name: str = Field(
        description="Name of the reward function.",
    )
    weight: float = Field(description="Weight of the reward function.", default=1.0)
    score_key: Optional[str] = Field(
        description="Score key of the reward function. If not specified, the name will be used as the score key. You can use '+' to add multiple score keys together, which will be added together as the final score. For example, 'vq_reward+mq_reward'.",
        default=None,
    )
    clip_min: float = Field(
        description="Clip minimum of the reward function.", default=-5.0
    )
    clip_max: float = Field(
        description="Clip maximum of the reward function.", default=5.0
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if self.score_key is None:
            self.score_key = self.name
        return self


class RemoteRewardConfig(BaseModel):
    scale: float = Field(description="Scale of the total reward result.", default=1.0)
    reward_fns: List[RewardFunctionConfig] = Field(
        default_factory=lambda: [
            RewardFunctionConfig(
                name="dance_grpo", weight=1.0, score_key="overall_reward"
            )
        ],
        description="List of reward functions for remote reward calculation.",
    )
    reward_clip_min: float = Field(
        description="Clip minimum of the total reward result.", default=-5.0
    )
    reward_clip_max: float = Field(
        description="Clip maximum of the total reward result.", default=5.0
    )
    batch_size: int = Field(
        default=1,
        description="Max number of completions per remote reward request. "
        "Payloads are accumulated until their total completions reach this limit. "
        "For example, with batch_size=48: training (24 completions/payload) sends 2 payloads per request; "
        "validation (1 completion/payload) sends 48 payloads per request.",
    )


def outdated_steps_limit(train_policy: Any) -> Optional[int]:
    """Return `allowed_outdated_steps`, or None when staleness is unbounded (-1)."""
    allowed = train_policy.allowed_outdated_steps
    return None if allowed < 0 else allowed


class GrpoConfig(BaseModel):
    type: Literal["grpo"]

    trainer_type: str = Field(
        default="grpo",
        description="Type of the trainer for GRPO.",
    )

    variant: str = Field(
        default="grpo",
        description="Variant of the GRPO, currently support `grpo`, `gspo`, `dapo`",
        choices=["grpo", "gspo", "dapo"],
    )

    dataset: DatasetConfig = Field(
        default_factory=DatasetConfig,
        description="Dataset configuration for GRPO training. It includes dataset name, subset, revision, train split, test split and test size.",
    )

    dataloader_shuffle: bool = Field(
        default=True,
        description="Shuffle the dataloader. If False, the dataloader will be used in the order it is loaded.",
    )
    dataloader_seed: int = Field(
        default=0, description="random seed for dataloader shuffling"
    )

    data_dispatch_as_rank_in_mesh: bool = Field(
        default=False,
        description="Whether to dispatch data according to rank in global mesh. If True, each rank will get its specific data shard based on its rank in the global mesh.",
    )

    dispatch_balance_key: Optional[str] = Field(
        default=None,
        description=(
            "Balance the rollouts of each training step across data ranks by a per-rollout weight. "
            "When set, the controller reads a non-negative number from "
            "`rollout.extra_info[dispatch_balance_key]` and assigns the rollouts of each "
            "training step to the data ranks so that the per-rank weight sums are as even as "
            "possible; every rank still receives exactly the same number of rollouts. "
            "Unset keeps FIFO round-robin dispatch. A rollout without the key or with a "
            "non-numeric value counts as weight 0 and is logged once. "
            "Cannot be combined with `data_dispatch_as_rank_in_mesh`."
        ),
    )

    dispatch_on_trainer_ready: bool = Field(
        default=False,
        description=(
            "Start a training step as soon as every policy replica is ready, with every "
            "pending rollout, possibly none. For trainers that keep their own replay data, "
            "so training never waits for rollouts. Each replica receives a multiple of its "
            "data-parallel size, and per-rank counts differ by at most one round; "
            "`train_batch_per_replica` then only sizes the dataset horizon and the "
            "in-flight ceiling. Requires disaggregated mode and cannot be combined with "
            "`on_policy`, `data_dispatch_as_rank_in_mesh` or `train.prefetch_payloads`."
        ),
    )

    enable_dataset_cache: bool = Field(
        default=False,
        description="Enable dataset cache process results, maybe accelerate the dataset loading",
    )
    dataloader_num_workers: int = Field(
        default=0, description="Number of subprocess to use for data loading"
    )
    dataloader_prefetch_factor: Optional[int] = Field(
        default=None,
        description="Number of batches loaded in advance by each worker.",
    )
    dataloader_batch_size: Optional[int] = Field(
        default=1,
        description="Batch size for each iteration of the dataloader for when fetch prompts from controller. This is only the setting of the dataloader iterator on the controller side.",
    )
    prompt_column_name: str = Field(
        default="",
        description="Column name for prompt",
    )
    response_column_name: str = Field(
        default="",
        description="Column name for response/reference answer",
    )
    reward_function: Union[str, List[str], Dict[str, float]] = Field(
        default_factory=lambda: ["single_choice"],
        description="Reward functions for the model. Currently support `single_choice`, `boxed_math`, and `format`. You can add weight to each reward function by passing a dict, e.g., {'single_choice': 0.9, 'format': 0.1}",
    )
    use_remote_reward: bool = Field(
        default=False,
        description="Whether to use remote reward calculation. If set to True, the reward calculation will be done in a remote worker. If False, the reward calculation will be done in the local process.",
    )
    remote_reward: RemoteRewardConfig = Field(
        default_factory=RemoteRewardConfig,
        description="Configuration for remote reward calculation.",
    )
    filter_reward_metric: Union[str, List[str]] = Field(
        default_factory=list,
        description="Reward function to filter in dynamic sampling for DAPO. If specified, only samples with different this rewards will be used for training. If None, no filtering will be applied.",
    )
    bypass_reward: bool = Field(
        default=False,
        description="Bypass reward computation and use fixed reward of 0.0 for all samples. Useful for distillation or debugging.",
    )

    group_reward_calculation: bool = Field(
        default=False,
        description="Whether to group the rollouts with the same prompt for reward calculation. If set to True, the rollouts with the same prompt will be grouped together and the reward will be calculated once for each group. This can save computation time when there are many rollouts with the same prompt. Notice that the specified reward fn must support reward calculation in batched group manner.",
    )

    temperature: float = Field(
        default=1.0,
        description="Temperature for sampling. The higher the temperature, the more random the completions.",
    )

    epsilon_low: float = Field(
        default=0.2,
        description="Epsilon value for clipping.",
    )

    epsilon_high: float = Field(
        default=0.2,
        description="Upper-bound epsilon value for clipping. If not specified, it defaults to the same value as the "
        "lower-bound specified in argument `epsilon`. Paper DAPO recommends `0.28`.",
    )

    advantage_low: float = Field(
        default=-5.0,
        description="Lower-bound advantage value for clipping.",
    )
    advantage_high: float = Field(
        default=5.0,
        description="Upper-bound advantage value for clipping.",
    )

    positive_nll_coef: Optional[float] = Field(
        default=None,
        description=(
            "[Optional] Coefficient for Positive Example LM Loss. Set a positive value to enable; None disables.\n"
            "Ref: VAPO Sec. 4.3 (Positive Example LM Loss): https://arxiv.org/pdf/2504.05118"
        ),
    )

    lower_bound_ratio: float = Field(
        default=3.0,
        description="Lower-bound ratio for dual-clip.",
    )

    loss_type: str = Field(
        default="token-mean",
        description="The type of loss to use for GRPO training.",
        choices=["token-mean", "seq-mean-token-sum", "seq-mean-token-mean"],
    )

    unbiased_loss_max_tokens: Optional[int] = Field(
        default=None,
        description="Maximum number of tokens to use for unbiased loss introduced in Dr.GRPO. If set to None, will not use unbiased loss."
        "Only available when `loss_type` is `seq-mean-token-mean`",
    )

    unbiased_advantage: bool = Field(
        default=False,
        description="Whether to divide the advantage by the standard deviation of rewards.",
    )

    algo: str = Field(
        default="grpo",
        description="Name of the registered rule-based algo that computes rewards and advantages "
        "(see `cosmos_rl.utils.constant.Algo`). Register additional algos with "
        "`cosmos_rl.dispatcher.algo.base.register_rule_based_algo`.",
    )

    overlong_reward: OverlongRewardConfig = Field(
        default_factory=OverlongRewardConfig,
        description="Configuration for overlong reward penalty. If enabled, the output will be penalized for responses that are too long.",
    )

    kl_beta: float = Field(
        default=0.0,
        description="KL coefficient. If `0.0`, the reference model is not loaded, reducing memory usage and improving "
        "training speed, but may be numerically unstable for long training runs.",
    )

    dpo_reference_policy: bool = Field(
        default=False,
        description="Opt into frozen-reference DPO log-ratios. The default preserves the existing reference-free preference objective. The frozen initial policy is checkpointed; resuming this mode requires its reference state.",
    )

    unbiased_kl_estimate: bool = Field(
        default=False,
        description=(
            "[Optional] Unbiased K3 with IS: D_KL ≈ E_{π_old}[ w · ( r − log r − 1 ) ], w=π_θ/π_old, r=π_ref/π_θ.\n"
            "Note: This option is ignored when `kl_beta` is 0.0.\n"
            "Ref: DeepSeek-V3.2 Sec.3.1 (Unbiased KL Estimate): https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf"
        ),
    )

    off_policy_masking_delta: Optional[float] = Field(
        default=None,
        description=(
            "Off-Policy Sequence Masking threshold δ (None disables). "
            "Per-sequence mask:"
            " M_i = 0 if Â_i < 0 and (1/|o_i|)∑_t log[π_old(o_{i,t}|·)/π_θ(o_{i,t}|·)] > δ; "
            "else M_i = 1."
            "Ref: DeepSeek-V3.2 Sec.3.1 Off-Policy Sequence Masking : https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf."
        ),
    )

    aipo_rho: Optional[float] = Field(
        default=None,
        description="Rho value for AIPO (Asynchronous Importance weighted Policy Optimization). The clipping constant of the importance sampling ratio, suggest [2,10]. "
        "reference: https://arxiv.org/pdf/2505.24034",
    )

    mu_iterations: int = Field(
        default=1,
        description="Number of iterations per batch (denoted as μ in the algorithm).",
    )

    mini_batch: int = Field(
        default=2,
        description="mini-batch size for GRPO training. Mini-batch is used to split the batch per optimization into smaller batches to fit into GPU memory.",
    )

    batch_size_per_optimize: Optional[int] = Field(
        default=None,
        description="batch size for each optimization in GRPO training. The batch in each training step is split into smaller batches which each performs one step optimization. If not set, it will be the same as the whole batch size per GPU for each training step.",
    )

    max_token_len_per_mini_batch: Optional[int] = Field(
        default=None,
        description="Maximum token length per mini batch. If set, dynamic mini-batch sizing will be applied based on this limit.",
    )

    entropy_coeff: float = Field(
        default=0.0,
        description="Coefficient for entropy regularization.",
    )

    allowed_outdated_steps: int = Field(
        default=4,
        ge=-1,
        description="Allowed outdated-async steps for rollout engine. "
        "If the number of left uncompleted rollout samples is larger than the `(allowed_outdated_steps + 1) * n_policy_replicas * train_batch_per_replica`, "
        "then rollout engine traffic will be throttled. "
        "-1 means unbounded: no prompt or rollout is rejected or filtered for "
        "its weight version, the soft throttle is off, and only "
        "`max_inflight_steps` bounds dispatch.",
    )

    on_policy: bool = Field(
        default=False,
        description="Enable fully synchronized (on-policy) rollout. If set to True, the rollout engine will wait until the expected weight version is updated before next generation starts.",
    )

    uncentralized_training: bool = Field(
        default=False,
        description="Whether to use uncentralized training. If set to True, the rollout results will be directly sent to the policy engine without going through the controller. This can reduce the communication overhead and speed up the training, only suitable for colocated mode.",
    )

    outdated_rollout_fetch_batch_size: int = Field(
        default=0,
        description="Number of outdated rollouts to fetch. If set to 0, the rollout engine will stop generating rollouts if the weight is outdated.",
    )

    max_inflight_steps: Optional[int] = Field(
        default=None,
        description=(
            "Hard ceiling on in-flight rollout samples, expressed as a multiple "
            "of one global training batch.  When the number of pending samples "
            "reaches max_inflight_steps * n_policy_replicas * train_batch_per_replica, "
            "all new prompt requests are rejected until the policy catches up.  "
            "An explicit value is kept as set: below allowed_outdated_steps + 1 "
            "the hard throttle engages before the soft throttle.  For DAPO, the "
            "soft throttle threshold is higher (scaled by "
            "max_retry_for_on_policy), so set this value above that threshold "
            "if you want soft-before-hard ordering.  None disables the hard "
            "throttle.  With allowed_outdated_steps = -1 this is the only "
            "bound on dispatch."
        ),
    )

    min_filter_prefix_tokens: Optional[int] = Field(
        default=None,
        description="Minimum number of tokens to filter the prefix tokens for the rollouts inside the same group. "
        "If the number of tokens is larger than the `min_filter_prefix_tokens`, the rollouts with the same prefix but different rewards will be filtered out in loss calculation.",
    )

    max_retry_for_on_policy: int = Field(
        default=-1,
        description="Maximum number of prompt batches attempted per weight version in disaggregated RL, including terminal-loss replacements, for both on-policy and asynchronous runs. If non-positive, will retry with no upper limit until enough samples are generated.",
    )

    reference_reset_interval: Optional[int] = Field(
        default=None,
        description="Interval to reset the reference model to the current model. If set to None or 0, the reference model will not be reset during training.",
    )

    reset_optimizer_with_reference: bool = Field(
        default=True,
        description="Whether to reset the optimizer state when the reference model is reset.",
    )

    balance_dp_token: bool = Field(
        default=False,
        description="Whether to balance the number of tokens in each data parallel replica when calculating the loss.",
    )

    # Refer to the decoupled objective concept from the AREAL paper: https://arxiv.org/abs/2505.24298.
    use_decoupled_loss: bool = Field(
        default=False,
        description="Whether to use decoupled loss. A decoupled loss separates the optimization of the behavior policy and the target policy, which can help to reduce the variance of the gradient estimate.",
    )

    # Related to the above decoupled loss to cap the behavior importance weights.
    behav_imp_weight_cap: Optional[float] = Field(
        default=None,
        description="Clipping cap for behavior importance weights. Useful when decoupled loss is used to avoid large variance.",
    )

    rollout_as_token_ids: bool = Field(
        default=False,
        description="Whether to use token ids for rollouts instead of text. This can save tokenization time during rollout generation.",
    )

    collect_rollout_logprobs: bool = Field(
        default=False,
        description="Whether to collect logprobs for rollouts instead of text. This can save logprob calculation time during rollout generation.",
    )

    use_rollout_logprobs_for_loss: bool = Field(
        default=False,
        description="Whether to use collected logprobs from rollouts for loss calculation. This is an alternative to calculating logprobs during training as old logprobs for importance sampling.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        assert self.variant in [
            "grpo",
            "dapo",
            "gspo",
        ], "variant must be one of ['grpo', 'dapo', 'gspo']"
        if self.dataloader_num_workers <= 0:
            self.dataloader_prefetch_factor = None
            self.dataloader_num_workers = 0
        if isinstance(self.reward_function, str):
            self.reward_function = {self.reward_function: 1.0}
        elif isinstance(self.reward_function, list):
            self.reward_function = {k: 1.0 for k in self.reward_function}
        assert self.bypass_reward or len(self.reward_function) > 0, (
            "reward_function must be a nonempty dict unless bypass_reward=True"
        )
        if isinstance(self.filter_reward_metric, str):
            self.filter_reward_metric = [self.filter_reward_metric]
        if self.dataloader_batch_size is not None and self.dataloader_batch_size <= 0:
            logger.warning(
                "dataloader_batch_size is not positive so disable it as None."
            )
            self.dataloader_batch_size = None
        if self.use_decoupled_loss:
            self.rollout_as_token_ids = True
            self.collect_rollout_logprobs = True
            logger.warning(
                "Decoupled loss is enabled, so rollout_as_token_ids is set to True."
            )
        if self.use_rollout_logprobs_for_loss:
            self.collect_rollout_logprobs = True
            # Decoding and retokenizing a completion can merge tokens or drop
            # special tokens. Original likelihoods belong to the sampled IDs.
            self.rollout_as_token_ids = True
            logger.warning(
                "use_rollout_logprobs_for_loss requires collected logprobs and original rollout token IDs."
            )
        assert not (self.use_rollout_logprobs_for_loss and self.use_decoupled_loss), (
            "Cannot use both use_rollout_logprobs_for_loss and use_decoupled_loss at the same time."
        )
        if self.variant == "dapo":
            if self.outdated_rollout_fetch_batch_size <= 0:
                self.outdated_rollout_fetch_batch_size = 128
                logger.warning(
                    "DAPO is enabled, so outdated_rollout_fetch_batch_size is set to 128 as a large value."
                )
        if self.max_inflight_steps is not None and self.max_inflight_steps < 1:
            raise ValueError(
                f"max_inflight_steps must be at least 1 when set; got "
                f"{self.max_inflight_steps}, which admits no prompt."
            )
        if self.uncentralized_training and self.variant != "grpo":
            raise ValueError(
                "Uncentralized training is only suitable for GRPO, but the current variant is {}. Please make sure this is intended.".format(
                    self.variant
                )
            )
        if self.dispatch_balance_key is not None and self.data_dispatch_as_rank_in_mesh:
            raise ValueError(
                "dispatch_balance_key balances the shared rollout queue and cannot be "
                "combined with data_dispatch_as_rank_in_mesh"
            )
        if self.dispatch_on_trainer_ready and (
            self.on_policy or self.data_dispatch_as_rank_in_mesh
        ):
            raise ValueError(
                "dispatch_on_trainer_ready dispatches whatever the shared rollout queue "
                "holds and cannot be combined with on_policy or "
                "data_dispatch_as_rank_in_mesh"
            )
        return self


class SubProfilerConfig(BaseModel):
    do_profile: bool = Field(
        default=False, description="Whether to profile, only used in runtime."
    )
    active_steps: int = Field(default=1, description="Number of active steps")
    warmup_steps: int = Field(default=1, description="Number of warmup steps")
    wait_steps: int = Field(default=1, description="Number of wait steps")
    rank_filter: List[int] = Field(default_factory=list, description="Rank filter")
    record_shape: bool = Field(default=False, description="Whether to record shape")
    profile_memory: bool = Field(default=False, description="Whether to profile memory")
    with_stack: bool = Field(default=False, description="Whether to profile stack")
    with_modules: bool = Field(default=False, description="Whether to profile modules")


class ProfilerConfig(BaseModel):
    enable_profiler: bool = Field(
        default=False,
        description="Enable profiler for training",
    )
    enable_nsys: bool = Field(
        default=False,
        description="Enable nsys for training",
    )
    sub_profiler_config: SubProfilerConfig = Field(
        default_factory=SubProfilerConfig, description="Sub profiler config"
    )


class FP8Config(BaseModel):
    enable_fp8: bool = Field(default=False, description="Whether to enable fp8.")
    fp8_recipe: str = Field(
        default="dynamic_scaling",
        description="Recipe for weight scale calculation.",
        choices=["dynamic_scaling", "delayed_scaling"],
    )
    quant_recipe: str = Field(
        default="rowwise",
        description="Quantization strategy for weight.",
        choices=["rowwise", "tensorwise"],
    )


class FP4Config(BaseModel):
    enable_fp4: bool = Field(default=False, description="Whether to enable fp4.")
    fp4_recipe: str = Field(
        default="dynamic_scaling",
        description="Recipe for weight scale calculation.",
        choices=["dynamic_scaling", "delayed_scaling"],
    )
    quant_recipe: str = Field(
        default="rowwise",
        description="Quantization strategy for weight.",
        choices=["rowwise", "tensorwise"],
    )


class TrainingConfig(BaseModel):
    prefetch_payloads: bool = Field(
        default=False,
        description="Worker-owned one-batch payload lookahead. Preserves training ACKs; unsupported modes and synchronization barriers remain synchronous.",
    )
    train_policy: Union[SFTDataConfig, GrpoConfig] = Field(
        discriminator="type", default=GrpoConfig(type="grpo")
    )

    # --------- Optimizer ---------

    optm_name: str = Field(
        default="AdamW",
        description="Optimizer name",
        choices=["AdamW", "Adam"],
    )
    optm_lr: Union[float, List[float], Dict[str, float]] = Field(
        default=1e-6,
        description="Learning rate for optimizer, can be a float, a list of floats for multiple optimizers, or a dict of {module_path : lr}.",
    )
    optm_impl: Union[str, List[str]] = Field(
        default="fused",
        description="Implementation type for optimizer. More info: https://pytorch.org/docs/stable/optim.html, can be a list of strings for multiple optimizers",
        choices=["fused", "foreach", "for-loop"],
    )
    optm_weight_decay: float = Field(
        default=0.01, description="Weight decay for optimizer"
    )
    optm_betas: tuple[float, float] = Field(
        default=(0.9, 0.999), description="Betas for optimizer"
    )
    optm_warmup_steps: Union[int, float] = Field(
        default=20,
        description="Warmup steps for optimizer, can be an integer or a float, if it is a float and range in [0.0, 1.0], it will be multiplied by the total steps",
    )
    optm_warmup_start_factor: float = Field(
        default=0.0,
        description="The initial learning rate will be `optm_warmup_start_factor * optm_lr` at the beginning of training, and then linearly increase to `optm_lr` in `optm_warmup_steps` steps.",
    )
    optm_decay_ratio: Optional[float] = Field(
        default=None,
        description="Ratio of total steps for decay, range in [0.0, 1.0], 0 means no decay.",
    )
    optm_decay_type: Optional[str] = Field(
        default=None,
        description="Type of decay for optimizer",
        choices=["sqrt", "cosine", "linear", "none"],
    )
    optm_min_lr_factor: float = Field(
        default=0.0, description="Minimum lr factor for optimizer, range in [0.0, 1.0]"
    )
    optm_grad_norm_clip: float = Field(
        default=1.0, description="Gradient norm clip for optimizer"
    )

    # --------- EMA ---------
    ema_enable: bool = Field(
        default=False,
        description="Whether to enable EMA for model parameters. Only support diffusers models for now.",
    )
    ema_decay: float = Field(default=0.9999, description="Decay rate for EMA")
    ema_update_step_interval: int = Field(
        default=0,
        description="Interval steps to update EMA parameters, 0 means update every step",
    )

    # --------- FSDP ---------

    master_dtype: str = Field(
        default="float32",
        description="The master weight data type for optimizers, is orthognal to `param_dtype`. Should be high precision for convergence consideration",
        choices=["bfloat16", "float16", "float32"],
    )
    param_dtype: str = Field(
        default="bfloat16",
        description="The data type for forward/backward. Outside forward/backward, params are in `master_dtype`",
        choices=["bfloat16", "float16", "float32"],
    )
    transfer_dtype: str = Field(
        default=None,
        description="The data type for transfer parameters between Policy and Rollout.",
        choices=["bfloat16", "float16", "float32"],
    )
    logprob_dtype: str = Field(
        default="float32",
        description="The data type for logprobs calculation.",
        choices=["bfloat16", "float16", "float32"],
    )

    fsdp_reduce_dtype: str = Field(
        default="float32",
        description="The data type for reduction in FSDP",
        choices=["float32"],
    )
    fsdp_offload: bool = Field(
        default=False,
        description="Whether to offload the model to CPU if using FSDP",
    )

    fsdp_reshard_after_forward: str = Field(
        default="default",
        description="Reshard the param after forward pass in FSDP",
        choices=["always", "never", "default"],
    )

    train_batch_per_replica: int = Field(
        default=8,
        description=(
            "The batch size for training per iteration in one replica. "
            "Must satisfy: (1) train_batch_per_replica >= mini_batch, "
            "(2) train_batch_per_replica % mini_batch == 0, "
            "(3) when PP is enabled: train_batch_per_replica % pp_micro_batch_size == 0, "
            "and (train_batch_per_replica / pp_micro_batch_size) % pp_size == 0."
        ),
    )

    # --------- Engineering ---------

    fp8: FP8Config = Field(default_factory=FP8Config)
    fp4: FP4Config = Field(default_factory=FP4Config)
    ckpt: CheckpointConfig = Field(default_factory=CheckpointConfig)
    resume: Union[bool, str] = Field(
        default=False,
        description="Resume training from a checkpoint. If True, will resume from the latest checkpoint of the `output_dir`. If a string, will resume from the specified checkpoint path.",
    )
    epoch: int = Field(default=1, description="Number of epochs for training")
    output_dir: str = Field(default="./outputs", description="Output directory")
    timestamp: str = Field(
        default="",
        description="Timestamp for the output directory and wandb ID, if not set, will be generated automatically",
    )
    epsilon: float = Field(default=1e-6, description="Epsilon for optimizer")
    async_tp_enabled: bool = Field(
        default=False, description="Whether to use async tensor parallelism"
    )
    compile: bool = Field(default=True, description="Whether to use torch.compile")
    sync_weight_interval: int = Field(
        default=1,
        description="The interval of train step for synchronizing weights between replicas.",
    )
    p2p_sync_pack_tensors: bool = Field(
        default=False,
        description=(
            "Pack small tensors into byte-bounded buffers for policy-to-policy "
            "initialization and dynamic-scale state synchronization."
        ),
    )
    p2r_sync_groups_per_round: int = Field(
        default=0,
        ge=-1,
        description=(
            "Number of globally ordered parameter groups per P2R NCCL round. "
            "Zero disables NCCL grouping. -1 (auto) groups the rollout's "
            "receives 64 per round when every receive lands in place, that is "
            "when each received shard is contiguous, on the rollout device and "
            "already in transfer_dtype, and otherwise receives one group per "
            "round: a receive that needs a temporary holds it until its round "
            "completes. With -1 the policy sends one group per round, and the "
            "TensorRT-LLM rollout also receives one group per round."
        ),
    )
    initial_weight_sync_check: bool = Field(
        default=True,
        description=(
            "On the first policy-to-rollout weight transfer of a fresh run, "
            "verify that the weights the rollout loaded itself equal the "
            "received policy weights. Set False when the policy and rollout "
            "models start from independently initialized or differently "
            "loaded weights, where the check fails by design. Resumed runs "
            "never run the check."
        ),
    )
    coalesce_weight_sync: bool = Field(
        default=False,
        description="If True, the controller coalesces (drops) redundant P2R+R2R "
        "weight-sync rounds while a round is still in flight to the rollouts "
        "(depth-1 drop-to-latest): it re-issues at the latest step only once the "
        "rollouts have adopted the previously staged version. No separate "
        "'steps to drop' knob -- any number of intermediate trainer steps "
        "collapse to a single pending round (always the latest weights). "
        "Reduces wasted weight transfers when the trainer outruns rollout drain. "
        "Only active for off-policy runs (allowed_outdated_steps != 0); ignored "
        "for on-policy, which requires step-exact weight sync.",
    )
    deterministic: bool = Field(
        default=False,
        description="Request reproducible training kernels (potentially slower). Native attention auto-selects FA2; explicit fa_version overrides it. Other non-repeatable operations emit PyTorch warnings, so validate exact replay for the model and environment.",
    )
    activation_offload: bool = Field(
        default=False,
        description="Whether to use activation offload",
    )
    fa_version: Optional[int] = Field(
        default=None,
        description="FlashAttention version. None selects FA2 for deterministic training, otherwise the hardware default. Explicit FA3 with deterministic training warns about unqualified replay; compile compatibility may still fall back to FA2.",
        choices=[2, 3],
    )

    seed: Optional[int] = Field(
        default=None,
        description="Random seed for training. If deterministic is set to True, will by default be set to 42.",
    )

    local_dataset: Optional[bool] = Field(
        default=True,
        description="Whether to use local dataset to query sample. If set to True, will use the local dataset.",
    )

    force_use_hf: Optional[bool] = Field(
        default=False,
        description="Whether to force using Huggingface dataset even if local dataset is available.",
    )

    non_text: bool = Field(
        default=False,
        description="Whether train in non-text mode. If set to True, the inputs and outputs are not pure text, but may contain other modalities like images, videos, tensors, etc.",
    )

    # --------- smoke-test helpers ---------

    max_num_steps: Optional[int] = Field(
        default=None,
        description=(
            "Optional upper bound on total training steps. "
            "General case: If set, training stops when either this step count or the epoch-based limit is reached (whichever comes first). Handy for quick smoke tests. "
            "Load-balanced batching: When enable_dp_load_balancing=true, this is **required** and controls the number of optimizer steps (times optimizer.step() is called). "
            "The actual number of batches processed = max_num_steps * load_balanced_batches_per_optimizer_step."
        ),
    )

    sequence_packing: bool = Field(
        default=False,
        description="Whether to enable sequence packing for training. If set to True, the input sequences will be packed into a single tensor for training.",
    )

    save_ckpt_at_exit: bool = Field(
        default=True,
        description="Whether to save checkpoint at exit. If set to True, the checkpoint will be saved when the process receives a specified signal, normally specified as SIGUSR1.",
    )

    signal_to_handle: List[str] = Field(
        default_factory=lambda: ["SIGUSR1"],
        description="The signal to handle. When the process receives any of these signals, it will trigger a checkpoint save if `save_ckpt_at_exit` is True. Specified as SIGUSR1.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if self.async_tp_enabled and not self.compile:
            raise ValueError(
                "Async tensor parallelism requires torch.compile to be enabled"
            )
        if self.max_num_steps is not None and self.max_num_steps <= 0:
            raise ValueError("max_num_steps must be positive if specified")
        if getattr(self.train_policy, "enable_dp_load_balancing", False):
            if self.max_num_steps is None:
                raise ValueError(
                    "max_num_steps must be set when enable_dp_load_balancing is true"
                )

        if isinstance(self.train_policy, GrpoConfig):
            if self.train_policy.on_policy:
                assert self.sync_weight_interval == 1, (
                    "sync_weight_interval must be 1 when on_policy is enabled"
                )
                self.train_policy.allowed_outdated_steps = 0
                logger.warning(
                    "on_policy is enabled, so allowed_outdated_steps is set to 0."
                )

        # Weight-sync coalescing is an off-policy-only optimization: it
        # intentionally lets rollouts run slightly stale, which on-policy (and
        # allowed_outdated_steps == 0) cannot tolerate.  Disable it rather than
        # silently mis-sync.  -1 (unbounded) is off-policy too.
        if self.coalesce_weight_sync:
            outdated_ok = getattr(self.train_policy, "allowed_outdated_steps", 0) != 0
            on_policy = getattr(self.train_policy, "on_policy", False)
            if on_policy or not outdated_ok:
                logger.warning(
                    "coalesce_weight_sync requires off-policy training with "
                    "allowed_outdated_steps != 0 (on_policy=%s, "
                    "allowed_outdated_steps=%s); disabling it.",
                    on_policy,
                    getattr(self.train_policy, "allowed_outdated_steps", 0),
                )
                self.coalesce_weight_sync = False

        if self.deterministic and self.seed is None:
            self.seed = 42

        if self.seed is not None and self.seed < 0:
            # Seed must be positive
            logger.warning("Seed is negative, setting to 42")
            self.seed = 42

        # If optm_lr is a dict, ensure `global` key is present for default learning rate
        # Otherwise, some uncovered params will be left `requires_grad=True` but with no optimizer updating them, which can cause confusion.
        if isinstance(self.optm_lr, dict):
            assert "global" in self.optm_lr, (
                "optm_lr dict must contain a 'global' key for default learning rate"
            )

        return self


class ParallelismConfig(BaseModel):
    n_init_replicas: int = Field(
        default=1,
        description="Number of initial replicas to be created",
    )
    tp_size: int = Field(default=2, description="Tensor parallelism size")
    cp_size: int = Field(default=1, description="Context parallelism size")
    ep_size: int = Field(default=1, description="Expert parallelism size")
    dp_shard_size: int = Field(
        default=1, description="Data Parallelism size in sharded mode"
    )
    pp_size: int = Field(default=1, description="Pipeline parallelism size")
    pp_dynamic_shape: bool = Field(
        default=False, description="Pipeline parallelism dynamic shape"
    )
    pp_micro_batch_size: int = Field(
        default=1,
        description=(
            "Pipeline parallelism micro batch size. "
            "n_microbatches = train_batch_per_replica / pp_micro_batch_size. "
            "Constraints: train_batch_per_replica % pp_micro_batch_size == 0, "
            "and n_microbatches % pp_size == 0 (for single-stage schedules). "
            "Smaller values reduce memory but increase pipeline bubbles."
        ),
    )
    dp_replicate_size: int = Field(
        default=1,
        description="Data Parallelism size in replica mode. Only configurable in SFT type job, must be 1 in GRPO type job for dynamic scaling support purpose.",
        choices=[1],
    )
    pp_schedule: str = Field(
        default="Interleaved1F1B",
        description=(
            "Pipeline parallelism schedule. "
            "Single-stage (1 stage per rank): '1F1B', 'GPipe'. "
            "Multi-stage (>=2 virtual stages per rank): 'Interleaved1F1B'. "
            "1F1B releases activations earlier than GPipe, reducing peak memory. "
            "Multi-stage schedules reduce pipeline bubbles but use more memory."
        ),
        choices=["1F1B", "GPipe", "Interleaved1F1B"],
    )
    pp_layers_per_stage: int = Field(
        default=2,
        description=(
            "Number of effective layers per PP stage. "
            "Layers are weighted (MoE=1.0, dense=0.5) to balance compute across stages. "
            "Only used for multi-stage schedules (Interleaved1F1B, etc.); "
            "ignored for single-stage schedules (GPipe, 1F1B) where it is computed automatically. "
            "Lower values = more virtual stages per rank = less pipeline bubbles but more memory."
        ),
    )

    @property
    def world_size(self):
        world_size = os.environ.get("WORLD_SIZE", 1)
        return int(world_size)

    @property
    def local_world_size(self):
        local_world_size = os.environ.get("LOCAL_WORLD_SIZE", 1)
        return int(local_world_size)


class RolloutParallelismConfig(ParallelismConfig):
    pass


class LoraConfig(BaseModel):
    r: int = Field(default=8, description="LoRA rank")
    lora_names: List[str] = Field(
        default=["default"],
        description="A List of name for the LoRA adapters. If multiple names are provided, then multiple LoRA adapters will be created and trained simultaneously.",
    )
    lora_path: Optional[str] = Field(
        default=None, description="Path to pre-trained LoRA weights"
    )
    lora_alpha: float = Field(default=8.0, description="LoRA alpha")
    lora_dropout: float = Field(default=0.0, description="LoRA dropout")
    target_modules: Union[List[str], str] = Field(
        default=None,
        description="LoRA target modules, can be a list of strings or 'all-linear'",
    )
    primary_adapter: Optional[str] = Field(
        default=None,
        description="The primary adapter name to be used for inference and evaluation when multiple adapters are trained simultaneously. If not set, the first adapter in `lora_names` will be used as the primary adapter.",
    )
    use_rslora: bool = Field(
        default=False,
        description="When set to True, uses [Rank-Stabilized LoRA](https://huggingface.co/papers/2312.03732)"
        " which sets the adapter scaling factor to `lora_alpha/math.sqrt(r)`, since it"
        " was proven to work better. Otherwise, it will use the original default"
        " value of `lora_alpha/r`.",
    )
    modules_to_save: Optional[List[str]] = Field(
        default=None,
        description="List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint. ",
    )
    alpha_pattern: Optional[Dict[str, float]] = Field(
        default=None,
        description="Per-module overrides for lora_alpha. Keys are regex patterns; evaluated in insertion order, first match wins.",
    )
    r_pattern: Optional[Dict[str, int]] = Field(
        default=None,
        description="Per-module overrides for LoRA rank r. Keys are regex patterns; evaluated in insertion order, first match wins.",
    )
    init_lora_weights: Union[
        bool,
        Literal["gaussian", "eva", "olora", "pissa", "pissa_niter_[number of iters]"],
    ] = Field(
        default=True,
        description="How to initialize the weights of the adapter layers."
        "Passing True (default) results in the default initialization from the reference implementation from Microsoft, with the LoRA B weight being set to 0. "
        "This means that without further training, the LoRA adapter will be a no-op."
        "Setting the initialization to False leads to random initialization of LoRA A and B, meaning that LoRA is not a no-op before training; this setting is intended for debugging purposes."
        "Passing ‘gaussian’ results in Gaussian initialization scaled by the LoRA rank for linear and layers. Pass 'loftq' to use LoftQ initialization. Passing 'eva' results in a data-driven initialization of Explained Variance Adaptation."
        "EVA initializes LoRA based on the SVD of layer input activations and achieves SOTA performance due to its ability to adapt to the finetuning data. Pass 'olora' to use OLoRA initialization. Passing 'pissa' results in the initialization of https://huggingface.co/papers/2404.02948",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if isinstance(self.target_modules, str):
            assert self.target_modules == "all-linear", (
                "target_modules must be a list of strings or 'all-linear'"
            )
        return self


class SampleConfig(BaseModel):
    num_steps: int = Field(
        default=40, description="Number of sampler inference steps for training"
    )
    eval_num_steps: int = Field(
        default=40, description="Number of sampler inference steps for evaluation"
    )
    guidance_scale: float = Field(
        default=4.5, description="Classifier-free guidance weight"
    )
    global_std: bool = Field(
        default=True, description="Whether to use all samples in a batch to compute std"
    )
    noise_level: float = Field(default=1.0, description="Noise level for sampling")
    deterministic_sampling: bool = Field(
        default=False, description="Whether to use deterministic sampling"
    )
    solver: str = Field(default="dpm2", description="Sampler solver to be used")


class TokenizerConfig(BaseModel):
    chunk_duration: int = 81
    load_mean_std: bool = False
    compile_encode: bool = False
    temporal_window: int = 16


class DiffusersConfig(BaseModel):
    dtype: str = Field(
        default="float32",
        description="Data type for the diffusers model, include the transformer and text encoder. The VAE is always in float32 for stability.",
        choices=["float16", "bfloat16", "float32"],
    )
    is_video: bool = Field(
        default=False, description="True if this model is video generate model"
    )
    max_prompt_length: int = Field(
        default=300, description="Maximum sequence length to use for the prompt"
    )
    weighting_scheme: str = Field(
        default="logit_normal", description="Method used to sample timestep"
    )
    train_flow_shift: float = Field(
        default=3.0, description="flow shift used for training"
    )
    offload: bool = Field(
        default=True,
        description="Whether to dynamic offload model parts from cuda to cpu",
    )
    logit_mean: float = Field(
        default=0.0,
        description="random sampling timestep logits mean for noise addition",
    )
    logit_std: float = Field(
        default=1.0,
        description="random sampling timestep logits std for noise addition",
    )
    inference_size: List[int] = Field(
        default=[1024, 1024],
        description="Image/video size for generation, [height, width]",
    )
    inference_frames: int = Field(
        default=41, description="Total frame of video size for generation"
    )
    train_frames: int = Field(
        default=41, description="Total frame of video size for training"
    )
    timesteps_fraction: float = Field(
        default=1.0,
        description="Fraction of timesteps to use during training. if set to less than 1.0, the model will be trained on a subset of the timesteps for each sample. this will speed up training but reduce the accuracy of policy gradient estimates.",
    )
    nft_beta: float = Field(
        default=1.0,
        description="Beta for the DiffusionNFT positive and negative loss computation",
    )
    weight_copy_decay_type: int = Field(
        default=0,
        description="Weight copy decay type for diffusers model in rl training",
    )
    lora: LoraConfig | None = Field(
        default=None, description="LoRA configuration for diffusers model"
    )
    sample: SampleConfig = Field(
        default_factory=SampleConfig, description="Sampling configuration"
    )
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)


class PolicyConfig(BaseModel):
    parallelism: ParallelismConfig = Field(default_factory=ParallelismConfig)

    diffusers: Optional[DiffusersConfig] = Field(default_factory=DiffusersConfig)

    is_diffusers: bool = Field(
        default=False, description="Whether this model is diffusers or not"
    )

    model_name_or_path: str = Field(
        # default="Qwen/Qwen2.5-3B-Instruct",  #'Qwen/Qwen2.5-VL-7B-Instruct'
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        description="The model name or path, compatible with huggingface model name or local path",
    )

    model_safetensor_path: Optional[str] = Field(
        default=None,
        description="The safetensor path",
    )

    model_revision: Optional[str] = Field(
        default=None,
        description="The revision of the model to use",
    )

    model_max_length: int = Field(
        default=4096,
        description="The maximum length for training, longer than this will be ignored for training stability",
    )

    model_gradient_checkpointing: bool = Field(
        default=True, description="Whether to use gradient checkpointing"
    )

    lora: LoraConfig | None = Field(default=None, description="LoRA configuration")
    trainable_map: Optional[Dict[str, bool]] = Field(
        default=None,
        description="Mapping of name -> bool. Keys can either be: "
        "- exact parameter names (from model.named_parameters()) "
        "- exact module paths (from model.named_modules()) ",
    )
    freeze_pattern: Optional[List[str]] = Field(
        default=None,
        description="Pattern-based configuration to freeze parts of the model. "
        "A list of regex patterns that match against parameter names; "
        "matched parameters will be frozen (requires_grad=False). "
        "Example: freeze_pattern = ['^visual\\..*'] freezes all visual components; "
        "freeze_pattern = ['^model\\.layers\\.[0-9]+\\.'] freezes layers 0-9.",
    )
    trainable_pattern: Optional[List[str]] = Field(
        default=None,
        description="Pattern-based configuration to train parts of the model. "
        "A list of regex patterns that match against parameter names; "
        "matched parameters will be set to require_grad=True otherwise require_grad=False. "
        "Example: trainable_pattern = ['^visual\\..*'] trains all visual components; "
        "trainable_pattern = ['^model\\.layers\\.[0-9]+\\.'] trains layers 0-9.",
    )

    enable_liger_kernel: bool = Field(
        default=False, description="Whether to use liger kernel."
    )
    enable_liger_cross_entropy: bool = Field(
        default=False,
        description="Whether to use liger cross entropy. Only valid for SFT now.",
    )
    enable_liger_fused_cross_entropy: bool = Field(
        default=False,
        description="Whether to use liger fused cross entropy. Only valid for SFT now.",
    )

    aux_loss_coeff: float = Field(
        default=0.0,
        description="Coefficient for auxiliary loss. If set to a positive value, the auxiliary loss will be added to the main loss.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        assert self.model_name_or_path is not None and self.model_name_or_path != "", (
            "model_name_or_path is required"
        )
        assert self.parallelism.tp_size > 0, "tp_size must be greater than 0"
        assert self.parallelism.ep_size > 0, "ep_size must be greater than 0"
        assert self.parallelism.cp_size > 0, "cp_size must be greater than 0"
        assert self.parallelism.pp_size > 0, "pp_size must be greater than 0"
        assert (
            self.parallelism.dp_shard_size >= -1 and self.parallelism.dp_shard_size != 0
        ), "dp_shard_size must be greater than 0 or -1 to be auto-inferred"
        assert self.trainable_pattern is None or self.freeze_pattern is None, (
            "trainable_pattern and freeze_pattern cannot be set at the same time"
        )
        return self


class SamplingConfig(BaseModel):
    temperature: float = Field(default=1.0, description="Temperature for sampling.")
    top_p: float = Field(default=1.0, description="Top-p for sampling.")
    top_k: int = Field(default=-1, description="Top-k for sampling.")
    repetition_penalty: float = Field(
        default=1.0, description="Repetition penalty for sampling."
    )
    use_flashinfer: bool = Field(
        default=False, description="Use flashinfer for sampling."
    )


class MultiTurnRolloutConfig(BaseModel):
    enable: bool = Field(
        default=False, description="Whether to enable multi-turn rollout."
    )
    enable_tools: bool = Field(
        default=False, description="Whether to enable tools in multi-turn rollout."
    )
    enable_thinking: bool = Field(
        default=False, description="Whether to enable thinking in multi-turn rollout."
    )
    custom_chat_template_path: Optional[str] = Field(
        default=None, description="The path to the custom chat template in chat."
    )
    max_assistant_turns: int = Field(
        default=5, gt=0, description="Max assistant turn count for multi-turn rollout."
    )
    add_generation_prompt: bool = Field(
        default=True,
        description="Whether to add generation prompt in multi-turn rollout.",
    )
    continue_final_message: bool = Field(
        default=False,
        description="Whether to continue the final message in multi-turn rollout.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if self.enable_tools:
            if self.add_generation_prompt:
                assert not self.continue_final_message, (
                    "continue_final_message must be False when add_generation_prompt is True"
                )
        return self


class RolloutAsyncConfig(BaseModel):
    max_concurrent_requests: int = Field(
        default=10,
        description="Maximum number of concurrent requests for rollout engine.",
    )


class ValidationConfig(BaseModel):
    enable: bool = Field(
        default=False,
        description="Enable validation during training.",
    )
    val_before_train: bool = Field(
        default=False,
        description="Enable validation before training starts (at step 0, after weight initialization).",
    )
    freq: int = Field(
        default=20,
        description="Validation frequency during training, in terms of training steps",
    )
    batch_size: Optional[int] = Field(
        default=None,
        description="Batch size for validation, will use the same rollout batch size as training if not set.",
    )
    dataset: DatasetConfig = Field(
        default_factory=DatasetConfig,
        description="Dataset configuration for validation. It includes dataset name, subset, revision and test split.",
    )

    temperature: float = Field(
        default=0.0, description="Temperature for sampling during validation."
    )
    top_p: Optional[float] = Field(
        default=None, description="Top-p for sampling during validation."
    )
    top_k: Optional[int] = Field(
        default=1, description="Top-k for sampling during validation."
    )
    repetition_penalty: float = Field(
        default=1.0, description="Repetition penalty for sampling during validation."
    )
    n_generation: int = Field(
        default=1,
        description="n parameter same like what in OpenAI chat API for validation.",
    )
    max_response_length: Optional[int] = Field(
        default=None,
        description="Max output length of rollout generation during validation.",
    )
    reward_function: Union[str, List[str], Dict[str, float]] = Field(
        default=[],
        description="Reward functions for the model. Currently support `single_choice`, `boxed_math`, and `format`. You can add weight to each reward function by passing a dict, e.g., {'single_choice': 0.9, 'format': 0.1}",
    )
    use_remote_reward: Optional[bool] = Field(
        default=None,
        description="Whether to use remote reward calculation. If None, will use the same as training policy. If set to True, the reward calculation will be done in a remote worker. If False, the reward calculation will be done in the local process.",
    )
    remote_reward: Optional[RemoteRewardConfig] = Field(
        default=None,
        description="Configuration for remote reward calculation. If None, will use the same as training policy.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if isinstance(self.reward_function, str):
            self.reward_function = {self.reward_function: 1.0}
        elif isinstance(self.reward_function, list):
            self.reward_function = {k: 1.0 for k in self.reward_function}
        assert isinstance(self.reward_function, dict), (
            "reward_function must be a dict of reward functions"
        )
        return self


class RolloutConfig(BaseModel):
    rollout_only: bool = Field(
        default=False,
        description="Run disaggregated generation and rewards without policy replicas or weight synchronization.",
    )
    max_prompts: Optional[int] = Field(
        default=None,
        gt=0,
        description="Optional total prompt limit for rollout-only execution; dataset epochs also bound execution.",
    )
    max_inflight_prompts: int = Field(
        default=128,
        gt=0,
        description="Maximum outstanding prompts across all rollout-only workers, including reward processing.",
    )
    completion_admission: bool = Field(
        default=False,
        description="Enable pre-generation completion identities and replay-protected reporting for disaggregated non-DAPO RL. Quality masks work in all modes independently.",
    )
    parallelism: RolloutParallelismConfig = Field(
        default_factory=RolloutParallelismConfig
    )
    enforce_eager: bool = Field(
        default=True, description="Whether to enable eager execution for vLLM."
    )
    include_stop_str_in_output: bool = Field(
        default=False, description="Whether to include stop string in output."
    )
    gpu_memory_utilization: float = Field(
        default=0.8,
        description="GPU memory utilization factor for rollout backend.",
    )
    enable_chunked_prefill: bool = Field(
        default=False, description="Whether to enable chunked prefill for vLLM."
    )
    max_response_length: int = Field(
        default=2048, description="Max output length of rollout generation."
    )
    n_generation: int = Field(
        default=16, description="n parameter same like what in OpenAI chat API."
    )
    n_generation_to_batch: bool = Field(
        default=False,
        description="Whether to treat n_generation as batch dimension in rollout generation.",
    )
    n_generation_mini_batch: Optional[int] = Field(
        default=None,
        description="The mini-batch size for n_generation, mainly used for diffusion rl to avoid cuda out-of-memory.",
    )

    batch_size: int = Field(default=1, description="Batch size for rollout.")

    quantization: str = Field(
        default="none",
        description="Quantization in vllm rollout generation.",
        choices=["none", "fp8"],
    )

    seed: Optional[int] = Field(default=None, description="random seed for rollout.")

    sampling_config: SamplingConfig = Field(default_factory=SamplingConfig)

    vllm_use_flashinfer: bool = Field(
        default=False, description="Use flashinfer for vllm rollout."
    )

    backend: str = Field(
        default="vllm",
        description="Backend for rollout. Currently support `vllm`, `vllm_async` and `trtllm`, and other custom backends.",
        choices=["vllm", "vllm_async", "trtllm"],
    )

    multi_turn_config: MultiTurnRolloutConfig = Field(
        default_factory=MultiTurnRolloutConfig,
        description="Configuration for multi-turn rollout.",
    )

    mode: str = Field(
        default="sync",
        description="Rollout mode, could be 'sync' or 'async'.",
        choices=["sync", "async"],
    )

    async_config: RolloutAsyncConfig = Field(
        default_factory=RolloutAsyncConfig,
        description="Configuration for async rollout.",
    )

    async_r2r_sync: Literal["disabled", "generation", "inference"] = Field(
        default="disabled",
        description=(
            "Async R2R weight sync mode.  'disabled' runs R2R synchronously on the "
            "inference stream.  'generation' runs R2R on a background thread and syncs "
            "the buffer to the live model before each rollout_generation() call.  "
            "'inference' additionally syncs before each policy forward pass."
        ),
    )
    r2r_sync_pack_tensors: bool = Field(
        default=False,
        description=(
            "Pack small tensors into byte-bounded buffers for rollout-to-rollout "
            "weight synchronization."
        ),
    )
    r2r_sync_bucket_size_bytes: int = Field(
        default=512 * 1024 * 1024,
        gt=0,
        description="Maximum packed R2R transfer size in bytes.",
    )
    r2r_sync_group_tensors: bool = Field(
        default=False,
        description=(
            "Issue the synchronous trainable-aware rollout-to-rollout broadcast "
            "(broadcast_all_params=false) as one grouped NCCL call instead of one "
            "call per tensor. The tensors and the trainable-only selection stay "
            "the same. No effect when r2r_sync_pack_tensors packs the transfer."
        ),
    )

    prefetch_rollout: bool = Field(
        default=False,
        description=(
            "Enable bounded prompt lookahead and background preparation. "
            "Single-rank disaggregated workers fetch on a background thread; "
            "multi-rank and colocated workers fetch on the control thread so "
            "distributed collectives stay coordinated. Colocated lookahead is "
            "limited to the current update's missing samples and drains before "
            "the learner changes the shared model. "
            "Backends that compose cosmos_rl.rollout.generation_mixin."
            "RolloutGenerationMixin (e.g. the gym example) additionally have their "
            "_prepare_sample hook dispatched on a background setup thread for each "
            "prefetched payload, so per-prompt setup work (env construction, "
            "tokenization, KV-cache prefill, ...) overlaps with in-flight engine "
            "calls on the previous batch.  Default off — most useful for "
            "simulation / multi-turn backends where per-prompt setup is non-trivial "
            "and straggler prompts would otherwise leave the engine underutilized "
            "at the tail of each rollout_generation() call.  The legacy "
            "enqueue_prefetch_payloads hook on RolloutBase is supported as a "
            "deprecation shim for backends that haven't yet migrated to the mixin."
        ),
    )

    prefetch_queue_maxsize: int = Field(
        default=2,
        ge=1,
        description=(
            "Maximum number of rollout prompt batches to keep in the bounded "
            "_prompt_queue when prefetch_rollout is enabled.  The default of 2 "
            "preserves the original one-batch look-ahead behavior.  Values above "
            "2 are useful only for absorbing bursty fetch/setup latency; each "
            "queued batch consumes the controller's samples_on_the_fly budget "
            "and can engage the soft throttle earlier, so keep this small relative "
            "to train.train_policy.allowed_outdated_steps."
        ),
    )

    broadcast_all_params: bool = Field(
        default=False,
        description=(
            "When true, R2R broadcasts the full model state_dict (trainable + "
            "non-trainable) instead of only the trainable subset.  Needed for "
            "models with frozen components (e.g. vision encoders) that must be "
            "synced across rollout replicas."
        ),
    )

    failure_exit_timeout_s: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Opt-in exit deadline for a disaggregated rollout process whose work "
            "loop failed. When set, a daemon timer armed before teardown calls "
            "os._exit(1) if the process has not exited this many seconds after "
            "the failure, so a teardown step that blocks (engine shutdown, "
            "packer close, distributed teardown) cannot keep a failed replica "
            "alive. None (default) never forces an exit."
        ),
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if isinstance(self.parallelism, dict):
            self.parallelism = RolloutParallelismConfig(**self.parallelism)

        backends_to_check = ["vllm", "trtllm", "vllm_async"]
        if self.backend in backends_to_check:
            _fields_no_need_to_check = [
                "n_init_replicas",
                "tp_size",
                "pp_size",
                "dp_shard_size",
            ]
            for field_name, field_info in RolloutParallelismConfig.model_fields.items():
                if field_name not in _fields_no_need_to_check:
                    default_value = field_info.default
                    actual_value = getattr(self.parallelism, field_name)
                    if actual_value != default_value:
                        raise ValueError(
                            f"Only {_fields_no_need_to_check} fields can be set for rollout parallelism."
                        )
        return self


class LoggingConfig(BaseModel):
    wandb_run_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Explicit W&B run ID. Unset preserves train.timestamp.",
    )
    wandb_run_name: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Exact W&B display name, without an appended timestamp. Unset preserves experiment_name behavior.",
    )
    wandb_resume: Optional[Literal["allow", "must", "never", "auto"]] = Field(
        default="allow",
        description="W&B resume policy; None defers to SDK settings, including environment configuration. Defaults to allow for compatibility. Initialization remains best-effort, including must mode.",
    )
    logger: List[str] = Field(
        default_factory=list,
        description="List of loggers to use, e.g., ['console', 'wandb']",
    )
    level: Optional[str] = Field(
        default=None,
        description=(
            "Log level for the 'cosmos' logger (DEBUG, INFO, WARNING, ...), "
            "applied to every component that loads this config -- including "
            "workers on other nodes, which is what makes it usable where an "
            "environment variable would have to be plumbed through the batch "
            "template. COSMOS_LOG_LEVEL overrides it, so an operator can raise "
            "verbosity for a single run without editing a shared config. "
            "Unset leaves the import-time level untouched."
        ),
    )
    log_interval: int = Field(
        default=100,
        description="Log interval (in steps) for loss averaging.",
    )
    multi_modal_log_interval: Optional[int] = Field(
        default=None,
        description="Log interval (in steps) for multi-modal logging such as images and videos.",
    )
    project_name: str = Field(
        default="cosmos_rl",
        description="Wandb project name for logging. If set, the training will be logged to this project.",
    )
    group_name: Optional[str] = Field(
        default=None,
        description="Wandb group name for logging. If set, the training will be logged to this group.",
    )
    experiment_name: Optional[str] = Field(
        default=None,
        description="A short display name for this run. If not set, will use the `output_dir` as the experiment name.",
    )
    report_mfu: bool = Field(
        default=False,
        description="Whether to report the MFU (Model FLOPs Utilization) to wandb.",
        json_schema_extra={"hide_in_doc": True},
    )

    @model_validator(mode="after")
    def check_params_value(self):
        if self.logger:
            self.logger = [logger.lower() for logger in self.logger]
        return self


class VLAConfig(BaseModel):
    objective_weighting: Optional[Literal["sample", "episode"]] = Field(
        default=None,
        description="Opt-in GRPO objective: equal action-chunk samples or nonempty episodes. Unset preserves each trainer's existing loss normalization.",
    )
    vla_type: str = Field(
        default="openvla-oft",
        description="VLA type: openvla-oft, openvla, or cosmos-policy",
        choices=["openvla-oft", "openvla", "cosmos-policy"],
    )

    num_envs: int = Field(default=1, description="Number of environments to rollout.")

    use_proprio: bool = Field(
        default=False, description="Whether to use proprioceptive information."
    )

    proprio_dim: int = Field(
        default=7, description="Dimension of proprioceptive information."
    )

    num_images_in_input: int = Field(
        default=1, description="Number of images in input."
    )

    training_chunk_size: int = Field(
        default=16, description="Number of chunks to train in one iteration."
    )

    save_video: bool = Field(
        default=False, description="Whether to save video of validation rollout."
    )

    continuous: bool = Field(
        default=False, description="Whether to enable continuous simulation + rollout."
    )

    trace_verbosity: int = Field(
        default=1,
        description="Verbosity level for tracing. 0=disabled, 1=validation only, 2=all.",
    )

    unnorm_key: str = Field(
        default="libero_10_no_noops",
        description="The unnormalized key for the dataset.",
    )

    max_steps: Optional[int] = Field(
        default=None,
        description="Override max steps per episode. None uses the simulator default.",
    )

    use_subprocess: Optional[bool] = Field(
        default=None,
        description="Run simulator in a subprocess. None = default per simulator (True for LIBERO/RoboTwin). Set False to run in-process and avoid subprocess hangs (e.g. multi-rank eval).",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        return self


class DistillationConfig(BaseModel):
    max_completed_bytes: Optional[int] = Field(
        default=None,
        gt=0,
        description="Maximum logical packed teacher-result bytes retained in Redis and in each learner inbox; ownership retires after consumption or cancellation.",
    )
    max_pending_requests: Optional[int] = Field(default=None, gt=0)
    max_pending_bytes: Optional[int] = Field(default=None, gt=0)
    max_request_bytes: Optional[int] = Field(default=None, gt=0)
    max_result_bytes: Optional[int] = Field(default=None, gt=0)
    enable: bool = Field(default=False, description="Whether to enable distillation.")

    parallelism: ParallelismConfig = Field(default_factory=ParallelismConfig)

    model_name_or_path: str = Field(
        # default="Qwen/Qwen2.5-3B-Instruct",  #'Qwen/Qwen2.5-VL-7B-Instruct'
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        description="The teacher model name or path, compatible with huggingface model name or local path",
    )

    model_revision: Optional[str] = Field(
        default=None,
        description="The revision of the teacher model to use",
    )

    compile: bool = Field(
        default=True, description="Whether to use torch.compile for teacher model."
    )
    # --------- FSDP ---------

    master_dtype: str = Field(
        default="float32",
        description="The master weight data type for teacher model, is orthognal to `param_dtype`. Should be high precision for convergence consideration",
        choices=["bfloat16", "float16", "float32"],
    )

    param_dtype: str = Field(
        default="bfloat16",
        description="The data type for forward/backward of teacher model. Outside forward/backward, params are in `master_dtype`",
        choices=["bfloat16", "float16", "float32"],
    )

    logprob_dtype: str = Field(
        default="float32",
        description="The data type for logprobs calculation of teacher model.",
        choices=["bfloat16", "float16", "float32"],
    )

    fsdp_reduce_dtype: str = Field(
        default="float32",
        description="The data type for reduction in FSDP for teacher model.",
        choices=["float32"],
    )

    fsdp_offload: bool = Field(
        default=False,
        description="Whether to offload the teacher model to CPU if using FSDP",
    )

    fsdp_reshard_after_forward: str = Field(
        default="never",
        description="Reshard the param after forward pass in FSDP for teacher model. Default to 'never' to avoid unnecessary overhead.",
        choices=["always", "never", "default"],
    )

    batch_size_per_replica: int = Field(
        default=8, description="Batch size for teacher model per replica."
    )

    max_token_len_per_mini_batch: Optional[int] = Field(
        default=None,
        description="Maximum token length per mini batch. If set, dynamic mini-batch sizing will be applied based on this limit for teacher model.",
    )

    sequence_packing: bool = Field(
        default=False,
        description="Whether to enable sequence packing for teacher model. If set to True, the input sequences will be packed into a single tensor for training stability.",
    )

    mini_batch: int = Field(
        default=1,
        description="mini batch size for teacher model in each replica.",
    )

    seed: Optional[int] = Field(
        default=None, description="Random seed for teacher model."
    )

    kl_penalty_coef: float = Field(
        default=1.0, description="The coefficient for KL penalty."
    )

    kl_discount_factor: float = Field(
        default=0.0, description="The discount factor for KL penalty."
    )

    include_prompt: bool = Field(
        default=False,
        description="Whether to include prompt in the teacher model KL calculation.",
    )

    top_k: int = Field(
        default=0,
        description="Top-k filtering for teacher model logits before KL calculation. If larger than 0, generalized Jensen-Shannon Divergence will be used.",
    )

    jsd_beta: float = Field(
        default=0.5,
        description="Interpolation coefficient between `0.0` and `1.0` of the Generalized Jensen-Shannon Divergence "
        "loss. When beta is `0.0`, the loss is the KL divergence. When beta is `1.0`, the loss is the Inverse KL "
        "Divergence.",
    )

    trainer_token_ids_from_teacher: bool = Field(
        default=True,
        description="Whether the trainer gets all top_k token ids directly from its redis interacted teacher model during distillation rather than from the rollout structure. This can simplify the rollout payload when being transferred in the framework.",
    )

    rollout_top_k_recompute: bool = Field(
        default=False,
        description="Whether to recompute all top-k logprobs with top-k token ids after the full sequence generated during rollout for distillation. This can ensure the completion generation process with no large top-k kept so that not degrade the generation efficiency.",
    )

    @model_validator(mode="after")
    def check_params_value(self):
        assert self.model_name_or_path is not None and self.model_name_or_path != "", (
            "model_name_or_path is required"
        )
        assert self.parallelism.tp_size > 0, "tp_size must be greater than 0"
        assert self.parallelism.ep_size > 0, "ep_size must be greater than 0"
        assert self.parallelism.cp_size > 0, "cp_size must be greater than 0"
        assert self.parallelism.pp_size > 0, "pp_size must be greater than 0"
        assert (
            self.parallelism.dp_shard_size >= -1 and self.parallelism.dp_shard_size != 0
        ), "dp_shard_size must be greater than 0 or -1 to be auto-inferred"
        if self.top_k <= 0:
            self.trainer_token_ids_from_teacher = False
            logger.warning(
                "top_k is not set for distillation, so trainer_token_ids_from_teacher is set to False."
            )
        return self


class Config(BaseModel):
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    controller_execution_id: Optional[str] = Field(
        default=None,
        description="Controller-owned attempt fence for application checkpoint recovery.",
        json_schema_extra={"hide_in_doc": True},
    )
    custom: Dict[str, Any] = Field(
        default_factory=dict, description="Custom script configuration."
    )
    train: TrainingConfig = Field(default_factory=TrainingConfig)
    rollout: RolloutConfig = Field(default_factory=RolloutConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    profiler: ProfilerConfig = Field(default_factory=ProfilerConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    distillation: DistillationConfig = Field(default_factory=DistillationConfig)
    vla: VLAConfig = Field(default_factory=VLAConfig)
    redis: str = Field(
        default="",
        description="Redis server address port, format: port",
        json_schema_extra={"hide_in_doc": True},
    )
    eth_ips: str = Field(
        default="",
        description="List of eth ip addresses, format: ip1;ip2;ip3",
        json_schema_extra={"hide_in_doc": True},
    )
    mode: str = Field(
        default="disaggregated",
        description="Running mode, could be 'disaggregated' or 'colocated' or 'colocated_separated'",
        choices=["disaggregated", "colocated", "colocated_separated"],
    )

    @classmethod
    def from_dict(cls, config_data: dict[str, Any]) -> "Config":
        if "train" in config_data:
            # Set unique timestamp for output directory
            if (
                "timestamp" not in config_data["train"]
                or config_data["train"]["timestamp"] == ""
            ):
                config_data["train"]["timestamp"] = datetime.now().strftime(
                    "%Y%m%d%H%M%S"
                )
                config_data["train"]["output_dir"] = os.path.join(
                    config_data["train"]["output_dir"],
                    config_data["train"]["timestamp"],
                )
        config = cls.model_validate(config_data)
        config = update_config_if_modelscope(config)
        # Apply the configured log level here rather than at each entry point:
        # every component -- controller, policy, rollout, reference, and any
        # embedder -- materialises its config through this one call, and there
        # is no earlier hook, since logging is configured at import time.
        # No-ops unless [logging].level is set or COSMOS_LOG_LEVEL is exported.
        configure_logging(config.logging.level)
        return config

    @property
    def execution_plan(self):
        return resolve_execution(self)

    @model_validator(mode="before")
    def preprocess(cls, data: dict) -> dict:
        data = normalize_execution(data)
        # Handle for train_policy type
        if len(data) == 0:
            # empty data, all fields set to default values.
            return data

        if "train_policy" in data.get("train", {}):
            train_policy_data = data["train"]["train_policy"]

            # Honor an explicit ``type`` declaration (the discriminator
            # for ``Union[SFTDataConfig, GrpoConfig]``); only infer
            # ``type`` from heuristics when the field is absent.
            # Pre-2026-05 behavior unconditionally overwrote ``type``
            # from GRPO-characteristic-field presence, which silently
            # flipped explicit ``type = "grpo"`` to ``"sft"`` for
            # non-LLM RL configs that don't naturally use ``temperature
            # / epsilon_low / epsilon_high / kl_beta / use_remote_reward``
            # (e.g. the gym example trainer in tools/gym_example/).
            # That behavior is now restricted to the "no explicit type"
            # path, where it still infers reasonably for legacy configs
            # that omit the discriminator.
            if "type" not in train_policy_data:
                if any(
                    key in train_policy_data
                    for key in [
                        "temperature",
                        "epsilon_low",
                        "epsilon_high",
                        "kl_beta",
                        "use_remote_reward",
                    ]
                ):
                    train_policy_data["type"] = "grpo"
                else:
                    train_policy_data["type"] = "sft"
        return data

    @model_validator(mode="after")
    def check_params_value(self):
        resolve_execution(self)
        if self.execution.path is not None and self.distillation.enable:
            for name, default in (
                ("max_pending_requests", 1024),
                ("max_pending_bytes", 256 * 1024**2),
                ("max_request_bytes", 16 * 1024**2),
                ("max_result_bytes", 64 * 1024**2),
                ("max_completed_bytes", 256 * 1024**2),
            ):
                if getattr(self.distillation, name) is None:
                    setattr(self.distillation, name, default)
        if self.rollout.rollout_only:
            if (
                self.mode != "disaggregated"
                or self.policy.parallelism.n_init_replicas != 0
            ):
                raise ValueError(
                    "rollout_only requires disaggregated mode and zero policy replicas"
                )
            if self.rollout.backend == "trtllm":
                raise ValueError("rollout_only does not yet support the TRT-LLM worker")
            if self.rollout.parallelism.n_init_replicas < 1:
                raise ValueError("rollout_only requires at least one rollout replica")
            if (
                self.train.train_policy.type != "grpo"
                or self.train.train_policy.variant == "dapo"
            ):
                raise ValueError(
                    "rollout_only currently supports non-DAPO GRPO rollout configuration"
                )
            if (
                self.rollout.n_generation < 1
                or self.rollout.batch_size < 1
                or self.train.epoch < 1
            ):
                raise ValueError(
                    "rollout_only requires positive n_generation, batch_size and epoch"
                )
            if (
                self.validation.enable
                or self.distillation.enable
                or self.train.resume
                or self.rollout.completion_admission
                or self.train.train_policy.data_dispatch_as_rank_in_mesh
                or self.rollout.async_r2r_sync != "disabled"
            ):
                raise ValueError(
                    "rollout_only does not support validation, distillation, resume, completion admission, rank dispatch or async weight sync"
                )
        if self.rollout.completion_admission:
            if (
                self.mode != "disaggregated"
                or self.train.train_policy.type != "grpo"
                or self.train.train_policy.variant == "dapo"
            ):
                raise ValueError(
                    "Identified completion reporting requires disaggregated non-DAPO RL"
                )
        if self.policy.parallelism.pp_size > 1:
            pp = self.policy.parallelism
            batch = self.train.train_batch_per_replica
            mbs = pp.pp_micro_batch_size

            assert mbs > 0, "pp_micro_batch_size must be greater than 0"

            assert batch % mbs == 0, (
                f"train_batch_per_replica ({batch}) must be divisible by "
                f"pp_micro_batch_size ({mbs}). "
                f"Try setting pp_micro_batch_size to a factor of {batch}."
            )

            # TODO: test FSDP CPU offload with PP and remove this restriction if it works
            assert not self.train.fsdp_offload, (
                "FSDP CPU offload (fsdp_offload=True) is not yet validated with "
                "pipeline parallelism (pp_size > 1). Disable fsdp_offload or pp."
            )

            # Validate mini_batch <= train_batch_per_replica for SFT
            if hasattr(self.train.train_policy, "mini_batch"):
                mb = self.train.train_policy.mini_batch
                assert batch % mb == 0, (
                    f"train_batch_per_replica ({batch}) must be divisible by "
                    f"mini_batch ({mb}). Set mini_batch <= train_batch_per_replica."
                )

        # Validate constraints for GRPO with LoRA
        if (
            isinstance(self.train.train_policy, GrpoConfig)
            and self.policy.lora is not None
        ):
            # compile must be disabled due to known incompatibilities
            if self.train.compile:
                raise ValueError(
                    "Invalid config: GRPO with LoRA requires train.compile=False."
                )
            # TP must be 1 to avoid unsupported/distributed behaviors
            if self.policy.parallelism.tp_size != 1:
                raise ValueError(
                    "Invalid config: GRPO with LoRA requires policy.parallelism.tp_size == 1."
                )
        if self.train.train_policy.type == "grpo":
            limit = outdated_steps_limit(self.train.train_policy)
            if limit is not None and limit + 1 < self.train.sync_weight_interval:
                self.train.train_policy.allowed_outdated_steps = (
                    self.train.sync_weight_interval - 1
                )
                logger.warning(
                    f"allowed_outdated_steps is less than sync_weight_interval - 1, setting allowed_outdated_steps to {self.train.sync_weight_interval - 1}."
                )
            if (
                limit is None
                and self.train.train_policy.max_inflight_steps is None
                and self.mode != "colocated"
            ):
                logger.warning(
                    "allowed_outdated_steps = -1 (unbounded) and max_inflight_steps "
                    "is unset: nothing bounds how many rollouts the controller "
                    "dispatches ahead of training. Set max_inflight_steps."
                )

        if self.train.train_policy.type == "grpo" and (
            self.train.train_policy.dispatch_on_trainer_ready
            and (self.mode == "colocated" or self.train.prefetch_payloads)
        ):
            raise ValueError(
                "train.train_policy.dispatch_on_trainer_ready dispatches rollouts as they "
                "arrive and requires disaggregated mode without train.prefetch_payloads"
            )

        # Handle for evaludation configuration.
        if isinstance(self.validation.dataset.split, str):
            self.validation.dataset.split = [self.validation.dataset.split]

        if self.train.train_policy.type == "grpo":
            if self.validation.use_remote_reward is None:
                self.validation.use_remote_reward = (
                    self.train.train_policy.use_remote_reward
                )
            else:
                assert (
                    self.train.train_policy.use_remote_reward
                    == self.validation.use_remote_reward
                ), (
                    "train.train_policy.use_remote_reward and validation.use_remote_reward must be the same."
                )
            if self.validation.remote_reward is None:
                self.validation.remote_reward = self.train.train_policy.remote_reward

        if self.train.transfer_dtype is None:
            # Default use master_dtype as transfer_dtype
            self.train.transfer_dtype = self.train.master_dtype

        if self.distillation.enable:
            if self.rollout.multi_turn_config.enable:
                raise ValueError(
                    "Multi-turn distillation is not supported: teacher requests "
                    "do not preserve per-trajectory conversation context and "
                    "token alignment. Disable distillation or multi-turn rollout."
                )
            self.train.train_policy.rollout_as_token_ids = True
            logger.info(
                "Distillation is enabled, so rollout_as_token_ids is set to True."
            )
            self.train.train_policy.bypass_reward = True
            logger.info("Distillation is enabled, so bypass_reward is set to True.")
        else:
            self.distillation.top_k = 0  # disable top_k if distillation is not enabled
            logger.info("Distillation is not enabled, so top_k is set to 0.")
        return self


COSMOS_CONFIG_SCHEMA = Config.model_json_schema(
    schema_generator=CustomJsonSchemaGenerator
)
