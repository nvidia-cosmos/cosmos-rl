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

import inspect
from typing import Optional, Callable, List, Dict, Iterator, Tuple, Any
from itertools import islice
import math
from tqdm import tqdm
from abc import ABC

import torch
import datasets
from torch.utils.data import DataLoader, Dataset, DistributedSampler, TensorDataset

from cosmos_rl.dispatcher.data.packer.base import BaseDataPacker
from cosmos_rl.policy.config import Config
from cosmos_rl.dispatcher.data import (
    CosmosDataset,
    RLDataset,
    RLPayload,
    CosmosValidationDataset,
)
from cosmos_rl.dispatcher.data import IdxAndRLPayload
from cosmos_rl.utils.checkpoint import CheckpointMananger
from cosmos_rl.dispatcher.data.resume import (
    ControllerResumeAdapter,
    ControllerResumeMetadata,
)
from cosmos_rl.utils.logging import logger
from cosmos_rl.utils.resume import NoCheckpointFound
from cosmos_rl.utils.util import split_train_n_val_dataset


class DataFetcherBase(ABC):
    """
    DataFetcherBase is the base class for all data fetchers.
    """

    def __init__(
        self,
        config: Config,
        data_packer: BaseDataPacker,
        val_data_packer: BaseDataPacker,
        dataset: Optional[Callable[[Config], Dataset]] = None,
        val_dataset: Optional[Callable[[Config], Dataset]] = None,
        is_rl: bool = True,
    ):
        self.config = config
        self.data_packer = data_packer
        self.val_data_packer = val_data_packer
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.is_rl = is_rl

    def load_dataset(self):
        if self.dataset is not None and isinstance(self.dataset, Callable):
            self.dataset = self.dataset(self.config)
        if self.val_dataset is not None and isinstance(self.val_dataset, Callable):
            self.val_dataset = self.val_dataset(self.config)

    def query_reference_answer(
        self, prompt_idx: int, dataset_type: str = "train"
    ) -> Any:
        """
        Query the reference answer from the dataset based on the prompt index.
        Args:
            prompt_idx (int): The index of the prompt in the dataset.
            dataset_type (str): The type of the dataset, either "train" or "val".
        Returns:
            Any: The reference answer corresponding to the prompt index.
        """
        if self.dataset is None:
            raise ValueError("Dataset is not loaded")
        if self.config.validation.enable and self.val_dataset is None:
            raise ValueError("Validation dataset is not loaded")

        if dataset_type == "train":
            return self.dataset.train_set.get_reference_answer(prompt_idx)
        elif dataset_type == "val":
            return self.val_dataset.val_set.get_reference_answer(prompt_idx)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")


class ControllerDataFetcher(DataFetcherBase):
    """
    ControllerDataFetcher is responsible for fetching data from the dataset for policy and rollout.
    """

    def __init__(
        self,
        config: Config,
        dataset: Optional[Callable[[Config], Dataset]] = None,
        val_dataset: Optional[Callable[[Config], Dataset]] = None,
        sampler: Optional[Callable] = None,
        batch_sampler: Optional[Callable] = None,
        val_sampler: Optional[Callable] = None,
        val_batch_sampler: Optional[Callable] = None,
        is_rl: bool = True,
        resume_adapter: Optional[ControllerResumeAdapter] = None,
    ):
        # ControllerDataFetcher doesn't need data packer.
        super().__init__(
            config,
            None,
            None,
            dataset,
            val_dataset,
            is_rl,
        )

        # Whether the first P2R compares the rollout's own startup weights with
        # the policy's. A resume clears it below: the restored weights differ.
        self.weight_sync_check_pending = getattr(
            config.train, "initial_weight_sync_check", True
        )

        self.ckpt_extra_info = {}
        self.resume_adapter = resume_adapter
        self.resume_metadata: Optional[ControllerResumeMetadata] = None
        if resume_adapter is not None and not is_rl:
            raise ValueError(
                "Controller resume adapters require controller-owned sampling"
            )
        self.epoch = 1
        self.train_iterator_exhausted = False
        self.remain_samples_num = -1
        self.sampler = sampler
        self.batch_sampler = batch_sampler
        self.val_sampler = val_sampler
        self.val_batch_sampler = val_batch_sampler

        # Undispatched dataloader rows, including shared-queue batch remainders.
        self.fetched_data_buffer: List = []
        self.fetched_data_buffer_for_validation: List = []
        # Dict to track the number of data fetched for each policy at current step when data_dispatch_as_rank_in_mesh is enabled.
        self.data_fetched_for_each_policy_at_step = {}

        if self.config.train.train_policy.type == "sft":
            assert self.config.train.train_policy.dataloader_batch_size, (
                "[DataFetcher] dataloader_batch_size must be set for SFT policy"
            )
            # Set n_generation to 1 for SFT policy to avoid duplicated data counting when calculating the related value.
            self.config.rollout.n_generation = 1

        # Controller should always load the dataset and dataloader.
        self.load_dataset()

    def set_rollout_global_mesh_size(self, global_mesh_size: int):
        self.rollout_global_mesh_size = global_mesh_size

    def set_policy_global_mesh_size(self, global_mesh_size: int):
        self.policy_global_mesh_size = global_mesh_size

    def load_dataset(self):
        """
        Load the dataset and dataloader for epochs.
        """
        super().load_dataset()

        remain_samples_num = 0
        if self.is_rl:
            self.rollout_batch_size = (
                self.config.train.train_policy.dataloader_batch_size
                or self.config.rollout.batch_size
            )
            if self.dataset is not None:
                assert isinstance(self.dataset, Dataset)
                self.dataset = CosmosDataset(config=self.config, train_set=self.dataset)
                logger.info(
                    "[Controller] Using provided dataset for training, dataset specification in the toml config will be ignored"
                )
            else:
                self.dataset = CosmosDataset(config=self.config)

            if (
                self.config.validation.enable
                and self.val_dataset is None
                and not self.config.validation.dataset.name
            ):
                # If validation is enabled but no val_dataset or validation dataset name is provided, split from training dataset.
                train_dataset, val_dataset = split_train_n_val_dataset(
                    self.dataset.train_set.dataset, self.config
                )
                self.dataset.train_set.dataset = train_dataset
                self.val_dataset = val_dataset

            if self.config.train.local_dataset:
                train_index_set = RLDataset(
                    TensorDataset(torch.arange(len(self.dataset.train_set))),
                    self.config,
                )
                assert len(train_index_set) == len(self.dataset.train_set)
                self.dataset.train_set = train_index_set

            remain_samples_num = (
                (
                    len(self.dataset.train_set)
                    * self.config.rollout.n_generation
                    * self.config.train.epoch
                )
                if self.dataset is not None
                else 0
            )  # Total number of samples of policy training will consume.

            if self.sampler is not None:
                logger.info("[DataFetcher] Using provided sampler for training")
                if isinstance(self.sampler, Callable):
                    train_sampler = self.sampler(
                        self.dataset.train_set,
                        num_replicas=1,
                        rank=0,
                        shuffle=self.config.train.train_policy.dataloader_shuffle,
                        drop_last=False,
                    )
                else:
                    train_sampler = self.sampler
            else:
                train_sampler = DistributedSampler(
                    self.dataset.train_set,
                    num_replicas=1,
                    rank=0,
                    shuffle=self.config.train.train_policy.dataloader_shuffle,
                    drop_last=False,
                    seed=self.config.train.train_policy.dataloader_seed,
                )
            self.train_sampler = train_sampler
            if self.batch_sampler is not None and isinstance(
                self.batch_sampler, Callable
            ):
                sig = inspect.signature(self.batch_sampler)
                kwargs = {
                    "dataset": self.dataset.train_set.dataset,
                    "num_replicas": 1,
                    "rank": 0,
                    "num_workers": self.config.train.train_policy.dataloader_num_workers,
                    "config": self.config,
                    "sampler": self.train_sampler,
                    "batch_size": self.rollout_batch_size,
                    "drop_last": False,
                }
                # Filter kwargs to only those the function accepts
                filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
                self.batch_sampler = self.batch_sampler(**filtered)
            if self.config.train.resume and self.resume_adapter is not None:
                metadata = self.resume_adapter.load_metadata(self.config)
                if metadata is None:
                    if isinstance(self.config.train.resume, str):
                        raise FileNotFoundError(self.config.train.resume)
                    self.config.train.resume = False
                    # Discovery found nothing. Do not reconstruct a cursor or
                    # turn step zero into a false 'no checkpoint' result.
                else:
                    if not isinstance(metadata, ControllerResumeMetadata):
                        raise TypeError(
                            "load_metadata must return ControllerResumeMetadata or None"
                        )
                    owner = (
                        "batch_sampler" if self.batch_sampler is not None else "sampler"
                    )
                    if metadata.sampling_owner != owner:
                        raise ValueError(
                            f"Resume sampling owner {metadata.sampling_owner!r} does not match {owner!r}"
                        )
                    self.resume_metadata = metadata
                    # Publish one selected checkpoint through controller config
                    # so custom trainers need not independently rediscover it.
                    self.config.train.resume = metadata.checkpoint_path
                    self.ckpt_extra_info = metadata.to_checkpoint_extra_info()
                    self.epoch = metadata.epoch
                    remain_samples_num = metadata.remaining_completions
                    self.weight_sync_check_pending = False
            elif self.config.train.resume:
                try:
                    self.ckpt_manager = CheckpointMananger(self.config)
                    self.ckpt_extra_info = (
                        self.ckpt_manager.load_extra_info_from_checkpoint()
                    )
                    # Workers must restore this selection, not independently
                    # discover an older/newer checkpoint or start from scratch.
                    self.config.train.resume = (
                        self.ckpt_manager.selected_checkpoint_path
                    )
                    # Only a successful resume replaces the initial reference
                    # weights. An automatic discovery miss is a fresh run.
                    self.weight_sync_check_pending = False
                    remain_samples_num = self.ckpt_extra_info.get(
                        "remain_samples_num", remain_samples_num
                    )
                    self.epoch = (
                        self.config.train.epoch
                        - (
                            math.ceil(
                                remain_samples_num
                                / (
                                    len(self.dataset.train_set)
                                    * self.config.rollout.n_generation
                                )
                            )
                        )
                        + 1
                    )
                    logger.info(
                        f"[DataFetcher] Resuming from checkpoint, current epoch: {self.epoch}, remaining samples: {remain_samples_num}"
                    )

                    train_dataloader_bias = (
                        max(
                            0,
                            len(self.dataset.train_set)
                            - (
                                (
                                    math.ceil(
                                        remain_samples_num
                                        / self.config.rollout.n_generation
                                    )
                                )
                                % len(self.dataset.train_set)
                            ),
                        )
                    ) % len(self.dataset.train_set)
                    logger.info(
                        f"[DataFetcher] Loaded extra info from checkpoint: {self.ckpt_extra_info} and Skipping the first {train_dataloader_bias} samples to align with the checkpoint"
                    )
                    from cosmos_rl.policy.trainer.sampler import SkippingSampler

                    if hasattr(self.train_sampler, "set_epoch"):
                        # Here the epoch from 1 to total epoch count, not start from 0
                        self.train_sampler.set_epoch(self.epoch)

                    self.train_sampler = SkippingSampler(
                        base_sampler=self.train_sampler,
                        skip_samples=train_dataloader_bias
                        // (
                            len(list(islice(iter(self.train_sampler), 1))[0])
                            if isinstance(
                                list(islice(iter(self.train_sampler), 1))[0], list
                            )
                            else 1
                        ),
                    )
                    if self.batch_sampler is not None:
                        if hasattr(self.batch_sampler, "set_epoch"):
                            self.batch_sampler.set_epoch(self.epoch)
                        self.batch_sampler = SkippingSampler(
                            base_sampler=self.batch_sampler,
                            skip_samples=train_dataloader_bias
                            // (
                                len(list(islice(iter(self.batch_sampler), 1))[0])
                                if isinstance(
                                    list(islice(iter(self.batch_sampler), 1))[0], list
                                )
                                else 1
                            ),
                        )
                except NoCheckpointFound:
                    if isinstance(self.config.train.resume, str):
                        raise
                    self.config.train.resume = False
                    self.ckpt_extra_info = {}
                    logger.info("No committed checkpoint found; starting a new run.")

            if hasattr(self.train_sampler, "set_epoch"):
                # Here the epoch from 1 to total epoch count, not start from 0
                self.train_sampler.set_epoch(self.epoch)
            if hasattr(self.batch_sampler, "set_epoch"):
                self.batch_sampler.set_epoch(self.epoch)

            if self.resume_metadata is not None:
                effective_sampler = (
                    self.batch_sampler
                    if self.batch_sampler is not None
                    else self.train_sampler
                )
                self.resume_adapter.restore_sampler(
                    effective_sampler, self.resume_metadata
                )

            if self.batch_sampler is not None:
                logger.info(
                    "[DataFetcher] Using custom batch Sampler that yields list of indices for training dataset."
                )
                self.train_dataloader = DataLoader(
                    self.dataset.train_set,
                    num_workers=self.config.train.train_policy.dataloader_num_workers,
                    prefetch_factor=self.config.train.train_policy.dataloader_prefetch_factor,
                    collate_fn=RLPayload.collate_fn,
                    batch_sampler=self.batch_sampler,
                )
            else:
                self.train_dataloader = DataLoader(
                    self.dataset.train_set,
                    batch_size=self.rollout_batch_size,
                    shuffle=False,
                    num_workers=self.config.train.train_policy.dataloader_num_workers,
                    prefetch_factor=self.config.train.train_policy.dataloader_prefetch_factor,
                    collate_fn=RLPayload.collate_fn,
                    sampler=self.train_sampler,
                )
            self.train_dataloader_iter = iter(self.train_dataloader)

            if self.config.validation.enable:
                self.val_batch_size = (
                    self.config.train.train_policy.dataloader_batch_size
                    or self.config.validation.batch_size
                    or self.rollout_batch_size
                )
                assert self.val_batch_size > 0, (
                    "[DataFetcher] val_batch_size should be greater than 0."
                )
                if self.val_dataset is not None:
                    assert isinstance(self.val_dataset, Dataset) or isinstance(
                        self.val_dataset, datasets.arrow_dataset.Dataset
                    )
                    self.val_dataset = CosmosValidationDataset(
                        config=self.config,
                        val_set=self.val_dataset,
                    )
                    logger.info(
                        "[DataFetcher] Using provided validation dataset for validation, dataset specification in the toml config will be ignored"
                    )
                else:
                    self.val_dataset = CosmosValidationDataset(config=self.config)
                if self.config.train.local_dataset:
                    val_index_set = RLDataset(
                        TensorDataset(torch.arange(len(self.val_dataset.val_set))),
                        self.config,
                    )
                    assert len(val_index_set) == len(self.val_dataset.val_set)
                    self.val_dataset.val_set = val_index_set
                if self.val_sampler is not None:
                    logger.info("[DataFetcher] Using provided sampler for validation")
                    if isinstance(self.val_sampler, Callable):
                        self.val_sampler = self.val_sampler(
                            self.val_dataset.val_set,
                            num_replicas=1,
                            rank=0,
                            shuffle=False,
                            drop_last=False,
                        )

                if self.val_batch_sampler is not None:
                    logger.info(
                        "[DataFetcher] Using custom batch Sampler that yields list of indices for validation dataset."
                    )
                    if isinstance(self.val_batch_sampler, Callable):
                        sig = inspect.signature(self.val_batch_sampler)
                        kwargs = {
                            "dataset": self.val_dataset.val_set.dataset,
                            "num_replicas": 1,
                            "rank": 0,
                            "num_workers": self.config.train.train_policy.dataloader_num_workers,
                            "config": self.config,
                            "sampler": self.val_sampler
                            if self.val_sampler is not None
                            else DistributedSampler(
                                self.val_dataset.val_set,
                                num_replicas=1,
                                rank=0,
                                shuffle=False,
                                drop_last=False,
                            ),
                            "batch_size": self.val_batch_size,
                            "drop_last": False,
                        }
                        # Filter kwargs to only those the function accepts
                        filtered = {
                            k: v for k, v in kwargs.items() if k in sig.parameters
                        }
                        self.val_batch_sampler = self.val_batch_sampler(**filtered)
                        self.val_dataloader = DataLoader(
                            self.val_dataset.val_set,
                            num_workers=self.config.train.train_policy.dataloader_num_workers,
                            prefetch_factor=self.config.train.train_policy.dataloader_prefetch_factor,
                            collate_fn=RLPayload.collate_fn,
                            batch_sampler=self.val_batch_sampler,
                        )
                else:
                    self.val_dataloader = DataLoader(
                        self.val_dataset.val_set,
                        batch_size=self.val_batch_size,
                        shuffle=False,
                        num_workers=self.config.train.train_policy.dataloader_num_workers,
                        prefetch_factor=self.config.train.train_policy.dataloader_prefetch_factor,
                        collate_fn=RLPayload.collate_fn,
                        sampler=self.val_sampler,
                    )
            else:
                self.val_dataset = None
                self.val_dataloader = None
        else:
            self.val_dataset = None
            self.val_dataloader = None

        # validation
        self.val_datasize: Optional[int] = (
            0 if self.val_dataset is None else len(self.val_dataset.val_set)
        )
        self.val_iters: Dict[int, Iterator] = {}
        self.activated_val_step: Optional[int] = None
        self.activated_val_iter: Optional[Iterator] = None
        self.activated_val_tqdm: Optional[tqdm] = None

        self.remain_samples_num = remain_samples_num

    def validate_after_resume(self, ckpt_extra_info: dict):
        from cosmos_rl.utils.resume import validate_resume_metadata

        validate_resume_metadata(self.ckpt_extra_info, ckpt_extra_info)

    def prune_rank_prompt_capacity(self, before_version):
        """Completed versions cannot consume another prompt slot."""
        for version in list(self.data_fetched_for_each_policy_at_step):
            if version < before_version:
                del self.data_fetched_for_each_policy_at_step[version]
        losses = getattr(self, "_rank_discarded_samples", {})
        for key in list(losses):
            if key[0] < before_version:
                del losses[key]

    def reopen_rank_prompt_capacity(
        self, weight_version, policy_rank, discarded_samples
    ):
        """Round losses per destination queue, never across policy replicas."""
        losses = getattr(self, "_rank_discarded_samples", None)
        if losses is None:
            losses = self._rank_discarded_samples = {}
        key = (weight_version, policy_rank)
        before = losses.get(key, 0)
        losses[key] = before + discarded_samples
        group = self.config.rollout.n_generation
        return math.ceil(losses[key] / group) - math.ceil(before / group)

    def get_batched_prompt(
        self,
        n: int,
        validation_step: Optional[int] = None,
        rank_in_mesh: Optional[int] = None,
        weight_version: Optional[int] = None,
    ) -> Tuple[List[RLPayload], bool]:
        if weight_version is not None:
            self.data_fetched_for_each_policy_at_step.setdefault(weight_version, {})
        prompt_batch_per_replica = math.ceil(
            self.config.train.train_batch_per_replica / self.config.rollout.n_generation
        )
        add_answer = (
            self.config.rollout.multi_turn_config.enable
            or not self.config.train.local_dataset
        )
        # query n prompts from the dataset [idx, payload]
        payloads_list: List[RLPayload] = []
        is_end = False

        is_validation = validation_step is not None
        weight_version = None if is_validation else weight_version

        rank_dispatch = self.config.train.train_policy.data_dispatch_as_rank_in_mesh

        def quota_for(rank):
            losses = getattr(self, "_rank_discarded_samples", {})
            return prompt_batch_per_replica + math.ceil(
                losses.get((weight_version, rank), 0) / self.config.rollout.n_generation
            )

        if rank_dispatch:
            if (
                rank_in_mesh is None
                or not 0 <= rank_in_mesh < self.rollout_global_mesh_size
            ):
                raise ValueError("rank_in_mesh must identify an active rollout rank")
            if (
                not is_validation
                and getattr(self, "train_iterator_exhausted", False)
                and not any(
                    index % self.rollout_global_mesh_size == rank_in_mesh
                    for index, _ in self.fetched_data_buffer
                )
            ):
                return [], True
            if weight_version is not None:
                # An index assigned to rollout rank r can reach only policy
                # ranks congruent to r modulo gcd(rollout_size, policy_size).
                # Once those quotas are full, pulling more data cannot help.
                stride = math.gcd(
                    self.rollout_global_mesh_size, self.policy_global_mesh_size
                )
                counts = self.data_fetched_for_each_policy_at_step[weight_version]
                capacity = sum(
                    max(0, quota_for(rank) - counts.get(rank, 0))
                    for rank in range(
                        rank_in_mesh % stride, self.policy_global_mesh_size, stride
                    )
                )
                n = min(n, capacity)
        if n <= 0:
            # Throttled is not exhausted: a subsequent version can consume the
            # same iterator and buffered items. In particular, do not roll epochs.
            return [], False

        if is_validation:
            iterator = self.validation_get_dataloader(validation_step)
            batch_size = self.val_batch_size
            fetched_data_buffer = self.fetched_data_buffer_for_validation
        else:
            iterator = self.train_dataloader_iter
            batch_size = self.rollout_batch_size
            fetched_data_buffer = self.fetched_data_buffer

        def _next_payload(
            iterator, add_answer: bool
        ) -> tuple[List[int], List[RLPayload]]:
            idxs, payloads = next(iterator)
            assert len(idxs) <= batch_size
            assert len(payloads) <= batch_size
            assert len(idxs) == len(payloads)
            updated_payloads: List[RLPayload] = []
            for idx, payload in zip(idxs, payloads):
                if add_answer:
                    if is_validation:
                        payload.reference_answer = (
                            self.val_dataset.val_set.get_reference_answer(idx)
                        )
                    else:
                        payload.reference_answer = (
                            self.dataset.train_set.get_reference_answer(idx)
                        )
                updated_payloads.append(payload)
            return idxs, updated_payloads

        if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
            """
            First use the fetched_data_buffer to fill the payloads_list.
            Then fetch new data from the iterator until we have n payloads or the iterator is exhausted.
            """
            assert rank_in_mesh is not None, (
                "rank_in_mesh should not be None when data_dispatch_as_rank_in_mesh is enabled"
            )
            while n - len(payloads_list) > 0:
                found = False
                for index, data in enumerate(fetched_data_buffer):
                    if data[0] % self.rollout_global_mesh_size == rank_in_mesh and (
                        weight_version is None
                        or self.data_fetched_for_each_policy_at_step[
                            weight_version
                        ].get(data[0] % self.policy_global_mesh_size, 0)
                        < quota_for(data[0] % self.policy_global_mesh_size)
                    ):
                        payloads_list.append(data[1])
                        if weight_version is not None:
                            self.data_fetched_for_each_policy_at_step[weight_version][
                                data[0] % self.policy_global_mesh_size
                            ] = (
                                self.data_fetched_for_each_policy_at_step[
                                    weight_version
                                ].get(data[0] % self.policy_global_mesh_size, 0)
                                + 1
                            )
                        found = True
                        break
                if found:
                    del fetched_data_buffer[index]
                else:
                    break
        elif weight_version is not None:
            # The training window/inflight cap applies to rows, not whole
            # dataloader batches. Drain retained rows before advancing input;
            # only returned payloads receive versions and admission accounting.
            take = min(n, len(fetched_data_buffer))
            payloads_list.extend(payload for _, payload in fetched_data_buffer[:take])
            del fetched_data_buffer[:take]

        # Rank filtering can reject a whole scan (for example a shuffled batch
        # containing only other ranks). Bound work per request and let callers
        # retry; do not drain all epochs into the spill buffer in one call.
        pulls_left = (
            max(1, math.ceil(n / batch_size)) * self.rollout_global_mesh_size
            if rank_dispatch
            else math.ceil((n - len(payloads_list)) / batch_size)
        )
        if (
            rank_dispatch
            and not is_validation
            and getattr(self, "train_iterator_exhausted", False)
        ):
            # Only buffered rows remain. Do not advance epochs on every poll.
            pulls_left = 0
            is_end = True
        while n - len(payloads_list) > 0 and pulls_left > 0:
            for _ in range(math.ceil(n / batch_size)):
                if pulls_left <= 0 or len(payloads_list) >= n:
                    break
                pulls_left -= 1
                payload: RLPayload | None = None
                try:
                    idxs, payloads = _next_payload(iterator, add_answer)
                except StopIteration:
                    if not is_validation:
                        self.epoch += 1
                        if hasattr(self.train_sampler, "set_epoch"):
                            # Here the epoch from 1 to total epoch count, not start from 0
                            self.train_sampler.set_epoch(self.epoch)
                        if hasattr(self.batch_sampler, "set_epoch"):
                            self.batch_sampler.set_epoch(self.epoch)
                        if self.epoch <= self.config.train.epoch:
                            logger.info(f"[Controller] Epoch {self.epoch} start.")
                            iterator = iter(self.train_dataloader)
                            self.train_dataloader_iter = iterator

                            idxs, payloads = _next_payload(iterator, add_answer)
                        else:
                            if self.epoch == self.config.train.epoch + 1:
                                # We only log this all finished information once.
                                logger.info(
                                    "[Controller] All epochs finished fetching rollout prompts, wait for rollouts generation and training to complete."
                                )
                            is_end = True
                            self.train_iterator_exhausted = True
                            break
                    else:
                        is_end = True
                        break
                assert len(idxs) == len(payloads)
                for idx, payload in zip(idxs, payloads):
                    idx = idx.item() if isinstance(idx, torch.Tensor) else idx
                    if self.config.train.local_dataset:
                        # If local dataset is enabled, we set prompt to None. And rollout worker will query
                        # the prompt from local dataset.
                        payload.prompt = None
                        payload.conversation = None
                        if not self.config.rollout.multi_turn_config.enable:
                            # For non-multi-turn rollout, we set reference answer to None.
                            payload.reference_answer = None
                    if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
                        assert rank_in_mesh is not None, (
                            "rank_in_mesh should not be None when data_dispatch_as_rank_in_mesh is enabled"
                        )
                        if (
                            idx % self.rollout_global_mesh_size == rank_in_mesh
                            and (
                                weight_version is None
                                or self.data_fetched_for_each_policy_at_step[
                                    weight_version
                                ].get(idx % self.policy_global_mesh_size, 0)
                                < quota_for(idx % self.policy_global_mesh_size)
                            )
                            and len(payloads_list) < n
                        ):
                            payloads_list.append(payload)
                            if weight_version is not None:
                                self.data_fetched_for_each_policy_at_step[
                                    weight_version
                                ][idx % self.policy_global_mesh_size] = (
                                    self.data_fetched_for_each_policy_at_step[
                                        weight_version
                                    ].get(idx % self.policy_global_mesh_size, 0)
                                    + 1
                                )
                        else:
                            # For data_dispatch_as_rank_in_mesh, we store the fetched data into the buffer if not suitable for current rank_in_mesh.
                            fetched_data_buffer.append((idx, payload))
                    elif weight_version is None or len(payloads_list) < n:
                        payloads_list.append(payload)
                    else:
                        fetched_data_buffer.append((idx, payload))
            if (
                is_end
                or not self.config.train.train_policy.data_dispatch_as_rank_in_mesh
            ):
                break
        # For data_dispatch_as_rank_in_mesh, we only allow is_end to be True when there is no more data suitable for current rank_in_mesh.
        is_end = is_end and (
            not rank_dispatch
            or not any(
                index % self.rollout_global_mesh_size == rank_in_mesh
                for index, _ in fetched_data_buffer
            )
        )
        if is_validation:
            self.fetched_data_buffer_for_validation = fetched_data_buffer
        else:
            self.fetched_data_buffer = fetched_data_buffer
        return payloads_list, is_end

    def validation_activate_dataloader(self, validation_step: int):
        if validation_step not in self.val_iters:
            logger.info(
                f"[DataFetcher] Activating validation dataloader for step {validation_step}, with length {(self.val_datasize or len(self.val_dataloader))}"
            )
            self.val_iters[validation_step] = iter(self.val_dataloader)
        if self.activated_val_tqdm is None:
            self.activated_val_tqdm = tqdm(
                desc="validation",
                total=(self.val_datasize or len(self.val_dataloader)),
            )
        self.activated_val_step = validation_step
        self.activated_val_iter = self.val_iters[validation_step]

    def validation_get_dataloader(
        self, validation_step: Optional[int] = None
    ) -> Iterator:
        if validation_step is None:
            return self.activated_val_iter
        else:
            return self.val_iters[validation_step]

    def clear_validation_status(self):
        self.val_iters.pop(self.activated_val_step, None)
        self.activated_val_step = None
        self.activated_val_iter = None
        if self.activated_val_tqdm is not None:
            self.activated_val_tqdm.clear()
        self.activated_val_tqdm = None


class WorkerDataFetcher(DataFetcherBase):
    """
    WorkerDataFetcher is responsible for fetching data locally for policy and rollout, according to the index returned by the controller.
    WorkerDataFetcher is much more simpler than ControllerDataFetcher, because it only supports query data by index.
    """

    def __init__(
        self,
        config: Config,
        data_packer: BaseDataPacker,
        val_data_packer: BaseDataPacker,
        dataset: Optional[Callable[[Config], Dataset]] = None,
        val_dataset: Optional[Callable[[Config], Dataset]] = None,
        is_rl: bool = True,
    ):
        super().__init__(
            config,
            data_packer,
            val_data_packer,
            dataset,
            val_dataset,
            is_rl,
        )

        if self.config.train.local_dataset:
            self.load_dataset()

    def load_dataset(self):
        super().load_dataset()

        if self.dataset is not None:
            assert isinstance(self.dataset, Dataset)
            self.dataset = CosmosDataset(config=self.config, train_set=self.dataset)
            logger.info(
                "[DataFetcher] Using provided dataset for training, dataset specification in the toml config will be ignored"
            )
        else:
            self.dataset = CosmosDataset(config=self.config)

        if self.config.validation.enable:
            if self.val_dataset is not None:
                assert isinstance(self.val_dataset, Dataset)
                self.val_dataset = CosmosValidationDataset(
                    config=self.config,
                    val_set=self.val_dataset,
                )
                logger.info(
                    "[DataFetcher] Using provided validation dataset for validation, dataset specification in the toml config will be ignored"
                )
            elif not self.config.validation.dataset.name:
                # If validation is enabled but no val_dataset or validation dataset name is provided, split from training dataset.
                train_dataset, val_dataset = split_train_n_val_dataset(
                    self.dataset.train_set.dataset, self.config
                )
                self.dataset.train_set.dataset = train_dataset
                self.val_dataset = val_dataset
                self.val_dataset = CosmosValidationDataset(
                    config=self.config,
                    val_set=self.val_dataset,
                )
            else:
                self.val_dataset = CosmosValidationDataset(config=self.config)

    def get_payload_by_index(
        self, index: int, is_validation: bool = False, attr: str = "prompt"
    ) -> RLPayload:
        row: IdxAndRLPayload = None
        if is_validation:
            if self.val_dataset is None or not self.config.validation.enable:
                raise ValueError(
                    "[DataFetcher] Validation dataset is not loaded or validation is not enabled"
                )
            row = self.val_dataset.val_set[index]
        else:
            if self.dataset is None:
                raise ValueError("[DataFetcher] Local dataset is not loaded")
            row = self.dataset.train_set[index]
        return getattr(row[1], attr)
