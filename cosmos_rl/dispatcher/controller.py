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

import copy
import subprocess
import atexit
import sys
import uuid
import asyncio
import time
import os
import math
import threading
import tempfile
from collections import OrderedDict
from typing import List, Dict, Tuple, Optional, Callable
from cosmos_rl.dispatcher.replica import Atom, Rollout
from cosmos_rl.dispatcher.protocol import Role, MESH_NAMES
from cosmos_rl.utils.logging import logger
from cosmos_rl.utils.report.wandb_logger import (
    is_wandb_available,
    init_wandb,
)
import cosmos_rl.utils.util as util
import cosmos_rl.utils.network_util as network_util
import cosmos_rl.utils.constant as constant
from torch.utils.data import Dataset
from cosmos_rl.utils.redis_stream import RedisStreamHandler
from cosmos_rl.dispatcher.status import (
    PolicyStatusManager,
    RolloutStatusManager,
    emit_controller_telemetry,
)
from cosmos_rl.policy.config import Config, SubProfilerConfig, outdated_steps_limit
from cosmos_rl.dispatcher.protocol import SetProfileRequest
from cosmos_rl.utils.parallelism_map import ParallelizedShardMapper
from cosmos_rl.dispatcher.data.schema import RLPayload
from cosmos_rl.execution.models import checkpoint_actor
from cosmos_rl.dispatcher.data.data_fetcher import ControllerDataFetcher
from cosmos_rl.dispatcher.data.resume import ControllerResumeAdapter
from cosmos_rl.dispatcher.data.admission_state import CompletionAdmissionState
from cosmos_rl.dispatcher.publication import ControllerPublisher, outbox_capacity


def _is_rollout_only(controller) -> bool:
    config = getattr(controller, "config", None)
    return getattr(getattr(config, "rollout", None), "rollout_only", False) is True


def _window_inflight_steps(policy) -> Optional[int]:
    """Training steps of rollouts the prompt window lets be in flight.

    ``max_inflight_steps``, capped at ``allowed_outdated_steps + 1`` when
    ``outdated_rollout_fetch_batch_size`` is 0 and staleness is bounded. None
    when neither bounds the window.
    """
    steps = policy.max_inflight_steps
    outdated_limit = outdated_steps_limit(policy)
    if policy.outdated_rollout_fetch_batch_size == 0 and outdated_limit is not None:
        soft_steps = outdated_limit + 1
        steps = soft_steps if steps is None else min(steps, soft_steps)
    return steps


def _checkpoint_actor_inflight_steps(policy) -> Optional[int]:
    """Training steps of rollouts ``checkpoint_actor`` lets be in flight."""
    outdated_limit = outdated_steps_limit(policy)
    return policy.max_inflight_steps or (
        None if outdated_limit is None else outdated_limit + 1
    )


def _fatal_publication(error):
    logger.critical("Controller publication failed; terminating execution: %s", error)
    os._exit(86)


def _wait_for_redis_ready(port: int, timeout: float) -> bool:
    """Return True once a redis server on ``port`` answers PING, False on timeout."""
    import redis

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            # socket_timeout bounds the PING reply as well: if a non-redis
            # process holds the port, the connect succeeds but no RESP answer
            # ever comes, and an unbounded recv would hang here forever.
            client = redis.Redis(
                port=port, socket_connect_timeout=1.0, socket_timeout=1.0
            )
            if client.ping():
                return True
        except redis.exceptions.RedisError:
            time.sleep(0.2)
    return False


#: Discard reports remembered by the refill path, mirroring the settlement
#: dedup window in :mod:`cosmos_rl.dispatcher.status`.
_REFILL_REPORT_DEDUP_WINDOW = 4096


class Controller:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Controller, cls).__new__(cls)
            cls._instance._init_dist()
        return cls._instance

    def __init__(self):
        if not hasattr(self, "config"):
            self._init_dist()
        self._init_status()

    def _init_status(self):
        self.completion_admission = None
        self.policy_status_manager = PolicyStatusManager()
        self.rollout_only_state = self.policy_status_manager.rollout_only_state
        self.rollout_status_manager = RolloutStatusManager()
        self.teacher_result_manager = set()
        self.stat_prompt_tokens_count = 0
        self.stat_completion_tokens_count = 0
        self.stat_n_samples = 0
        self.begin_time = None
        # nccl error check
        self.post_ncclerror_policy_invoke_id = 0
        self.post_ncclerror_rollout_invoke_id = 0
        # Soft-throttle dedup state (see _update_soft_throttle_state).
        # ``_soft_throttle_engaged_since`` is None when not engaged, else
        # wall-clock ts of entry; ``_soft_throttle_last_log_ts`` is the
        # last time we emitted a heartbeat while engaged.
        self._soft_throttle_engaged_since: Optional[float] = None
        self._soft_throttle_last_log_ts: float = 0.0

    def _init_dist(self):
        self.config = None
        self.temp_kv_store = {}

        self.life_cycle_lock = asyncio.Lock()
        self._rank_input_exhausted = False
        self.shut_down_event = threading.Event()

    def setup(
        self,
        config: Config,
        redis_port: int,
        redis_logfile_path: str,
        dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        custom_logger_fns: Optional[List[Callable]] = None,
        hook_fns: Optional[Dict[str, Callable]] = None,
        sampler: Optional[Callable] = None,
        batch_sampler: Optional[Callable] = None,
        val_sampler: Optional[Callable] = None,
        val_batch_sampler: Optional[Callable] = None,
        resume_adapter: Optional[ControllerResumeAdapter] = None,
        completion_admission: bool = False,
    ):
        if self.config is not None:
            raise Exception(
                "[Controller] Config has been set. Please do not call setup again."
            )

        rollout_only = getattr(config.rollout, "rollout_only", False) is True
        if rollout_only and (completion_admission or resume_adapter is not None):
            raise ValueError(
                "rollout_only does not support completion admission or controller resume"
            )
        self.config = config
        # Never restore an execution fence from a checkpoint/config file. A
        # resumed application starts a fresh attempt and discards old results.
        from uuid import uuid4

        config.controller_execution_id = (
            uuid4().hex if resume_adapter is not None or rollout_only else None
        )
        task_type = config.train.train_policy.type
        if type(completion_admission) is not bool:
            raise TypeError(
                "completion_admission must be a bool; quality decisions belong "
                "in RolloutResult.completion_trainable before reward processing"
            )
        if completion_admission or getattr(
            config.rollout, "completion_admission", False
        ):
            if (
                task_type != "grpo"
                or config.train.train_policy.variant == "dapo"
                or config.mode != "disaggregated"
            ):
                raise ValueError(
                    "Application admission currently requires disaggregated non-DAPO GRPO"
                )
            self.completion_admission = CompletionAdmissionState(hook_fns=hook_fns)
        self.policy_to_rollout_shard_mapper = ParallelizedShardMapper.get_instance(
            config
        )

        if "wandb" in config.logging.logger and is_wandb_available():
            init_wandb(config)
        else:
            logger.warning(
                "Wandb is not available. Please install it to use wandb logging features."
            )

        # Treat SFT with multiple replicas as RL for controller data fetcher
        # It can be regarded as RL without rollout workers
        self.is_rl = (
            task_type != "sft" or self.config.policy.parallelism.n_init_replicas > 1
        )
        self.is_diffusers = self.config.policy.is_diffusers
        self.weight_version_to_prompt_num = {}  # Non-DAPO disaggregated quotas.
        # Completion-level rejection can leave a training step short after
        # its normal prompt quota has already been issued.  Credits reopen
        # prompt slots for that same weight version without erasing the total
        # attempt count used by max_retry_for_on_policy.
        self.weight_version_to_replacement_prompt_num: Dict[int, int] = {}
        self.weight_version_to_replacement_prompt_issued: Dict[int, int] = {}
        self.weight_version_to_discarded_sample_num: Dict[int, int] = {}
        # Discard reports reach the refill path from both the HTTP route and a
        # backend settling directly; dedupe by report id so one terminal group
        # can never reopen two prompt slots.
        self._applied_refill_report_ids: OrderedDict[str, None] = OrderedDict()

        self.data_fetcher = ControllerDataFetcher(
            config=config,
            dataset=dataset,
            val_dataset=val_dataset,
            sampler=sampler,
            batch_sampler=batch_sampler,
            val_sampler=val_sampler,
            val_batch_sampler=val_batch_sampler,
            is_rl=self.is_rl,
            resume_adapter=resume_adapter,
        )

        ips = network_util.get_eth_ips()
        if len(ips) > 0:
            self.config.eth_ips = ";".join(ips)

        random_db_file_name = f"cosmos_rl_{str(uuid.uuid4())}.rdb"
        config_file_path = tempfile.NamedTemporaryFile(
            delete=False, suffix=".redis_config.conf"
        )

        custom_config = """
maxmemory 500G
maxmemory-policy noeviction
"""
        # redis-server binds its port itself, in a daemonized child (see
        # write_redis_config), so neither the port probe nor the parent exit
        # code can guarantee the port: a process grabbing it between the probe
        # and redis's bind used to go unnoticed until workers failed to
        # connect. Only a successful PING proves the server is up; on failure
        # retry on the next free port. self.config.redis is set only after
        # verification, so workers never see a port redis does not serve on.
        max_attempts = 10
        candidate_port = redis_port
        for attempt in range(max_attempts):
            redis_free_port = network_util.find_available_port(candidate_port)
            redis_cfg_path = network_util.write_redis_config(
                redis_free_port,
                redis_logfile_path,
                file_path=config_file_path.name,
                custom_config=custom_config,
            )
            redis_server_cmd = f'redis-server {redis_cfg_path} --dbfilename {random_db_file_name} --save ""'

            redis_server_proc = subprocess.Popen(
                redis_server_cmd, shell=True, stdout=sys.stdout, stderr=sys.stderr
            )

            # The parent exits immediately after daemonizing; a non-zero code
            # still catches config errors, for which retrying cannot help.
            redis_server_proc.wait()
            ret_code = redis_server_proc.returncode
            if ret_code is not None and ret_code != 0:
                raise RuntimeError(
                    f"Failed to start redis server with command: {redis_server_cmd} with return code {ret_code}"
                )

            if _wait_for_redis_ready(redis_free_port, timeout=10.0):
                logger.info(
                    f"[Controller] Redis server started on port {redis_free_port} with command {redis_server_cmd}"
                )
                break
            logger.warning(
                f"[Controller] Redis server did not come up on port {redis_free_port} "
                f"(attempt {attempt + 1}/{max_attempts}, likely lost the port to another "
                "process); retrying on the next free port"
            )
            candidate_port = redis_free_port + 1
        else:
            raise RuntimeError(
                f"Redis server failed to start after {max_attempts} attempts, "
                f"starting from port {redis_port}. Check {redis_logfile_path} for details."
            )
        self.config.redis = str(redis_free_port)

        self.redis_controller = ControllerPublisher(
            RedisStreamHandler(ips=["0.0.0.0"], port=redis_free_port),
            on_failure=_fatal_publication,
            max_pending=outbox_capacity(
                config.policy.parallelism.n_init_replicas,
                config.rollout.parallelism.n_init_replicas,
            ),
        )

        # Terminal discards must free the samples AND reopen the prompt slot
        # they were fetched under; binding them here keeps the two in step for
        # every caller of ``settle_discarded_samples``.
        self.policy_status_manager.set_discard_refill_hook(
            self.register_discarded_samples_for_refill
        )
        self.policy_status_manager.setup(
            config,
            self.redis_controller,
            data_fetcher=self.data_fetcher,
            remain_samples_num=0
            if config.rollout.rollout_only
            else self.data_fetcher.remain_samples_num,
            samples_per_epoch=len(self.data_fetcher.dataset.train_set)
            * config.rollout.n_generation
            if self.is_rl and not config.rollout.rollout_only
            else 0,
            tokenizer=util.setup_tokenizer(config.policy.model_name_or_path)
            if (self.is_rl and not self.is_diffusers)
            else None,
            current_step=self.data_fetcher.ckpt_extra_info.get("step", 0),
            max_num_steps=config.train.max_num_steps,
            custom_logger_fns=custom_logger_fns,
            hook_fns=hook_fns,
        )
        self.rollout_status_manager.setup(
            config, self.redis_controller, self.policy_status_manager, self.data_fetcher
        )

        # Register the exit function to be called when the program exits
        def exit_server(redis_server_proc, redis_free_port):
            logger.info("Stopping redis server")
            redis_server_proc.terminate()
            redis_server_proc.wait()

            redis_terminate_cmd = f"redis-cli -p {redis_free_port} shutdown nosave"
            redis_terminate = subprocess.Popen(
                redis_terminate_cmd,
                shell=True,
                stdout=sys.stdout,
                stderr=sys.stderr,
            )
            redis_terminate.wait()
            try:
                os.unlink(config_file_path.name)
            except Exception:
                # best effort to remove the config file
                pass
            logger.info("Redis server stopped.")

        atexit.register(exit_server, redis_server_proc, redis_free_port)

    async def update_kv_store(self, key: str, value: str):
        self.temp_kv_store[key] = value

    async def clear_temp_kv_store(self, key: str):
        self.temp_kv_store.pop(key)

    async def get_kv_store(self, key: str) -> str:
        return self.temp_kv_store.get(key)

    """
    Rollout functionality
    """

    async def get_batched_prompt(
        self,
        n: int,
        validation_step: Optional[int] = None,
        rank_in_mesh: Optional[int] = None,
    ) -> Tuple[List[RLPayload], bool]:
        result = await self._get_batched_prompt_impl(n, validation_step, rank_in_mesh)
        status = self.policy_status_manager
        if (
            validation_step is None
            and status.application_callbacks.has("rollout_dispatch_inflight")
            # Only these fetches are throttled against in-flight rollouts.
            and self.config.mode != "colocated"
            and self.config.train.train_policy.type != "sft"
            and not _is_rollout_only(self)
        ):
            inflight_steps = (
                _checkpoint_actor_inflight_steps(self.config.train.train_policy)
                if checkpoint_actor(self.config)
                else _window_inflight_steps(self.config.train.train_policy)
            )
            emit_controller_telemetry(
                status.application_callbacks,
                "rollout_dispatch_inflight",
                inflight_rollouts=status.samples_on_the_fly,
                inflight_ceiling=None
                if inflight_steps is None
                else inflight_steps
                * self.config.train.train_batch_per_replica
                * len(status),
            )
        return result

    async def request_stop(self, reason: str) -> bool:
        """Close training admission and request successful, checkpointed completion.

        Call from the controller event loop, not directly from a worker or
        background thread. Existing issued training and validation finish;
        buffered and late training results are discarded by Cosmos. A true
        return value acknowledges the request, not completion of shutdown.
        """
        async with self.life_cycle_lock:
            if _is_rollout_only(self):
                if not self.rollout_status_manager.rollout_init_done:
                    raise RuntimeError(
                        "request_stop requires initialized rollout replicas"
                    )
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("stop reason must be a nonempty string")
                if self.policy_status_manager.stop_reason is not None:
                    return False
                self.policy_status_manager.stop_reason = reason
                return True
            if (
                self.policy_status_manager.stop_reason is None
                and self.config.train.train_policy.type != "sft"
            ):
                expected = self.config.rollout.parallelism.n_init_replicas
                arrived = self.rollout_status_manager.get_all_atoms_arrived_replicas()
                if len(arrived) < expected:
                    raise RuntimeError(
                        "request_stop requires initialized rollout replicas"
                    )
            return self.policy_status_manager.request_stop(reason)

    _SOFT_THROTTLE_HEARTBEAT_S = 5.0

    def close_exhausted_rank_input(self) -> bool:
        """Close prompts only when even all remaining slots cannot form a batch.

        Runs on the controller event loop under its lifecycle lock. Existing
        generation/reports still drain through ordinary end-of-data completion,
        including final validation and checkpointing; no update is fabricated.
        """
        policy = self.config.train.train_policy
        if (
            not getattr(policy, "data_dispatch_as_rank_in_mesh", False)
            or policy.type == "sft"
            or self.config.mode == "colocated"
            or getattr(self.data_fetcher, "train_iterator_exhausted", False) is not True
        ):
            return False
        if getattr(self, "_rank_input_exhausted", False):
            return True
        status = self.policy_status_manager
        queues = status.rollout_buffer_per_rank
        size = len(queues)
        if (
            not size
            or size != self.data_fetcher.policy_global_mesh_size
            or len(status.get_all_atoms_arrived_replicas()) != size
            or not status.policy_init_done
            or status.rollout_admission_closed()
        ):
            # A lost/changed cohort is not evidence of successful exhaustion.
            return False
        possible = [queue.qsize() for queue in queues]
        if status._payload_lookahead is not None:
            for rollout in status._payload_lookahead[2]:
                possible[rollout.prompt_idx % size] += 1
        for replica in self.rollout_status_manager.rollout_replicas.values():
            for (
                _,
                rank,
            ), count in replica.producer_reservations.outstanding_rank_counts().items():
                if not 0 <= rank < size:
                    return False
                possible[rank] += count
        for index, _ in self.data_fetcher.fetched_data_buffer:
            possible[index % size] += self.config.rollout.n_generation
        if all(
            count >= self.config.train.train_batch_per_replica for count in possible
        ):
            return False
        self._rank_input_exhausted = True
        logger.info(
            "[Controller] Rank-affine dataset exhausted: remaining completion "
            "capacity %s cannot fill batch %d on every policy; closing prompt "
            "input and draining issued work without another partial update.",
            possible,
            self.config.train.train_batch_per_replica,
        )
        return True

    def register_discarded_samples_for_refill(
        self,
        weight_version: int,
        discarded_samples: int,
        report_id: Optional[str] = None,
        *,
        policy_rank: Optional[int] = None,
    ) -> int:
        """Reopen same-weight prompt capacity after terminal sample loss.

        Prompt quotas are counted in prompts while discard reports are counted
        in generated completions.  One replacement prompt can replenish up to
        ``n_generation`` discarded completions; any surplus completions are
        handled by the existing staleness filter after the current step fills.
        """

        if _is_rollout_only(self):
            return 0
        train_policy = self.config.train.train_policy
        # Every non-DAPO disaggregated RL run spends a prompt-version quota.
        # Positive staleness only postpones exhaustion: losing all usable
        # groups leaves no update that could unlock the next version.
        if (
            discarded_samples <= 0
            or getattr(train_policy, "type", None) == "sft"
            or train_policy.variant == "dapo"
            or self.config.mode == "colocated"
            or checkpoint_actor(self.config)
        ):
            return 0
        if type(weight_version) is not int or weight_version < 0:
            logger.warning(
                "[Controller] Ignoring discarded-sample refill without a valid "
                "weight version: version=%r count=%d",
                weight_version,
                discarded_samples,
            )
            return 0

        rank_dispatch = getattr(train_policy, "data_dispatch_as_rank_in_mesh", False)
        if rank_dispatch and (
            type(policy_rank) is not int
            or not 0 <= policy_rank < self.data_fetcher.policy_global_mesh_size
        ):
            raise ValueError("Rank-dispatch refill requires the reserved policy rank")
        if report_id is not None:
            applied = getattr(self, "_applied_refill_report_ids", None)
            if applied is None:
                applied = self._applied_refill_report_ids = OrderedDict()
            if report_id in applied:
                return 0
            applied[report_id] = None
            if len(applied) > _REFILL_REPORT_DEDUP_WINDOW:
                applied.popitem(last=False)

        if rank_dispatch:
            return self.data_fetcher.reopen_rank_prompt_capacity(
                weight_version, policy_rank, discarded_samples
            )

        credits = getattr(self, "weight_version_to_replacement_prompt_num", None)
        if credits is None:
            credits = self.weight_version_to_replacement_prompt_num = {}
        issued = getattr(self, "weight_version_to_replacement_prompt_issued", None)
        if issued is None:
            issued = self.weight_version_to_replacement_prompt_issued = {}
        discarded = getattr(self, "weight_version_to_discarded_sample_num", None)
        if discarded is None:
            discarded = self.weight_version_to_discarded_sample_num = {}

        discarded[weight_version] = discarded.get(weight_version, 0) + discarded_samples
        required_replacement_prompts = math.ceil(
            discarded[weight_version] / self.config.rollout.n_generation
        )
        replacement_prompts = max(
            0,
            required_replacement_prompts
            - issued.get(weight_version, 0)
            - credits.get(weight_version, 0),
        )
        credits[weight_version] = credits.get(weight_version, 0) + replacement_prompts
        logger.info(
            "[Controller] Reopened %d replacement prompt slot(s) for weight "
            "version %d after %d discarded completion(s)",
            replacement_prompts,
            weight_version,
            discarded_samples,
        )
        return replacement_prompts

    def _prune_refill_state(self, *, before_weight_version: int) -> None:
        """Drop refill bookkeeping for weight versions already trained.

        Prompt versions only ever advance, so a credit below the version being
        assigned can never be spent; keeping it would grow these dicts for the
        life of the run.
        """
        for attr in (
            "weight_version_to_replacement_prompt_num",
            "weight_version_to_replacement_prompt_issued",
            "weight_version_to_discarded_sample_num",
        ):
            state = getattr(self, attr, None)
            if not state:
                continue
            for version in [v for v in state if v < before_weight_version]:
                del state[version]

    def _assign_prompt_weight_versions(
        self,
        payloads: List[RLPayload],
        *,
        starting_weight_version: int,
        prompt_quota: int,
    ) -> None:
        """Assign prompt versions, consuming same-version refill credits first."""

        weight_version = starting_weight_version
        self._prune_refill_state(before_weight_version=starting_weight_version)
        credits = getattr(self, "weight_version_to_replacement_prompt_num", None)
        if credits is None:
            credits = self.weight_version_to_replacement_prompt_num = {}
        issued_replacements = getattr(
            self, "weight_version_to_replacement_prompt_issued", None
        )
        if issued_replacements is None:
            issued_replacements = self.weight_version_to_replacement_prompt_issued = {}
        for payload in payloads:
            while True:
                refill_credit = credits.get(weight_version, 0)
                # Total issued includes replacements for retry-limit tracking.
                # They must not consume still-unissued NORMAL quota slots:
                # failures can arrive before every rollout replica has fetched
                # its first prompt batch.
                issued = self.weight_version_to_prompt_num.get(
                    weight_version, 0
                ) - issued_replacements.get(weight_version, 0)
                if refill_credit > 0:
                    credits[weight_version] = refill_credit - 1
                    issued_replacements[weight_version] = (
                        issued_replacements.get(weight_version, 0) + 1
                    )
                    break
                if issued < prompt_quota:
                    break
                weight_version += 1

            payload.weight_version = weight_version
            self.weight_version_to_prompt_num[weight_version] = (
                self.weight_version_to_prompt_num.get(weight_version, 0) + 1
            )

    def _limit_prompt_fetch_to_window(
        self, n: int, *, starting_weight_version: int, prompt_quota: int
    ) -> int:
        """Bound the whole fetch before it advances the dataset.

        Queued/admitted batches determine the starting stamp, as in native
        assignment. Use weights already reported or staged for transfer to
        bound what workers can reach without another generation. The controller
        can be ahead of those weights between sync intervals or while syncs
        are coalesced. Blocked future work must not occupy every throttle slot
        and prevent terminal-loss replacements.
        """
        status = self.policy_status_manager
        policy = self.config.train.train_policy
        available_versions = [
            version
            for version in (
                getattr(status, "_weight_last_staged_step", None),
                getattr(status, "_weight_max_adopted_version", None),
            )
            if type(version) is int and version >= 0
        ]
        # Before the initial sync, the restored controller step is the weight
        # version the startup protocol will deliver. Staged transfers may still
        # be in flight; waiting for them does not require another training step.
        reachable_weight_version = min(
            status.current_step, max(available_versions, default=status.current_step)
        )
        outdated_limit = outdated_steps_limit(policy)
        # None: unbounded staleness, so no version ceiling on the window.
        ceiling = (
            None
            if outdated_limit is None
            else reachable_weight_version + outdated_limit
        )
        self._prune_refill_state(before_weight_version=starting_weight_version)
        replacements = getattr(self, "weight_version_to_replacement_prompt_issued", {})
        credits = getattr(self, "weight_version_to_replacement_prompt_num", {})
        last_tracked = max(
            (
                version
                for state in (self.weight_version_to_prompt_num, replacements, credits)
                for version in state
            ),
            default=starting_weight_version - 1,
        )
        # Walk the window only until it holds n slots: every version past the last
        # tracked one adds prompt_quota free slots, so the walk ends a few versions
        # in even when allowed_outdated_steps leaves the window unbounded.
        normal: Dict[int, int] = {}
        refill: Dict[int, int] = {}
        slots = 0
        version = starting_weight_version
        while (ceiling is None or version <= ceiling) and slots < n:
            if version > last_tracked and prompt_quota <= 0:
                break
            normal[version] = max(
                0,
                prompt_quota
                - self.weight_version_to_prompt_num.get(version, 0)
                + replacements.get(version, 0),
            )
            refill[version] = credits.get(version, 0)
            slots += normal[version] + refill[version]
            version += 1
        bounded = min(n, slots)

        # Preserve intentional soft-throttle overflow, but enforce a configured
        # hard ceiling over the whole batch. Round up to one complete prompt:
        # a partial group must not strand a batch that needs its last completion.
        inflight_steps = _window_inflight_steps(policy)
        if inflight_steps is not None:
            remaining = max(
                0,
                inflight_steps * self.config.train.train_batch_per_replica * len(status)
                - status.samples_on_the_fly,
            )
            bounded = min(
                bounded, math.ceil(remaining / self.config.rollout.n_generation)
            )
        now = time.monotonic()
        if (
            bounded < n
            and now - getattr(self, "_prompt_window_last_log_ts", -math.inf)
            >= self._SOFT_THROTTLE_HEARTBEAT_S
        ):
            self._prompt_window_last_log_ts = now
            logger.info(
                "[Controller] Prompt window limited fetch %d -> %d: "
                "current_step=%d latest_reported_weight_version=%s "
                "staged_weight_version=%s reachable_weight_version=%d "
                "starting_version=%d ceiling=%s "
                "pending_admitted=%d dispatched_steps=%s outstanding=%d "
                "normal_slots=%s refill_slots=%s",
                n,
                bounded,
                status.current_step,
                getattr(status, "_weight_max_adopted_version", None),
                getattr(status, "_weight_last_staged_step", None),
                reachable_weight_version,
                starting_weight_version,
                ceiling,
                status.total_pending_rollouts(),
                list(status.dispatched_rollouts_by_step),
                status.samples_on_the_fly,
                normal,
                refill,
            )
        return bounded

    def _update_soft_throttle_state(
        self,
        *,
        engaged: bool,
        current_pending: int,
        threshold: int,
        allowed_outdated_steps: int,
        rollouts_per_global_batch: int,
    ) -> None:
        """Emit entry / heartbeat / exit logs for the non-DAPO soft throttle.

        The throttle silently returns ``payloads=[]`` to rollout workers
        whenever ``samples_on_the_fly >= threshold`` and
        ``outdated_rollout_fetch_batch_size == 0`` (the common config),
        which is invisible in the controller log.  This helper makes the
        transitions audible without flooding: log on entry, then once
        every ``_SOFT_THROTTLE_HEARTBEAT_S`` seconds while still engaged,
        plus a release line when the counter drops back below the
        threshold.
        """
        now = time.time()
        if engaged:
            if self._soft_throttle_engaged_since is None:
                self._soft_throttle_engaged_since = now
                self._soft_throttle_last_log_ts = now
                logger.info(
                    "[Controller] Soft throttle ENGAGED: "
                    "samples_on_the_fly=%d >= threshold=%d "
                    "(allowed_outdated_steps=%d, "
                    "rollouts_per_global_batch=%d); rollout workers will "
                    "receive empty payload lists until the counter drops.",
                    current_pending,
                    threshold,
                    allowed_outdated_steps,
                    rollouts_per_global_batch,
                )
            elif (
                now - self._soft_throttle_last_log_ts >= self._SOFT_THROTTLE_HEARTBEAT_S
            ):
                self._soft_throttle_last_log_ts = now
                duration = now - self._soft_throttle_engaged_since
                logger.info(
                    "[Controller] Soft throttle still engaged after %.1fs: "
                    "samples_on_the_fly=%d threshold=%d",
                    duration,
                    current_pending,
                    threshold,
                )
        else:
            if self._soft_throttle_engaged_since is not None:
                duration = now - self._soft_throttle_engaged_since
                self._soft_throttle_engaged_since = None
                logger.info(
                    "[Controller] Soft throttle RELEASED after %.1fs: "
                    "samples_on_the_fly=%d < threshold=%d",
                    duration,
                    current_pending,
                    threshold,
                )

    def _get_rollout_only_prompts(self, n: int) -> Tuple[List[RLPayload], bool]:
        """Issue bounded producer work without any training step or policy quota."""
        if self.policy_status_manager.stop_reason is not None:
            return [], True
        state = self.rollout_only_state
        pending = state.pending_prompts
        dataset = getattr(self.data_fetcher, "dataset", None)
        if dataset is not None and len(dataset.train_set) == 0:
            state.input_ended = True
            return [], True
        limit = self.config.rollout.max_prompts
        remaining = None if limit is None else limit - state.source_occurrences_seen
        if remaining is not None and remaining <= 0:
            return [], True
        generation = self.config.rollout.n_generation
        # Charge a prompt until every one of its completion slots settles.
        # Counting slots/n_generation would undercharge partially reported work.
        outstanding_prompts = sum(
            replica.producer_reservations.outstanding_prompts
            for replica in self.rollout_status_manager
        )
        capacity = self.config.rollout.max_inflight_prompts - outstanding_prompts
        n = min(n, capacity, remaining if remaining is not None else n)
        if n <= 0:
            return [], state.input_ended and not pending
        output = getattr(getattr(self.config, "execution", None), "output", None)
        ledger = getattr(self, "_generation_ledger", None)
        if output is not None and ledger is None:
            from cosmos_rl.execution.sink import GenerationLedger

            ledger = self._generation_ledger = GenerationLedger(self.config)
        payloads = []
        scanned = 0
        while len(payloads) < n and scanned < max(n, 128):
            if limit is not None and state.source_occurrences_seen >= limit:
                break
            if not pending and not state.input_ended:
                fetched, state.input_ended = self.data_fetcher.get_batched_prompt(
                    n - len(payloads)
                )
                pending.extend(fetched)
            if not pending:
                break
            payload = pending.pop(0)
            occurrence = state.source_occurrences_seen
            state.source_occurrences_seen += 1
            scanned += 1
            if ledger is not None and ledger.reserve(payload, occurrence):
                continue
            payload.weight_version = 0
            payload.generation_occurrence = occurrence
            payloads.append(payload)
        state.prompts_issued += len(payloads)
        state.outstanding_completions += len(payloads) * generation
        ended = (state.input_ended and not pending) or (
            limit is not None and state.source_occurrences_seen >= limit
        )
        return payloads, ended

    def finalize_generation(self):
        """Seal the corpus only after all admitted completion slots settle."""
        if self.config.execution.output is None:
            return
        if self.policy_status_manager.stop_reason is not None:
            return
        if getattr(self, "_generation_finalized", False):
            return
        if self.rollout_only_state.outstanding_completions:
            raise ValueError("Cannot finalize generation with unsettled outputs")
        state = self.rollout_only_state
        limit = self.config.rollout.max_prompts
        if not (
            state.input_ended
            and not state.pending_prompts
            or limit is not None
            and state.source_occurrences_seen >= limit
        ):
            raise ValueError("Cannot finalize generation before input admission closes")
        ledger = getattr(self, "_generation_ledger", None)
        if ledger is None:
            from cosmos_rl.execution.sink import GenerationLedger

            ledger = self._generation_ledger = GenerationLedger(self.config)
        ledger.finalize(self.rollout_only_state.source_occurrences_seen)
        self._generation_finalized = True

    def _get_checkpoint_actor_prompts(self, n):
        status = self.policy_status_manager
        if len(status) == 0:
            return [], bool(getattr(status, "_first_policy_replica_arrived", False))
        if status.training_finished():
            return [], True
        policy = self.config.train.train_policy
        inflight = _checkpoint_actor_inflight_steps(policy)
        if inflight is not None:
            remaining = max(
                0,
                inflight * self.config.train.train_batch_per_replica * len(status)
                - status.samples_on_the_fly,
            )
            n = min(n, math.ceil(remaining / self.config.rollout.n_generation))
        if n <= 0:
            return [], False
        pending = getattr(self, "_checkpoint_actor_pending", None)
        if pending is None:
            pending = self._checkpoint_actor_pending = []
            self._checkpoint_actor_input_ended = False
        if not pending and not self._checkpoint_actor_input_ended:
            fetched, self._checkpoint_actor_input_ended = (
                self.data_fetcher.get_batched_prompt(n)
            )
            pending.extend(fetched)
        payloads, pending[:] = pending[:n], pending[n:]
        for payload in payloads:
            # This is the actor's own immutable lineage, never a learner step.
            payload.weight_version = 0
        status.samples_on_the_fly += len(payloads) * self.config.rollout.n_generation
        return payloads, self._checkpoint_actor_input_ended and not pending

    async def _get_batched_prompt_impl(
        self,
        n: int,
        validation_step: Optional[int] = None,
        rank_in_mesh: Optional[int] = None,
    ) -> Tuple[List[RLPayload], bool]:
        is_validation = validation_step is not None
        if _is_rollout_only(self):
            if is_validation:
                raise ValueError("Validation is unavailable in rollout_only mode")
            return self._get_rollout_only_prompts(n)
        if not is_validation and getattr(self, "_rank_input_exhausted", False) is True:
            return [], True
        if not is_validation and self.policy_status_manager.stop_reason is not None:
            if (
                self.policy_status_manager.completion_step is not None
                or self.policy_status_manager.step_boundary.stopped_step is not None
            ):
                return [], True
        if (
            not is_validation
            and self.policy_status_manager.stop_reason is not None
            and self.config.train.train_policy.type != "sft"
            and self.config.mode != "colocated"
        ):
            return [], True

        if not is_validation and checkpoint_actor(self.config):
            return self._get_checkpoint_actor_prompts(n)

        # Short-circuit when all policy replicas have unregistered during
        # teardown.  Without this guard, global_batch_size becomes 0 and
        # downstream asserts / divisions crash the controller.
        if len(self.policy_status_manager) == 0:
            if is_validation:
                if self.data_fetcher.activated_val_iter is None:
                    logger.warning(
                        "[Controller] No policy replicas registered during "
                        "validation prompt fetch for step %s, and no active "
                        "validation dataloader remains; signaling validation "
                        "end.",
                        validation_step,
                    )
                    return [], True
                logger.info(
                    "[Controller] Serving validation prompt fetch for step %s "
                    "after policy replicas unregistered; final validation must "
                    "complete before rollout shutdown.",
                    validation_step,
                )
                return self.data_fetcher.get_batched_prompt(
                    n,
                    validation_step,
                    rank_in_mesh,
                    weight_version=None,
                )
            logger.warning(
                "[Controller] No policy replicas registered. "
                "Assuming training is finished; signaling end of rollouts."
            )
            return [], True

        rank_dispatch = getattr(
            self.config.train.train_policy, "data_dispatch_as_rank_in_mesh", False
        )
        # Tag the prompt with specific weight-version for weight version control in on-policy training or outdated rollout control.
        rollouts_per_global_batch = self.config.train.train_batch_per_replica * len(
            self.policy_status_manager
        )
        global_batch_size = math.ceil(
            rollouts_per_global_batch / self.config.rollout.n_generation
        )  # global_batch_size: number of prompts needed for single policy step.
        rollouts_per_global_batch = rollouts_per_global_batch or 1
        # get_batched_prompt is called in single thread, so we use `total_pending_rollouts()` based on `current_step` to calculate the weight version for each payload.
        # This could ensure that each step of policy will get enough and accurate prompts to generae rollouts needed.
        weight_version_for_current_batch = self.policy_status_manager.current_step + (
            self.policy_status_manager.total_pending_rollouts()
            // rollouts_per_global_batch
        )
        rank_quota = (
            rank_dispatch
            and not is_validation
            and self.config.train.train_policy.type != "sft"
            and self.config.train.train_policy.variant != "dapo"
            and self.config.mode != "colocated"
        )
        if rank_quota:
            weight_version_for_current_batch = (
                self.policy_status_manager.current_step
                + self.policy_status_manager.pending_rank_training_batches()
            )
            # Whole replacement groups can overfill a destination by at most
            # n_generation-1 completions. Do not let that bounded surplus block
            # a missing peer, or interpret it as another complete global batch.
            group = self.config.rollout.n_generation
            global_batch_size = math.ceil(
                self.config.train.train_batch_per_replica / group
            ) * len(self.policy_status_manager)
            rollouts_per_global_batch = global_batch_size * group
            self.data_fetcher.prune_rank_prompt_capacity(
                self.policy_status_manager.current_step
            )
        rank_surplus = (
            (self.config.rollout.n_generation - 1) * len(self.policy_status_manager)
            if rank_quota
            else 0
        )

        is_sft = self.config.train.train_policy.type == "sft"
        # Need to control the number of fetched prompts with the corresponding weight version when it's not validation step, not sft and not colocated mode.
        step_fetched_count_control = (
            not is_validation and not is_sft and not self.config.mode == "colocated"
        )

        if step_fetched_count_control:
            current_pending_rollouts = self.policy_status_manager.samples_on_the_fly

            # Soft throttle:
            # 1. Detect the current left pending rollouts in all policy replicas.
            # 2. Check the config.train.train_policy.allowed_outdated_steps.
            # 3. If the current pending rollouts is larger than the allowed outdated version count, reduce the number of prompts to generate.
            allowed_outdated_steps = (
                self.config.train.train_policy.allowed_outdated_steps
            )
            soft_throttle_threshold = (
                allowed_outdated_steps + 1
            ) * rollouts_per_global_batch + rank_surplus
            # allowed_outdated_steps = -1 (unbounded) turns the soft throttle off.
            staleness_bounded = (
                outdated_steps_limit(self.config.train.train_policy) is not None
            )
            soft_throttle_engaged = (
                staleness_bounded
                and current_pending_rollouts >= soft_throttle_threshold
                and self.config.train.train_policy.variant != "dapo"
            )
            self._update_soft_throttle_state(
                engaged=soft_throttle_engaged,
                current_pending=current_pending_rollouts,
                threshold=soft_throttle_threshold,
                allowed_outdated_steps=allowed_outdated_steps,
                rollouts_per_global_batch=rollouts_per_global_batch,
            )
            if soft_throttle_engaged:
                original_n = n
                n = min(
                    n,
                    self.config.train.train_policy.outdated_rollout_fetch_batch_size,
                )
                # Only emit the legacy "n reduced from X to Y > 0" warning
                # when the throttle clamps to a non-zero batch.  The n == 0
                # case is now covered by _update_soft_throttle_state above.
                if 0 < n < original_n:
                    logger.warning(
                        f"[Controller] Current pending rollouts {current_pending_rollouts} is larger than the allowed outdated version count {allowed_outdated_steps * len(self.policy_status_manager)}. Generate with batch {n}"
                    )
            if (
                self.config.train.train_policy.variant == "dapo"
                and self.config.train.train_policy.max_retry_for_on_policy > 0
                and staleness_bounded
            ):
                # In DAPO, we also need to control the number of outdated weight versions when fetching new prompts.
                # Estimating the number of outdated weight versions when the generation results of these fetched prompts start training based on the total pending rollouts
                estimated_delta_weight_version = (
                    self.policy_status_manager.total_pending_rollouts()
                    // rollouts_per_global_batch
                )
                allowed_unfinished_weight_versions = (
                    self.config.train.train_policy.allowed_outdated_steps
                    - estimated_delta_weight_version
                )
                # Estimating the number of unfinished rollouts based on the samples on the fly and the pending rollouts
                estimated_unfinished_rollouts = max(
                    self.policy_status_manager.samples_on_the_fly
                    - self.policy_status_manager.total_pending_rollouts(),
                    0,
                )
                if (
                    estimated_unfinished_rollouts
                    >= (1 + allowed_unfinished_weight_versions)
                    * self.config.train.train_policy.max_retry_for_on_policy
                    * rollouts_per_global_batch
                ):
                    n = min(
                        n,
                        self.config.train.train_policy.outdated_rollout_fetch_batch_size,
                    )
                    if n > 0:
                        # Log only when n is reduced but not when set to 0 since 0 is logged too frequently
                        logger.warning(
                            f"[Controller] Current pending rollouts {current_pending_rollouts} is larger than the allowed outdated version count {self.config.train.train_policy.allowed_outdated_steps * len(self.policy_status_manager)}. Generate with batch {n}"
                        )

            # Hard throttle: reject all remaining prompts when pending
            # rollouts hit a hard ceiling.  This prevents unbounded
            # accumulation when outdated_rollout_fetch_batch_size > 0.
            # It is the only bound when allowed_outdated_steps = -1.  An explicit
            # max_inflight_steps below allowed_outdated_steps + 1 makes it fire
            # before the non-DAPO soft throttle.  For DAPO the soft threshold is
            # higher (scaled by max_retry_for_on_policy), so the hard throttle
            # may fire before DAPO's soft throttle — set max_inflight_steps
            # accordingly if using DAPO.
            max_inflight = self.config.train.train_policy.max_inflight_steps
            if max_inflight is not None:
                hard_threshold = max_inflight * rollouts_per_global_batch + rank_surplus
                if current_pending_rollouts >= hard_threshold:
                    return [], is_validation

        if (
            step_fetched_count_control
            and len(self.rollout_status_manager.replica_scaling_log) == 0
            # Don't do the weight version control at fetching when there is replica scaling since the pending rollout count may not reflect the real training status of the policy replicas during scaling, which may lead to too aggressive throttling and cause starvation of rollout generation.
            and len(self.policy_status_manager.replica_scaling_log) == 0
        ):
            if self.config.train.train_policy.variant != "dapo" and not rank_dispatch:
                n = self._limit_prompt_fetch_to_window(
                    n,
                    starting_weight_version=weight_version_for_current_batch,
                    prompt_quota=global_batch_size,
                )
                if n == 0:
                    return [], (
                        not self.config.validation.enable
                        and self.policy_status_manager.training_finished()
                    )
            payloads_list, is_end = self.data_fetcher.get_batched_prompt(
                n,
                validation_step,
                rank_in_mesh,
                weight_version=weight_version_for_current_batch
                if not is_sft and self.config.train.train_policy.variant != "dapo"
                else None,
            )
            current_fetch_count = len(payloads_list)
            if self.config.train.train_policy.variant != "dapo" and getattr(
                self.config.train.train_policy, "data_dispatch_as_rank_in_mesh", False
            ):
                # The fetcher sealed destination-specific capacity for this
                # version. Global refill must not move it to another queue or
                # relabel it when another rank has consumed the global quota.
                for payload in payloads_list:
                    payload.weight_version = weight_version_for_current_batch
                self.weight_version_to_prompt_num[weight_version_for_current_batch] = (
                    self.weight_version_to_prompt_num.get(
                        weight_version_for_current_batch, 0
                    )
                    + current_fetch_count
                )
            elif self.config.train.train_policy.variant != "dapo":
                self._assign_prompt_weight_versions(
                    payloads_list,
                    starting_weight_version=weight_version_for_current_batch,
                    prompt_quota=global_batch_size,
                )
            else:
                # record the number of valid prompts for current weight version
                if (
                    weight_version_for_current_batch
                    not in self.weight_version_to_prompt_num
                ):
                    self.weight_version_to_prompt_num[
                        weight_version_for_current_batch
                    ] = current_fetch_count
                else:
                    self.weight_version_to_prompt_num[
                        weight_version_for_current_batch
                    ] += current_fetch_count
                for i in range(current_fetch_count):
                    # Assign estimated weight version to each payload for weight version control.
                    payloads_list[i].weight_version = weight_version_for_current_batch

            # Replacements at later stamps also consume their version's budget.
            if self.config.train.train_policy.max_retry_for_on_policy > 0:
                for version in dict.fromkeys(p.weight_version for p in payloads_list):
                    already_retried_times = math.ceil(
                        self.weight_version_to_prompt_num.get(version, 0)
                        / global_batch_size
                    )
                    if (
                        already_retried_times
                        > self.config.train.train_policy.max_retry_for_on_policy
                    ):
                        raise RuntimeError(
                            f"[Controller] After {self.config.train.train_policy.max_retry_for_on_policy} retries, samples for weight version {version} are still not enough. May be the dataset is too difficult for current model? Or you could also set the `max_retry_for_on_policy` to 0 or negative to always retry."
                        )
            # logger.info(f"[Controller] Fully Synchronized mode is enabled, weight_versions: {weight_versions}, train_batch_per_replica: {self.config.train.train_batch_per_replica}, policy_replicas: {len(self.policy_status_manager)}")
        else:
            # Colocated preparation owns its refill budget. A fixed prompt
            # quota cannot distinguish a usable group from a local rejection.
            payloads_list, is_end = self.data_fetcher.get_batched_prompt(
                n,
                validation_step,
                rank_in_mesh,
                weight_version=weight_version_for_current_batch
                if not is_sft
                and self.config.train.train_policy.variant != "dapo"
                and self.config.mode != "colocated"
                else None,
            )
            current_fetch_count = len(payloads_list)
            for i in range(current_fetch_count):
                if is_sft:
                    # For SFT with multiple replicas, we need to set the weight version, epoch and remain_samples_num for the replica side control
                    payloads_list[
                        i
                    ].weight_version = self.policy_status_manager.current_step
                    payloads_list[i].extra_info = (
                        {}
                        if payloads_list[i].extra_info is None
                        else payloads_list[i].extra_info
                    )
                    # The epoch in data_fetcher starts from 1 and need to minus 1 to be consistent with the worker side.
                    payloads_list[i].extra_info["epoch"] = self.data_fetcher.epoch - 1
                    payloads_list[i].extra_info["remain_samples_num"] = (
                        self.policy_status_manager.remain_samples_num
                    )
                else:
                    payloads_list[i].weight_version = 0
        if not is_validation:
            count = current_fetch_count * self.config.rollout.n_generation
            if self.config.mode == "colocated":
                dispatch = self.policy_status_manager.training_dispatches.get(
                    self.policy_status_manager.current_step
                )
                if dispatch is not None and not dispatch.settled:
                    dispatch.colocated_fetched_rollouts = (
                        dispatch.colocated_fetched_rollouts or 0
                    ) + count
            self.policy_status_manager.samples_on_the_fly += count

        # Unified end-of-job signal: step-bounded runs (``max_num_steps`` <
        # ``steps_by_dataset``) never exhaust the dataset, so ``is_end`` from
        # the data fetcher only ever fires on epoch exhaustion (data-bounded).
        # Without this, step-bounded rollouts have no NCCL-free way to stop and
        # used to rely on a forced last-step weight sync ("ending signal") that
        # races rollout teardown and wedges ``ncclCommAbort`` (see
        # rollout_multirank_shutdown.md).  Asserting ``is_end`` once training is
        # finished routes BOTH cases through the same prompt-stream checkout
        # path (keyed on ``prompt_fetch_end``). Checked-out workers remain
        # command participants until the explicit ``StopCommand`` broadcast.
        #
        # Safe against starvation: the controller advances ``current_step``
        # only at dispatch time, and only after it has buffered enough rollouts
        # for that step.  So by the time ``training_finished()`` is true every
        # rollout the run needs has already been generated and handed to the
        # policy; asserting ``is_end`` here only stops *surplus* speculative
        # generation.
        #
        # Scoped to non-validation fetches AND non-validation runs: when
        # validation is enabled the final validation is driven by the
        # controller R2R broadcast (``is_final_validation``) and the rollout's
        # self-terminate paths are intentionally disabled, so that case keeps
        # its existing controller-broadcast shutdown untouched (symmetric with
        # the ``trigger_weight_sync`` / STOP-broadcast validation gating).
        if (
            not is_validation
            and not self.config.validation.enable
            and self.policy_status_manager.training_finished()
        ):
            is_end = True

        return payloads_list, is_end

    async def set_profile(self, request: SetProfileRequest):
        replica = self.policy_status_manager[request.replica_name]
        if replica is None:
            logger.warning(
                f"[Controller] Replica {request.replica_name} not found in policy replicas. The profile request takes no effect."
            )
            return {
                "message": "Replica not found in policy replicas. The profile request takes no effect."
            }
        if replica.sub_profiler_config.do_profile:
            logger.warning(
                f"[Controller] Replica {request.replica_name} is already in profile mode. The profile request takes no effect."
            )
            return {
                "message": "Replica is already in profile mode. The profile request takes no effect."
            }
        else:
            kwargs_dict = request.model_dump()
            # remove the replica_name from the kwargs_dict
            kwargs_dict.pop("replica_name")
            # add do_profile to the kwargs_dict
            kwargs_dict["do_profile"] = True
            replica.sub_profiler_config = SubProfilerConfig(**kwargs_dict)
            logger.info(
                f"[Controller] Set profile mode for replica {request.replica_name}."
            )
            return {"message": f"Set replica {request.replica_name} to profile mode."}

    async def set_trace_path(
        self, replica_name: str, trace_path: str, global_rank: int
    ):
        replica = self.policy_status_manager[replica_name]
        if replica is None:
            logger.warning(
                f"[Controller] Replica {replica_name} not found in policy replicas. The trace path request takes no effect."
            )
            return None
        return await replica.set_trace_path(trace_path, global_rank)

    async def put_application_rollouts(self, request, rollouts: List[Rollout]):
        async with self.life_cycle_lock:
            await self._put_application_rollouts_locked(request, rollouts)

    async def _put_application_rollouts_locked(
        self,
        request,
        rollouts: List[Rollout],
        *,
        plan=None,
        requested_versions=None,
        requested_policy_ranks=None,
    ):
        admission = self.completion_admission
        if plan is None:
            plan = admission.prepare(self, request, rollouts)
        try:
            accepted = admission.settle(
                self,
                request,
                plan,
                requested_versions=requested_versions,
                requested_policy_ranks=requested_policy_ranks,
            )
            accepted = self.policy_status_manager.filter_outdated_rollouts(accepted)
            await self.put_rollouts(accepted)
        except BaseException:
            admission.failed = True
            # Accounting may already be partially mutated. An HTTP error
            # alone leaves workers training or waiting on corrupt state.
            # Do not wait for distributed teardown on this fatal path.
            logger.critical(
                "Completion settlement failed; terminating controller",
                exc_info=True,
            )
            os._exit(86)

    async def put_rollouts(self, rollouts: List[Rollout]):
        """
        Dispatch the rollouts to the policy replicas in a round-robin manner.
        rollouts: List[Rollout]: The rollouts to be dispatched
        """
        completion_tokens_count, n_samples = self.policy_status_manager.put_rollouts(
            rollouts
        )

        self.stat_completion_tokens_count += completion_tokens_count
        self.stat_n_samples += n_samples

        # Statistic
        if self.begin_time is None:
            self.begin_time = time.time()

        # Print pending rollouts inside all policy replicas
        pending_count = self.policy_status_manager.total_pending_rollouts()
        in_flight_count = self.policy_status_manager.samples_on_the_fly
        outdated_filtered_count = self.policy_status_manager.filter_records.get(
            "outdated", 0
        )

        elapsed_time_in_seconds = time.time() - self.begin_time
        # ``pending_count`` is what's queued in rollout_buffer awaiting the
        # trainer; ``in_flight_count`` (samples_on_the_fly) is the throttle
        # input — prompts dispatched but not yet trained-on, including
        # both rollouts mid-flight on workers and rollouts in the buffer.
        # Drift in ``in_flight_count`` against ``outdated_filtered_count``
        # is the leading indicator of soft-throttle pinning.
        logger.info(
            f"[Controller] Stat: {self.stat_n_samples} samples, "
            f"{self.stat_completion_tokens_count} completion tokens, "
            f"{pending_count} pending rollouts, "
            f"{in_flight_count} in-flight, "
            f"{outdated_filtered_count} filtered (outdated), "
            f"{elapsed_time_in_seconds:.2f}s elapsed"
        )

    """
    State of controller
    """

    def policy_mesh_and_group_size(self) -> tuple[List[str], List[int]]:
        mesh_names = copy.deepcopy(MESH_NAMES)
        group_sizes = []
        for replica in self.policy_status_manager:
            group_sizes.append(replica.group_size)
            break

        return mesh_names, group_sizes

    def rollout_mesh_and_group_size(self) -> tuple[List[str], List[int]]:
        mesh_names = copy.deepcopy(MESH_NAMES)
        group_sizes = []
        for replica in self.rollout_status_manager:
            group_sizes.append(replica.group_size)
            break

        return mesh_names, group_sizes

    def replica_heartbeat(self, replica_name: str):
        if replica_name in self.policy_status_manager:
            self.policy_status_manager.heartbeat(replica_name)
        elif replica_name in self.rollout_status_manager:
            self.rollout_status_manager.heartbeat(replica_name)
        elif replica_name in self.teacher_result_manager:
            pass
        else:
            logger.error(f"[Controller] Replica {replica_name} not found")

    """
    Life-cycle of controller
    """

    async def register(self, atom: Atom, role: Role):
        async with self.life_cycle_lock:
            if self.policy_status_manager.stop_reason is not None:
                raise RuntimeError(
                    "Cannot register new participants after request_stop"
                )
            if _is_rollout_only(self) and role != Role.ROLLOUT:
                raise ValueError("rollout_only accepts only rollout replicas")
            if role == Role.POLICY:
                self.policy_status_manager.register(
                    atom, self.config, self.rollout_status_manager
                )
            elif role == Role.ROLLOUT:
                if atom.report_session_id is None:
                    raise ValueError(
                        "Rollout registration requires matching receipt-aware workers"
                    )
                self.rollout_status_manager.register(
                    atom, self.config, self.policy_status_manager
                )
            elif role == Role.REFERENCE:
                self.teacher_result_manager.add(atom.replica_name)
                logger.info(
                    f"[Controller] Registering reference replica {atom.replica_name}"
                )
            else:
                raise Exception(f"[Controller] Unknown role: {role}")
            # Replicas beyond the configured initial counts (elastic scale-up)
            # widen the same command fan-out bursts.
            self.redis_controller.ensure_capacity(
                outbox_capacity(
                    len(self.policy_status_manager.policy_replicas),
                    len(self.rollout_status_manager.rollout_replicas),
                )
            )

    async def unregister(self, replica_name: str):
        logger.info(f"[Controller] Unregistering replica {replica_name}")
        async with self.life_cycle_lock:
            teacher_departed = replica_name in self.teacher_result_manager
            if replica_name in self.policy_status_manager:
                self.policy_status_manager.unregister(replica_name)
            elif replica_name in self.rollout_status_manager:
                self.rollout_status_manager.unregister(
                    replica_name, self.policy_status_manager
                )
            elif replica_name in self.teacher_result_manager:
                self.teacher_result_manager.remove(replica_name)
            else:
                raise Exception(f"[Controller] Replica {replica_name} not found")
            if self.teacher_result_manager and (
                teacher_departed
                or (not self.policy_status_manager and not self.rollout_status_manager)
            ):
                # No producer can submit another teacher request after both
                # learner and rollout departure. STOP does not require a final
                # weight sync, so that sync cannot own teacher termination.
                # Each departing teacher passes the marker to the next one.
                await self.end_reference_replica()

    async def end_reference_replica(self):
        self.redis_controller.publish_teacher_request(
            {"is_end": True, "prompt_idx": -1, "completion_token_ids": []}, "controller"
        )

    async def set_replica_ncclerror(self, replica_name: str, error: str):
        if replica_name in self.policy_status_manager:
            self.policy_status_manager.set_ncclerror(replica_name, int(time.time()))

            # we use a time window to check nccl report, the last report will invoke post_ncclerror
            self.post_ncclerror_policy_invoke_id += 1
            current_invoke_id = self.post_ncclerror_policy_invoke_id
            await asyncio.sleep(constant.COSMOS_NCCL_ERROR_CLEAN_REPLICA_DELAY)
            if current_invoke_id == self.post_ncclerror_policy_invoke_id:
                # only the latest invoke will trigger the nccl error check
                await self.post_ncclerror(
                    self.policy_status_manager.get_all_policy_report_ncclerror(),
                    Role.POLICY,
                )
                self.policy_status_manager.clear_ncclerror()
        elif replica_name in self.rollout_status_manager:
            # This is a diagnostic acknowledgement, not proof that the other
            # replicas died or that this worker's communicator can be reused.
            # Rollout mesh invalidation and heartbeat-based departure retain
            # their existing owners; do not reap peers from one report.
            logger.warning(
                "[Controller] Rollout replica %s reported NCCL failure: %s",
                replica_name,
                error,
            )
        else:
            logger.error(
                f"[Controller] Replica {replica_name} not found in both policy and rollout."
            )

    async def post_ncclerror(
        self, replicas_report_ncclerror: Dict[str, int], role: Role
    ):
        """
        This function is used to clean the hang replicas and trigger the buildmesh command
        """
        all_replicas_ = (
            self.policy_status_manager.policy_replicas
            if role == Role.POLICY
            else self.rollout_status_manager.rollout_replicas
        )
        live_replicas = {rn: all_replicas_[rn] for rn in replicas_report_ncclerror}
        hang_replicas = [
            replica_name
            for replica_name in all_replicas_
            if replica_name not in live_replicas
        ]

        logger.info(f"[Controller] will clean hang replicas: {hang_replicas}")

        if len(live_replicas) == 1:
            # if there is only one replica, it's critical status, we should warning user to scale up the replica
            logger.warning(
                "[Controller] Only one replica is live, it's critical status, user should scale up the replica ASAP!"
            )

        # step 1, manual unregister the hang replicas, we only trigger buildmesh command after update the status
        if role == Role.POLICY:
            for hang_replica in hang_replicas:
                self.policy_status_manager.unregister(hang_replica)
        elif role == Role.ROLLOUT:
            raise NotImplementedError(
                f"[Controller] Rollout replica {hang_replica} set timeout ack not supported"
            )
        else:
            raise Exception(f"[Controller] Unknown role during post_ncclerror: {role}")
