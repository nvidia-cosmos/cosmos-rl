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

import heapq
import time
import math
import threading
import msgpack
import uuid
from functools import wraps
from collections import OrderedDict
from queue import Empty, Queue
from strenum import StrEnum
from typing import Dict, List, Iterator, Any, Optional, Callable
from cosmos_rl.utils.constant import COSMOS_HEARTBEAT_TIMEOUT
from cosmos_rl.utils.logging import logger
from cosmos_rl.utils.util import RollingDict
from cosmos_rl.policy.config import Config, outdated_steps_limit
from cosmos_rl.dispatcher.rollout_only import RolloutOnlyState
from cosmos_rl.execution.models import checkpoint_actor
from cosmos_rl.dispatcher.replica import Replica, Atom, Rollout
from cosmos_rl.dispatcher.protocol import MESH_NAMES, Role
import cosmos_rl.dispatcher.command as command
from cosmos_rl.utils.redis_stream import RedisStreamHandler
from cosmos_rl.utils.redis_publication import PublicationPlan
from cosmos_rl.dispatcher.dispatch import TrainingDispatch
from cosmos_rl.dispatcher.validation_round import (
    ValidationRound,
    validation_report_digest,
)
from cosmos_rl.utils.payload_transport import PayloadTransportRegistry
from cosmos_rl.utils.report.wandb_logger import (
    is_wandb_available,
    log_wandb,
)
from cosmos_rl.dispatcher.data.data_fetcher import ControllerDataFetcher
from transformers import AutoTokenizer
import numpy as np
from cosmos_rl.utils.util import aggregate_report_data
from cosmos_rl.utils.application_callbacks import CallbackContext, CallbackRegistry


#: Controller telemetry hooks. They receive only detached integers and must not
#: block or fail controller decisions, so they run on a best-effort worker.
CONTROLLER_TELEMETRY_HOOKS = (
    "trainer_rollout_wait",
    "outdated_rollouts_filtered",
    "rollout_dispatch_inflight",
)


def controller_application_callbacks(hook_fns=None) -> CallbackRegistry:
    """Bind the controller's application hooks and check their policies."""
    callbacks = CallbackRegistry(hook_fns, CallbackContext(role="controller"))
    for name in CONTROLLER_TELEMETRY_HOOKS:
        registration = callbacks.validate(name, borrowed=False)
        if registration is not None and registration.policy != "best_effort":
            raise ValueError(
                f"Callback {name} is telemetry; register it with policy='best_effort'"
            )
    return callbacks


def emit_controller_telemetry(callbacks: CallbackRegistry, name: str, **values):
    """Hand ``values`` to a telemetry hook; a failure is logged, never raised.

    A best-effort hook already runs off the controller thread, but ``invoke``
    itself can raise, for example once the registry closed during shutdown.
    """
    try:
        callbacks.invoke(name, borrowed=False, **values)
    except Exception:
        logger.warning(
            "[Controller] Telemetry hook %s failed; ignored", name, exc_info=True
        )


# HTTP retries are immediate; retaining the most recent reports bounds memory
# while covering a much larger window than any request can remain in flight.
_REPORT_DEDUP_WINDOW = 4096

# Reward components may be dynamic. The producer caps component names at 64
# characters, leaving room for the prefix and suffix within this wire limit.
_MAX_ADMISSION_KEY_LENGTH = 128
_MAX_ADMISSION_KEYS_PER_STEP = 256
_ADMISSION_SUMMARY_KEYS = frozenset(
    f"rollout/completion_admission_{suffix}_count"
    for suffix in (
        "group",
        "original",
        "eligible",
        "excluded",
        "insufficient_group",
        "training_discarded",
    )
)

#: Settlement sources owned by the controller itself.  Their drops are stale or
#: filtered samples whose prompt slot must stay spent, so they never reopen
#: prompt capacity and never warrant the "no weight version" warning.
_INTERNAL_SETTLEMENT_SOURCES = frozenset(
    {
        "rollout_failure",
        "filter_outdated",
        "dapo_filter",
        "terminal_result_cleanup",
        "terminal_buffer_cleanup",
        "colocated_discard",
        "colocated_queue_discard",
    }
)


# Debug-only accounting log for ``samples_on_the_fly``. Only the mutation
# sites that can drift from dispatch accounting call this helper; the
# dispatch-side increment is intentionally not wrapped because prompt fetches
# can be hot.
def _log_samples_on_the_fly_mutation(
    source: str,
    before: int,
    after: int,
    *,
    extra: str = "",
) -> None:
    delta = after - before
    extra_str = f" {extra}" if extra else ""
    logger.debug(
        "[Controller samples_on_the_fly] source=%s before=%d delta=%+d after=%d%s",
        source,
        before,
        delta,
        after,
        extra_str,
    )


def need_weight_sync(
    *,
    step: int,
    total_steps: int,
    sync_weight_interval: int,
    validation_enabled: bool,
    validation_freq: Optional[int],
) -> bool:
    """Pure decision: should the controller trigger a P2R/R2R weight sync
    after training ``step``?

    Weight sync after step N exists to ship the freshly trained weights to
    the rollouts so they generate the rollouts trained at step N+1.  On the
    **final** step there is no N+1, so the sync is never consumed -- and
    issuing it anyway (the old ``or step == total_steps`` "ending signal")
    raced rollout self-terminate at end-of-data: the policy's deferred final
    P2R landed after the recipient rollout had already drained + aborted,
    orphaning the P2R recv and wedging ``ncclCommAbort`` (see
    rollout_multirank_shutdown.md).

    So for non-validation runs we **never** sync on the final step; rollouts
    stop via the unified prompt-stream ``is_end`` path
    (``controller.get_batched_prompt`` forces ``is_end`` once training is
    finished, feeding the ``prompt_consume_end`` fast path), with the
    explicit ``StopCommand`` broadcast as the backstop for any rank that
    never observes ``is_end`` (e.g. one wedged on the weight-version gate).

    Validation-enabled runs are the exception: the final/periodic validation
    is driven by the controller R2R broadcast and the rollout needs the
    synced weights to run it, so the last-step sync is kept (mirrored by the
    validation gating in the ``trigger_weight_sync`` exclusion and the STOP
    broadcast suppression).
    """
    need = step % sync_weight_interval == 0
    if validation_enabled:
        if validation_freq:
            need = need or (step % validation_freq == 0)
        need = need or step == total_steps
        return need
    # Non-validation: suppress the sync entirely on the final step.
    if step == total_steps:
        return False
    return need


def should_broadcast_stop(
    *,
    n_policy: int,
    had_policy_replicas: bool,
    stop_broadcast_sent: bool,
    validation_enabled: bool,
    training_finished: bool,
    all_rollouts_ended: bool,
) -> bool:
    """Pure decision: should the controller broadcast the end-of-job
    ``StopCommand`` to the rollout set now?

    STOP is the NCCL-free, authoritative end-of-job signal for the rollouts
    (see :class:`~cosmos_rl.dispatcher.command.StopCommand`).  It must fire
    exactly once, at the moment the policy side is genuinely done:

    - ``n_policy == 0`` **and** ``had_policy_replicas``: every policy replica
      has unregistered after finishing its main loop (or been reaped).  A
      bare ``n_policy == 0`` at cold start -- before any policy has been
      seen -- must not trigger it.
    - ``training_finished`` **or** ``all_rollouts_ended``: distinguishes
      genuine end-of-job from a transient ``n_policy == 0`` during dynamic
      policy rescaling (scale-to-zero / rolling restart,
      ``current_step < total_steps``), where stopping the rollouts would be
      wrong.  ``all_rollouts_ended`` covers the post-``is_end`` case where
      the buffer-only recompute still leaves ``total_steps > current_step``
      (untrained buffer backlog the policy will never drain) so
      ``training_finished()`` is false even though the policy has already
      unregistered -- without this OR-guard STOP never fires and rollouts
      wedge (the GRPO end-of-data failure in CI).
    - ``not validation_enabled``: validation runs keep the final weight sync
      and stop via the R2R ``replica_should_stop`` broadcast instead, so STOP
      would race that path.
    - ``not stop_broadcast_sent``: one-shot; once sent we never re-broadcast.

    The caller still decides separately whether any rollout replicas remain
    to receive it; this is purely the "are we at the stop point?" gate.
    """
    policy_side_done = training_finished or all_rollouts_ended
    return (
        n_policy == 0
        and had_policy_replicas
        and not stop_broadcast_sent
        and not validation_enabled
        and policy_side_done
    )


def should_coalesce_skip(
    *,
    coalesce_enabled: bool,
    forced: bool,
    last_staged_step: int,
    max_adopted_version: int,
) -> bool:
    """Pure decision: should the controller *skip* (coalesce) this weight-sync
    round instead of issuing a fresh P2R+R2R?

    Depth-1 drop-to-latest.  A round the controller issued at
    ``last_staged_step`` is still *in flight* exactly while the rollouts have
    not yet adopted it -- i.e. ``last_staged_step > max_adopted_version``
    (``max_adopted_version`` is the freshest weight version any rollout has
    generated with, tracked from the stamped ``rollout.weight_version``).
    Issuing another round while one is in flight would only pile redundant
    ~1.6 GB transfers onto the rollout's ``WeightSyncThread`` queue -- every
    intermediate version is superseded before it is ever adopted (the rollout's
    ``sync_buffer_to_live`` always jumps to the latest ``buf_ver``).  So we skip;
    once the rollouts catch up the next tick issues at ``current_step`` (the
    latest) -> drop-to-latest.

    Note "in flight" is *derived*, not tracked: there is exactly one source of
    truth (the adopted-version comparison), so no counter can drift.

    ``forced`` overrides the skip for the one round that must never be coalesced
    away: a validation-trigger step, where the rollout needs that exact version
    to validate.  (The first sync issues naturally -- ``last_staged_step`` starts
    at -1, so the comparison is false -- and the staleness ceiling is enforced
    independently by ``filter_outdated_rollouts``.)

    When ``coalesce_enabled`` is False this is always False -> behaviour is
    identical to the unconditional every-interval sync.
    """
    if not coalesce_enabled or forced:
        return False
    return last_staged_step > max_adopted_version


class ReplicaScalingEnum(StrEnum):
    """
    Enum for replica scaling event.
    """

    REPLICA_SCALING_UP = "replica_scaling_up"
    REPLICA_SCALING_DOWN = "replica_scaling_down"


class ReplicaScalingLog:
    event: ReplicaScalingEnum
    replica_name: str
    timestamp: int

    def __init__(
        self, event: ReplicaScalingEnum, replica_name: str, timestamp: int = None
    ):
        self.event = event
        self.replica_name = replica_name
        self.timestamp = timestamp if timestamp is not None else int(time.time())

    @staticmethod
    def up(replica: Replica):
        return ReplicaScalingLog(ReplicaScalingEnum.REPLICA_SCALING_UP, replica.name)

    @staticmethod
    def down(replica: Replica):
        return ReplicaScalingLog(ReplicaScalingEnum.REPLICA_SCALING_DOWN, replica.name)


class PolicyStatus(StrEnum):
    """
    Enum for policy status.
    There are 7 statuses:
    UNINITIALIZED: The policy is uninitialized.
    READY: The policy is ready to run.
    RUNNING: The policy is running.
    REDUCED: The policy has finished reduce.
    END: The policy has finished.
    VALIDATED: The policy has finished validation.
    """

    UNINITIALIZED = "uninitialized"
    READY = "ready"
    RUNNING = "running"
    REDUCED = "reduced"
    END = "end"
    VALIDATED = "validated"


class JobPhase(StrEnum):
    """Controller job phase for non-validation RL shutdown.

    STOPPING and DONE remain implicit via ``stop_broadcast_sent``,
    ``should_broadcast_stop``, and ``_maybe_finalize``.
    """

    RUNNING = "running"
    DRAINING = "draining"


def _dispatch_on_trainer_ready(config) -> bool:
    """Whether a step starts on trainer readiness with every pending rollout.

    SFT policy configs have no such field, hence the default.
    """
    return getattr(config.train.train_policy, "dispatch_on_trainer_ready", False)


def _serialize_policy_lifecycle(method):
    """Serialize stop snapshots against heartbeat-thread membership changes."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lifecycle_lock:
            return method(self, *args, **kwargs)

    return wrapped


def _terminal_dispatch_failure(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            # Queue extraction/state sealing may already have happened. Do not
            # turn an internal partial dispatch into a retriable HTTP request.
            self.terminal_error = error
            raise

    return wrapped


def _report_trainer_rollout_wait(method):
    """Report whether a training trigger left a ready trainer short of rollouts."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        callbacks = self.application_callbacks
        if not callbacks.has("trainer_rollout_wait"):
            return method(self, *args, **kwargs)
        self._waiting_for_rollouts = False
        result = method(self, *args, **kwargs)
        # Colocated rollouts are prepared locally, so the trainer never waits.
        if self.config.mode != "colocated":
            emit_controller_telemetry(
                callbacks,
                "trainer_rollout_wait",
                waiting=self._waiting_for_rollouts,
                pending_rollouts=self.total_pending_rollouts(),
                required_rollouts=self.config.train.train_batch_per_replica
                * len(self.get_all_atoms_arrived_replicas()),
            )
        return result

    return wrapped


class PolicyStatusManager:
    """
    A class to manage the status of a policy.
    """

    policy_replicas: Dict[str, Replica]
    policy_init_done: bool = False
    replica_scaling_log: List[ReplicaScalingLog]

    # Global status
    remain_samples_num: int
    current_step: int
    total_steps: int

    # Instance status
    status: Dict[str, PolicyStatus]

    def __init__(self):
        self._lifecycle_lock = threading.RLock()
        self.policy_replicas = {}
        # Replaced by ``setup`` with the registered hooks.
        self.application_callbacks = controller_application_callbacks()
        self._waiting_for_rollouts = False
        # One-shot weight check on the first P2R; ``setup`` takes the data
        # fetcher's decision (config and resume).
        self.weight_sync_check_pending = True
        # number of steps that needed to interate over all the samples across all the epochs.
        self.total_steps = 0
        # current step of the policy training, this step could won't reach to total_steps because of dynmaic sampling.
        # Some samples could be filtered out due to dynamic sampling and they won't be used for policy training.
        # This step is the actual weight update step, it is also binded to the weight version.
        self.current_step = 0

        self.rollout_buffer = Queue()
        self.remain_samples_num = 0
        self.samples_on_the_fly = 0
        self.rollout_only_state = RolloutOnlyState()
        self._applied_discard_report_ids: Dict[str, OrderedDict[str, None]] = {}
        # Set by the controller; see ``set_discard_refill_hook``.
        self._discard_refill_hook: Optional[Callable[..., int]] = None
        self._applied_completion_admission_report_ids: Dict[
            str, OrderedDict[str, None]
        ] = {}

        # Actual rollout count for each in-flight real training command.
        # Entries are keyed by the command step and consumed after its full
        # policy ACK set, keeping samples_on_the_fly accounting symmetric.
        self.dispatched_rollouts_by_step: Dict[int, int] = {}
        self.training_dispatches: OrderedDict[int, TrainingDispatch] = OrderedDict()
        self._payload_lookahead = None
        self._payload_training_rollouts = ()
        self._payload_notifications = {}
        self._payload_dispatch_members = None
        self._dispatch_balance_warned = False
        self.sft_ack_groups: OrderedDict[tuple[bool, int], TrainingDispatch] = (
            OrderedDict()
        )
        # Autonomous SFT has no controller-owned inter-step quiescent boundary.
        # Seal the cohort before publishing its first mesh; never infer the
        # participants of already-running work from membership at first ACK.
        self.sft_cohort: Optional[Dict[str, Replica]] = None
        self._sft_retired_step = {False: -1, True: -1}
        self.report_data_list = []

        self.status = {}

        self.train_report_data = RollingDict(maxlen=20)

        self.replica_scaling_log = []

        # NCCL payload transfer cleanup: disabled by default, auto-enabled
        # on first detection of a transport-prefixed completion at rollout
        # ingestion (see ``_maybe_arm_transport_cleanup``).  The discard path
        # keeps a fallback flip so a run whose first transport activity is a
        # discard still arms.
        self._nccl_cleanup_enabled = False

        # Validation related
        self.val_report_data: Dict[int, List[Any]] = {}
        self.validation_round: Optional[ValidationRound] = None
        self._completed_validation_reports = OrderedDict()

        # Indicate whether on-policy rollout collection has completed for the current policy step
        self.on_policy_rollout_completed: bool = False

        # Record filter rewards distribution for dynamic sampling
        self.filter_records = {}
        self.completion_admission_records: Dict[int, Dict[str, int | float]] = {}

        # Non-validation RL: explicit end-of-data phase (see ``JobPhase``).
        self.job_phase = JobPhase.RUNNING
        self.draining_total_steps: Optional[int] = None
        self.last_real_datafetch_acked_step: Optional[int] = None
        self.last_real_datafetch_acked_total_steps: Optional[int] = None
        self.completion_step: Optional[int] = None
        self.completion_recipients: set[str] = set()
        self.completion_acks: set[str] = set()
        self.terminal_complete = False
        self.stop_reason: Optional[str] = None
        self.terminal_error: Optional[Exception] = None
        self._stop_policy_recipients: set[str] = set()
        from cosmos_rl.dispatcher.step_boundary import StepBoundary

        self.step_boundary = StepBoundary()

        # For rank specific data dispatch
        self.rollout_buffer_per_rank: List[Queue] = []

        # --- Weight-sync coalescing (depth-1 drop-to-latest) state ---
        # ``_weight_last_staged_step``: weight_step of the most recent issued
        #   round (-1 = none issued yet, so the first sync issues naturally).
        # ``_weight_max_adopted_version``: highest rollout-reported weight
        #   version seen (updated from put_rollouts).  A round is "in flight"
        #   iff _weight_last_staged_step > _weight_max_adopted_version -- the
        #   single derived source of truth the coalescing gate keys on.
        # ``_weight_coalesced_skips``: count of coalesced (skipped) rounds, for
        #   the bench report (observability only).
        self._weight_last_staged_step: int = -1
        self._weight_max_adopted_version: int = -1
        self._weight_coalesced_skips: int = 0
        # Latest accepted-rollout staleness percentiles, merged into the
        # train_ack report_data (operator-facing tuning signal).
        self._weight_staleness_recent: Dict[str, int] = {}

    def setup(
        self,
        config: Config,
        redis_handler: RedisStreamHandler,
        data_fetcher: ControllerDataFetcher,
        remain_samples_num: int,
        samples_per_epoch: int,
        tokenizer: Optional[AutoTokenizer] = None,
        current_step: int = 0,
        max_num_steps: Optional[int] = None,
        custom_logger_fns: Optional[List[Callable]] = None,
        hook_fns: Optional[Dict[str, Callable]] = None,
    ):
        self.redis_handler = redis_handler
        self.config = config
        self.remain_samples_num = remain_samples_num
        self.samples_per_epoch = samples_per_epoch
        self.tokenizer = tokenizer
        self.current_step = current_step
        self.max_num_steps = max_num_steps
        self.custom_logger_fns = (
            custom_logger_fns if custom_logger_fns is not None else []
        )
        self.hook_fns = hook_fns if hook_fns is not None else {}
        self.application_callbacks = controller_application_callbacks(self.hook_fns)
        self.data_fetcher = data_fetcher
        default_weight_sync_check = getattr(
            getattr(config, "train", None), "initial_weight_sync_check", True
        )
        self.weight_sync_check_pending = getattr(
            data_fetcher, "weight_sync_check_pending", default_weight_sync_check
        )

        self.recompute_total_steps()
        # For resume case to activate dataloader and validation if needed
        if (
            self.config.train.resume
            and self.config.validation.enable
            and self.config.validation.val_before_train
            and self.current_step > 0
            and (
                self.current_step % self.config.validation.freq == 0
                or self.current_step == self.total_steps
            )
        ):
            self.data_fetcher.validation_activate_dataloader(self.current_step)

    def n_atoms_per_replica(self) -> int:
        """
        Get the number of GPUs per replica.
        """
        if len(self.policy_replicas) == 0:
            return 0
        return next(iter(self.policy_replicas.values())).n_atoms_per_replica()

    def __len__(self) -> int:
        """
        Get the number of policies.
        """
        return len(self.policy_replicas)

    def __iter__(self) -> Iterator[Replica]:
        """
        Iterate over the policy replicas.
        """
        for replica in sorted(self.policy_replicas.values(), key=lambda x: x.name):
            yield replica

    def __contains__(self, replica_name: str) -> bool:
        """
        Check if the replica is in the status manager.
        """
        return replica_name in self.policy_replicas

    def __getitem__(self, replica_name: str) -> Replica:
        """
        Get the replica from the status manager.
        """
        return self.policy_replicas.get(replica_name)

    def training_finished(self) -> bool:
        """
        Check if the training is finished.
        """
        total_steps = self.training_horizon()
        if self.sft_cohort is not None:
            final = self.sft_ack_groups.get((False, total_steps))
            return (
                self.terminal_error is None
                and (self.terminal_complete or (final is not None and final.settled))
                and all(group.settled for group in self.sft_ack_groups.values())
            )
        return (
            self.terminal_error is None
            and not self.dispatched_rollouts_by_step
            and self._payload_lookahead is None
            and (
                self.terminal_complete
                or (self.current_step >= total_steps and total_steps > 0)
            )
        )

    def training_horizon(self) -> int:
        """Return the immutable drain horizon once rollout input is closed."""
        if self.draining_total_steps is not None:
            return self.draining_total_steps
        return self.total_steps

    def rollout_admission_closed(self) -> bool:
        """Whether new rollout results can no longer feed a training step."""
        return (
            self.stop_reason is not None
            or self.terminal_complete
            or self.completion_step is not None
        )

    @_serialize_policy_lifecycle
    def request_stop(self, reason: str) -> bool:
        """Request successful early completion on the controller event loop.

        Discard unissued training inputs, finish issued training/validation,
        then use the existing final-checkpoint/ACK protocol. First reason wins.
        This operation does not provide crash recovery or elastic membership.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("stop reason must be a nonempty string")
        if self.stop_reason is not None or self.rollout_admission_closed():
            return False
        participants = self.get_all_atoms_arrived_replicas()
        if not participants or not self.policy_init_done:
            raise RuntimeError("request_stop requires initialized policy replicas")
        self._stop_policy_recipients = {replica.name for replica in participants}
        self.stop_reason = reason
        self.enter_draining_phase()
        self.cleanup_buffered_rollouts()
        logger.info("[Controller] Application requested successful stop: %s", reason)
        self._try_complete_requested_stop()
        return True

    @_serialize_policy_lifecycle
    def _try_complete_requested_stop(self) -> None:
        if self.config.train.train_policy.type == "sft":
            # SFT owns its loop and checkpoints through its existing trainer
            # interface after all replicas agree on a completed-step boundary.
            return
        if (
            self.stop_reason is None
            or self.terminal_complete
            or self.completion_step is not None
        ):
            return
        participants = {
            replica.name for replica in self.get_all_atoms_arrived_replicas()
        }
        if participants != self._stop_policy_recipients:
            raise RuntimeError(
                "Policy membership changed during requested stop; cannot certify completion"
            )
        if (
            self.dispatched_rollouts_by_step
            or not self.all_ready_or_reduced()
            or self.data_fetcher.activated_val_iter is not None
        ):
            return
        # current_step is incremented on dispatch. Only use it once the
        # command's complete ACK set has removed its dispatch record.
        if self._payload_lookahead is not None:
            self.try_trigger_data_fetch_and_training()
        else:
            self.trigger_training_complete()

    def maintain_life_status(self):
        """
        Maintain the life status of the rollout.
        """
        dead_replicas = set()
        now = time.time()
        for replica in self:
            if now - replica.status.heartbeat_timestamp > COSMOS_HEARTBEAT_TIMEOUT:
                logger.warning(f"[Controller] Policy {replica.name} is dead")
                dead_replicas.add(replica.name)
        for replica_name in dead_replicas:
            self.unregister(replica_name)

    def set_status(self, name: str, status: PolicyStatus):
        """
        Set the status of the policy.
        """
        if name not in self.status:
            assert status == PolicyStatus.UNINITIALIZED, (
                "Policy status should be UNINITIALIZED when first created"
            )
            self.status[name] = status
            return
        assert status != PolicyStatus.UNINITIALIZED, (
            "Policy status should not be UNINITIALIZED when already created"
        )
        self.status[name] = status

    def recompute_total_steps(
        self, explicit_num_remaining_samples: Optional[int] = None
    ):
        """
        Set the ranks of the policies.
        """
        if self.job_phase == JobPhase.DRAINING or self.training_finished():
            # Training is finished, do not recompute total steps
            return
        # Update total_steps based on remaining samples and replicas
        num_policy_replicas = len(self.get_all_atoms_arrived_replicas())
        if num_policy_replicas == 0:
            return

        num_remaining_samples = (
            explicit_num_remaining_samples
            if explicit_num_remaining_samples is not None
            else self.remain_samples_num
        )

        steps_by_dataset = self.current_step + num_remaining_samples // (
            self.config.train.train_batch_per_replica * num_policy_replicas
        )

        # If max_num_steps is set, honour the smaller one.
        if self.config.train.max_num_steps is not None:
            self.total_steps = min(steps_by_dataset, self.config.train.max_num_steps)
        else:
            self.total_steps = steps_by_dataset

    def _total_steps_from_remaining_samples(self, num_remaining_samples: int) -> int:
        """Compute ``total_steps`` from a sample count without mutating state."""
        num_policy_replicas = len(self.get_all_atoms_arrived_replicas())
        if num_policy_replicas == 0:
            return self.total_steps
        steps_by_dataset = self.current_step + num_remaining_samples // (
            self.config.train.train_batch_per_replica * num_policy_replicas
        )
        if self.config.train.max_num_steps is not None:
            return min(steps_by_dataset, self.config.train.max_num_steps)
        return steps_by_dataset

    def enter_draining_phase(self) -> None:
        """Close rollout input and freeze the advertised training horizon."""
        if self.job_phase != JobPhase.RUNNING:
            return
        self.job_phase = JobPhase.DRAINING
        self.draining_total_steps = self.total_steps
        logger.info(
            "[Controller] Job phase RUNNING -> DRAINING at frozen horizon %d",
            self.draining_total_steps,
        )

    def _try_complete_validated_terminal_step(self) -> bool:
        """Close a fully ACKed final validation even without sampler exhaustion."""
        if not self.config.validation.enable:
            return False
        final_dispatch = self.training_dispatches.get(self.current_step)
        round_ = self.validation_round
        if (
            self.current_step != self.training_horizon()
            or self.data_fetcher.activated_val_iter is not None
            or self._payload_lookahead is not None
            or self.dispatched_rollouts_by_step
            or round_ is None
            or round_.step != self.current_step
            or not round_.complete
            or final_dispatch is None
            or final_dispatch.total_steps != self.training_horizon()
            or not final_dispatch.settled
        ):
            return False
        self.enter_draining_phase()
        self.terminal_complete = True
        self.cleanup_buffered_rollouts()
        return True

    def finish_draining_phase(
        self,
        rollout_status_manager: "RolloutStatusManager",
    ) -> None:
        """Dispatch complete tail batches, then complete without inventing work."""
        if self.stop_reason is not None:
            self._try_complete_requested_stop()
            return
        if self._try_complete_validated_terminal_step():
            return
        if not rollout_status_manager.all_rollouts_ended():
            return
        if self.job_phase == JobPhase.RUNNING:
            self.enter_draining_phase()

        if self.rollout_admission_closed():
            self.cleanup_buffered_rollouts()
            return
        # READY/REDUCED describes current members, not the sealed recipient
        # set of an issued update. Losing an unacknowledged participant cannot
        # turn that update into a successful synthetic completion.
        if self.dispatched_rollouts_by_step or not self.all_ready_or_reduced():
            return
        if self.data_fetcher.activated_val_iter is not None:
            # Validation temporarily blocks training, not ownership of the
            # accepted tail. Its final receipt resumes this same drain.
            return

        frozen_total = self.training_horizon()
        if self.current_step < frozen_total and self.rollouts_enough_for_one_step():
            previous_step = self.current_step
            self.try_trigger_data_fetch_and_training()
            if self.current_step > previous_step:
                return

        if self.config.validation.enable:
            round_ = self.validation_round
            if (
                round_ is None
                or round_.step != self.current_step
                or not round_.complete
            ):
                policies = self.get_all_atoms_arrived_replicas()
                if not policies:
                    return
                self.trigger_weight_sync(
                    policies[0],
                    rollout_status_manager,
                    self.current_step,
                    frozen_total,
                    force_validation=True,
                )
                return

        self.cleanup_buffered_rollouts()
        if (
            self.real_terminal_command_acked()
            or self._try_complete_validated_terminal_step()
        ):
            self.terminal_complete = True
            return
        self.trigger_training_complete()

    def on_rollout_is_end(
        self,
        rollout_status_manager: "RolloutStatusManager",
    ) -> None:
        """Single entry for rollout HTTP ``is_end`` POST (not prompt fetch)."""
        if (
            getattr(
                getattr(getattr(self, "config", None), "rollout", None),
                "rollout_only",
                False,
            )
            is True
        ):
            return
        if not rollout_status_manager.all_rollouts_ended():
            return
        self.finish_draining_phase(rollout_status_manager)

    @property
    def validation_drained(self) -> bool:
        """Early validation completion permits ordinary STOP after policy exit."""
        round_ = self.validation_round
        return (
            self.job_phase == JobPhase.DRAINING
            and self.terminal_complete
            and round_ is not None
            and round_.step == self.current_step
            and round_.complete
            and self.data_fetcher.activated_val_iter is None
        )

    def should_weight_sync_after_train_ack(
        self,
        step: int,
        rollout_status_manager: "RolloutStatusManager",
    ) -> bool:
        """Whether ``train_ack`` should schedule P2R/R2R for ``step``."""
        if checkpoint_actor(self.config):
            return False
        if self.job_phase == JobPhase.DRAINING and not (
            self.config.validation.enable
            and self.data_fetcher.activated_val_iter is not None
        ):
            return False
        need_sync_weight = need_weight_sync(
            step=step,
            total_steps=self.total_steps,
            sync_weight_interval=self.config.train.sync_weight_interval,
            validation_enabled=self.config.validation.enable,
            validation_freq=(
                self.config.validation.freq if self.config.validation.enable else None
            ),
        )
        if rollout_status_manager.all_rollouts_ended():
            # Validation runs can exhaust the training prompt stream (``is_end``)
            # before the final ``train_ack`` lands.  ``status.ended`` only means
            # "no more training prompts", not "validation + shutdown complete".
            # Keep every already-activated validation's R2R, including a
            # periodic round that precedes the final accepted tail update.
            # Suppressing it would strand the active sampler and the drain.
            if not (
                self.config.validation.enable
                and need_sync_weight
                and self.data_fetcher.activated_val_iter is not None
            ):
                return False
        if need_sync_weight:
            targets = self._weight_sync_rollout_targets(rollout_status_manager)
            if not targets:
                logger.warning(
                    "[Controller] Suppressing weight sync for step=%s because "
                    "there are no rollout replicas available to receive it "
                    "(validation_enabled=%s total_steps=%s)",
                    step,
                    self.config.validation.enable,
                    self.total_steps,
                )
                return False
        return need_sync_weight

    def trigger_training_complete(self) -> None:
        """Stop policy replicas at synthetic coordinates without advancing K."""
        if self._payload_lookahead is not None:
            raise RuntimeError("Cannot complete before admitted lookahead is trained")
        if self.data_fetcher.activated_val_iter is not None:
            return

        arrived_replicas = self.get_all_atoms_arrived_replicas()
        if len(arrived_replicas) == 0:
            return
        if self.completion_step is not None:
            return

        frozen_total = self.training_horizon()
        completion_step = self.current_step + 1
        recipients = {replica.name for replica in arrived_replicas}

        # Stage the complete recipient snapshot before the first publish.  A
        # partial publication can then hang, but can never look successful or
        # admit late rollout results that no future trainer can consume.
        self.completion_step = completion_step
        self.completion_recipients = recipients
        self.completion_acks = set()
        for replica in arrived_replicas:
            self.set_status(replica.name, PolicyStatus.RUNNING)

        do_save = bool(
            (frozen_total > 0 or self.stop_reason is not None)
            and self.config.train.ckpt.enable_checkpoint
        )
        for replica in arrived_replicas:
            command.TrainingCompleteCommand.trigger(
                replica=replica,
                global_step=completion_step,
                total_steps=completion_step,
                final_step=self.current_step,
                checkpoint_total_steps=frozen_total,
                remain_samples_num=self.remain_samples_num,
                do_save=do_save,
                redis_handler=self.redis_handler,
            )

    def record_completion_ack(self, replica_name: str, step: int) -> bool:
        """Record one ACK for the active synthetic completion command."""
        if (
            step != self.completion_step
            or replica_name not in self.completion_recipients
        ):
            return False
        if replica_name in self.completion_acks:
            return True
        self.completion_acks.add(replica_name)
        if self.completion_acks == self.completion_recipients:
            self.terminal_complete = True
        return True

    def _weight_sync_rollout_targets(
        self,
        rollout_status_manager: "RolloutStatusManager",
    ) -> List[Replica]:
        """Return a communicator-safe rollout recipient set."""
        return rollout_status_manager.get_safe_weight_sync_replicas(
            validation_enabled=self.config.validation.enable
        )

    @_serialize_policy_lifecycle
    def prepare_validation_round(self, step, total_steps, replicas, *, force=False):
        """Seal reporting ownership before publishing the validating command."""
        if not self.config.validation.enable or step is None:
            return None
        if self.config.train.train_policy.type == "sft":
            return None
        if not (
            force
            or (
                (step == 0 and self.config.validation.val_before_train)
                or (step > 0 and step % self.config.validation.freq == 0)
                or step == total_steps
            )
        ):
            return None
        reporters = set()
        for replica in replicas:
            ranks = {
                atom.global_rank
                for atom in replica.atoms.values()
                if atom.validation_reporter is True
            }
            if not ranks:
                raise ValueError("Validation replica did not register its reporters")
            reporters.update((replica.name, rank) for rank in ranks)
        previous = self.validation_round
        if previous is not None:
            if previous.step == step:
                if previous.complete:
                    return None
                if previous.reporters != reporters:
                    raise ValueError("Active validation cannot change its reporters")
                return previous.round_id
            if not previous.complete:
                raise ValueError("Cannot replace an unfinished validation round")
        if self.data_fetcher.activated_val_step not in (None, step):
            raise ValueError("Validation sampler belongs to another step")
        self.data_fetcher.validation_activate_dataloader(step)
        self.validation_round = ValidationRound(
            step, reporters, self.config.validation.n_generation
        )
        return self.validation_round.round_id

    @_serialize_policy_lifecycle
    def fetch_validation_prompts(
        self, n, step, rank_in_mesh, round_id, replica, sequence
    ):
        if n <= 0:
            raise ValueError("Validation fetch size must be positive")
        round_ = self.validation_round
        if round_ is None or round_.step != step:
            raise ValueError("No matching validation round")
        return round_.fetch(
            round_id,
            replica,
            sequence,
            (n, rank_in_mesh),
            lambda: self.data_fetcher.get_batched_prompt(
                n, step, rank_in_mesh, weight_version=None
            ),
        )

    def get_status(self, name: str) -> PolicyStatus:
        """
        Get the status of the policy.
        """
        if name not in self.status:
            raise KeyError(f"Policy {name} not found")
        return self.status[name]

    def all_with_status(self, status: List[PolicyStatus]) -> bool:
        """
        Check if all policies have the given status.
        """
        return all([x in status for x in self.status.values()])

    def any_with_status(self, status: List[PolicyStatus]) -> bool:
        """
        Check if any policies have the given status.
        """
        return any([x in status for x in self.status.values()])

    def all_reduced(self) -> bool:
        """
        Check if all policies are reduced.
        """
        return self.all_with_status([PolicyStatus.REDUCED])

    def all_ready(self) -> bool:
        """
        Check if all policies are ready.
        """
        return self.all_with_status([PolicyStatus.READY])

    def all_ready_or_reduced(self) -> bool:
        """
        Check if all policies are ready or reduced.
        """
        return self.all_with_status([PolicyStatus.READY, PolicyStatus.REDUCED])

    def set_ncclerror(self, replica_name: str, timestamp: int):
        """
        Set the timeout ack of the policy.
        """
        self[replica_name].status.nccl_error_timestamp = timestamp

    def clear_ncclerror(self):
        """
        Clear the timeout ack of the policy.
        """
        for replica in self:
            replica.status.nccl_error_timestamp = None

    def get_all_policy_report_ncclerror(self) -> Dict[str, int]:
        """
        Get all the timeout ack of the policies.
        """
        return {
            replica.name: replica.status.nccl_error_timestamp
            for replica in self
            if replica.status.nccl_error_timestamp is not None
        }

    def heartbeat(self, replica_name: str):
        timestamp: int = int(time.time())
        if replica_name not in self:
            logger.warning(
                f"[Controller] Replica {replica_name} not found in policy status manager."
            )
            return
        self[replica_name].status.heartbeat_timestamp = timestamp

    def shutdown(self):
        """
        Shutdown the status manager.
        """
        self.policy_init_done = False
        callbacks = getattr(self, "application_callbacks", None)
        if callbacks is not None:
            callbacks.close()

    @_serialize_policy_lifecycle
    def unregister(self, replica_name: str):
        """
        Unregister the replica from the status manager.
        """
        assert replica_name in self, (
            f"Replica {replica_name} not found in policy status manager"
        )

        replica = self.policy_replicas.pop(replica_name)
        self.status.pop(replica_name)
        self.replica_scaling_log.append(ReplicaScalingLog.down(replica))

        if self.training_finished() or replica_name in self.completion_acks:
            # This policy replica is normally finished
            # Do not trigger rebuild mesh since everything is gonna be finished shortly
            logger.info(f"[Controller] Replica {replica_name} is stopping.")
            return

        final = (
            self.sft_ack_groups.get((False, self.training_horizon()))
            if self.sft_cohort is not None
            else self.training_dispatches.get(self.training_horizon())
        )
        if final is not None and replica_name in final.report_digests:
            # A completed participant may leave before its peer's final
            # report arrives. Retain its receipt and the original ACK set.
            return
        if self.sft_cohort is not None and replica_name in self.sft_cohort:
            self._fail_sft_membership("a participant departed before its final ACK")
        valid_replicas = self.get_all_atoms_arrived_replicas()
        if not valid_replicas:
            self.terminal_error = RuntimeError(
                "All policy replicas departed before training completed; "
                "resume the job from a checkpoint (scale-to-zero rebootstrap is unsupported)"
            )
            raise self.terminal_error
        if any(
            not group.settled and replica_name in group.participants
            for group in self.training_dispatches.values()
        ):
            self._fail_pending_policy_membership()
        if replica.in_mesh and len(valid_replicas) > 0:
            self.trigger_rebuild_mesh(valid_replicas)
            if _dispatch_on_trainer_ready(self.config):
                # The survivors may be ready and waiting on a rollout completion
                # that a replay-pool trainer does not need; losing a peer is the
                # other transition that leaves them with nothing to wake them.
                self.try_trigger_data_fetch_and_training()

    @_serialize_policy_lifecycle
    def register(
        self,
        atom: Atom,
        config: Config,
        rollout_status_manager: "RolloutStatusManager",
        **kwargs,
    ):
        """
        Register the atom to the status manager.
        """
        if self.stop_reason is not None:
            raise RuntimeError("Cannot register policy participants after request_stop")
        if self.terminal_error is not None:
            raise self.terminal_error
        if (
            config.train.train_policy.type == "sft"
            and config.policy.parallelism.n_init_replicas > 1
            and not atom.report_session_id
        ):
            raise ValueError("Multi-replica SFT requires a policy process session ID")
        replica = self[atom.replica_name]
        if replica is None and self.dispatched_rollouts_by_step:
            raise RuntimeError(
                "Cannot join or replace policy participants during an unsettled update"
            )
        if self.sft_cohort is not None and (
            replica is not self.sft_cohort.get(atom.replica_name)
            or replica is None
            or str(atom) not in replica.atoms
        ):
            raise RuntimeError(
                "SFT membership is sealed; joining or replacing participants "
                "requires restarting from a checkpoint"
            )
        if replica is None:
            replica = Replica(atom.replica_name, Role.POLICY, [atom])
            self.policy_replicas[atom.replica_name] = replica
        else:
            if not replica.arrive(atom):
                return replica
        atom.bind_replica(replica)
        current_policy_replica = replica

        # post register hook
        if not self.policy_init_done:
            if len(self.policy_replicas) > config.policy.parallelism.n_init_replicas:
                config.policy.parallelism.n_init_replicas = len(self.policy_replicas)
                logger.info(
                    f"[Controller] Update policy n_init_replicas to {config.policy.parallelism.n_init_replicas} replicas"
                )

        # Check if all atoms of the replica have arrived
        if replica.all_atoms_arrived:
            if replica.start_time == -1:
                replica.start_time = int(time.time())
            logger.info(
                f"[Controller] All atoms of {Role.POLICY} Replica {replica.name} has been set."
            )
            self.set_status(replica.name, PolicyStatus.UNINITIALIZED)
            # Check total valid policy replicas
            valid_replicas = []
            if not hasattr(self, "policy_atoms_in_replica"):
                self.policy_atoms_in_replica = int(math.prod(atom.group_size))

            for r in self.policy_replicas.values():
                if r.all_atoms_arrived:
                    valid_replicas.append(r)

            # Load weight for the first loaded replica policy
            if len(valid_replicas) == 1:
                assert not hasattr(self, "_first_policy_replica_arrived"), (
                    "Expect only one policy replica to load weight during training process"
                )
                self._first_policy_replica_arrived = True
                # This is the first policy replica to arrive, it is responsible for weight initialization
                command.WeightResumeCommand.trigger(
                    current_policy_replica, redis_handler=self.redis_handler
                )

                if config.policy.parallelism.n_init_replicas <= 1:
                    # A single policy replica gets no policy-to-policy
                    # broadcast, so it can serve waiting rollouts right away,
                    # but only once their cohort and mesh build are complete.
                    self.trigger_initial_p2r(
                        current_policy_replica, config, rollout_status_manager
                    )
                else:
                    # The first P2R to an already waiting rollout is issued in
                    # post_register_hook once the cohort is complete, after
                    # the policy-to-policy broadcast. Issued here, the loaded
                    # replica would block on rollout readiness while every
                    # other policy replica waits in the broadcast collective.
                    logger.info(
                        "[Controller] Deferring the first PolicyToRolloutUnicastCommand until the policy cohort completes"
                    )
            self.post_register_hook(
                valid_replicas,
                atom.replica,
                config,
                rollout_status_manager,
            )
        return replica

    def _fail_sft_membership(self, reason: str):
        self.terminal_error = RuntimeError(
            f"SFT completion is uncertain: {reason}; the original ACK set is "
            "retained as incomplete. Elastic recovery is unsupported; restart "
            "from a checkpoint. Remaining workers may require the job timeout."
        )
        raise self.terminal_error

    def _fail_pending_policy_membership(self):
        self.terminal_error = RuntimeError(
            "Policy membership changed during an unsettled update; completion "
            "is uncertain and the original ACK set remains incomplete. "
            "Restart from a checkpoint; elastic step recovery is unsupported."
        )
        raise self.terminal_error

    @_serialize_policy_lifecycle
    def trigger_rebuild_mesh(self, valid_replicas: List[Replica]):
        if self.dispatched_rollouts_by_step:
            self._fail_pending_policy_membership()
        # Always tell the policy to rebuild mesh even there is only one policy replica
        sorted_valid_replicas = sorted(valid_replicas, key=lambda x: x.start_time)
        if (
            self.config.train.train_policy.type == "sft"
            and self.config.policy.parallelism.n_init_replicas > 1
        ):
            if self.sft_cohort is not None:
                # Even identical names would replace the communicator while
                # an autonomous optimizer step may still be using it.
                self._fail_sft_membership("an active mesh rebuild was requested")
            if not sorted_valid_replicas:
                raise ValueError("Cannot publish an empty SFT mesh")
            self.sft_cohort = {r.name: r for r in sorted_valid_replicas}
        try:
            command.BuildMeshCommand.trigger(
                sorted_valid_replicas, redis_handler=self.redis_handler
            )
        except Exception as error:
            if self.sft_cohort is not None:
                # Publication may already have reached a subset of trainers.
                self.terminal_error = error
            raise
        self.recompute_total_steps()
        self.data_fetcher.set_policy_global_mesh_size(len(sorted_valid_replicas))
        self.rearrange_rollout_buffer_after_mesh_rebuild(sorted_valid_replicas)

    def rearrange_rollout_buffer_after_mesh_rebuild(
        self, sorted_valid_replicas: List[Replica]
    ):
        # Only handle the case when data dispatch as rank in mesh is enabled for GRPO
        # Currently SFT does not support rank specific data dispatch
        if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
            new_rollout_buffer_per_rank: List[Queue[Rollout]] = [
                Queue() for _ in range(len(sorted_valid_replicas))
            ]
            for q in self.rollout_buffer_per_rank:
                while not q.empty():
                    rollout: Rollout = q.get()
                    new_rollout_buffer_per_rank[
                        rollout.prompt_idx % len(sorted_valid_replicas)
                    ].put(rollout)
            self.rollout_buffer_per_rank = new_rollout_buffer_per_rank

    def trigger_initial_p2r(
        self,
        loaded_policy_replica: Replica,
        config: Config,
        rollout_status_manager: "RolloutStatusManager",
    ):
        """Send the first weights to a rollout that is already waiting.

        Rollouts that register after this point receive their P2R from the
        rollout-side post_register_hook instead. A checkpoint actor and
        colocated mode send no weights to rollouts.
        """
        if checkpoint_actor(config) or getattr(config, "mode", None) == "colocated":
            return
        valid_rollout_replicas = sorted(
            (
                r
                for r in rollout_status_manager.rollout_replicas.values()
                if r.all_atoms_arrived
            ),
            key=lambda x: x.start_time,
        )
        if not valid_rollout_replicas:
            logger.info(
                "[Controller] No valid rollout replicas found, skip PolicyToRolloutUnicastCommand"
            )
            return
        if not rollout_status_manager.rollout_init_done:
            # The rollout mesh is built when the last rollout registers. A
            # transfer issued before that would run ahead of the mesh build
            # on its target, so the rollout-side post_register_hook issues it
            # once both cohorts are complete. Gate on the cohort flag, not on
            # the live count: a rollout lost after the cohort completed must
            # not suppress the transfer to its survivors.
            logger.info(
                "[Controller] Rollout cohort incomplete, the first PolicyToRolloutUnicastCommand follows the last rollout registration"
            )
            return
        if any(r.weights_loaded_in_view_of_command for r in valid_rollout_replicas):
            # The rollout-side post_register_hook already sent the first
            # weights; a second P2R and R2R would repeat the transfer and the
            # initial validation round.
            return
        any_valid_rollout_replica = valid_rollout_replicas[0]
        command.PolicyToRolloutUnicastCommand.trigger(
            src_replica=loaded_policy_replica,
            dst_replica=any_valid_rollout_replica,
            src_replica_size=self.policy_atoms_in_replica,
            dst_replica_size=rollout_status_manager.rollout_atoms_in_replica,
            # Resume progress is known before registration. Async
            # adoption needs the version on P2R itself, including
            # singleton rollouts without a native R2R broadcast.
            weight_step=self.current_step,
            total_steps=None,
            redis_handler=self.redis_handler,
            do_weight_sync_check=self.take_weight_sync_check(),
        )
        command.RolloutToRolloutBroadcastCommand.trigger(
            src_replica=any_valid_rollout_replica,
            dst_replicas=valid_rollout_replicas,
            weight_step=self.current_step,  # we must pass the current step to rollout replicas to track the weight version even in resume ckpt.
            total_steps=None,
            redis_handler=self.redis_handler,
            validation_round_id=self.prepare_validation_round(
                self.current_step, None, valid_rollout_replicas
            ),
        )
        logger.info(
            f"[Controller] Trigger PolicyToRolloutUnicastCommand to {any_valid_rollout_replica.name} after the policy cohort completed"
        )

    def post_register_hook(
        self,
        valid_replicas: List[Replica],
        target_replica: Replica,
        config: Config,
        rollout_status_manager: "RolloutStatusManager",
    ):
        sorted_valid_replicas = sorted(valid_replicas, key=lambda x: x.start_time)

        if (
            not self.policy_init_done
            and len(valid_replicas) >= config.policy.parallelism.n_init_replicas
        ):
            # This is the case when all required replicas have arrived

            self.policy_init_done = True
            if config.validation.enable and config.validation.val_before_train:
                self.data_fetcher.validation_activate_dataloader(0)
            # Trigger mesh building (Typically only occurs during initialization)

            # we need buildmesh, event there is only one replica. (trigger HANccl buildmesh)
            # 1. Trigger mesh building
            self.trigger_rebuild_mesh(valid_replicas)

            # 2. Trigger weight/optimizer state synchronization
            if len(valid_replicas) > 1:
                # Only broadcast when there are multiple policy replicas
                initialized_replica = None
                for replica in sorted_valid_replicas:
                    # We will select the first replica that has weights loaded in view of command
                    if (
                        replica.weights_loaded_in_view_of_command
                        and replica in valid_replicas
                    ):
                        initialized_replica = replica
                        break
                assert initialized_replica is not None, (
                    "No replica was selected to load weights"
                )
                command.PolicyToPolicyBroadcastCommand.trigger(
                    src_replica=initialized_replica,
                    dst_replicas=valid_replicas,
                    total_steps=self.total_steps,
                    redis_handler=self.redis_handler,
                )
                # 3. Hand the loaded weights to a rollout that registered
                # before the cohort was complete. Commands run in order on
                # the loaded replica, so the broadcast above finishes before
                # it blocks on rollout readiness here.
                self.trigger_initial_p2r(
                    initialized_replica, config, rollout_status_manager
                )
            # Set all policy replicas to `ready`
            for replica in valid_replicas:
                self.set_status(replica.name, PolicyStatus.READY)

            if self.config.mode == "colocated":
                # In colocated mode, we initially trigger data fetch for step 1 since the rollouts are generated locally.
                self.current_step += 1
                if self.config.validation.enable and (
                    self.current_step % self.config.validation.freq == 0
                    or self.current_step == self.total_steps
                ):
                    self.data_fetcher.validation_activate_dataloader(self.current_step)

                items_count = self.config.train.train_batch_per_replica
                required_rollouts = items_count * len(valid_replicas)
                self.remain_samples_num -= required_rollouts
                # One logical update has one checkpoint decision and progress
                # snapshot, including at an epoch boundary on the first step.
                do_save = self.check_checkpoint_saving(required_rollouts)
                publications = []
                for replica in valid_replicas:
                    fetch = command.DataFetchCommand.for_replica(
                        replica=replica,
                        items_count=items_count,
                        global_step=self.current_step,
                        total_steps=self.total_steps,
                        # `remain_samples_num` is just for checkpointing the training progress
                        remain_samples_num=self.remain_samples_num,
                        do_save=do_save,
                    )
                    publications.append(
                        (replica.name + "_command", "command", fetch.pack())
                    )
                    self.set_status(replica.name, PolicyStatus.RUNNING)
                    logger.info(
                        f"[Controller] Policy Replica {replica.name} is ready in colocated mode."
                    )
                # No remote rollouts were reserved for this initial local step.
                self.dispatched_rollouts_by_step[self.current_step] = 0
                self._seal_training_dispatch(valid_replicas, self.total_steps, 0)
                self.redis_handler.publish_plan(PublicationPlan.create(publications))
        elif (
            not self.policy_init_done
            and len(valid_replicas) < config.policy.parallelism.n_init_replicas
        ):
            # This is the case when replicas are in the initialization stage
            logger.info(
                f"Waiting for {config.policy.parallelism.n_init_replicas - len(valid_replicas)} more replicas to arrive"
            )
        else:
            # This is the case when the dynamic scaling is triggered
            assert self.policy_init_done, (
                "Policy initialization must be done before building another mesh"
            )

            assert target_replica.status.mesh_rank == -1, (
                "Target replica should not be in the mesh"
            )

            # This occurs when new dynamic scaling is triggered
            initialized_replica = None
            for replica in sorted_valid_replicas:
                if (
                    replica.weights_loaded_in_view_of_command
                    and replica in valid_replicas
                ):
                    # We will select the first replica that has weights loaded in view of command
                    # to broadcast weights
                    initialized_replica = replica
                    break
            assert initialized_replica is not None, (
                "No replica was selected to load weights"
            )
            self.trigger_rebuild_mesh(valid_replicas)

            command.PolicyToPolicyUnicastCommand.trigger(
                src_replica=initialized_replica,
                dst_replica=target_replica,
                total_steps=self.total_steps,
                redis_handler=self.redis_handler,
            )
            self.set_status(target_replica.name, PolicyStatus.READY)

        if self.policy_init_done and _dispatch_on_trainer_ready(config):
            # The other dispatch points are a rollout completion and a training
            # ACK, so without this the first step would wait for the first
            # finished episode, which a trainer serving itself from a replay pool
            # does not need. This is the transition that starts such a run and
            # resumes it after a rescale.
            self.try_trigger_data_fetch_and_training()

    @_serialize_policy_lifecycle
    def validation_report_validation_results(
        self,
        validation_step: int,
        validation_results: List[List[Rollout]],
        rollout_status_manager: "RolloutStatusManager",
        *,
        request=None,
    ):
        round_ = self.validation_round
        if (
            request is None
            or not request.validation_round_id
            or request.src_global_rank is None
            or request.report_sequence is None
        ):
            raise ValueError("Validation report requires a matching round and reporter")
        reporter = (request.src_replica_name, request.src_global_rank)
        receipt = self._completed_validation_reports.get(reporter)
        if receipt is not None and receipt[:3] == (
            request.validation_round_id,
            validation_step,
            request.report_sequence,
        ):
            if receipt[3] != validation_report_digest(request.payloads, request.is_end):
                raise ValueError("Completed validation retry changed its result")
            return
        if round_ is None or round_.step != validation_step:
            raise ValueError("No matching validation round")
        if len(validation_results) != len(request.payloads) or any(
            len(group) != round_.generations for group in validation_results
        ):
            raise ValueError("Validation extraction lost issued generations")
        if (
            not round_.complete
            and self.data_fetcher.activated_val_step != validation_step
        ):
            raise ValueError("Validation sampler no longer belongs to this round")
        if not round_.report(
            request.validation_round_id,
            reporter,
            request.report_sequence,
            request.payloads,
            request.is_end,
        ):
            return
        if validation_step not in self.val_report_data:
            self.val_report_data[validation_step] = []

        self.val_report_data[validation_step].extend(validation_results)
        validation_finished = round_.complete

        if self.data_fetcher.activated_val_tqdm:
            self.data_fetcher.activated_val_tqdm.update(len(request.payloads))
        else:
            logger.error("[Controller] Validation tqdm is not activated")
        # Check if all rollout replicas have reported validation results
        if validation_finished and self.data_fetcher.activated_val_iter is not None:
            # A lost final reply may outlive the start of the next round. Keep
            # just the last terminal receipt per source, not its payload groups.
            for source, (sequence, digest) in round_.completed_receipts().items():
                self._completed_validation_reports[source] = (
                    round_.round_id,
                    round_.step,
                    sequence,
                    digest,
                )
                self._completed_validation_reports.move_to_end(source)
            while len(self._completed_validation_reports) > _REPORT_DEDUP_WINDOW:
                self._completed_validation_reports.popitem(last=False)
            # Validation is finished, trigger next step training
            self.data_fetcher.clear_validation_status()

            try:
                all_rollouts_lists: List[List[Rollout]] = self.val_report_data.pop(
                    validation_step
                )
                if all_rollouts_lists:
                    rewards = []
                    for rollouts in all_rollouts_lists:
                        rewards.extend([r.reward for r in rollouts])
                    avg_reward = np.mean(rewards)
                    std_reward = np.std(rewards)
                    max_reward = np.max(rewards)
                    min_reward = np.min(rewards)

                    report_data = {
                        "val/reward_avg": avg_reward,
                        "val/reward_std": std_reward,
                        "val/reward_max": max_reward,
                        "val/reward_min": min_reward,
                        "val/rollout_count": len(rewards),
                        "val/step": validation_step,
                        "val/train_total_steps": self.total_steps,  # the total steps of the training when current validation step is triggered. This total_steps may change due to dynamic sampling.
                    }
                    logger.info(
                        f"[Controller] Validation finished, average reward: {avg_reward}, total rollouts: {len(rewards)}, max reward: {max_reward}, min reward: {min_reward}, std reward: {std_reward} at step {validation_step}"
                    )
                    report_data_list = [
                        rollout.report_metrics
                        if rollout.report_metrics is not None
                        else {}
                        for rollouts in all_rollouts_lists
                        for rollout in rollouts
                    ]
                    report_data = aggregate_report_data(
                        report_data_list, report_data, prefix="val/"
                    )
                    report_data_str = ", ".join(
                        [f"{k}: {v}" for k, v in report_data.items()]
                    )
                    logger.info(
                        f"[Controller] Validation report data from total {sum(len(rollouts) for rollouts in all_rollouts_lists)} rollouts: {report_data_str}"
                    )
                    if "wandb" in self.config.logging.logger and is_wandb_available():
                        log_wandb(
                            data=report_data,
                            step=validation_step,
                        )

                    # call custom logger fns
                    for custom_logger_fn in self.custom_logger_fns:
                        try:
                            custom_logger_fn(report_data, validation_step)
                        except Exception as e:
                            logger.warning(
                                f"[Controller] Error calling custom logger function: {e}"
                            )

            except Exception as e:
                logger.error(f"[Controller] Error reporting validation results: {e}")

            # The order is important, because the previous code block logs the previous step's validation results
            # while `try_trigger_data_fetch_and_training` will immediately report the next step's results
            if self.job_phase == JobPhase.DRAINING:
                self.finish_draining_phase(rollout_status_manager)
            else:
                self.try_trigger_data_fetch_and_training()

    def take_weight_sync_check(self) -> bool:
        """Whether the next P2R runs the one-shot initial weight check.

        True once per controller, for a fresh run with
        ``train.initial_weight_sync_check`` set; later P2R transfers skip it.
        """
        pending, self.weight_sync_check_pending = self.weight_sync_check_pending, False
        return pending

    def total_pending_rollouts(self) -> int:
        """
        Get the total pending rollouts.
        """
        reserved = len(self._payload_lookahead[2]) if self._payload_lookahead else 0
        if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
            return reserved + sum(q.qsize() for q in self.rollout_buffer_per_rank)
        return reserved + self.rollout_buffer.qsize()

    def next_rollout_training_step(self) -> int:
        """Return the training step targeted by the next arriving rollout.

        Policy execution is serial, but rollout production may fill multiple
        future batches while the current policy step is running. Existing
        buffered rollouts therefore determine which undispatched step owns a
        new admission report; generation weight alone does not when outdated
        rollouts are allowed.
        """

        if _dispatch_on_trainer_ready(self.config):
            # The next step takes every pending rollout.
            return self.current_step + 1
        required_rollouts = self.config.train.train_batch_per_replica * max(
            len(self.get_all_atoms_arrived_replicas()), 1
        )
        return (
            self.current_step + self.total_pending_rollouts() // required_rollouts + 1
        )

    def pending_rank_training_batches(self) -> int:
        """Only a balanced set of queues advances rank-affine prompt versions."""
        reserved = len(self._payload_lookahead[2]) if self._payload_lookahead else 0
        batch = self.config.train.train_batch_per_replica
        return reserved // (batch * max(len(self.rollout_buffer_per_rank), 1)) + min(
            (q.qsize() // batch for q in self.rollout_buffer_per_rank), default=0
        )

    @staticmethod
    def _parse_non_negative_count(metrics: Dict[str, Any], key: str) -> int:
        value = metrics.get(key, 0)
        if type(value) is int and value >= 0:
            return value
        logger.warning(
            "[Controller] Ignoring malformed accounting metric %s=%r; expected a "
            "non-negative integer",
            key,
            value,
        )
        return 0

    @classmethod
    def parse_dynamic_sampling_counts(
        cls, metrics: Optional[Dict[str, Any]]
    ) -> Dict[str, int]:
        """Sanitize DAPO counts once before any metric or counter mutation."""
        metrics = metrics or {}
        return {
            key: cls._parse_non_negative_count(metrics, key)
            for key in ("sampled", "filtered_positive", "filtered_negative")
        }

    def _settle_samples_on_the_fly(
        self,
        count: int,
        source: str,
        weight_version: Optional[int] = None,
        report_id: Optional[str] = None,
        policy_rank: Optional[int] = None,
    ) -> None:
        """Release ``count`` reserved samples, optionally reopening a prompt slot.

        Backends settle terminal drops through this counter.  Freeing the
        samples alone leaves the prompt-version slot they were fetched under
        consumed, which strands a strict on-policy step one group short
        forever -- so a caller that knows the version the drop belongs to
        should pass it and get the slot back.  Internal callers pass nothing:
        staleness and DAPO filtering drop samples whose prompt slot must stay
        spent.
        """
        if count <= 0:
            return
        if (
            getattr(
                getattr(getattr(self, "config", None), "rollout", None),
                "rollout_only",
                False,
            )
            is True
        ):
            self.rollout_only_state.settle(count)
            return
        before = self.samples_on_the_fly
        if type(count) is not int or count > before:
            raise ValueError("Rollout settlement exceeds outstanding reservations")
        self.samples_on_the_fly = before - count
        _log_samples_on_the_fly_mutation(
            source,
            before,
            self.samples_on_the_fly,
            extra=f"settled_count={count}",
        )
        if weight_version is not None:
            self._reopen_prompt_slot(
                weight_version=weight_version,
                count=count,
                source=source,
                report_id=report_id,
                policy_rank=policy_rank,
            )
        elif source not in _INTERNAL_SETTLEMENT_SOURCES:
            self._warn_settlement_without_weight_version(source, count)

    def _warn_settlement_without_weight_version(self, source: str, count: int) -> None:
        """Say once per source that a settled drop left its prompt slot spent."""
        warned = getattr(self, "_warned_versionless_settlement", None)
        if warned is None:
            warned = self._warned_versionless_settlement = set()
        if source in warned:
            return
        warned.add(source)
        logger.warning(
            "[Controller] '%s' settled %d sample(s) without a weight version. "
            "The prompt slot(s) they were fetched under stay consumed, so a "
            "strict on-policy step can stall one group short; pass "
            "weight_version= to release them.",
            source,
            count,
        )

    def _reopen_prompt_slot(
        self,
        *,
        weight_version: int,
        count: int,
        source: str,
        report_id: Optional[str],
        policy_rank: Optional[int] = None,
    ) -> None:
        hook = getattr(self, "_discard_refill_hook", None)
        if hook is None:
            return
        if type(weight_version) is not int or weight_version < 0:
            logger.warning(
                "[Controller] '%s' settled %d sample(s) with an invalid weight "
                "version %r; prompt capacity was not reopened.",
                source,
                count,
                weight_version,
            )
            return
        if policy_rank is None:
            hook(weight_version, count, report_id)
        else:
            hook(weight_version, count, report_id, policy_rank=policy_rank)

    def set_discard_refill_hook(self, hook: Optional[Callable[..., int]]) -> None:
        """Register the controller callback that reopens prompt capacity.

        Settling a terminal discard frees samples but not the prompt-version
        slot those samples were fetched under.  Binding the two here means a
        backend that settles directly -- rather than through the HTTP rollout
        report -- cannot free the samples and leave the slot leaked, which is
        exactly what deadlocks strict zero-staleness training.
        """
        self._discard_refill_hook = hook

    def settle_discarded_samples(
        self,
        source_replica: str,
        report_id: Any,
        count: int,
        weight_version: Optional[int] = None,
        policy_rank: Optional[int] = None,
    ) -> int:
        """Settle one idempotent report of terminally discarded samples.

        ``weight_version`` is the version the discarded samples were generated
        for; supplying it lets the controller reopen that version's prompt
        slot.  Omitting it settles the samples only, so a strict run can stall
        one group short -- warn loudly rather than fail silently.
        """
        if count <= 0:
            return 0
        if not isinstance(report_id, str) or not report_id:
            logger.warning(
                "[Controller] Ignoring discarded_samples=%d from %s without "
                "a non-empty discard_report_id",
                count,
                source_replica,
            )
            return 0

        applied_ids = self._applied_discard_report_ids.setdefault(
            source_replica, OrderedDict()
        )
        if report_id in applied_ids:
            return 0
        rollout_only = (
            getattr(
                getattr(getattr(self, "config", None), "rollout", None),
                "rollout_only",
                False,
            )
            is True
        )
        outstanding = (
            self.rollout_only_state.outstanding_completions
            if rollout_only
            else self.samples_on_the_fly
        )
        if type(count) is not int or count > outstanding:
            raise ValueError("Discard report exceeds outstanding reservations")
        applied_ids[report_id] = None
        if len(applied_ids) > _REPORT_DEDUP_WINDOW:
            applied_ids.popitem(last=False)

        if rollout_only:
            self.rollout_only_state.settle(count)
            return count
        self.filter_records["rollout_failed"] = (
            self.filter_records.get("rollout_failed", 0) + count
        )
        self._settle_samples_on_the_fly(
            count,
            "rollout_failure",
            weight_version=weight_version,
            report_id=report_id if isinstance(report_id, str) else None,
            policy_rank=policy_rank,
        )
        if weight_version is None:
            logger.warning(
                "[Controller] Discard report %s from %s settled %d sample(s) "
                "without a weight version; the prompt slot they were fetched "
                "under stays consumed and a strict on-policy step can stall.",
                report_id,
                source_replica,
                count,
            )
        return count

    def forget_discard_reports(self, source_replica: str) -> None:
        """Release discard-report deduplication state for an ended replica."""
        self._applied_discard_report_ids.pop(source_replica, None)
        self._applied_completion_admission_report_ids.pop(source_replica, None)

    def _discard_rollouts(self, rollouts: List[Rollout], source: str) -> int:
        if not rollouts:
            return 0
        self._publish_payload_transport_cleanup(rollouts, [])
        self._settle_samples_on_the_fly(len(rollouts), source)
        return len(rollouts)

    def cleanup_buffered_rollouts(self) -> int:
        """Release every buffered rollout without consuming resumable budget."""
        dropped: List[Rollout] = []
        queues = (
            self.rollout_buffer_per_rank
            if self.config.train.train_policy.data_dispatch_as_rank_in_mesh
            else [self.rollout_buffer]
        )
        for rollout_queue in queues:
            while True:
                try:
                    dropped.append(rollout_queue.get_nowait())
                except Empty:
                    break
        return self._discard_rollouts(dropped, "terminal_buffer_cleanup")

    def cleanup_terminal_rollouts(
        self,
        rollouts: List[Rollout],
        metrics: Optional[Dict[str, Any]],
        *,
        is_dapo: bool,
    ) -> int:
        """Settle a post-terminal HTTP result without normal admission."""
        if rollouts:
            self._publish_payload_transport_cleanup(rollouts, [])
        settled_count = len(rollouts)
        if is_dapo:
            counts = self.parse_dynamic_sampling_counts(metrics)
            if counts["sampled"] != len(rollouts):
                logger.warning(
                    "[Controller] DAPO sampled=%d does not match %d extracted "
                    "terminal rollouts; using extracted count",
                    counts["sampled"],
                    len(rollouts),
                )
            settled_count += counts["filtered_positive"] + counts["filtered_negative"]
        self._settle_samples_on_the_fly(settled_count, "terminal_result_cleanup")
        return settled_count

    def real_terminal_command_acked(self) -> bool:
        """Whether this controller observed a fully ACKed real T/T command."""
        terminal_step = self.training_horizon()
        return (
            self.last_real_datafetch_acked_step == terminal_step
            and self.last_real_datafetch_acked_total_steps == terminal_step
        )

    def record_real_datafetch_acked(self, step: int, total_steps: int) -> None:
        """Record a fully ACKed real command and close natural-final input."""
        self.last_real_datafetch_acked_step = step
        self.last_real_datafetch_acked_total_steps = total_steps
        terminal_step = self.training_horizon()
        if step != terminal_step or total_steps != terminal_step:
            return
        # Activate first so a result handler cannot re-admit work between the
        # final ACK and cleanup.  FastAPI handlers do not yield in this region.
        self.terminal_complete = True
        self.cleanup_buffered_rollouts()

    def get_all_atoms_arrived_replicas(self) -> List[Replica]:
        """
        Get all the replicas that have all atoms arrived.
        """
        return [
            replica
            for replica in self.policy_replicas.values()
            if replica.all_atoms_arrived
        ]

    def put_rollout(self, rollout: Rollout):
        """
        Dispatch the rollout to the policy replicas in a round-robin manner.
        It is that replica's responsibility to dispatch the rollout to further (DP_SHARD) atoms.
        """
        if self.config.rollout.include_stop_str_in_output:
            if self.tokenizer.eos_token is not None and rollout.completion is not None:
                if not rollout.completion.endswith(self.tokenizer.eos_token):
                    rollout.completion = rollout.completion + self.tokenizer.eos_token
                    if (
                        self.config.rollout.multi_turn_config.enable
                        and rollout.completed_conversation[-1].role == "assistant"
                    ):
                        rollout.completed_conversation[
                            -1
                        ].content += self.tokenizer.eos_token
        if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
            # Dispatch based on prompt idx
            target_rank = rollout.prompt_idx % len(self.rollout_buffer_per_rank)
            self.rollout_buffer_per_rank[target_rank].put(rollout)
        else:
            self.rollout_buffer.put(rollout)
        self.try_trigger_data_fetch_and_training()

    def put_rollouts(self, rollouts: List[Rollout]):
        """
        Put the rollouts to the rollout buffer.

        Note on ``on_policy_rollout_completed``: this flag is a notification
        primitive set here when the pending queue drains so the trainer knows
        the current on-policy step is complete. It is reset by the trainer
        step-completion handler. It must NOT be used as a producer-side
        admission gate: the controller's prompt dispatch (driven by
        ``try_trigger_data_fetch_and_training`` inside ``put_rollout``) can
        issue step ``N+1`` prompts before the trainer wakes up and resets the
        flag, so step ``N+1`` rollouts can legitimately arrive while the flag
        is still ``True``. Their on-policy validity was already established
        at prompt-dispatch time (weight-version check); dropping them here
        destroys valid training data and, in the on-policy producer-consumer
        pipeline, deterministically deadlocks the trainer.
        """
        completion_tokens_count = 0
        n_samples = 0

        for rollout in rollouts:
            if self.config.train.train_policy.rollout_as_token_ids:
                completion_tokens_count += len(rollout.completion_token_ids)
            elif not self.config.train.non_text:
                completion_tokens_count += len(
                    self.tokenizer.encode(rollout.completion)
                )
            n_samples += 1
            self._maybe_arm_transport_cleanup(rollout)
            self.put_rollout(rollout)
            if self.config.train.train_policy.on_policy:
                if self.total_pending_rollouts() == 0:
                    self.on_policy_rollout_completed = True
                    # Do not break: keep admitting any remaining rollouts in
                    # this batch. They are valid data for the next step and
                    # dropping them starves the consumer.

        return completion_tokens_count, n_samples

    def update_dynamic_sampling_statistics(
        self, filter_records: Dict[str, int], *, settle=True
    ):
        """
        Update the dynamic sampling statistics.
        """
        counts = self.parse_dynamic_sampling_counts(filter_records)
        for k in ["sampled", "filtered_positive", "filtered_negative"]:
            self.filter_records[k] = self.filter_records.get(k, 0) + counts[k]

        # Update the remaining samples number to reflect the filtering results
        filtered_count = counts["filtered_positive"] + counts["filtered_negative"]
        self.remain_samples_num -= filtered_count
        # Filtered DAPO generations have no payload and can never reach a
        # training ACK, so settle their prompt-side in-flight accounting here.
        if settle:
            self._settle_samples_on_the_fly(filtered_count, "dapo_filter")

    def update_completion_admission_statistics(
        self,
        metrics: Optional[Dict[str, Any]],
        *,
        source_replica: str,
        report_id: Any,
        training_step: Any,
    ) -> bool:
        """Idempotently accumulate admission counters by target training step."""

        if not isinstance(report_id, str) or not report_id:
            logger.warning(
                "[Controller] Ignoring completion-admission telemetry from %s "
                "without a non-empty report ID",
                source_replica,
            )
            return False
        if type(training_step) is not int or training_step < 1:
            logger.warning(
                "[Controller] Ignoring completion-admission telemetry from %s "
                "with invalid training step %r",
                source_replica,
                training_step,
            )
            return False

        applied_ids = self._applied_completion_admission_report_ids.setdefault(
            source_replica, OrderedDict()
        )
        if report_id in applied_ids:
            return False
        applied_ids[report_id] = None
        if len(applied_ids) > _REPORT_DEDUP_WINDOW:
            applied_ids.popitem(last=False)

        records = self.completion_admission_records.setdefault(training_step, {})

        dropped = 0
        for key in metrics or {}:
            if not isinstance(key, str) or not key.startswith(
                "rollout/completion_admission_"
            ):
                continue
            if len(key) > _MAX_ADMISSION_KEY_LENGTH:
                dropped += 1
                continue
            if len(records) >= _MAX_ADMISSION_KEYS_PER_STEP and key not in records:
                dropped += 1
                if key not in _ADMISSION_SUMMARY_KEYS:
                    continue
                # Preserve fixed counters even when dynamic reward fields arrive first.
                victim = next(
                    (k for k in reversed(records) if k not in _ADMISSION_SUMMARY_KEYS),
                    None,
                )
                if victim is None:
                    continue
                del records[victim]
            if key.startswith(
                "rollout/completion_admission_excluded_reward_"
            ) and key.endswith("_sum"):
                value = metrics.get(key)
                if (
                    isinstance(value, (int, float, np.number))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ):
                    increment: int | float = float(value)
                else:
                    logger.warning(
                        "[Controller] Ignoring malformed admission telemetry "
                        "%s=%r; expected a finite number",
                        key,
                        value,
                    )
                    continue
            else:
                increment = self._parse_non_negative_count(metrics, key)
            records[key] = records.get(key, 0) + increment
        if dropped:
            logger.warning(
                "Skipped %d admission metrics over the limits for step %d",
                dropped,
                training_step,
            )
        return True

    def _take_completion_admission_statistics(
        self, training_step: int
    ) -> Dict[str, int | float]:
        """Return admission metrics assigned to one training step."""

        return self.completion_admission_records.pop(training_step, {})

    def filter_outdated_rollouts(self, rollouts: List[Rollout]) -> List[Rollout]:
        """
        Filter out the outdated rollouts based on the current step.

        When NCCL payload transfer is active, discarded rollouts may hold
        GPU buffers on the rollout worker.  This method publishes explicit
        cleanup messages so the rollout worker releases them immediately
        instead of waiting for age-based cleanup.
        """
        if checkpoint_actor(self.config):
            return rollouts
        allowed_outdated_steps = self.config.train.train_policy.allowed_outdated_steps
        # None: allowed_outdated_steps = -1, nothing is filtered for staleness.
        staleness_limit = outdated_steps_limit(self.config.train.train_policy)
        filtered_rollouts = []
        accepted_staleness: List[int] = []
        discarded_staleness: List[int] = []
        rank_pending = None
        if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
            reserved_per_rank = (
                self.config.train.train_batch_per_replica
                if self._payload_lookahead
                else 0
            )
            rank_pending = [
                q.qsize() + reserved_per_rank for q in self.rollout_buffer_per_rank
            ]
        for idx, rollout in enumerate(rollouts):
            assert rollout.weight_version <= self.current_step, (
                f"Rollout weight version {rollout.weight_version} is greater than current step {self.current_step}"
            )
            # Adoption signal for weight-sync coalescing: the freshest weight
            # version any rollout has actually generated with confirms that
            # round was delivered + adopted (deadlock-free re-arm signal).
            if rollout.weight_version > self._weight_max_adopted_version:
                self._weight_max_adopted_version = rollout.weight_version
            # Estimate the step when this rollout will be used for training
            # This is estimated based on the current step, the number of pending rollouts,
            # and the number of rollouts before this rollout in the current batch.
            estimated_step = self.current_step + (
                idx + self.total_pending_rollouts()
            ) // (
                self.config.train.train_batch_per_replica
                * max(len(self.get_all_atoms_arrived_replicas()), 1)
            )
            if _dispatch_on_trainer_ready(self.config):
                # The next step takes every pending rollout, so queue depth
                # does not delay this one.
                estimated_step = self.current_step
            if rank_pending is not None:
                target = rollout.prompt_idx % len(rank_pending)
                estimated_step = (
                    self.current_step
                    + rank_pending[target] // self.config.train.train_batch_per_replica
                )
            staleness = estimated_step - rollout.weight_version
            if staleness_limit is None or staleness <= staleness_limit:
                filtered_rollouts.append(rollout)
                accepted_staleness.append(staleness)
                if rank_pending is not None:
                    rank_pending[target] += 1
            else:
                discarded_staleness.append(staleness)
                logger.debug(
                    f"[Controller] Filtered out outdated rollout with version {rollout.weight_version}, current step {self.current_step}, estimated step {estimated_step}, pending rollouts {self.total_pending_rollouts()}, preceeding rollouts in this batch {idx}, allowed_outdated_steps {allowed_outdated_steps}"
                )

        # Operator-facing weight-version staleness (see weight-sync coalescing
        # plan, Phase 1b): how outdated the *accepted* rollouts are vs the live
        # weight version, so the sync frequency can be tuned.  Stashed for the
        # train_ack report (`rollout/weight_staleness_*`) and logged inline with
        # the config knobs so the headroom vs allowed_outdated_steps is obvious.
        if accepted_staleness:
            p50 = int(np.percentile(accepted_staleness, 50))
            p99 = int(np.percentile(accepted_staleness, 99))
            smax = int(np.max(accepted_staleness))
            self._weight_staleness_recent = {
                "rollout/weight_staleness_p50": p50,
                "rollout/weight_staleness_p99": p99,
                "rollout/weight_staleness_max": smax,
            }
            logger.info(
                "[Controller] weight staleness: accepted p50=%d p99=%d max=%d, "
                "discarded=%d/%d (allowed_outdated_steps=%d, sync_weight_interval=%d)",
                p50,
                p99,
                smax,
                len(discarded_staleness),
                len(rollouts),
                allowed_outdated_steps,
                self.config.train.sync_weight_interval,
            )

        discarded_count = len(rollouts) - len(filtered_rollouts)

        # Update remaining samples number
        self.remain_samples_num -= discarded_count
        k = "outdated"
        self.filter_records[k] = self.filter_records.get(k, 0) + discarded_count

        if discarded_count > 0:
            self._settle_samples_on_the_fly(discarded_count, "filter_outdated")
            self._publish_payload_transport_cleanup(rollouts, filtered_rollouts)
        self._report_outdated_rollouts(
            "ingest", len(filtered_rollouts), discarded_count
        )

        return filtered_rollouts

    def _report_outdated_rollouts(self, stage: str, accepted: int, dropped: int):
        if self.application_callbacks.has("outdated_rollouts_filtered"):
            emit_controller_telemetry(
                self.application_callbacks,
                "outdated_rollouts_filtered",
                stage=stage,
                accepted=accepted,
                dropped=dropped,
            )

    def _maybe_arm_transport_cleanup(self, rollout: Rollout) -> None:
        """Arm cleanup tracking on first sight of a transport-prefixed rollout.

        Flip at the rollout-ingestion site (first *detection* of a completion
        carrying a registered transport prefix) rather than on the first
        published discard -- otherwise a run that never discards a stale
        rollout never arms even while NCCL traffic flows.  Cheap to call per
        rollout: short-circuits once armed, else one registry prefix match.
        """
        if self._nccl_cleanup_enabled:
            return
        completion = getattr(rollout, "completion", None)
        if PayloadTransportRegistry.active_for_completion(completion) is None:
            return
        self._nccl_cleanup_enabled = True
        logger.info(
            "[Controller] Detected payload-transport-prefixed rollouts; "
            "transport cleanup publishing is now active."
        )

    def _publish_payload_transport_cleanup(
        self,
        rollouts: List[Rollout],
        filtered: List[Rollout],
    ) -> None:
        """Delegate per-transport cleanup dispatch to the registry.

        The grouping/dispatch logic lives in
        :meth:`PayloadTransportRegistry.handle_discarded`.  This wrapper
        only resolves the controller's Redis client and, as a fallback
        to the ingestion-site detection in
        :meth:`_maybe_arm_transport_cleanup`, flips the
        ``_nccl_cleanup_enabled`` "first-detection" flag (used to
        debounce the "now active" log line so it appears at most once).

        Called by :meth:`filter_outdated_rollouts` whenever any rollout
        is discarded; ``handle_discarded`` itself is a cheap no-op when
        no payload-transport-prefixed rollouts are present, so calling
        it unconditionally is safe.
        """
        redis_client = self._resolve_cleanup_redis_client()
        # A discarded duplicate must not evict a producer buffer still needed
        # by the current command or an admitted, not-yet-fetched next batch.
        protected = list(self._payload_training_rollouts)
        if self._payload_lookahead is not None:
            protected.extend(self._payload_lookahead[2])
        published = PayloadTransportRegistry.handle_discarded(
            rollouts,
            [*filtered, *protected],
            config=self.config,
            redis_client=redis_client,
        )
        if published and not self._nccl_cleanup_enabled:
            self._nccl_cleanup_enabled = True
            logger.info(
                "[Controller] Detected payload-transport-prefixed rollouts; "
                "transport cleanup publishing is now active."
            )

    def _resolve_cleanup_redis_client(self) -> Any:
        """Return the controller's Redis client (or None) for cleanup."""
        redis_handler = getattr(self, "redis_handler", None)
        if redis_handler is None:
            return None
        if hasattr(redis_handler, "redis_clients") and redis_handler.redis_clients:
            return redis_handler.redis_clients[0]
        if hasattr(redis_handler, "redis_client"):
            return redis_handler.redis_client
        return None

    def sft_report_summary(
        self,
        train_step: int,
        total_steps: int,
        is_validation: bool = False,
        *,
        reports: List[Dict[str, Any]],
    ):
        try:
            report_data = {}
            report_data = aggregate_report_data(reports, report_data)
            report_data_str = ", ".join([f"{k}: {v}" for k, v in report_data.items()])
            logger.debug(
                f"[Controller] {'Validation' if is_validation else 'Train'} report data from total {self.config.train.train_batch_per_replica * len(self.get_all_atoms_arrived_replicas())} data batch: {report_data_str}"
            )
            if "wandb" in self.config.logging.logger and is_wandb_available():
                log_wandb(
                    data=report_data,
                    step=train_step,
                )
            if "console" in self.config.logging.logger:
                if is_validation:
                    logger.info(
                        f"[SFT] Validation Loss: {report_data['val/avg_loss']:.5f} at step {train_step}/{total_steps}, epoch {self.data_fetcher.epoch - 1}."
                    )
                else:
                    logger.info(
                        f"Step: {train_step}/{total_steps}, Loss: {report_data['train/loss_avg']:.5f}, Max Loss {report_data['train/loss_max']:.5f}, Grad norm: {report_data['optimizer/grad_norm']:.5f}, Iteration time: {report_data['train/iteration_time']:.2f}s."
                    )
            for custom_logger_fn in self.custom_logger_fns:
                # We add a separate try-except block to handle the error of custom logger function.
                # This is to avoid the error of custom logger function affecting the fundamental logging system.
                try:
                    custom_logger_fn(report_data, train_step)
                except Exception as e:
                    logger.warning(
                        f"[Controller] Error calling custom logger function: {e}"
                    )
        except Exception as e:
            import traceback

            logger.warning(
                f"[Controller] Warning reporting training results: {e}\n{traceback.format_exc()}"
            )

    @_serialize_policy_lifecycle
    def sft_train_ack(
        self,
        replica_name: str,
        report_data: Dict[str, Any],
        step: int,
        total_steps: int,
    ):
        if self.terminal_error is not None:
            raise self.terminal_error
        if self.sft_cohort is None:
            raise ValueError("SFT ACK arrived before mesh publication")
        if total_steps != self.training_horizon() or not 0 <= step <= total_steps:
            raise ValueError("SFT ACK does not match the published training schedule")
        if (
            replica_name not in self.sft_cohort
            or self.policy_replicas.get(replica_name)
            is not self.sft_cohort[replica_name]
        ):
            raise ValueError("SFT ACK is not from the original mesh participant")
        is_validation = "val/avg_loss" in report_data
        key = (is_validation, step)
        group = self.sft_ack_groups.get(key)
        if group is None:
            if step <= self._sft_retired_step[is_validation]:
                raise ValueError("SFT ACK belongs to an expired report group")
            while len(self.sft_ack_groups) >= _REPORT_DEDUP_WINDOW:
                oldest = next(iter(self.sft_ack_groups))
                if not self.sft_ack_groups[oldest].settled:
                    self._fail_sft_membership("too many unsettled SFT ACK groups")
                self.sft_ack_groups.popitem(last=False)
                phase, retired_step = oldest
                self._sft_retired_step[phase] = max(
                    self._sft_retired_step[phase], retired_step
                )
            group = TrainingDispatch(
                step,
                total_steps,
                frozenset(self.sft_cohort),
                0,
            )
            self.sft_ack_groups[key] = group
        if not group.acknowledge(replica_name, step, total_steps, report_data):
            return
        if not is_validation and step > self.current_step:
            # Validation ACKs can overwrite REDUCED while other training ACKs
            # for the same step are still in flight. Advance from the worker's
            # completed step, never from these transient status flags.
            self.current_step = step
            if self.config.validation.enable and (
                self.current_step % self.config.validation.freq == 0
                or self.current_step == self.total_steps
            ):
                self.data_fetcher.validation_activate_dataloader(self.current_step)
        # SFT workers advance autonomously. Transient validation/training flags
        # cannot represent several in-flight steps or determine their ACK sets.
        if group.complete:
            reports = group.settle()
            if not is_validation:
                self.remain_samples_num -= (
                    self.config.train.train_batch_per_replica * len(group.participants)
                )
            self.sft_report_summary(
                train_step=step,
                total_steps=total_steps,
                is_validation=is_validation,
                reports=reports,
            )

    @_serialize_policy_lifecycle
    def _report_teacher_update_skip(
        self, step, total_steps, admission_records, reports
    ):
        if not any(data.get("train/teacher_update_skipped") for data in reports):
            return False
        if not all(data.get("train/teacher_update_skipped") == 1 for data in reports):
            raise RuntimeError("Policy replicas reported inconsistent teacher outcomes")
        # A skipped update has no loss or optimizer statistics. Retire this
        # step's reports even with logging disabled or a failed logging sink;
        # otherwise they poison every subsequent healthy report aggregation.
        self.filter_records = {}
        report = self.train_report_data.setdefault(step, {})
        report.update(admission_records)
        report.update(
            {
                "train_step": step,
                "train/total_steps": total_steps,
                "train/teacher_update_skipped": 1,
            }
        )
        logger.warning(
            "[Controller] Step %s/%s skipped: teacher targets unavailable; "
            "optimizer and scheduler did not advance",
            step,
            total_steps,
        )
        try:
            if "wandb" in self.config.logging.logger:
                log_wandb(data=report, step=step)
        except Exception as error:
            logger.warning("[Controller] Could not report skipped update: %s", error)
        for callback in self.custom_logger_fns:
            try:
                callback(report, step)
            except Exception as error:
                logger.warning("[Controller] Skipped-update logger failed: %s", error)

        return True

    @_serialize_policy_lifecycle
    def train_ack(
        self,
        replica_name: str,
        step: int,
        total_steps: int,
        profile_finished: bool,
        report_data: Dict[str, Any],
        rollout_status_manager: "RolloutStatusManager",
        *,
        report_session_id: Optional[str] = None,
        src_global_rank: Optional[int] = None,
    ):
        if self.terminal_error is not None:
            raise self.terminal_error
        if replica_name not in self:
            raise Exception(f"Replica {replica_name} not found")
        if self.sft_cohort is not None:
            participant = self.sft_cohort.get(replica_name)
            if (
                participant is None
                or participant is not self[replica_name]
                or not report_session_id
                or not any(
                    atom.report_session_id == report_session_id
                    and atom.global_rank == src_global_rank
                    for atom in participant.atoms.values()
                )
            ):
                raise ValueError("SFT ACK is not from the original mesh participant")

        # Synthetic completion ACKs have their own persistent recipient set.
        # Record them before logging/reduction bookkeeping and before the
        # worker can unregister.  They are never real DataFetch evidence.
        if self.record_completion_ack(replica_name, step):
            self.set_status(replica_name, PolicyStatus.REDUCED)
            return

        if self.config.train.train_policy.type == "sft":
            # For SFT with multiple replicas, we handle train_ack differently
            return self.sft_train_ack(
                replica_name,
                report_data,
                step,
                total_steps,
            )

        dispatch = self.training_dispatches.get(step)
        if dispatch is None:
            raise ValueError("Training ACK has no matching dispatched step")
        if not dispatch.settled and (
            self.dispatched_rollouts_by_step.get(step) != dispatch.rollout_count
            or dispatch.rollout_count > self.samples_on_the_fly
        ):
            raise ValueError("Training ACK exceeds outstanding dispatch reservations")
        if not dispatch.acknowledge(replica_name, step, total_steps, report_data):
            return
        self.set_status(replica_name, PolicyStatus.REDUCED)
        if profile_finished:
            self[replica_name].sub_profiler_config.do_profile = False

        if dispatch.complete:
            reports = dispatch.settle()
            # Scaling exemptions last only through the next completed update,
            # not for the rest of this job after any historical departure.
            self.replica_scaling_log.clear()
            rollout_status_manager.replica_scaling_log.clear()
            # Admission metadata is step-scoped. Snapshot and clear it at the
            # step boundary even when logging is disabled or reporting fails.
            completion_admission_records = self._take_completion_admission_statistics(
                step
            )
            _sotf_before = self.samples_on_the_fly
            # Settle exactly the rollout count recorded for this real command.
            _dispatch_record = self.dispatched_rollouts_by_step.pop(step)
            self._payload_training_rollouts = ()
            if _dispatch_record != dispatch.rollout_count:
                raise RuntimeError("Training dispatch accounting changed after sealing")
            _train_decrement = dispatch.rollout_count
            self.samples_on_the_fly -= _train_decrement
            _log_samples_on_the_fly_mutation(
                "train_ack",
                _sotf_before,
                self.samples_on_the_fly,
                extra=(
                    f"step={step} replica={replica_name} "
                    f"recorded_dispatch={_train_decrement}"
                ),
            )
            assert self.samples_on_the_fly >= 0, (
                "samples_on_the_fly should not be negative"
            )
            if (
                getattr(self.config, "mode", None) != "colocated"
                and not self.config.validation.enable
                and (
                    _train_decrement > 0
                    # Without rollouts, such a step still updates the policy.
                    or _dispatch_on_trainer_ready(self.config)
                )
            ):
                self.record_real_datafetch_acked(step, total_steps)
            # All replicas have been reduced; decide whether to weight-sync.
            # See ``need_weight_sync`` for the end-of-data rationale (the
            # final-step sync is suppressed for non-validation runs because it
            # is never consumed and races rollout teardown).
            #
            need_sync_weight = self.should_weight_sync_after_train_ack(
                step, rollout_status_manager
            )

            if self.config.mode == "colocated":
                for data in reports:
                    self.update_dynamic_sampling_statistics(data)
            # Per-step reports/counters do not depend on optional logger success.
            filter_records, self.filter_records = self.filter_records, {}
            if self._report_teacher_update_skip(
                step, total_steps, completion_admission_records, reports
            ):
                reports = []
            # Sum and report data
            if self.config.logging.logger and not all([not data for data in reports]):
                try:
                    total_loss_avg = np.mean(
                        [data["train/loss_avg"] for data in reports]
                    )
                    total_loss_max = np.max(
                        [data["train/loss_max"] for data in reports]
                    )
                    total_learning_rate = reports[0]["train/learning_rate"]
                    total_iter_time_avg = np.mean(
                        [data["train/iteration_time"] for data in reports]
                    )
                    # KL loss
                    total_kl_loss_avg = np.mean(
                        [data.get("train/kl_loss_avg", 0) for data in reports]
                    )
                    total_kl_loss_max = np.max(
                        [data.get("train/kl_loss_max", 0) for data in reports]
                    )
                    total_grad_norm = np.mean(
                        [data.get("train/grad_norm", 0) for data in reports]
                    )
                    total_entropy = np.mean(
                        [data.get("train/entropy", 0) for data in reports]
                    )
                    total_effective_entropy = np.mean(
                        [data.get("train/effective_entropy", 0) for data in reports]
                    )
                    train_step = step
                    policy_report_data = {
                        "train/loss_avg": total_loss_avg,
                        "train/loss_max": total_loss_max,
                        "train/learning_rate": total_learning_rate,
                        "train/iteration_time": total_iter_time_avg,
                        "train/kl_loss_avg": total_kl_loss_avg,
                        "train/kl_loss_max": total_kl_loss_max,
                        "train/grad_norm": total_grad_norm,
                        "train/entropy": total_entropy,
                        "train/effective_entropy": total_effective_entropy,
                        "train/total_steps": total_steps,
                    }
                    policy_report_data = aggregate_report_data(
                        reports, policy_report_data
                    )
                    policy_report_data.update(completion_admission_records)
                    if len(filter_records) > 0:
                        total_samples_for_filtering = sum(
                            v for v in filter_records.values()
                        )
                        if total_samples_for_filtering > 0:
                            for k, v in filter_records.items():
                                policy_report_data.update(
                                    {
                                        f"rollout/{k}_ratio": v
                                        / total_samples_for_filtering
                                    }
                                )
                    # Operator-facing weight-version staleness + coalescing
                    # activity (see weight-sync coalescing plan, Phase 1b/2).
                    if self._weight_staleness_recent:
                        policy_report_data.update(self._weight_staleness_recent)
                    policy_report_data["rollout/weight_coalesced_skips"] = (
                        self._weight_coalesced_skips
                    )
                    self.train_report_data.setdefault(train_step, {}).update(
                        policy_report_data
                    )
                    report_data_str = ", ".join(
                        [
                            f"{k}: {v}"
                            for k, v in self.train_report_data[train_step].items()
                            if k not in ["rollout_images", "rollout_videos"]
                        ]
                    )
                    logger.info(
                        f"[Controller] Train report data from total {dispatch.rollout_count} rollouts: {report_data_str}"
                    )

                    if "wandb" in self.config.logging.logger and is_wandb_available():
                        # Convert multimodal data to wandb compatible format if needed
                        import wandb

                        for modality in ["rollout_images", "rollout_videos"]:
                            if modality in self.train_report_data[train_step]:
                                # We only support logging a list of images/videos for now, and the caption of each image/video is set as the prompt and reward of the rollout that generated this image/video.
                                def _caption(prompt: str, reward_val: Any) -> str:
                                    return (
                                        f"{prompt[:100]} | avg: {float(reward_val):.2f}"
                                    )

                                raw_data = self.train_report_data[train_step][modality]
                                if modality == "rollout_images":
                                    wandb_mm_data = [
                                        wandb.Image(
                                            mm_result_sample["path"],
                                            caption=_caption(
                                                mm_result_sample["prompt"],
                                                mm_result_sample["reward"],
                                            ),
                                        )
                                        for mm_result_sample in raw_data
                                    ]
                                else:
                                    wandb_mm_data = [
                                        wandb.Video(
                                            mm_result_sample["path"],
                                            caption=_caption(
                                                mm_result_sample["prompt"],
                                                mm_result_sample["reward"],
                                            ),
                                            format="mp4",
                                        )
                                        for mm_result_sample in raw_data
                                    ]
                                self.train_report_data[train_step][modality] = (
                                    wandb_mm_data
                                )
                        log_wandb(
                            data=self.train_report_data[train_step],
                            step=train_step,
                        )
                    if "console" in self.config.logging.logger:
                        step_report = self.train_report_data[train_step]
                        # A step dispatched on trainer readiness can carry no rollouts.
                        rollout_summary = (
                            f"Reward Mean: {step_report['train/reward_mean']:.4f}, Reward Std: {step_report['train/reward_std']:.4f}, Reward Max: {step_report['train/reward_max']:.4f}, Reward Min: {step_report['train/reward_min']:.4f}, Completion Length Mean: {step_report['rollout/completion_length_mean']:.2f}, Completion Length Max: {step_report['rollout/completion_length_max']:.2f}, "
                            if "train/reward_mean" in step_report
                            else "No rollouts, "
                        )
                        logger.info(
                            f"Step: {train_step}/{total_steps}, {rollout_summary}Average loss: {total_loss_avg:.5f}, Max loss: {total_loss_max:.5f}, Learning rate: {total_learning_rate:.5e}, Entropy: {total_entropy:.5f}, Effective Entropy: {total_effective_entropy:.5f}, Grad Norm: {total_grad_norm:.5f}, KL Loss Avg: {total_kl_loss_avg:.5f}, KL Loss Max: {total_kl_loss_max:.5f}, Iteration time: {total_iter_time_avg:.2f}s."
                        )
                        if len(filter_records) > 0:
                            logger.info(
                                f"Dynamic sampling rewards distribution so far: {filter_records}."
                            )
                    for custom_logger_fn in self.custom_logger_fns:
                        # We add a separate try-except block to handle the error of custom logger function.
                        # This is to avoid the error of custom logger function affecting the fundamental logging system.
                        try:
                            custom_logger_fn(
                                self.train_report_data[train_step], train_step
                            )
                        except Exception as e:
                            logger.warning(
                                f"[Controller] [Controller] Error calling custom logger function: {e}"
                            )
                except Exception as e:
                    import traceback

                    logger.warning(
                        f"[Controller] Warning reporting training results: {e}\n{traceback.format_exc()}"
                    )

            # All replicas have been reduced, trigger weight sync
            any_loaded_replica = None
            sorted_replicas = sorted(
                self.get_all_atoms_arrived_replicas(), key=lambda x: x.start_time
            )
            for replica in sorted_replicas:
                if any_loaded_replica is None:
                    any_loaded_replica = replica
                self.set_status(replica.name, PolicyStatus.READY)

            # P->R & R->R
            if need_sync_weight:
                # Weight-sync coalescing (depth-1 drop-to-latest): while a
                # previously issued round is still in flight to the rollouts
                # (last_staged > max_adopted), skip issuing redundant P2R+R2R
                # rounds -- every intermediate version is superseded on the
                # rollout before it is adopted.  Once the rollouts catch up, the
                # next tick issues at the latest step.
                tp = self.config.train.train_policy
                coalesce_enabled = (
                    self.config.train.coalesce_weight_sync
                    and getattr(tp, "allowed_outdated_steps", 0) != 0
                    and not getattr(tp, "on_policy", False)
                )
                forced = self._weight_sync_forced(step, self.total_steps)
                if should_coalesce_skip(
                    coalesce_enabled=coalesce_enabled,
                    forced=forced,
                    last_staged_step=self._weight_last_staged_step,
                    max_adopted_version=self._weight_max_adopted_version,
                ):
                    self._weight_coalesced_skips += 1
                    logger.info(
                        "[Controller] Coalesced weight-sync skip "
                        "(last_staged=%d, current=%d, max_adopted=%d, "
                        "total_skips=%d)",
                        self._weight_last_staged_step,
                        step,
                        self._weight_max_adopted_version,
                        self._weight_coalesced_skips,
                    )
                else:
                    self.trigger_weight_sync(
                        any_loaded_replica,
                        rollout_status_manager,
                        step,
                        self.total_steps,
                    )
            # Trigger/finalize only after every policy status is normalized;
            # otherwise a command published mid-ACK can be overwritten READY.
            if self.job_phase == JobPhase.DRAINING:
                self.finish_draining_phase(rollout_status_manager)
            else:
                self.try_trigger_data_fetch_and_training()
            if self.config.train.train_policy.on_policy:
                # Reset on-policy rollout completed flag for next step
                self.on_policy_rollout_completed = False

    def trigger_weight_sync(
        self,
        policy_replica: Replica,
        rollout_status_manager: "RolloutStatusManager",
        current_step: int,
        total_steps: int,
        *,
        force_validation: bool = False,
    ):
        if checkpoint_actor(self.config):
            return
        valid_rollout_replicas = self._weight_sync_rollout_targets(
            rollout_status_manager
        )
        any_loaded_rollout_replica = (
            valid_rollout_replicas[0] if valid_rollout_replicas else None
        )
        if any_loaded_rollout_replica is None:
            return
        validation_round_id = self.prepare_validation_round(
            current_step, total_steps, valid_rollout_replicas, force=force_validation
        )
        command.PolicyToRolloutUnicastCommand.trigger(
            src_replica=policy_replica,
            dst_replica=any_loaded_rollout_replica,
            src_replica_size=self.policy_atoms_in_replica,
            dst_replica_size=rollout_status_manager.rollout_atoms_in_replica,
            weight_step=current_step,
            total_steps=total_steps,
            redis_handler=self.redis_handler,
            do_weight_sync_check=self.take_weight_sync_check(),
        )

        command.RolloutToRolloutBroadcastCommand.trigger(
            src_replica=any_loaded_rollout_replica,
            dst_replicas=valid_rollout_replicas,
            weight_step=current_step,
            total_steps=total_steps,
            redis_handler=self.redis_handler,
            validation_round_id=validation_round_id,
        )

        # Weight-sync coalescing: record this as the latest staged round.  It
        # counts as "in flight" until the rollouts adopt it
        # (_weight_max_adopted_version catches up), gating the next round.
        self._weight_last_staged_step = current_step

    def _weight_sync_forced(self, step: int, total_steps: int) -> bool:
        """The one round that must never be coalesced away: a validation-trigger
        step, where the rollout needs that exact weight version to validate.

        Nothing else needs forcing -- the first sync issues naturally (the gate
        comparison is false while ``last_staged_step`` is -1), and the staleness
        ceiling is enforced independently by ``filter_outdated_rollouts``.
        """
        val = self.config.validation
        if getattr(val, "enable", False):
            freq = getattr(val, "freq", 0)
            if freq and step % freq == 0:
                return True
            if step == total_steps:
                return True
        return False

    def rollouts_enough_for_one_step(self) -> bool:
        """
        Check if the rollouts are enough.
        """
        if self._payload_lookahead is not None:
            return True
        if self.config.mode == "colocated":
            # Colocated mode always has enough rollouts since they are locally prepared.
            return True
        if _dispatch_on_trainer_ready(self.config):
            # The trainer keeps its own replay data, so a step needs no rollouts.
            return True

        if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
            if not self.rollout_buffer_per_rank:
                return False
            # In this dispatch mode, each rank has its own rollout buffer.
            return all(
                q.qsize() >= self.config.train.train_batch_per_replica
                for q in self.rollout_buffer_per_rank
            )

        return self.total_pending_rollouts() >= (
            self.config.train.train_batch_per_replica
            * len(self.get_all_atoms_arrived_replicas())
        )

    def _revalidate_rollouts_before_dispatch(self):
        """An admission-time queue estimate is not a use-time version fence.

        Cohort changes and uneven rank-local queues can postpone already
        accepted work. Recheck against the actual pre-update version before
        sealing a batch; do not predict future steps or change allowed lag.
        Called only when a complete batch could otherwise be dispatched.
        """
        policy = self.config.train.train_policy
        allowed = (
            outdated_steps_limit(policy)
            if hasattr(policy, "allowed_outdated_steps")
            else None
        )
        if self.config.mode == "colocated" or allowed is None:
            return
        queues = (
            self.rollout_buffer_per_rank
            if self.config.train.train_policy.data_dispatch_as_rank_in_mesh
            else [self.rollout_buffer]
        )
        original, accepted = [], []
        for queue in queues:
            for _ in range(queue.qsize()):
                rollout = queue.get_nowait()
                original.append(rollout)
                if self.current_step - rollout.weight_version <= allowed:
                    accepted.append(rollout)
                    queue.put(rollout)
        discarded = len(original) - len(accepted)
        if discarded:
            # Like admission-time staleness filtering, this spends the old
            # prompt budget rather than refilling an obsolete weight version.
            self._settle_samples_on_the_fly(discarded, "filter_outdated")
            self.remain_samples_num -= discarded
            self.filter_records["outdated"] = (
                self.filter_records.get("outdated", 0) + discarded
            )
            self._publish_payload_transport_cleanup(original, accepted)
        self._report_outdated_rollouts("dispatch", len(accepted), discarded)

    def check_checkpoint_saving(self, required_rollouts: int):
        # Decide whether to save checkpoint
        # First check if we need to save checkpoint based on epoch
        do_save = False
        if self.current_step == self.training_horizon():
            # Always save checkpoint at the last step
            do_save = True
        elif self.config.train.ckpt.save_freq_in_epoch > 0:
            # Checkpointing based on epoch if `save_freq_in_epoch` is set
            if (
                self.remain_samples_num + required_rollouts - 1
            ) // self.samples_per_epoch != (
                self.remain_samples_num - 1
            ) // self.samples_per_epoch:
                # New epoch begins and old epoch ends
                # So check the epoch number against save_freq_in_epoch for saving checkpoint
                epoch = (
                    self.config.train.epoch
                    - (self.remain_samples_num + required_rollouts - 1)
                    // self.samples_per_epoch
                )
                do_save = epoch % self.config.train.ckpt.save_freq_in_epoch == 0
                if do_save:
                    logger.info(
                        f"[Controller] Epoch {epoch} ends, triggering checkpoint saving at step {self.current_step}"
                    )
        else:
            # Checkpointing based on step if `save_freq_in_epoch` is not set
            do_save = (
                self.current_step % self.config.train.ckpt.save_freq == 0
                and self.current_step > 0
            )
        # Finally check if checkpointing is enabled
        # Only `do_save` when checkpointing is enabled
        return do_save and self.config.train.ckpt.enable_checkpoint

    @_serialize_policy_lifecycle
    @_terminal_dispatch_failure
    @_report_trainer_rollout_wait
    def try_trigger_data_fetch_and_training(self):
        if self.terminal_error is not None:
            raise self.terminal_error
        if self.stop_reason is not None and self._payload_lookahead is None:
            self._try_complete_requested_stop()
            return
        if self._try_complete_validated_terminal_step():
            return
        if self.dispatched_rollouts_by_step:
            # Live READY/REDUCED flags are not the sealed recipient set of
            # already-issued work, including in ordinary RUNNING mode.
            from cosmos_rl.policy.trainer.prefetch import prefetch_fallback_reason

            if prefetch_fallback_reason(self.config) is None:
                replicas = self.get_all_atoms_arrived_replicas()
                if self._payload_dispatch_members != self._payload_prefetch_members(
                    replicas
                ):
                    raise RuntimeError(
                        "Policy membership changed during payload admission"
                    )
                publications = []
                self._reserve_payload_lookahead(replicas, publications)
                if publications:
                    self.redis_handler.publish_plan(
                        PublicationPlan.create(publications)
                    )
            return
        # If the validation dataloader is activated, do not trigger data fetch and training
        if self.data_fetcher.activated_val_iter is not None:
            return

        arrived_replicas = self.get_all_atoms_arrived_replicas()
        # no replicas arrived, do nothing
        if len(arrived_replicas) == 0:
            return

        if self.training_finished():
            return

        training_horizon = self.training_horizon()

        all_ready_or_reduced = self.all_ready_or_reduced()
        self._waiting_for_rollouts = (
            all_ready_or_reduced and not self.rollouts_enough_for_one_step()
        )
        all_ready_or_reduced = all_ready_or_reduced and not self._waiting_for_rollouts

        if all_ready_or_reduced:
            if self._payload_lookahead is not None and (
                self._payload_lookahead[1]
                != self._payload_prefetch_members(arrived_replicas)
            ):
                raise RuntimeError("Policy membership changed with admitted lookahead")
            if self._payload_lookahead is None:
                self._revalidate_rollouts_before_dispatch()
            if not self.rollouts_enough_for_one_step():
                self._waiting_for_rollouts = True
                return
            items_counts = self._dispatch_counts(arrived_replicas)
            required_rollouts = sum(items_counts)
            rollouts_of_this_step: List[Rollout] = []
            publications = []
            # Decrease the consumed rollouts number.
            self.remain_samples_num -= required_rollouts

            # From controller's perspective, the training step is already increased
            self.current_step += 1

            # Record the count echoed by this real command's eventual ACK set.
            self.dispatched_rollouts_by_step[self.current_step] = required_rollouts

            if self.config.validation.enable and (
                self.current_step % self.config.validation.freq == 0
                or self.current_step == training_horizon
            ):
                self.data_fetcher.validation_activate_dataloader(self.current_step)

            # FIXME: (lms) will this dipatch style cause non-alignment with VeRL?
            # This dispatch style will cause rollouts from same prompt may be dispatched to different replicas.
            # Interleave-style data dispatch
            if self._payload_lookahead is not None:
                identity, _, rollouts_of_this_step = self._payload_lookahead
                self._payload_lookahead = None
                notifications, self._payload_notifications = (
                    self._payload_notifications,
                    {},
                )
            else:
                identity = None
                notifications = {}
            if identity is None and self.config.mode != "colocated":
                # Colocated mode no need real rollout dispatching since they are all local.
                for replica, rollout in self._take_dispatch_rows(
                    arrived_replicas, items_counts
                ):
                    publications.append(
                        (
                            replica.name + "_rollout",
                            "rollout",
                            msgpack.packb(rollout.model_dump()),
                        )
                    )
                    rollouts_of_this_step.append(rollout)

            # Decide whether to save checkpoint
            do_save = self.check_checkpoint_saving(required_rollouts)

            from cosmos_rl.policy.trainer.prefetch import prefetch_fallback_reason

            if prefetch_fallback_reason(self.config) is None:
                self._payload_training_rollouts = tuple(rollouts_of_this_step)

            for replica, items_count in zip(arrived_replicas, items_counts):
                fetch = command.DataFetchCommand.for_replica(
                    replica=replica,
                    items_count=items_count,
                    global_step=self.current_step,
                    total_steps=training_horizon,
                    # `remain_samples_num` is just for checkpointing the training progress
                    remain_samples_num=self.remain_samples_num,
                    # do_save from `check_checkpoint_saving` indicates whether the replica should save checkpoint after this training step
                    do_save=do_save,
                )
                fetch.prefetched_batch_id = identity
                fetch.payload_notification = notifications.get(replica.name)
                publications.append(
                    (replica.name + "_command", "command", fetch.pack())
                )
                self.set_status(replica.name, PolicyStatus.RUNNING)

            self._seal_training_dispatch(
                arrived_replicas, training_horizon, required_rollouts
            )
            self._payload_dispatch_members = self._payload_prefetch_members(
                arrived_replicas
            )
            # Publish the real command before its independent notification.
            # The background reader can then stage/fetch the future batch even
            # while the main command is executing. Late rollout arrival uses
            # this same reservation path without issuing another DataFetch.
            self._reserve_payload_lookahead(arrived_replicas, publications)
            # One immutable operation contains all payloads and commands. Redis
            # retries the same identity after a lost reply; ambiguous partial
            # publication poisons the handler instead of issuing another step.
            self.redis_handler.publish_plan(PublicationPlan.create(publications))

            # Report the reward, length, etc.
            # These properties are already ready to be reported before being trained
            if self.config.logging.logger and rollouts_of_this_step:
                rewards = []
                completion_lengths = []
                advantages = []
                filter_rewards = []
                for rollout in rollouts_of_this_step:
                    rewards.append(rollout.reward)
                    completion_length = (
                        (
                            len(rollout.completion_token_ids)
                            if self.config.train.train_policy.rollout_as_token_ids
                            else len(self.tokenizer.encode(rollout.completion))
                        )
                        if not self.config.train.non_text
                        else 1
                    )
                    advantages.extend([rollout.advantage] * completion_length)
                    filter_rewards.append(rollout.filter_reward)
                    completion_lengths.append(completion_length)
                report_data = {
                    "train/reward_mean": np.mean(rewards),
                    "train/reward_std": np.std(rewards),
                    "train/reward_max": np.max(rewards),
                    "train/reward_min": np.min(rewards),
                    "rollout/completion_length_mean": np.mean(completion_lengths),
                    "rollout/completion_length_std": np.std(completion_lengths),
                    "rollout/completion_length_max": np.max(completion_lengths),
                    "rollout/completion_length_min": np.min(completion_lengths),
                    "rollout/advantage_mean": np.mean(advantages),
                    "rollout/advantage_std": np.std(advantages),
                    "rollout/advantage_max": np.max(advantages),
                    "rollout/advantage_min": np.min(advantages),
                    "rollout/filter_reward_mean": np.mean(filter_rewards),
                    "rollout/filter_reward_std": np.std(filter_rewards),
                    "rollout/filter_reward_max": np.max(filter_rewards),
                    "rollout/filter_reward_min": np.min(filter_rewards),
                }

                report_data_list = [
                    rollout.report_metrics if rollout.report_metrics is not None else {}
                    for rollout in rollouts_of_this_step
                ]
                report_data = aggregate_report_data(
                    report_data_list, report_data, prefix="train/"
                )
                self.train_report_data[self.current_step] = report_data

    def validate_colocated_discard(self, count: int) -> TrainingDispatch:
        """Only the preparing dispatch can retire known terminal outcomes.

        The caller holds the controller lifecycle lock and fences the reporting
        source with its ordered HTTP receipt before changing either balance.
        """
        dispatch = self.training_dispatches.get(self.current_step)
        if (
            self.config.mode != "colocated"
            or type(count) is not int
            or count <= 0
            or dispatch is None
            or not dispatch.preparation_required
            or dispatch.settled
            or dispatch.preparation_decision != "wait"
            or self.dispatched_rollouts_by_step.get(self.current_step)
            != dispatch.rollout_count
            or dispatch.colocated_fetched_rollouts is None
            or count > dispatch.colocated_fetched_rollouts
            or count > self.samples_on_the_fly
        ):
            raise ValueError("Colocated discard exceeds preparing reservations")
        return dispatch

    def settle_colocated_discard(self, count: int) -> None:
        dispatch = self.validate_colocated_discard(count)
        self._settle_samples_on_the_fly(count, "colocated_discard")
        # Cancellation settles the remaining fetched balance, not the original
        # count whose terminal outcomes may already have been acknowledged.
        dispatch.colocated_fetched_rollouts -= count
        self.filter_records["rollout_failed"] = (
            self.filter_records.get("rollout_failed", 0) + count
        )

    def validate_colocated_queue_discard(self, count: int) -> TrainingDispatch | None:
        """Retire queued input, never an already-sealed optimizer reservation."""
        if (
            self.config.mode != "colocated"
            or type(count) is not int
            or count <= 0
            or count > self.samples_on_the_fly
        ):
            raise ValueError("Colocated queue discard exceeds outstanding reservations")
        dispatch = self.training_dispatches.get(self.current_step)
        if self.dispatched_rollouts_by_step:
            if (
                dispatch is None
                or dispatch.settled
                or not dispatch.preparation_required
                or set(self.dispatched_rollouts_by_step) != {self.current_step}
                or self.dispatched_rollouts_by_step[self.current_step]
                != dispatch.rollout_count
            ):
                raise ValueError("Cannot discard an uncertain colocated queue")
            if dispatch.preparation_decision == "wait":
                if count > dispatch.colocated_carried_rollouts:
                    raise ValueError("Colocated queue discard exceeds carried input")
                return dispatch
            if (
                dispatch.preparation_decision != "train"
                or count > self.samples_on_the_fly - dispatch.rollout_count
            ):
                raise ValueError("Colocated queue discard overlaps a prepared batch")
        elif not (self.training_finished() or self.rollout_admission_closed()):
            raise ValueError(
                "Colocated queue discard has no preparing or terminal owner"
            )
        return None

    def settle_colocated_queue_discard(self, count: int) -> None:
        dispatch = self.validate_colocated_queue_discard(count)
        self._settle_samples_on_the_fly(count, "colocated_queue_discard")
        if dispatch is not None:
            # Cancellation must not release a stale queue entry twice.
            dispatch.colocated_carried_rollouts -= count
        self.filter_records["rollout_failed"] = (
            self.filter_records.get("rollout_failed", 0) + count
        )

    @_serialize_policy_lifecycle
    def colocated_preparation(
        self, replica_name, step, total_steps, ready, report_session_id, src_global_rank
    ):
        """Agree execution or cancel an unstarted colocated dispatch, never an update."""
        if self.terminal_error is not None:
            raise self.terminal_error
        if self.config.mode != "colocated":
            raise ValueError("Preparation is only supported in colocated mode")
        dispatch = self.training_dispatches.get(step)
        replica = self.policy_replicas.get(replica_name)
        if (
            dispatch is None
            or replica is None
            or not any(
                atom.global_rank == src_global_rank == 0
                and atom.report_session_id == report_session_id
                for atom in replica.atoms.values()
            )
        ):
            raise ValueError(
                "Preparation is not from a registered dispatch participant"
            )
        decision = dispatch.prepare(replica_name, step, total_steps, ready)
        if decision == "wait" or dispatch.settled or dispatch.reports:
            return decision
        # Colocated prompts are fetched after dispatch. Bind their reservation
        # only once every replica has prepared, before training or cancellation.
        count = (
            self.config.train.train_batch_per_replica * len(dispatch.participants)
            if decision == "train"
            else dispatch.colocated_carried_rollouts
            + (dispatch.colocated_fetched_rollouts or 0)
        )
        if (
            self.current_step != step
            or set(self.dispatched_rollouts_by_step) != {step}
            or self.dispatched_rollouts_by_step[step] != dispatch.rollout_count
            or self.samples_on_the_fly < count
        ):
            raise RuntimeError("Cannot bind an uncertain colocated reservation")
        dispatch.rollout_count = count
        self.dispatched_rollouts_by_step[step] = count
        if decision == "stop":
            self._cancel_colocated_preparation(dispatch)
        return decision

    @_terminal_dispatch_failure
    def _cancel_colocated_preparation(self, dispatch):
        step = dispatch.step
        if (
            not self.policy_init_done
            or self.current_step != step
            or set(self.dispatched_rollouts_by_step) != {step}
            or self.dispatched_rollouts_by_step[step] != dispatch.rollout_count
            or self.samples_on_the_fly < dispatch.rollout_count
            or (
                self.validation_round is not None and not self.validation_round.complete
            )
            or (
                self.data_fetcher.activated_val_iter is not None
                and self.data_fetcher.activated_val_step != step
            )
        ):
            raise RuntimeError("Cannot cancel an uncertain colocated dispatch")
        # No participant has permission to train until all preparation reports
        # say ready. Restore pre-dispatch progress, not synthetic successful ACKs.
        self.dispatched_rollouts_by_step.pop(step)
        # The initial local dispatch consumes progress but reserves zero remote
        # rollouts. Progress debit and transport reservation are not identical.
        self.remain_samples_num += self.config.train.train_batch_per_replica * len(
            dispatch.participants
        )
        self.samples_on_the_fly -= dispatch.rollout_count
        self.current_step = step - 1
        dispatch.cancelled = dispatch.settled = True
        # Validation for this update was scheduled at dispatch but its weights
        # were never produced or published. Do not leave a phantom drain waiter.
        if self.data_fetcher.activated_val_iter is not None:
            self.data_fetcher.clear_validation_status()
        self.train_report_data.pop(step, None)
        for participant in dispatch.participants:
            self.set_status(participant, PolicyStatus.REDUCED)
        self.request_stop(
            "colocated dataset exhausted before a complete training batch"
        )
        self._try_complete_requested_stop()

    @staticmethod
    def _payload_prefetch_members(replicas):
        return tuple(
            sorted(
                (
                    replica.name,
                    tuple(
                        sorted(
                            (atom.global_rank, atom.report_session_id)
                            for atom in getattr(replica, "atoms", {}).values()
                        )
                    ),
                )
                for replica in replicas
            )
        )

    def _dispatch_counts(self, replicas):
        """Return the rollouts each of ``replicas`` receives this step.

        Fixed dispatch gives every replica ``train_batch_per_replica``. With
        ``dispatch_on_trainer_ready`` the step takes every pending rollout,
        possibly none: rollouts go out in rounds of one per data rank of a
        replica, each round to the replica with the fewest rollouts per data
        rank so far. Rollouts too few for any replica's round stay queued for
        the next step.
        """
        if not _dispatch_on_trainer_ready(self.config):
            return [self.config.train.train_batch_per_replica] * len(replicas)
        dp_sizes = [replica.data_rank_count() for replica in replicas]
        counts = [0] * len(replicas)
        pending = self.total_pending_rollouts()
        while True:
            fitting = [i for i, dp_size in enumerate(dp_sizes) if dp_size <= pending]
            if not fitting:
                return counts
            index = min(fitting, key=lambda i: (counts[i] / dp_sizes[i], i))
            counts[index] += dp_sizes[index]
            pending -= dp_sizes[index]

    def _take_dispatch_rows(self, replicas, counts):
        """Pop one training step of rollouts as ``(replica, rollout)`` rows.

        ``counts`` holds each replica's rollout count, from ``_dispatch_counts``.
        Rows interleave replicas, so the ``k``-th row of a replica is its
        ``k``-th published rollout and the policy worker hands it to data rank
        ``k % dp_size``. The real dispatch and the payload lookahead both use
        this one selection, so counts and accounting do not depend on the path.
        """
        if self.config.train.train_policy.data_dispatch_as_rank_in_mesh:
            rows = []
            for index, (replica, count) in enumerate(
                sorted(zip(replicas, counts), key=lambda pair: pair[0].start_time)
            ):
                queue = self.rollout_buffer_per_rank[index]
                items = sorted(
                    (queue.get_nowait() for _ in range(queue.qsize())),
                    key=lambda r: r.prompt_idx,
                )
                for item in items[count:]:
                    queue.put_nowait(item)
                rows.extend((replica, rollout) for rollout in items[:count])
            return rows
        replicas = list(replicas)
        taken = [self.rollout_buffer.get_nowait() for _ in range(sum(counts))]
        key = getattr(self.config.train.train_policy, "dispatch_balance_key", None)
        if key is None:
            streams = [[] for _ in replicas]
            arrivals = iter(taken)
            for position in range(max(counts, default=0)):
                for index, count in enumerate(counts):
                    if position < count:
                        streams[index].append(next(arrivals))
        else:
            streams = self._balance_dispatch_streams(replicas, taken, counts, key)
        return [
            (replica, streams[index][position])
            for position in range(max(counts, default=0))
            for index, replica in enumerate(replicas)
            if position < counts[index]
        ]

    def _balance_dispatch_streams(self, replicas, rollouts, counts, key):
        """Order ``rollouts`` into per-replica streams with even per-rank weight.

        Every ``(replica, data rank)`` slot receives exactly ``count // dp_size``
        rollouts of its replica's ``count``. Heavier rollouts are placed first,
        each on the slot with the smallest weight sum that still has room; equal
        weights keep arrival order.
        """
        slots = []  # (replica index, data rank, dp size)
        for index, (replica, count) in enumerate(zip(replicas, counts)):
            dp_size = replica.data_rank_count()
            if count % dp_size:
                raise ValueError(
                    f"The dispatch count ({count}) must be divisible by the "
                    f"data-parallel size ({dp_size}) of replica {replica.name}"
                )
            slots.extend((index, rank, dp_size) for rank in range(dp_size))
        assigned = {slot: [] for slot in slots}
        # Min-heap of (weight sum, slot order) over slots with room; a full
        # slot is not pushed back. Ties go to the earlier slot.
        heap = [
            (0.0, order)
            for order, slot in enumerate(slots)
            if counts[slot[0]] // slot[2] > 0
        ]
        weights = [self._dispatch_weight(rollout, key) for rollout in rollouts]
        for i in sorted(range(len(rollouts)), key=lambda i: (-weights[i], i)):
            load, order = heapq.heappop(heap)
            slot = slots[order]
            assigned[slot].append(rollouts[i])
            if len(assigned[slot]) < counts[slot[0]] // slot[2]:
                heapq.heappush(heap, (load + weights[i], order))
        streams = [[None] * count for count in counts]
        for (index, rank, dp_size), rollouts_of_slot in assigned.items():
            for turn, rollout in enumerate(rollouts_of_slot):
                streams[index][rank + turn * dp_size] = rollout
        return streams

    def _dispatch_weight(self, rollout, key):
        value = (rollout.extra_info or {}).get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value >= 0
        ):
            return float(value)
        if not self._dispatch_balance_warned:
            self._dispatch_balance_warned = True
            logger.warning(
                f"[Controller] Rollout with prompt_idx={rollout.prompt_idx} has no "
                f"non-negative numeric extra_info[{key!r}]; such rollouts count as "
                "weight 0 for dispatch balancing (logged once)"
            )
        return 0.0

    def _reserve_payload_lookahead(self, replicas, publications):
        from cosmos_rl.policy.trainer.prefetch import prefetch_fallback_reason

        if prefetch_fallback_reason(self.config) is not None:
            return None
        step, horizon = self.current_step, self.training_horizon()
        if (
            self.stop_reason is not None
            or self._payload_lookahead is not None
            or step >= horizon
            or self.data_fetcher.activated_val_iter is not None
        ):
            return None
        # The next update's pre-update version is K, not K-1. Preserve lag.
        self._revalidate_rollouts_before_dispatch()
        if not self.rollouts_enough_for_one_step():
            return None
        rows = self._take_dispatch_rows(replicas, self._dispatch_counts(replicas))
        identity = uuid.uuid4().hex
        self._payload_lookahead = (
            identity,
            self._payload_prefetch_members(replicas),
            [rollout for _, rollout in rows],
        )
        # Complete per-replica metadata lets each pure-DP worker select its own
        # shard without a training collective in the notification thread.
        self._payload_notifications = {}
        for replica in replicas:
            notification = command.PayloadPrefetchCommand(
                replica.name,
                identity,
                step + 1,
                self._payload_lookahead[1],
                [
                    rollout.model_dump()
                    for recipient, rollout in rows
                    if recipient is replica
                ],
            )
            self._payload_notifications[replica.name] = notification._serialize()
            publications.append(
                (replica.name + "_command", "command", notification.pack())
            )
        return identity

    def _seal_training_dispatch(self, replicas, total_steps, rollout_count):
        if self.current_step in self.training_dispatches:
            raise ValueError("Training step already has a sealed dispatch")
        self.training_dispatches[self.current_step] = TrainingDispatch(
            self.current_step,
            total_steps,
            frozenset(replica.name for replica in replicas),
            rollout_count,
            preparation_required=self.config.mode == "colocated",
            colocated_carried_rollouts=self.samples_on_the_fly
            if self.config.mode == "colocated"
            else 0,
        )
        while len(self.training_dispatches) > _REPORT_DEDUP_WINDOW:
            oldest = next(iter(self.training_dispatches))
            if not self.training_dispatches[oldest].settled:
                raise RuntimeError("Too many unsettled training dispatches")
            self.training_dispatches.popitem(last=False)


class RolloutStatusManager:
    """
    A class to manage the status of rollout replicas.
    """

    rollout_replicas: Dict[str, Replica]
    rollout_init_done: bool
    replica_scaling_log: List[ReplicaScalingLog]

    def __init__(self):
        self.rollout_replicas = {}
        self.rollout_init_done = False
        self.replica_scaling_log = []
        self._ended_reporters: Dict[str, set[int]] = {}
        self._command_participant_ended_replicas: set[str] = set()

    def setup(
        self,
        config: Config,
        redis_handler: RedisStreamHandler,
        policy_status_manager: PolicyStatusManager,
        data_fetcher: ControllerDataFetcher,
    ):
        self.redis_handler = redis_handler
        self.config = config
        # Rollout status manager has to access some information throug policy status manager.
        self.policy_status_manager = policy_status_manager
        # Data fetcher is needed to set global mesh size when rebuilding mesh for replica specific dispatch.
        self.data_fetcher = data_fetcher
        """
        Maintain the life status of the policy and rollout replicas.
        """
        return len(self.rollout_replicas)

    def n_atoms_per_replica(self) -> int:
        """
        Get the number of GPUs per replica.
        """
        if len(self.rollout_replicas) == 0:
            return 0
        return next(iter(self.rollout_replicas.values())).n_atoms_per_replica()

    def __len__(self) -> int:
        """
        Get the number of rollout replicas.
        """
        return len(self.rollout_replicas)

    def __iter__(self) -> Iterator[Replica]:
        """
        Iterate over the policy replicas.
        """
        for replica in sorted(self.rollout_replicas.values(), key=lambda x: x.name):
            yield replica

    def __contains__(self, replica_name: str) -> bool:
        """
        Check if the replica is in the status manager.
        """
        return replica_name in self.rollout_replicas

    def __getitem__(self, replica_name: str) -> Replica:
        """
        Get the replica from the status manager.
        """
        return self.rollout_replicas.get(replica_name)

    def maintain_life_status(self, policy_status_manager: PolicyStatusManager):
        """
        Maintain the life status of the rollout.
        """
        now = time.time()
        dead_replicas = set()
        for replica in self:
            if now - replica.status.heartbeat_timestamp > COSMOS_HEARTBEAT_TIMEOUT:
                logger.warning(f"[Controller] Rollout {replica.name} is dead")
                dead_replicas.add(replica.name)
        for replica_name in dead_replicas:
            self.unregister(replica_name, policy_status_manager=policy_status_manager)

    def heartbeat(self, replica_name: str):
        timestamp: int = int(time.time())
        if replica_name not in self:
            logger.warning(
                f"[Controller] Replica {replica_name} not found in both policy and rollout."
            )
            return
        self[replica_name].status.heartbeat_timestamp = timestamp

    ############################################################
    # utility functions
    ############################################################
    def get_all_atoms_arrived_replicas(self) -> List[Replica]:
        """
        Get all the replicas that have all atoms arrived.
        """
        return [
            replica
            for replica in self.rollout_replicas.values()
            if replica.all_atoms_arrived
        ]

    def unregister(self, replica_name: str, policy_status_manager: PolicyStatusManager):
        """
        Unregister the replica from the status manager.
        """
        assert replica_name in self, (
            f"Replica {replica_name} not found in policy status manager"
        )

        replica = self.rollout_replicas.pop(replica_name)
        self.release_producer_reservations(replica, policy_status_manager)
        self._ended_reporters.pop(replica_name, None)
        self._command_participant_ended_replicas.discard(replica_name)
        self.replica_scaling_log.append(ReplicaScalingLog.down(replica))
        if policy_status_manager.training_finished():
            # This policy replica is normally finished
            # Do not trigger rebuild mesh since everything is gonna be finished shortly
            logger.info(f"[Controller] Replica {replica_name} is stopping.")
            return

        # Workers that promise to remain in their command loop until STOP are
        # safe mesh members. Legacy rankless-ended workers make no such
        # guarantee and must remain excluded.
        safe_survivors = [
            survivor
            for survivor in self.get_all_atoms_arrived_replicas()
            if not survivor.status.ended
            or survivor.name in self._command_participant_ended_replicas
        ]
        if replica.in_mesh and safe_survivors:
            # A one-member rebuild is still required: async R2R must replace
            # the departed replica's communicator before version bookkeeping.
            self.trigger_rebuild_mesh(safe_survivors)
        elif replica.in_mesh:
            logger.info(
                "[Controller] Replica %s unregistering with no safe rollout "
                "mesh survivors; skipping rebuild.",
                replica_name,
            )

        # Removing the last still-generating member can close the input set
        # just like its final HTTP checkout. Re-evaluate only after publishing
        # the survivor mesh; drain must still wait for every issued update's
        # ACKs and retain the original checkpoint horizon. This does not settle
        # accepted work owned by training or recover its remote payloads.
        if self.all_rollouts_ended():
            policy_status_manager.on_rollout_is_end(self)

    @staticmethod
    def release_producer_reservations(replica, policy_status_manager):
        """Retire only unreported slots, never buffered/dispatched payloads."""
        ledger = replica.producer_reservations
        try:
            rank_counts = ledger.outstanding_rank_counts()
            counts = ledger.retire()
            if rank_counts:
                for (version, rank), count in rank_counts.items():
                    policy_status_manager.settle_discarded_samples(
                        source_replica=replica.name,
                        report_id=f"producer-retired:{ledger.incarnation}:{version}:{rank}",
                        count=count,
                        weight_version=version,
                        policy_rank=rank,
                    )
                    counts[version] -= count
            for version, count in counts.items():
                policy_status_manager.settle_discarded_samples(
                    source_replica=replica.name,
                    report_id=f"producer-retired:{ledger.incarnation}:{version}",
                    count=count,
                    weight_version=version,
                )
        except BaseException as error:
            policy_status_manager.terminal_error = error
            raise

    def register(
        self,
        atom: Atom,
        config: Config,
        policy_status_manager: PolicyStatusManager,
        **kwargs,
    ):
        """
        Register the atom to the status manager.
        """
        replica = self[atom.replica_name]
        if replica is None:
            replica = Replica(atom.replica_name, Role.ROLLOUT, [atom])
            self.rollout_replicas[atom.replica_name] = replica
        else:
            if not replica.arrive(atom):
                return replica
        atom.bind_replica(replica)

        # post register hook
        if not self.rollout_init_done:
            if len(self.rollout_replicas) > config.rollout.parallelism.n_init_replicas:
                config.rollout.parallelism.n_init_replicas = len(self.rollout_replicas)
                logger.info(
                    f"[Controller] Update rollout n_init_replicas to {config.rollout.parallelism.n_init_replicas} replicas"
                )

        # Check if all atoms of the replica have arrived
        if replica.all_atoms_arrived:
            if replica.start_time == -1:
                replica.start_time = int(time.time())
            logger.info(
                f"[Controller] All atoms of {Role.ROLLOUT} Replica {replica.name} has been set."
            )
            # Check total valid rollout replicas
            valid_replicas = []
            if not hasattr(self, "rollout_atoms_in_replica"):
                self.rollout_atoms_in_replica = int(math.prod(atom.group_size))
            for replica in self.rollout_replicas.values():
                if replica.all_atoms_arrived:
                    valid_replicas.append(replica)
            self.post_register_hook(
                valid_replicas,
                atom.replica,
                config,
                policy_status_manager,
            )
        return replica

    @staticmethod
    def _expected_reporting_ranks(replica: Replica) -> set[int]:
        return {
            atom.global_rank
            for atom in replica.atoms.values()
            if (
                atom.rollout_reporter
                if atom.rollout_reporter is not None
                else atom.tp_rank() == 0
                and atom.pp_rank() == atom.group_size[MESH_NAMES.index("pp")] - 1
            )
        }

    def get_safe_weight_sync_replicas(
        self, *, validation_enabled: bool
    ) -> List[Replica]:
        """Return an R2R recipient set that matches a valid communicator."""
        replicas = sorted(
            self.get_all_atoms_arrived_replicas(), key=lambda item: item.start_time
        )
        if validation_enabled:
            return replicas
        if any(
            replica.status.ended
            and replica.name not in self._command_participant_ended_replicas
            for replica in replicas
        ):
            # A rankless legacy checkout does not promise to keep consuming
            # commands. Publishing to it or to a subset of its communicator
            # can deadlock, so wait for unregister/rebuild.
            return []
        # Command-participating ended workers remain available through STOP.
        # Keep the complete registered topology; an R2R subset would use a
        # stale all-replica communicator.
        return replicas

    def rollout_end(
        self,
        replica_name: str,
        src_global_rank: Optional[int] = None,
        stays_command_participant: bool = False,
    ) -> bool:
        """
        Record a local reporter checkout and return a whole-replica transition.

        Rankless requests retain the legacy whole-replica meaning. They may
        explicitly promise to remain command participants through STOP.
        """
        replica = self[replica_name]
        if replica is None:
            logger.warning(
                f"[Controller] Rollout {replica_name} not found in RolloutStatusManager"
            )
            return False
        if replica.status.ended:
            return False
        if src_global_rank is None:
            if stays_command_participant:
                self._command_participant_ended_replicas.add(replica_name)
            else:
                self._command_participant_ended_replicas.discard(replica_name)
            replica.status.ended = True
            return True

        expected = self._expected_reporting_ranks(replica)
        if src_global_rank not in expected:
            logger.warning(
                "[Controller] Ignoring rollout end from unexpected rank %s "
                "for %s; expected one of %s",
                src_global_rank,
                replica_name,
                sorted(expected),
            )
            return False
        reporters = self._ended_reporters.setdefault(replica_name, set())
        reporters.add(src_global_rank)
        if expected and expected.issubset(reporters):
            self._command_participant_ended_replicas.add(replica_name)
            replica.status.ended = True
            return True
        return False

    def all_rollouts_ended(self) -> bool:
        """
        Check if all rollouts have ended.
        """
        return len(self.rollout_replicas) > 0 and all(
            [replica.status.ended for replica in self.rollout_replicas.values()]
        )

    def _rollout_mesh_is_used(self) -> bool:
        """Whether the mesh this rebuild creates can ever carry a broadcast.

        The rollout mesh communicator has exactly one consumer,
        ``RolloutToRolloutBroadcastCommand``, whose source must be a rollout
        replica that received weights from a policy replica. With no policy
        replicas -- none configured and none registered -- no weight update is
        ever produced, so every mesh built is unused.

        That is not merely wasteful. ``ncclCommInitRank`` is a collective over
        a fixed membership snapshot and the rebuild is triggered BY membership
        changing, so a member departing before it reaches its own call blocks
        every survivor. Not building a communicator the job cannot use removes
        that exposure rather than narrowing it.

        Deciding this HERE, rather than in each worker, is what makes it safe.
        The configured count is mutated in place as policy replicas register
        (see ``register`` below), and workers read the config independently at
        startup, so the same predicate evaluated per-worker can disagree --
        and a collective that only some ranks enter is the hang being avoided.
        One decision per rebuild, carried on the command, cannot diverge.

        The configured count alone is sufficient, and deliberately so. It is
        monotone non-decreasing -- ``register`` below raises it to the live
        replica count and nothing ever lowers it -- and that raise happens
        inside the same call that inserts the replica. So a registered policy
        replica with a configured count of zero cannot occur, and consulting
        the live count as well would only add a branch nothing can reach.

        The practical consequence is worth stating plainly: once any policy
        replica has ever registered this is permanently True, so the skip only
        ever applies to a job configured with no policy replicas at all.
        """
        return (
            self.config.policy.parallelism.n_init_replicas > 0
            and not checkpoint_actor(self.config)
        )

    def trigger_rebuild_mesh(
        self,
        valid_replicas: List[Replica],
    ):
        sorted_valid_replicas = sorted(valid_replicas, key=lambda x: x.start_time)
        command.BuildMeshCommand.trigger(
            sorted_valid_replicas,
            redis_handler=self.redis_handler,
            mesh_is_used=self._rollout_mesh_is_used(),
        )
        self.data_fetcher.set_rollout_global_mesh_size(len(sorted_valid_replicas))

    def post_register_hook(
        self,
        valid_replicas: List[Replica],
        target_replica: Replica,
        config: Config,
        policy_status_manager: PolicyStatusManager,
    ):
        assert target_replica in valid_replicas
        any_loaded_policy_replica = None
        sorted_valid_policy_replicas = sorted(
            [r for r in policy_status_manager], key=lambda x: x.start_time
        )
        for replica in sorted_valid_policy_replicas:
            if replica.weights_loaded_in_view_of_command:
                # We will select the first replica that has weights loaded in view of command
                # to broadcast weights
                any_loaded_policy_replica = replica
                break

        # Queue the mesh build before any transfer: a worker executes its commands
        # in order, and a P2R queued ahead of BuildMesh would hold the receiver in
        # the transfer while the other workers wait in the mesh collective.
        cohort_completed_now = (
            not self.rollout_init_done
            and len(valid_replicas) == config.rollout.parallelism.n_init_replicas
        )
        if cohort_completed_now:
            self.rollout_init_done = True
            self.trigger_rebuild_mesh(valid_replicas)
        elif not self.rollout_init_done:
            assert len(valid_replicas) < config.rollout.parallelism.n_init_replicas
            logger.info(
                f"Waiting for {config.rollout.parallelism.n_init_replicas - len(valid_replicas)} more replicas to arrive"
            )
        else:
            # Dynamic mesh building, no matter what the length of valid_replicas is,
            # we will always trigger mesh building if there are more than one rollout replicas
            self.trigger_rebuild_mesh(valid_replicas)

        # First P->R Unicast if the policy is ready and all rollout replicas are not ready.
        # With several policy replicas, wait until the policy cohort is complete:
        # PolicyStatusManager.post_register_hook issues the first transfer right
        # after the policy-to-policy broadcast, so the loaded replica never blocks
        # on rollout readiness while its peers wait in the broadcast collective.
        # Before the rollout cohort is complete there is no BuildMesh yet, so a
        # transfer to an early rollout would again run ahead of its mesh build;
        # the last rollout registration (above) or trigger_initial_p2r issues it.
        # Count only complete policy replicas: a replica with atoms still
        # missing has not joined the policy-to-policy broadcast yet.
        policy_cohort_ready = getattr(
            policy_status_manager, "policy_init_done", True
        ) or len(policy_status_manager.get_all_atoms_arrived_replicas()) >= (
            config.policy.parallelism.n_init_replicas
        )
        if (
            self.rollout_init_done
            and policy_cohort_ready
            and all(
                [
                    not replica.weights_loaded_in_view_of_command
                    for replica in valid_replicas
                ]
            )
            and any_loaded_policy_replica is not None
            and not checkpoint_actor(config)
        ):
            command.PolicyToRolloutUnicastCommand.trigger(
                src_replica=any_loaded_policy_replica,
                dst_replica=target_replica,
                src_replica_size=policy_status_manager.policy_atoms_in_replica,
                dst_replica_size=self.rollout_atoms_in_replica,
                weight_step=policy_status_manager.current_step,
                total_steps=policy_status_manager.total_steps,
                redis_handler=self.redis_handler,
                do_weight_sync_check=policy_status_manager.take_weight_sync_check(),
            )
            logger.info(
                f"[Controller] Trigger PolicyToRolloutUnicastCommand to {target_replica.name} via Rollout registration"
            )
        else:
            logger.info(
                "[Controller] No valid policy replicas found in Rollout registration or some rollout already get weight from policy, skip PolicyToRolloutUnicastCommand"
            )

        if cohort_completed_now:
            # ONLY ONCE PER LIFE CYCLE
            # Trigger RolloutToRolloutBroadcastCommand only once after all initial rollout replicas are loaded
            any_loaded_rollout_replica = None
            sorted_valid_replicas = sorted(valid_replicas, key=lambda x: x.start_time)
            for replica in sorted_valid_replicas:
                if (
                    replica.weights_loaded_in_view_of_command
                    and replica in valid_replicas
                ):
                    # We will select the first replica that has weights loaded in view of command
                    # to broadcast weights
                    any_loaded_rollout_replica = replica
                    break
            if any_loaded_rollout_replica is not None and not checkpoint_actor(config):
                command.RolloutToRolloutBroadcastCommand.trigger(
                    src_replica=any_loaded_rollout_replica,
                    dst_replicas=valid_replicas,
                    weight_step=self.policy_status_manager.current_step,  # we must pass the current step to rollout replicas to track the weight version even in resume ckpt.
                    total_steps=None,
                    redis_handler=self.redis_handler,
                    validation_round_id=policy_status_manager.prepare_validation_round(
                        policy_status_manager.current_step, None, valid_replicas
                    ),
                )
