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

"""Async weight synchronization for disaggregated rollout workers.

This module implements an opt-in asynchronous weight sync path where P2R
(policy-to-rollout) and R2R (rollout-to-rollout) weight transfers execute
on a dedicated background thread with its own CUDA stream.  Weights are
written into a *buffer model* (a parameter-only clone) and copied to the
live model at explicit sync points -- either before each
``rollout_generation()`` call or before each policy inference call.

Architecture
------------

::

    Main thread                    WeightSyncThread
    ───────────                    ────────────────
    rollout_generation()           ← P2R/R2R commands from controller
      └─ sync_buffer_to_live()        └─ execute on weight_sync_stream
           copy buffer → live              write into buffer_state_dict
           (on inference_stream)           record CUDA event
                                           bump _buffer_version

Enabling
--------
Set ``[rollout].async_r2r_sync`` to ``"generation"`` or ``"inference"``
in the experiment config.  Default is ``"disabled"`` (synchronous path).

- ``generation``: sync buffer to live before each ``rollout_generation()``.
- ``inference``: additionally sync before each policy forward pass.

The ``[rollout].broadcast_all_params`` toggle (default ``false``) controls
whether R2R broadcasts all model parameters or only trainable ones.  Set
to ``true`` for models with non-trainable params that must be synced
(e.g. frozen vision encoders).
The synchronous trainable-aware path (``broadcast_all_params=false``) issues
one NCCL collective per tensor unless ``[rollout].r2r_sync_group_tensors``
groups them into one.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from contextlib import contextmanager
from enum import Enum
from typing import TYPE_CHECKING, Optional, Sequence

import torch
from contextlib import nullcontext
from torch.distributed.tensor import DTensor

from cosmos_rl.utils.logging import logger
from cosmos_rl.utils.pynccl import (
    bounded_drain_or_abort,
    get_nccl_timeout_ms,
    nccl_abort_all,
    nccl_broadcast,
    nccl_group,
)
from cosmos_rl.utils.transport_failure import TransportDeadline
from cosmos_rl.utils.tensor_packing import (
    iter_tensor_byte_buckets,
    pack_tensors_into_buffer,
    packed_nbytes,
    unpack_tensors_from_buffer,
)

# Bounded wait for in-flight GPU work on the WeightSyncThread stream during
# teardown.  A grouped R2R broadcast is enqueued asynchronously and pynccl only
# bounds the enqueue phase, so a broadcast whose peer departed can hang on the
# device with no watchdog.  After this deadline we abort all NCCL comms so
# ``stop()`` (and in turn ``destroy_distributed``) cannot wedge.
_WST_STREAM_DRAIN_TIMEOUT_S = float(
    os.getenv("COSMOS_WST_STREAM_DRAIN_TIMEOUT_S", "10.0")
)
_WST_QUEUE_DRAIN_TIMEOUT_S = float(
    os.getenv("COSMOS_WST_QUEUE_DRAIN_TIMEOUT_S", "120.0")
)

if TYPE_CHECKING:
    pass

try:
    import redis as _redis_lib
except ImportError:
    _redis_lib = None


class AsyncR2RSyncMode(Enum):
    """When to synchronize the async R2R broadcast with inference.

    - ``DISABLED``: R2R runs synchronously on ``inference_stream``.
    - ``GENERATION``: R2R runs on a separate CUDA stream; buffer is synced
      to live model before each ``rollout_generation()`` call.
    - ``INFERENCE``: Like GENERATION, but also syncs before each policy
      inference call inside the rollout servicer.
    """

    DISABLED = "disabled"
    GENERATION = "generation"
    INFERENCE = "inference"


# How long a participant waits for the rest of the round before cancelling it.
# A worker that consumes the R2R command only after finishing a long episode
# arrives legitimately late, and a false cancellation ends the job, so the
# margin is generous compared with the healthy wait of a few seconds.
_R2R_BARRIER_TIMEOUT_S = 300
_SYNC_NOOP_LOG_INTERVAL = 50

# Payload published on the barrier's go-channel to cancel a round, and the
# companion key a late subscriber reads instead.  Both are needed: pub/sub only
# reaches workers that have already subscribed, and the key only reaches
# workers that look at it.
_R2R_ABORT_SIGNAL = "abort"

# Marker prefix on the stored abort reason.  The check has to be "this value is
# an abort record", not "this key holds something": the abort key shares a
# namespace with the barrier counter, and a client that answers a GET for a key
# it was never given -- a loose test double, a misconfigured proxy -- would
# otherwise cancel every healthy round.
_R2R_ABORT_MARKER = "cosmos-r2r-abort:"


class R2RAborted(RuntimeError):
    """The R2R round was cancelled before any NCCL work was launched.

    Raised on every participant, including the ones that were ready: the round
    did not happen.  It is terminal for the job.

    Nothing recovers a cancelled round.  Waiting for the next
    ``sync_weight_interval`` does not: the rollouts keep the pre-cancellation
    weights, so every prompt exceeds ``allowed_outdated_steps`` and is
    rejected, no rollouts are reported, and the trainer never reaches the next
    sync boundary -- the round that would break the cycle is gated behind the
    thing the cancelled round stopped.  On Slurm job 2142899 the last
    completed sync was step 6; the controller then logged "Soft throttle still
    engaged" 67 times, out to 195s, until the job was killed.

    Re-issuing the round does not either.  Retrying the same step needs its own
    rendezvous, because these Redis keys are step-scoped and the barrier
    counter is a monotonic INCR: on job 2143533 a second attempt kept
    incrementing the first one's counter, every arriver read a count already
    past the world size and declared itself the last worker -- 8/7 through 12/7
    inside one second, five workers each publishing its own go signal -- and
    the barrier stopped synchronising anything.  Rotating to a different source
    does not work either: the P2R protocol negotiates shard instructions per
    target, so a replica that has never been one starts from nothing.

    So the rollout workers are failed loudly instead, at the point where the
    cause is still attributable, rather than idling on a round that will never
    complete.  Note this does not by itself release the allocation: the policy
    hangs in its own teardown and never unregisters, so the controller's
    dead-policy escalation does not fire.  That is pre-existing (job 2142899
    behaves the same way without any of this) and is not addressed here.
    """


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def get_async_r2r_sync_mode(worker) -> AsyncR2RSyncMode:
    """Read ``async_r2r_sync`` from ``[rollout]`` in worker config."""
    return AsyncR2RSyncMode(worker.config.rollout.async_r2r_sync)


def get_broadcast_all_params(worker) -> bool:
    """Read ``broadcast_all_params`` from ``[rollout]`` in worker config."""
    return worker.config.rollout.broadcast_all_params


def get_r2r_sync_group_tensors(worker) -> bool:
    """Read ``r2r_sync_group_tensors`` from ``[rollout]`` in worker config."""
    return getattr(worker.config.rollout, "r2r_sync_group_tensors", False)


# ---------------------------------------------------------------------------
# Buffer model helpers
# ---------------------------------------------------------------------------


def create_buffer_model(worker, device=None) -> None:
    """Clone backing storages once, preserving tied and overlapping state views."""
    model = worker.rollout.get_underlying_model()
    target_device = device or next(model.parameters()).device
    buffer_sd: dict[str, torch.Tensor] = {}
    storages = {}
    for name, param in model.state_dict().items():
        if (
            not isinstance(param, torch.Tensor)
            or isinstance(param, DTensor)
            or param.layout != torch.strided
            or param.is_quantized
            or param.is_conj()
            or param.is_neg()
        ):
            raise ValueError(
                f"Async weight buffer requires plain strided tensors: {name}"
            )
        storage = param.untyped_storage()
        # _cdata identifies zero-byte storages too; data_ptr() alone does not.
        key = (param.device, storage._cdata)
        if key not in storages:
            raw = torch.empty(0, dtype=torch.uint8, device=param.device).set_(
                storage, 0, (storage.nbytes(),), (1,)
            )
            storages[key] = raw.to(device=target_device, copy=True)
        buffer_sd[name] = torch.empty(0, dtype=param.dtype, device=target_device).set_(
            storages[key].untyped_storage(),
            param.storage_offset(),
            param.size(),
            param.stride(),
        )
    worker._buffer_state_dict = buffer_sd
    # Version publication and copy scheduling share a short CPU lock. Device
    # storage ownership is ordered separately in both directions by CUDA events.
    worker._buffer_lock = threading.Lock()
    worker._buffer_writing = False
    worker._buffer_write_failed = False
    worker._buffer_adopt_event = None
    if torch.device(target_device).type == "cuda":
        # Initial device-to-device clones are asynchronous too. A first writer
        # must not race those copies merely because no adoption happened yet.
        worker._buffer_adopt_event = torch.cuda.Event()
        worker._buffer_adopt_event.record(torch.cuda.current_stream(target_device))
    worker._buffer_weight_version = getattr(worker, "current_weight_version", 0)
    worker._buffer_version = 0
    worker._buffer_synced_version = 0
    total_bytes = sum(t.numel() for t in storages.values())
    logger.info(
        "[WeightSync] Created buffer model: %d tensors, %.1f MB on %s",
        len(buffer_sd),
        total_bytes / (1024 * 1024),
        target_device,
    )


def _storage_extent(tensor: torch.Tensor) -> int:
    """Number of storage elements ``tensor`` spans past its storage offset."""
    if tensor.numel() == 0:
        return 0
    return 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.size(), tensor.stride())
    )


def _rebuild_over_buffer(view_tensor, sd, buffer_sd, storage_to_sd_keys):
    """Return a buffer-backed equivalent of ``view_tensor``, or ``None``.

    Resolves the base parameter by untyped-storage identity, then either
    maps the base's buffer clone directly (when ``view_tensor`` is the
    base itself under another name) or rebuilds the same view over the
    clone.
    """
    if not isinstance(view_tensor, torch.Tensor) or isinstance(view_tensor, DTensor):
        return None
    storage_key = (view_tensor.device, view_tensor.untyped_storage().data_ptr())
    view_offset = view_tensor.storage_offset()
    for sd_key in storage_to_sd_keys.get(storage_key, ()):
        live_base = sd[sd_key]
        buffer_base = buffer_sd.get(sd_key)
        if buffer_base is None or buffer_base.dtype != view_tensor.dtype:
            continue
        # The entry is the base parameter under another name: its buffer
        # clone is a standalone same-shape tensor, so map it directly (the
        # clone of a non-dense base has different strides, which is fine
        # for a whole-tensor receive target).
        if (
            view_tensor.size() == live_base.size()
            and view_tensor.stride() == live_base.stride()
            and view_offset == live_base.storage_offset()
        ):
            return buffer_base
        # Preserve absolute offsets for storage-preserving clones, and still
        # support a rebased standalone clone supplied by legacy callers.
        relative_offset = (
            buffer_base.storage_offset() + view_offset - live_base.storage_offset()
        )
        if (
            relative_offset >= 0
            and live_base.stride() == buffer_base.stride()
            and relative_offset + _storage_extent(view_tensor)
            <= buffer_base.untyped_storage().nbytes() // buffer_base.element_size()
        ):
            return torch.as_strided(
                buffer_base,
                view_tensor.size(),
                view_tensor.stride(),
                relative_offset,
            )
    return None


def redirect_view_map_to_buffer(worker) -> None:
    """Replace weight_inplace_view_map entries with buffer_model tensors.

    After this call, P2R nccl_recv writes directly into the buffer
    tensors instead of the live model parameters.

    Raises ``RuntimeError`` if any entry cannot be redirected: a receive
    target left on the live model would race inference, and its received
    updates would be overwritten with stale buffer data by the next
    ``sync_buffer_to_live``.
    """
    buffer_sd = worker._buffer_state_dict
    old_map = worker.weight_inplace_view_map
    model = worker.rollout.get_underlying_model()

    # View entries (e.g. the q/k/v slices of a fused qkv parameter) do not
    # appear in the state dict under their own key, and their data_ptr sits
    # somewhere inside the base parameter's storage. Resolve them by storage
    # identity and rebuild the same view over the buffer's clone of the base
    # tensor; matching by data_ptr alone would map an offset-zero view to the
    # full base tensor and leave nonzero-offset views unredirected.
    sd = model.state_dict()
    storage_to_sd_keys: dict[tuple[torch.device, int], list[str]] = {}
    for name, tensor in sd.items():
        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, DTensor):
            # DTensor storages have no accessible data pointer; DTensor
            # entries are redirected by the exact-name match below.
            continue
        storage_to_sd_keys.setdefault(
            (tensor.device, tensor.untyped_storage().data_ptr()), []
        ).append(name)

    new_map: dict[str, torch.Tensor] = {}
    view_redirected = 0
    failed: list[str] = []
    for hf_key, view_tensor in old_map.items():
        if hf_key in buffer_sd and buffer_sd[hf_key].shape == view_tensor.shape:
            new_map[hf_key] = buffer_sd[hf_key]
            continue
        buffered = _rebuild_over_buffer(view_tensor, sd, buffer_sd, storage_to_sd_keys)
        if buffered is not None:
            new_map[hf_key] = buffered
            view_redirected += 1
            continue
        failed.append(hf_key)

    if failed:
        raise RuntimeError(
            f"[WeightSync] Could not redirect {len(failed)}/{len(old_map)} view "
            f"map entries to buffer tensors (first entries: {failed[:5]}). "
            "Async weight sync requires every receive target to be "
            "buffer-backed: a live-model target would race inference and its "
            "received updates would be overwritten with stale data by the "
            'next buffer->live sync. Set rollout.async_r2r_sync="disabled" '
            "for this model."
        )

    worker.weight_inplace_view_map = new_map
    logger.info(
        "[WeightSync] Redirected all %d view map entries to buffer tensors "
        "(%d rebuilt as views over buffer base tensors)",
        len(old_map),
        view_redirected,
    )


def sync_buffer_to_live(worker) -> None:
    """Copy buffer params to live model if a new version is available.

    This is a pure data-plane operation: it copies tensors from the
    buffer model into the live model.  It does **not** trigger
    validation or shutdown — those are handled by
    ``process_wst_deferred_actions`` on the main thread.

    Never waits for a writer/barrier on CPU: keep the previous live version while
    the buffer is owned by a transfer. A completed adoption event also gates the
    next buffer write, so it cannot overwrite storage still being read here.
    """
    if getattr(worker, "_buffer_write_failed", False):
        raise RuntimeError("Cannot adopt a buffer after a failed weight transfer")
    buf_ver = getattr(worker, "_buffer_version", 0)
    synced_ver = getattr(worker, "_buffer_synced_version", 0)
    if buf_ver <= synced_ver:
        cnt = getattr(worker, "_sync_noop_cnt", 0) + 1
        worker._sync_noop_cnt = cnt
        if cnt == 1 or cnt % _SYNC_NOOP_LOG_INTERVAL == 0:
            logger.debug(
                "[WeightSync] sync_buffer_to_live: no-op (buf_ver=%d, "
                "synced_ver=%d, noop_count=%d)",
                buf_ver,
                synced_ver,
                cnt,
            )
        return

    if not worker._buffer_lock.acquire(blocking=False):
        return
    try:
        if worker._buffer_write_failed:
            raise RuntimeError("Cannot adopt a buffer after a failed weight transfer")
        if worker._buffer_writing:
            return
        _schedule_buffer_adoption(worker)
    except BaseException:
        worker._buffer_write_failed = True
        _fail_the_job(worker)
        raise
    finally:
        worker._buffer_lock.release()


def _schedule_buffer_adoption(worker) -> None:
    """Called with the publication lock; no peer waits or synchronization here."""
    buf_ver = worker._buffer_version
    synced_ver = worker._buffer_synced_version
    if buf_ver <= synced_ver:
        return
    worker._sync_noop_cnt = 0
    wst: WeightSyncThread | None = getattr(worker, "_weight_sync_thread", None)
    has_event = wst is not None and wst._last_event is not None

    inf_stream = worker.inference_stream
    if has_event:
        inf_stream.wait_event(wst._last_event)

    live_sd = getattr(worker, "_live_state_dict_cache", None)
    if live_sd is None:
        model = worker.rollout.get_underlying_model()
        live_sd = model.state_dict()
        worker._live_state_dict_cache = live_sd
    buffer_sd = worker._buffer_state_dict
    t0 = time.monotonic()
    with torch.cuda.stream(inf_stream):
        for name in live_sd:
            if name in buffer_sd:
                live_sd[name].copy_(buffer_sd[name])
        adopted = torch.cuda.Event()
        adopted.record(inf_stream)
    worker._buffer_adopt_event = adopted
    worker._buffer_synced_version = buf_ver
    worker.current_weight_version = worker._buffer_weight_version
    # The copies are ordered before the next forward on the inference stream.
    worker.rollout.on_weights_applied(worker.current_weight_version)
    elapsed_ms = (time.monotonic() - t0) * 1000
    # ``superseded`` = buffer versions transferred since the last adopt but
    # jumped over here (never adopted into the live model) -> wasted NCCL
    # transfers.  Coalescing (Phase 2) should drive this to ~0.
    superseded = max(0, buf_ver - synced_ver - 1)
    logger.info(
        "[WeightSync] Synced buffer -> live (%d params, ver %d->%d, "
        "superseded=%d, wait_event=%s, %.1f ms CPU enqueue)",
        len(live_sd),
        synced_ver,
        buf_ver,
        superseded,
        has_event,
        elapsed_ms,
    )


def process_wst_deferred_actions(worker) -> None:
    """Handle validation/shutdown deferred by the WST or sync command callbacks.

    Must be called on the main thread only (never from inference
    callbacks). Weight-sync handlers set lightweight flags after a
    broadcast that requires validation or shutdown; this function
    reacts to those flags.
    """
    if getattr(worker, "_pending_validation_step", None) is not None:
        worker._pending_validation_step = None
        if worker.validation_flag.is_set():
            worker.do_validation()
    if getattr(worker, "_pending_shutdown", False):
        worker._pending_shutdown = False
        data = {"is_end": True, "prompt_idx": -1, "completion_token_ids": []}
        worker.redis_controller.publish_teacher_request(data, worker.replica_name)
        logger.info("[WeightSync] Published end event to reference")
        if worker.validation_flag.is_set():
            worker.do_validation()
        worker.shutdown_signal.set()


# ---------------------------------------------------------------------------
# WeightSyncThread
# ---------------------------------------------------------------------------


@contextmanager
def completed_weight_transfer(stream, context, *, timeout_s=None):
    """Finish live weight writes, or terminate without uncertain native cleanup."""
    operation = TransportDeadline(
        get_nccl_timeout_ms() / 1000.0 if timeout_s is None else timeout_s,
        context,
    )
    try:
        yield
        ready = torch.cuda.Event()
        ready.record(stream)
        operation.wait_event(ready, synchronize=True)
    finally:
        operation.close()


class WeightSyncThread:
    """Background thread executing P2R and R2R on a dedicated CUDA stream.

    Commands execute in controller publication order. Each P2R stages the
    source buffer for its following R2R; a later P2R must not overtake that
    broadcast and overwrite the accepted round's weights.
    The thread writes into ``_buffer_state_dict``; the live model is
    never touched.

    P2R is executed by calling ``worker._execute_p2r_recv(command, stream)``
    directly with the WST's own CUDA stream, avoiding any stream-swap hacks.
    """

    def __init__(self, worker):
        self._worker = worker
        self._queue: queue.Queue = queue.Queue()
        self._seq = 0
        self._stream = torch.cuda.Stream()
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._last_event: torch.cuda.Event | None = None
        self._fence_failed = False
        self._fenced_seq = -1
        self._task_failed = False
        # Backlog observability (see weight-sync coalescing plan): high-water
        # queue depth and total executed transfers.  A healthy (coalesced) run
        # keeps ``_max_qdepth`` ~1; a piled-up run shows it climbing while most
        # transfers are superseded before they are ever adopted.
        self._max_qdepth = 0
        self._executed = 0
        # Outcome of the most recent P2R, as opposed to ``_task_failed`` which
        # latches any failure until a mesh rebuild clears it.  The R2R source
        # guard needs "did the P2R I am about to broadcast actually land",
        # which a sticky flag cannot answer.
        self._p2r_failed = False
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="weight-sync",
        )

    def start(self) -> None:
        """Start the background thread."""
        self._thread.start()
        logger.info("[WeightSyncThread] Started background thread")

    def enqueue_p2r(self, command) -> None:
        """Enqueue a P2R without overtaking earlier accepted broadcasts."""
        self._seq += 1
        self._idle.clear()
        self._queue.put((self._seq, ("p2r", command)))
        qdepth = self._queue.qsize()
        if qdepth > self._max_qdepth:
            self._max_qdepth = qdepth
        logger.info(
            "[WeightSyncThread] Enqueued P2R (step=%s, seq=%d, buf_ver=%d, "
            "qdepth=%d, max_qdepth=%d)",
            getattr(command, "weight_step", "?"),
            self._seq,
            getattr(self._worker, "_buffer_version", -1),
            qdepth,
            self._max_qdepth,
        )

    def enqueue_r2r(self, command) -> None:
        """Enqueue the broadcast after its corresponding source transfer."""
        self._seq += 1
        self._idle.clear()
        self._queue.put((self._seq, ("r2r", command)))
        qdepth = self._queue.qsize()
        if qdepth > self._max_qdepth:
            self._max_qdepth = qdepth
        logger.info(
            "[WeightSyncThread] Enqueued R2R (step=%s, seq=%d, buf_ver=%d, "
            "qdepth=%d, max_qdepth=%d)",
            getattr(command, "weight_step", "?"),
            self._seq,
            getattr(self._worker, "_buffer_version", -1),
            qdepth,
            self._max_qdepth,
        )

    def fence(
        self,
        queue_timeout: float = _WST_QUEUE_DRAIN_TIMEOUT_S,
        stream_timeout: float = _WST_STREAM_DRAIN_TIMEOUT_S,
    ) -> bool:
        """Fence every command received before STOP.

        Queue completion only proves that the background thread has enqueued
        the CUDA work.  The stream fence is therefore ordered strictly after
        ``queue.join()``.  A queue timeout is an abnormal teardown path: abort
        NCCL, attempt the bounded stream drain, and report failure instead of
        allowing the caller to treat a warning as successful synchronization.
        """
        if getattr(self, "_fence_failed", False):
            return False

        current_seq = getattr(self, "_seq", None)
        if (
            current_seq is not None
            and getattr(self, "_fenced_seq", None) == current_seq
            and getattr(self._queue, "unfinished_tasks", 1) == 0
        ):
            return True

        done = threading.Event()

        def _join_with_timeout():
            self._queue.join()
            done.set()

        t = threading.Thread(target=_join_with_timeout, daemon=True)
        t.start()
        queue_drained = done.wait(timeout=queue_timeout)
        if not queue_drained:
            logger.error(
                "[ABNORMAL teardown] WeightSyncThread[%s] queue did not "
                "drain within %.1fs; aborting NCCL before shutdown",
                self._worker.replica_name,
                queue_timeout,
            )
            try:
                nccl_abort_all()
            except Exception:
                logger.exception(
                    "[WeightSyncThread] NCCL abort failed after queue timeout"
                )

        stream_drained = bounded_drain_or_abort(
            self._stream,
            stream_timeout,
            f"WeightSyncThread[{self._worker.replica_name}]",
        )
        result = (
            queue_drained
            and stream_drained
            and not getattr(self, "_task_failed", False)
        )
        self._fence_failed = not result
        self._fenced_seq = current_seq
        return result

    def reset_for_rebuild(self) -> bool:
        """Quiesce pending work and clear latched failure ahead of a rebuild.

        Returns whether a completed prior failure was cleared. Clearing the
        latch first permits a real queue/stream drain instead of short-circuiting
        on that old failure. A failed new drain is terminal for this rebuild:
        aborting a communicator does not join a host task or prove that it can
        no longer issue CUDA work. Never publish a new mesh over uncertain work.
        """
        had_failure = bool(
            getattr(self, "_fence_failed", False)
            or getattr(self, "_task_failed", False)
        )
        self._clear_latched_failure()
        try:
            drained = self.fence()
        except BaseException:
            self._fence_failed = True
            raise
        if not drained:
            self._fence_failed = True
            raise RuntimeError(
                f"WeightSyncThread[{self._worker.replica_name}] cannot quiesce "
                "old work before mesh rebuild; refusing to clear its failure"
            )
        return had_failure

    def _clear_latched_failure(self) -> None:
        self._fence_failed = False
        self._task_failed = False
        self._fenced_seq = None

    def drain(self, timeout: float = _WST_QUEUE_DRAIN_TIMEOUT_S) -> bool:
        """Compatibility wrapper for the full queue-and-stream fence."""
        return self.fence(queue_timeout=timeout)

    def stop(self) -> bool:
        """Signal the thread to stop and wait for it to finish.

        A Python thread join is not sufficient: a grouped R2R broadcast
        enqueued on ``self._stream`` runs asynchronously on the GPU, and pynccl
        only bounds the *enqueue* phase (``run_task`` stops polling after
        ``ncclSuccess``).  Fence the queue and stream before asking the thread
        to exit so no accepted task is dropped; timeout paths abort NCCL and
        report failure.
        """
        fenced = self.fence()
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10.0)
        if self._thread.is_alive():
            logger.error(
                "[ABNORMAL teardown] WeightSyncThread[%s] did not stop "
                "within 10s; aborting NCCL",
                self._worker.replica_name,
            )
            try:
                nccl_abort_all()
            except Exception:
                logger.exception(
                    "[WeightSyncThread] NCCL abort failed after thread timeout"
                )
            fenced = False
        # A timed-out task can leave its barrier only after _stop is set. Drain
        # once more after the thread exits so no CUDA work can appear behind
        # the earlier timeout-path drain.
        post_stop_drained = bounded_drain_or_abort(
            self._stream,
            _WST_STREAM_DRAIN_TIMEOUT_S,
            f"WeightSyncThread[{self._worker.replica_name}] post-stop",
        )
        return fenced and post_stop_drained

    def _run(self) -> None:
        try:
            torch.cuda.set_device(self._worker.device)
        except BaseException:
            self._task_failed = True
            _fail_the_job(self._worker)
            logger.exception("[WeightSyncThread] Device initialization failed")
            return
        logger.info(
            "[WeightSyncThread] Thread started on device %s",
            self._worker.device,
        )
        while not self._stop.is_set():
            try:
                seq, (cmd_type, command) = self._queue.get(timeout=0.1)
            except queue.Empty:
                self._idle.set()
                continue
            try:
                if cmd_type == "p2r":
                    self._execute_p2r(command)
                elif cmd_type == "r2r":
                    self._execute_r2r(command)
            except R2RAborted as exc:
                # A cancelled round ends the job.  Continuing does not work:
                # the rollouts hold weights the trainer has moved past, every
                # prompt is rejected for staleness, nothing is reported, and
                # the trainer never reaches the next sync boundary -- so the
                # job stalls silently while holding its allocation.  Fail here
                # instead, naming the source and the reason.
                self._task_failed = True
                _fail_the_job(self._worker)
                logger.error(
                    "[WeightSyncThread] R2R round cancelled, failing the job: %s",
                    exc,
                )
            except BaseException:
                self._task_failed = True
                # Failures before _buffer_write (for example a payload flush)
                # must also close generation. Logging alone leaves the main
                # loop waiting for a weight version that can never arrive.
                _fail_the_job(self._worker)
                logger.exception(
                    "[WeightSyncThread] Error executing %s command",
                    cmd_type,
                )
            finally:
                self._queue.task_done()
                if self._queue.empty():
                    self._idle.set()

    def _execute_p2r(self, command) -> None:
        """Run the P2R receive on the WST's CUDA stream."""
        t0 = time.monotonic()
        try:
            with self._buffer_write(command.weight_step):
                self._worker._execute_p2r_recv(command, self._stream)
        except BaseException:
            self._p2r_failed = True
            raise
        self._p2r_failed = False

        self._executed += 1
        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.info(
            "[WeightSyncThread] P2R done (step=%s, ver=%s, %.1f ms, "
            "qdepth_after=%d, executed=%d)",
            command.weight_step,
            self._worker._buffer_weight_version,
            elapsed_ms,
            self._queue.qsize(),
            self._executed,
        )

    @contextmanager
    def _buffer_write(self, weight_step):
        worker = self._worker
        with worker._buffer_lock:
            if worker._buffer_write_failed or worker._buffer_writing:
                raise RuntimeError("Weight buffer is unavailable for transfer")
            worker._buffer_writing = True
            adopted = worker._buffer_adopt_event
        operation = None
        try:
            operation = TransportDeadline(
                get_nccl_timeout_ms() / 1000.0,
                f"weight buffer {worker.replica_name} step {weight_step}",
            )
            if adopted is not None:
                self._stream.wait_event(adopted)
            yield
            ready = torch.cuda.Event()
            ready.record(self._stream)
            # Native enqueue success does not prove device completion. Fence
            # on this background thread before exposing the version, while
            # inference keeps using the last adopted live weights. The hard
            # deadline also contains a CUDA call that never returns.
            operation.wait_event(ready, synchronize=True)
            operation.close()
            operation = None
            with worker._buffer_lock:
                self._last_event = ready
                if weight_step is not None:
                    worker._buffer_weight_version = weight_step
                worker._buffer_version += 1
                worker._buffer_writing = False
        except BaseException:
            if operation is not None:
                try:
                    operation.close()
                except BaseException:
                    pass  # Preserve the original transfer failure.
            with worker._buffer_lock:
                # Native writes may still be outstanding. Do not publish or
                # reuse this partially written buffer after any uncertain failure.
                worker._buffer_write_failed = True
                worker._buffer_writing = False
            _fail_the_job(worker)
            raise

    def _assert_seeded_before_broadcast(self, command, weight_step) -> None:
        """Cancel the round unless this replica can legitimately be the source.

        Only the source can tell: the destinations have nothing to compare
        against, and the controller does not learn whether a P2R succeeded.
        Cancelling here -- before the barrier and before any NCCL call -- is
        what keeps the peers from paying the barrier and broadcast timeouts.
        """
        worker = self._worker
        if getattr(worker, "replica_name", None) != getattr(
            command, "src_replica_name", None
        ):
            return

        # Never seeded: no P2R and no earlier R2R has landed, so the buffer
        # still holds whatever the engine loaded at startup.
        never_seeded = getattr(worker, "_buffer_version", 0) <= 0
        # Seeded once, but the P2R staging *this* round threw.  Broadcasting
        # now would hand out stale weights under the new step number.
        stale = getattr(self, "_p2r_failed", False)
        if not (never_seeded or stale):
            return

        reason = (
            f"rollout {worker.replica_name} was selected as the R2R source for "
            f"step {weight_step} but its own weights are not valid ("
            + (
                "no weight sync has ever completed"
                if never_seeded
                else "the P2R staging this round failed"
            )
            + "); cancelling the round rather than broadcasting stale or "
            "uninitialised weights to every rollout replica"
        )
        abort_r2r_round(worker, weight_step, reason)
        raise R2RAborted(reason)

    def _execute_r2r(self, command) -> None:
        """Redis barrier + grouped NCCL broadcast on buffer_model.

        When commands are routed directly from the background command
        thread (bypassing the main-thread handler), the WST is
        responsible for bookkeeping that would normally be done in the
        handler: ``flush_pending_sends``, ``set_weight_synced``.
        """
        worker = self._worker

        # Flush any pending async NCCL sends before reusing the communicator.
        if hasattr(worker, "data_packer") and hasattr(
            worker.data_packer, "flush_pending_sends"
        ):
            worker.data_packer.flush_pending_sends()

        weight_step = command.weight_step

        # Refuse to broadcast weights this replica does not have.
        #
        # The controller picks the R2R source from
        # ``weights_loaded_in_view_of_command``, which is set when the P2R is
        # *published* and never cleared on failure, so a source whose P2R threw
        # can still be chosen. Keep this guard even though ``_run`` now stops
        # the owner on failure: direct calls must not broadcast an unseeded
        # buffer either. Every
        # destination would accept it, set the sticky ``weight_synced`` bit, and
        # start generating against base weights while reporting them as the
        # current version.  Nothing raises; the wrong weights simply train.
        # Use the controller's authoritative recipient set for this round as the
        # barrier participant count so it stays in lockstep as replicas finish.
        expected_world_size = len(getattr(command, "dst_replica_names", None) or [])

        # A one-member round also must not label an unseeded model as a newly
        # received version merely because it has no NCCL peers.
        self._assert_seeded_before_broadcast(command, weight_step)

        if expected_world_size > 1 and not r2r_barrier(
            worker,
            weight_step,
            expected_world_size=expected_world_size,
        ):
            logger.info(
                "[WeightSyncThread] R2R cancelled during teardown (step=%s)",
                weight_step,
            )
            return
        t0 = time.monotonic()
        with self._buffer_write(weight_step):
            if expected_world_size <= 1:
                # One-member rounds have no NCCL communicator.
                transferred_cnt, bytes_broadcast = 0, 0
            else:
                transferred_cnt, bytes_broadcast = do_nccl_broadcast_grouped(
                    worker,
                    command.src_replica_name,
                    self._stream,
                )
        # WST R2R always transfers the full state dictionary, even if the
        # command requested trainable-only weights. Publish the frozen-state
        # receipt only after the buffer write succeeds, never on cancellation.
        worker.non_trainable_params_received = True
        self._executed += 1

        if weight_step is not None and weight_step >= 0:
            cfg = worker.config
            is_initial = weight_step == 0 and cfg.validation.val_before_train
            is_periodic = weight_step > 0 and weight_step % cfg.validation.freq == 0
            is_final = weight_step == command.total_steps
            should_do_validation = cfg.validation.enable and (
                is_initial
                or is_periodic
                or is_final
                or bool(getattr(command, "validation_round_id", None))
            )
            if should_do_validation:
                worker.current_step = weight_step
                from cosmos_rl.rollout.validation import validation_round_for_command

                worker.validation_round_id = validation_round_for_command(command)
                if worker.validation_round_id is not None:
                    worker.validation_flag.set()
                    worker._pending_validation_step = weight_step

        if command.replica_should_stop():
            worker._pending_shutdown = True

        # Mark weight_synced only after the broadcast has completed,
        # so the main loop does not start serving before weights are
        # actually available in the buffer.
        if not worker.state.weight_synced():
            worker.state.set_weight_synced()
            logger.info(
                "[WeightSyncThread] set_weight_synced after first R2R broadcast "
                "(step=%s)",
                weight_step,
            )

        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.info(
            "[WeightSyncThread] R2R done: %d params, %.1f MB, %.0f ms, step=%s, "
            "ver=%s, qdepth_after=%d, executed=%d",
            transferred_cnt,
            bytes_broadcast / (1024 * 1024),
            elapsed_ms,
            weight_step,
            worker._buffer_weight_version,
            self._queue.qsize(),
            self._executed,
        )


# ---------------------------------------------------------------------------
# Redis barrier for R2R
# ---------------------------------------------------------------------------


def setup_redis_barrier(worker) -> None:
    """Set up Redis client and barrier prefix for R2R coordination.

    Idempotent.  The WeightSyncThread uses these attributes in
    ``r2r_barrier`` to synchronize all rollout workers before each
    NCCL broadcast.
    """
    if hasattr(worker, "_r2r_redis"):
        return

    worker._r2r_redis = None
    worker._r2r_world_size = len(getattr(worker, "replica_name_to_rank", {}))

    if _redis_lib is not None:
        try:
            redis_host = "localhost"
            redis_port = 6379
            redis_db = 0
            redis_controller = getattr(worker, "redis_controller", None)
            if redis_controller and hasattr(redis_controller, "redis_clients"):
                clients = redis_controller.redis_clients
                if clients:
                    conn_kwargs = clients[0].connection_pool.connection_kwargs
                    redis_host = conn_kwargs.get("host", redis_host)
                    redis_port = conn_kwargs.get("port", redis_port)
                    redis_db = conn_kwargs.get("db", redis_db)
            config = getattr(worker, "config", None)
            if config and hasattr(config, "redis") and config.redis:
                redis_port = int(config.redis)
            r2r_redis = _redis_lib.Redis(
                host=redis_host,
                port=redis_port,
                db=redis_db,
                decode_responses=True,
            )
            r2r_redis.ping()
            worker._r2r_redis = r2r_redis
        except Exception as exc:
            logger.warning(
                "[WeightSync] Redis unavailable for R2R barrier (%s); "
                "barrier will be skipped.",
                exc,
            )

    exp_name = "default"
    try:
        exp_name = getattr(worker.config.logging, "experiment_name", "default")
    except Exception:
        pass
    job_id = os.environ.get("SLURM_JOB_ID", "test")
    worker._r2r_barrier_prefix = f"cosmos_rl:{exp_name}:{job_id}:r2r"

    logger.info(
        "[WeightSync] Redis barrier setup (redis=%s, world_size=%d, barrier_prefix=%s)",
        worker._r2r_redis is not None,
        worker._r2r_world_size,
        worker._r2r_barrier_prefix,
    )


def _read_abort_reason(r2r_redis, abort_key: str, weight_step: int):
    """Return this round's cancellation reason, or None if it was not cancelled.

    Only a value carrying :data:`_R2R_ABORT_MARKER` counts.  Anything else --
    including whatever a client returns for a key that was never set -- is not
    an abort record and must not cancel the round.
    """
    try:
        raw = r2r_redis.get(abort_key)
    except Exception:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    if not isinstance(raw, str) or not raw.startswith(_R2R_ABORT_MARKER):
        return None
    reason = raw[len(_R2R_ABORT_MARKER) :]
    return reason or f"R2R round for step {weight_step} was cancelled by its source"


def _round_keys(prefix: str, weight_step: int) -> tuple:
    """Barrier counter, go channel and abort marker for one round.

    One round per step: a cancelled round ends the job rather than being
    retried, so ``weight_step`` is a sufficient round identity and these are
    the key names the fleet has always used.
    """
    return (
        f"{prefix}:barrier:{weight_step}",
        f"{prefix}:go:{weight_step}",
        f"{prefix}:abort:{weight_step}",
    )


def _fail_the_job(worker) -> None:
    """Bring the worker down after a cancelled round.

    Uses the same signals as the ordinary teardown path
    (``rollout_control.handle_shutdown``) rather than raising out of the
    weight-sync thread, whose exceptions its own run loop catches -- that would
    leave the worker alive but permanently unable to sync.
    """
    for attr in ("shutdown_signal", "shutdown_mp_signal"):
        signal = getattr(worker, attr, None)
        if signal is not None and not signal.is_set():
            signal.set()


def abort_r2r_round(worker, weight_step: int, reason: str) -> bool:
    """Cancel this R2R round for every participant, as fast as Redis allows.

    Publishes on the barrier's go-channel so workers already waiting wake on
    their next ``get_message`` poll -- about a second -- and writes the reason
    to a key so workers that have not subscribed yet still see it.  Without
    both, a cancelled round costs the barrier timeout and then a full
    ``COSMOS_NCCL_TIMEOUT_MS`` blocking in ``ncclBroadcast``.

    Returns whether the signal was delivered; a Redis failure here is not
    fatal, it only means the peers fall back to those timeouts.
    """
    r2r_redis = getattr(worker, "_r2r_redis", None)
    if r2r_redis is None:
        return False
    prefix = getattr(worker, "_r2r_barrier_prefix", None)
    if not prefix:
        return False
    try:
        _, go_channel, abort_key = _round_keys(prefix, weight_step)
        r2r_redis.set(abort_key, f"{_R2R_ABORT_MARKER}{reason}")
        r2r_redis.expire(abort_key, 600)
        r2r_redis.publish(go_channel, _R2R_ABORT_SIGNAL)
        logger.error(
            "[R2R Barrier] Cancelled step %s for all participants: %s",
            weight_step,
            reason,
        )
        return True
    except Exception:
        logger.exception(
            "[R2R Barrier] Could not publish the abort for step %s; peers will "
            "fall back to the barrier and NCCL timeouts.",
            weight_step,
        )
        return False


def r2r_barrier(
    worker,
    weight_step: int,
    expected_world_size: Optional[int] = None,
) -> bool:
    """Redis-based barrier so all rollout workers start R2R broadcast together.

    Uses an atomic INCR counter per weight step.  The last worker to arrive
    publishes a "go" signal; earlier workers block on pub/sub until they
    receive it (or timeout).  Silently skipped if Redis is unavailable.

    ``expected_world_size`` is the authoritative number of participants for
    *this* broadcast round, derived from the controller's ``dst_replica_names``
    in the R2R command.  Using it (instead of the cached ``_r2r_world_size``,
    which is frozen at setup) keeps the barrier in lockstep with the controller:
    when a replica reaches end-of-data and the controller drops it from the
    broadcast set, the remaining workers expect the shrunken count and the
    barrier completes immediately rather than spinning for the full timeout.
    """
    r2r_redis = getattr(worker, "_r2r_redis", None)
    if expected_world_size is not None and expected_world_size > 0:
        world_size = expected_world_size
    else:
        # Fall back to the live mesh size, then the cached value.  The cached
        # ``_r2r_world_size`` becomes stale once replicas leave the mesh.
        world_size = len(getattr(worker, "replica_name_to_rank", {})) or getattr(
            worker, "_r2r_world_size", 0
        )
    if r2r_redis is None or world_size <= 1:
        return True

    prefix = worker._r2r_barrier_prefix
    barrier_key, go_channel, abort_key = _round_keys(prefix, weight_step)

    try:
        # A round cancelled by its source (see ``abort_r2r_round``) must not be
        # joined at all.  Check before incrementing so this worker is not
        # counted towards a go signal that will never be useful.
        aborted = _read_abort_reason(r2r_redis, abort_key, weight_step)
        if aborted is not None:
            raise R2RAborted(aborted)

        count = r2r_redis.incr(barrier_key)
        r2r_redis.expire(barrier_key, 600)

        if count >= world_size:
            r2r_redis.publish(go_channel, "go")
            logger.info(
                "[R2R Barrier] Last worker arrived (count=%d/%d, step=%d), "
                "published go signal.",
                count,
                world_size,
                weight_step,
            )
            return True

        logger.info(
            "[R2R Barrier] Waiting for other workers (count=%d/%d, step=%d)...",
            count,
            world_size,
            weight_step,
        )
        t0 = time.monotonic()

        pubsub = r2r_redis.pubsub()
        pubsub.subscribe(go_channel)
        try:
            # Re-read after subscribing: an abort published between the
            # check above and ``subscribe`` would otherwise be missed.
            aborted = _read_abort_reason(r2r_redis, abort_key, weight_step)
            if aborted is not None:
                raise R2RAborted(aborted)

            recheck = int(r2r_redis.get(barrier_key) or 0)
            if recheck >= world_size:
                elapsed_ms = (time.monotonic() - t0) * 1000
                logger.info(
                    "[R2R Barrier] Go signal already sent (recheck=%d/%d), "
                    "%.1f ms wait.",
                    recheck,
                    world_size,
                    elapsed_ms,
                )
                return True

            # Allow teardown to interrupt the wait: if the WeightSyncThread is
            # asked to stop, abort the barrier rather than blocking ``wst.stop()``
            # (and in turn ``destroy_distributed()``) for the full timeout.
            wst = getattr(worker, "_weight_sync_thread", None)
            stop_event = getattr(wst, "_stop", None)
            deadline = time.monotonic() + _R2R_BARRIER_TIMEOUT_S
            while time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    logger.info(
                        "[R2R Barrier] Stop requested while waiting (step=%d); "
                        "aborting barrier.",
                        weight_step,
                    )
                    return False
                msg = pubsub.get_message(timeout=1.0)
                if msg is not None and msg.get("type") == "message":
                    payload = msg.get("data")
                    if isinstance(payload, bytes):
                        payload = payload.decode("utf-8", "replace")
                    if payload == _R2R_ABORT_SIGNAL:
                        raise R2RAborted(
                            _read_abort_reason(r2r_redis, abort_key, weight_step)
                            or f"R2R round for step {weight_step} was cancelled"
                        )
                    break
            else:
                # The go message may have been published just as the deadline
                # passed; the counter is authoritative.
                arrived = int(r2r_redis.get(barrier_key) or 0)
                if arrived < world_size:
                    # Entering the broadcast short of a participant blocks every
                    # arrived worker inside NCCL for COSMOS_NCCL_TIMEOUT_MS, and
                    # the missing one was often already gone.  Cancel the round
                    # for everyone instead so the job fails within the barrier
                    # timeout with the count on record.
                    reason = (
                        f"R2R barrier for step {weight_step} timed out after "
                        f"{_R2R_BARRIER_TIMEOUT_S}s with {arrived}/{world_size} "
                        f"workers arrived"
                    )
                    abort_r2r_round(worker, weight_step, reason)
                    raise R2RAborted(reason)
        finally:
            pubsub.unsubscribe(go_channel)
            pubsub.close()

        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.info(
            "[R2R Barrier] All workers ready (step=%d), waited %.1f ms.",
            weight_step,
            elapsed_ms,
        )
        return True
    except R2RAborted:
        # An explicit cancellation, not a Redis fault. Propagate it: proceeding
        # would enter a collective whose source has already walked away.
        raise
    except Exception as exc:
        logger.warning("[R2R Barrier] Redis error (%s); skipping barrier.", exc)
        return True


# ---------------------------------------------------------------------------
# NCCL broadcast helpers
# ---------------------------------------------------------------------------


def _require_r2r_communicator(comm_idx: int) -> None:
    if comm_idx < 0:
        raise RuntimeError(
            "[Rollout] rollout-to-rollout broadcast requested but no global "
            "mesh communicator exists (the controller reported the mesh "
            "unused when it was last rebuilt). This replica cannot "
            "participate; a peer that did build one will wait for it."
        )


def do_nccl_broadcast_tensors(
    worker,
    tensors: Sequence[torch.Tensor],
    src_rank: int,
    comm_idx: int,
    stream,
    *,
    group_unpacked: bool,
) -> tuple[int, int]:
    """Broadcast an ordered tensor selection, optionally packed by bytes.

    ``group_unpacked`` selects the shape when packing is disabled: one NCCL
    group, or one collective per tensor. The full-state R2R path always groups.
    The trainable-aware path groups only with ``rollout.r2r_sync_group_tensors``.
    """
    _require_r2r_communicator(comm_idx)

    # FSDP2 state_dict entries are DTensors. R2R peers have matching FSDP
    # layouts, so each corresponding-rank communicator must broadcast the
    # local shard rather than the global DTensor wrapper. Besides being the
    # actual NCCL allocation, the local tensor also makes byte accounting and
    # packing operate on the transferred size instead of the global size.
    transfer_source = [
        tensor.to_local() if isinstance(tensor, DTensor) else tensor
        for tensor in tensors
    ]
    if not transfer_source:
        return 0, 0

    bytes_broadcast = sum(
        param.nelement() * param.element_size() for param in transfer_source
    )
    non_contig: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.cuda.stream(stream):
        pack_tensors = getattr(
            getattr(worker.config, "rollout", None),
            "r2r_sync_pack_tensors",
            False,
        )
        bucket_size_bytes = getattr(
            getattr(worker.config, "rollout", None),
            "r2r_sync_bucket_size_bytes",
            512 * 1024 * 1024,
        )

        with torch.inference_mode():
            transfer_tensors = []
            for param in transfer_source:
                if param.is_contiguous():
                    transfer_tensor = param
                else:
                    transfer_tensor = param.contiguous()
                    non_contig.append((param, transfer_tensor))
                transfer_tensors.append(transfer_tensor)

            buckets = (
                list(iter_tensor_byte_buckets(transfer_tensors, bucket_size_bytes))
                if pack_tensors
                else []
            )
            multi_tensor_buckets = [bucket for bucket in buckets if len(bucket) > 1]
            if multi_tensor_buckets:
                required_buffer_bytes = max(
                    packed_nbytes(bucket) for bucket in multi_tensor_buckets
                )
                packed_buffer = getattr(worker, "_r2r_sync_packed_buffer", None)
                if (
                    packed_buffer is None
                    or packed_buffer.device != transfer_tensors[0].device
                    or packed_buffer.numel() < required_buffer_bytes
                ):
                    packed_buffer = torch.empty(
                        required_buffer_bytes,
                        dtype=torch.uint8,
                        device=transfer_tensors[0].device,
                    )
                    worker._r2r_sync_packed_buffer = packed_buffer

                is_src = worker.rank_in_rollout_repicas == src_rank
                for bucket in buckets:
                    if len(bucket) == 1:
                        nccl_broadcast(bucket[0], src_rank, comm_idx)
                        continue
                    payload = (
                        pack_tensors_into_buffer(bucket, packed_buffer)
                        if is_src
                        else packed_buffer[: packed_nbytes(bucket)]
                    )
                    nccl_broadcast(payload, src_rank, comm_idx)
                    if not is_src:
                        unpack_tensors_from_buffer(payload, bucket)
            else:
                with nccl_group(comm_idx) if group_unpacked else nullcontext():
                    for transfer_tensor in transfer_tensors:
                        nccl_broadcast(transfer_tensor, src_rank, comm_idx)
            for param, recv_tensor in non_contig:
                param.copy_(recv_tensor)
    return len(transfer_source), bytes_broadcast


def do_nccl_broadcast_grouped(worker, src_replica_name: str, stream) -> tuple:
    """NCCL broadcast of all model params, optionally packed by bytes.

    Uses buffer tensors when ``_buffer_state_dict`` exists.
    Returns ``(param_count, bytes_broadcast)``.
    """
    assert worker.rank_in_rollout_repicas >= 0
    assert len(worker.replica_name_to_rank) > 0
    comm_idx = worker.global_commnicator_idex
    _require_r2r_communicator(comm_idx)
    src_rank = worker.replica_name_to_rank[src_replica_name]

    buffer_sd = getattr(worker, "_buffer_state_dict", None)
    if buffer_sd is not None:
        tensors = list(buffer_sd.values())
    else:
        model = worker.rollout.get_underlying_model()
        tensors = list(model.state_dict().values())

    return do_nccl_broadcast_tensors(
        worker,
        tensors,
        src_rank,
        comm_idx,
        stream,
        group_unpacked=True,
    )


# ---------------------------------------------------------------------------
# Orchestration: ensure_wst, install_inference_sync
# ---------------------------------------------------------------------------


def ensure_wst(worker) -> WeightSyncThread:
    """Idempotent setup: buffer model, Redis barrier, view-map redirect, WST.

    Safe to call multiple times.  After this returns the WST is running
    and all P2R / R2R commands can be enqueued to it.
    """
    if worker.parallel_dims.world_size != 1:
        raise ValueError("async_r2r_sync requires one rank per rollout replica")
    if not hasattr(worker, "_buffer_state_dict"):
        create_buffer_model(worker)
    if hasattr(worker, "weight_inplace_view_map") and not getattr(
        worker, "_view_map_redirected", False
    ):
        redirect_view_map_to_buffer(worker)
        worker._view_map_redirected = True
    setup_redis_barrier(worker)
    if not hasattr(worker, "_weight_sync_thread"):
        worker._weight_sync_thread = WeightSyncThread(worker)
    wst: WeightSyncThread = worker._weight_sync_thread
    if not wst._thread.is_alive():
        wst.start()
    return wst


def install_inference_sync(worker) -> None:
    """Wrap the rollout servicer's policy_fn to sync buffer before each call.

    In "inference" mode, P2R/R2R may still be in-flight on the WST
    when a callback triggers policy inference.  This wrapper ensures
    buffer params are copied to the live model before each forward pass.
    """
    rollout = worker.rollout
    servicer = getattr(rollout, "_servicer", None)
    if servicer is None:
        logger.warning(
            "[WeightSync] Cannot install inference-level sync: "
            "rollout has no _servicer attribute. Falling back to "
            "generation-level sync."
        )
        return

    original_policy_fn = servicer.policy_fn
    _inf_sync_count = [0]

    def _synced_policy_fn(observation):
        _inf_sync_count[0] += 1
        t0 = time.monotonic()
        sync_buffer_to_live(worker)
        sync_ms = (time.monotonic() - t0) * 1000
        if sync_ms > 0.5 or _inf_sync_count[0] <= 3:
            logger.info(
                "[InferenceSync] policy_fn call #%d: sync=%.2fms, "
                "buf_ver=%d, synced_ver=%d",
                _inf_sync_count[0],
                sync_ms,
                getattr(worker, "_buffer_version", -1),
                getattr(worker, "_buffer_synced_version", -1),
            )
        # The copy and every forward consuming it must use the same ordered
        # stream. Custom auxiliary streams need their own final-reader contract.
        with torch.cuda.stream(worker.inference_stream):
            return original_policy_fn(observation)

    servicer.policy_fn = _synced_policy_fn
    logger.info(
        "[WeightSync] Installed inference-level buffer sync on rollout servicer"
    )
