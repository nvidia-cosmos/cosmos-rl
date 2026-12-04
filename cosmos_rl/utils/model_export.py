# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owned model-export tasks: completion and failures belong to the trainer."""

import functools
import threading
import os
import stat
import uuid

from safetensors.torch import save_file


def save_safetensors_file(tensors, filename, metadata=None):
    """Write a safetensors file with ordinary file permissions.

    safetensors >= 0.8 writes a private temporary file and renames it over the
    destination, so the file ends up mode 0600 regardless of the umask, and a
    replaced file loses its previous mode. Other members of the output
    directory's group then cannot read the export. Keep an existing file's
    mode; give a new file the mode an ordinary create would.
    """
    try:
        mode = stat.S_IMODE(os.stat(filename).st_mode)
    except FileNotFoundError:
        mode = _new_file_mode(
            os.path.dirname(os.path.abspath(filename)), _current_umask_key()
        )
    save_file(tensors, filename, metadata=metadata)
    os.chmod(filename, mode)


def _current_umask_key():
    """Read the process umask without toggling it, so cache keys stay fresh."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status:
            for line in status:
                if line.startswith("Umask:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


@functools.lru_cache(maxsize=64)
def _new_file_mode(directory, umask_key=None):
    """Mode of a file freshly created in ``directory`` (umask and default ACL applied).

    Probing a file avoids os.umask(), which is process-wide and not safe to
    toggle from the background export thread. One probe per directory serves
    every shard of an export while the umask is unchanged.
    """
    del umask_key
    probe = os.path.join(directory, f".{uuid.uuid4().hex}.mode")
    fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        return stat.S_IMODE(os.fstat(fd).st_mode)
    finally:
        os.close(fd)
        os.unlink(probe)


def staged_export_path(destination, token=None):
    """A sibling on the same filesystem; never expose a half-written export."""
    return f"{destination}.incomplete-{token or uuid.uuid4().hex}"


def publish_export_directory(staged, destination):
    """Publish a complete directory; preserve an overwritten export for recovery.

    Replacement has a short missing-path window, never a partial-directory
    window. A process crash in that window leaves the previous sibling intact.
    Concurrent writers to the same destination are not supported.
    """
    previous = None
    if os.path.lexists(destination):
        previous = f"{destination}.previous-{uuid.uuid4().hex}"
        os.replace(destination, previous)
    try:
        os.replace(staged, destination)
    except BaseException:
        if previous is not None and not os.path.lexists(destination):
            os.replace(previous, destination)
        raise
    return destination


class ModelExportThread(threading.Thread):
    """A join observes writer/upload failures instead of reporting clean exit."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.error = None

    def run(self):
        try:
            super().run()
        except BaseException as error:
            self.error = error

    def join(self, timeout=None):
        super().join(timeout)
        if not self.is_alive() and self.error is not None:
            raise RuntimeError("Model export failed") from self.error


def finish_model_export(trainer):
    thread = getattr(trainer, "upload_thread", None)
    if thread is not None:
        thread.join()
        trainer.upload_thread = None


def finish_checkpoint_writes(trainer):
    """Drain both independent owners, even when one of their writers failed."""
    errors = []
    try:
        finish_model_export(trainer)
    except Exception as error:
        errors.append(error)
    manager = getattr(trainer, "ckpt_manager", None)
    if manager is not None and hasattr(manager, "finalize"):
        try:
            manager.finalize()
        except Exception as error:
            errors.append(error)
    if errors:
        raise RuntimeError(
            "Checkpoint/export finalization failed: " + "; ".join(map(str, errors))
        ) from errors[0]
