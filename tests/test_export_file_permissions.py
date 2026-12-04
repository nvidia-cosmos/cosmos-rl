# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exported safetensors files keep ordinary, umask-respecting permissions."""

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cosmos_rl.utils import model_export
from cosmos_rl.utils.model_export import finish_model_export, save_safetensors_file
from cosmos_rl.policy.trainer.llm_trainer.llm_trainer import LLMTrainer
from test_model_export_lifecycle import make_trainer


@pytest.fixture
def umask():
    previous = os.umask(0o022)
    yield os.umask
    os.umask(previous)


def mode(path):
    return stat.S_IMODE(Path(path).stat().st_mode)


def private_save_file(tensors, filename, metadata=None):
    """What safetensors >= 0.8 does: rename a 0600 temporary file into place."""
    save_file(tensors, filename, metadata=metadata)
    os.chmod(filename, 0o600)


@pytest.mark.parametrize(
    ("mask", "expected"), [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)]
)
def test_new_file_respects_umask(tmp_path, monkeypatch, umask, mask, expected):
    monkeypatch.setattr(model_export, "save_file", private_save_file)
    shard = tmp_path / "00000.safetensors"
    umask(mask)
    save_safetensors_file({"weight": torch.arange(4)}, shard)
    assert mode(shard) == expected
    torch.testing.assert_close(load_file(shard)["weight"], torch.arange(4))
    assert list(tmp_path.iterdir()) == [shard]


def test_shards_of_one_directory_share_one_probe(tmp_path, monkeypatch, umask):
    monkeypatch.setattr(model_export, "save_file", private_save_file)
    probes = []
    real_open = os.open
    monkeypatch.setattr(
        model_export.os,
        "open",
        lambda path, *args: probes.append(path) or real_open(path, *args),
    )
    umask(0o002)
    for index in range(3):
        save_safetensors_file({"weight": torch.ones(1)}, tmp_path / f"{index}.st")
    assert len(probes) == 1
    assert {mode(tmp_path / f"{index}.st") for index in range(3)} == {0o664}
    # A umask change in the same directory re-probes rather than reusing a stale mode.
    umask(0o077)
    save_safetensors_file({"weight": torch.ones(1)}, tmp_path / "private.st")
    assert mode(tmp_path / "private.st") == 0o600
    assert len(probes) == 2


def test_overwrite_keeps_existing_mode_and_writes_metadata(
    tmp_path, monkeypatch, umask
):
    monkeypatch.setattr(model_export, "save_file", private_save_file)
    shard = tmp_path / "00000.safetensors"
    save_file({"weight": torch.zeros(4)}, shard)
    shard.chmod(0o640)
    umask(0o077)
    save_safetensors_file({"weight": torch.arange(4)}, shard, metadata={"format": "pt"})
    assert mode(shard) == 0o640
    with safe_open(shard, framework="pt") as saved:
        assert saved.metadata() == {"format": "pt"}
        torch.testing.assert_close(saved.get_tensor("weight"), torch.arange(4))


def test_failed_write_leaves_no_probe_or_destination(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr(model_export, "save_file", fail)
    with pytest.raises(OSError, match="write failed"):
        save_safetensors_file({"weight": torch.ones(1)}, tmp_path / "x.safetensors")
    assert list(tmp_path.iterdir()) == []


def test_llm_export_publishes_readable_shards(tmp_path, monkeypatch, umask):
    """The background export thread fixes shard modes before the config is saved."""
    trainer, module = make_trainer(tmp_path, monkeypatch)
    assert module.save_file is save_safetensors_file
    observed = []

    def save_config(path):
        index = json.loads((Path(path) / "model.safetensors.index.json").read_text())
        for name in set(index["weight_map"].values()):
            observed.append((mode(Path(path) / name), load_file(Path(path) / name)))

    trainer.hf_config = SimpleNamespace(save_pretrained=save_config)
    monkeypatch.setattr(model_export, "save_file", private_save_file)
    umask(0o022)
    LLMTrainer.export_safetensors(trainer, str(tmp_path), "export")
    finish_model_export(trainer)

    assert len(observed) == 1
    shard_mode, tensors = observed[0]
    assert shard_mode == 0o644
    torch.testing.assert_close(tensors["weight"], torch.full((1, 2), 3.0))
    assert mode(tmp_path / "export/00000.safetensors") == 0o644


def test_diffusers_export_publishes_readable_shards(tmp_path, monkeypatch, umask):
    from cosmos_rl.policy.trainer.diffusers_trainer import diffusers_trainer as module

    assert module.save_file is save_safetensors_file
    trainer, _ = make_trainer(tmp_path, monkeypatch)
    trainer.model = SimpleNamespace(transformer=trainer.model)
    trainer.is_lora = False
    trainer.max_size_bytes = 1024**3
    monkeypatch.setattr(model_export, "save_file", private_save_file)
    umask(0o002)
    module.DiffusersTrainer.export_safetensors(
        trainer, str(tmp_path), "export", trainable_only=True
    )
    finish_model_export(trainer)
    files = list((tmp_path / "export/transformer").glob("*.safetensors"))
    assert len(files) == 1
    assert mode(files[0]) == 0o664
