# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
from cosmos_rl.dispatcher import run_web_panel as panel
from cosmos_rl.policy.config import Config


def test_controller_metadata_omits_secrets_without_changing_worker_config(monkeypatch):
    config = Config.model_validate(
        {
            "controller_execution_id": "attempt-1",
            "redis": "6379",
            "eth_ips": "worker-host",
            "custom": {
                "payload_transfer": "nccl",
                "endpoint_api_key": "dummy",
                "auth": {
                    "clientSecret": "dummy",
                    "balance_dp_token": False,
                    "aws_access_key_id": "dummy",
                },
                "urls": [
                    "https://example.org/first?X-Amz-Signature=dummy",
                    "https://example.org/second",
                ],
                "nested": [
                    {"Authorization": "dummy", "max_tokens": 10, "hf_token": "dummy"}
                ],
                "secretKey": "dummy",
                "label": "training",
            },
        }
    )
    original = jsonable_encoder(config)
    monkeypatch.setattr(panel, "controller", SimpleNamespace(config=config))
    response = TestClient(panel.app).get("/api/meta")
    assert response.status_code == 200
    value = response.json()["config"]
    assert value["custom"] == {
        "payload_transfer": "nccl",
        "auth": {"balance_dp_token": False},
        "urls": ["https://example.org/second"],
        "nested": [{"max_tokens": 10}],
        "label": "training",
    }
    assert jsonable_encoder(config) == original
    worker = Config.from_dict(value)
    assert worker.redis == "6379"
    assert worker.controller_execution_id == "attempt-1"
    assert worker.eth_ips == "worker-host"


def test_metadata_before_setup_and_url_credentials(monkeypatch):
    controller = SimpleNamespace(config=None)
    monkeypatch.setattr(panel, "controller", controller)
    assert asyncio.run(panel.meta()) == {"config": None}
    controller.config = {
        "custom": {
            "endpoint": "https://user:dummy@example.org/path",
            "api-token": "dummy",
            "url": "https://example.org/?access_token=dummy",
            "public_url": "https://example.org/",
        }
    }
    assert asyncio.run(panel.meta()) == {
        "config": {"custom": {"public_url": "https://example.org/"}}
    }


def test_metadata_handles_acronyms_fragments_and_string_lists(monkeypatch):
    from pydantic import TypeAdapter

    custom = {
        "HFToken": "dummy",
        "APIToken": "dummy",
        "text": "example https://[incomplete",
        "urls": [
            "https://example.org/ok",
            "https://example.org/?X-Amz-Security-Token=dummy",
            "https://example.org/?X-Amz-Credential=dummy",
            "https://example.org/#access_token=dummy",
            "https://example.org/#/callback?access_token=dummy",
        ],
    }
    monkeypatch.setattr(panel, "controller", SimpleNamespace(config={"custom": custom}))
    filtered = asyncio.run(panel.meta())["config"]["custom"]
    assert filtered == {"text": custom["text"], "urls": ["https://example.org/ok"]}
    assert TypeAdapter(list[str]).validate_python(filtered["urls"]) == filtered["urls"]
    assert len(custom["urls"]) == 5
