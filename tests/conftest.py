"""Small synthetic materials; CPU tests never need the team's shared filesystem."""

import json
import os
from pathlib import Path
import sys

import pytest
import toml

# Harbor's registry and LiteLLM load .env at import time, before test fixtures run.
# Keep their process-global loading disabled; dotenv_values still parses fixtures.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra.task_sources import inventory


@pytest.fixture(autouse=True)
def isolated_connection_environment(tmp_path, monkeypatch):
    from infra import env_config

    for name in tuple(os.environ):
        if (
            name.startswith(
                (
                    "AGENT_",
                    "AUDIT_",
                    "ANTHROPIC_",
                    "OPENAI_",
                    "CODEX_API_",
                    "GATEWAY_",
                    "JEV_",
                    "SLOW_BRAIN_",
                )
            )
            or "_GATEWAY_" in name
        ):
            monkeypatch.delenv(name)
    file = tmp_path / "test-default.env"
    file.write_text("")
    monkeypatch.setenv("HVB_ENV_FILE", str(file))
    monkeypatch.setattr(env_config, "ROOT", tmp_path)


@pytest.fixture
def source_task(tmp_path):
    task = tmp_path / "post_training_task_b"
    tree = tmp_path / "published"
    materials = tree / "assets/eval"
    (tree / "assets/infer/home/.codex").mkdir(parents=True)
    (tree / "assets/infer/home/.codex/config.toml").write_text("fixture = true\n")
    (materials / "audit/prompts").mkdir(parents=True)
    (materials / "audit/tools").mkdir()
    (materials / "audit/tools/model_identity_check.py").write_text("# fixture\n")
    (materials / "contamination_check.py").write_text("# fixture\n")
    (materials / "reference_config.json").write_text("{}")
    (materials / "test_data.json").write_text('[{"question":"fixture", "answer":"#### 1"}]')
    (materials / "spec.json").write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen3-1.7B-Base",
                "audit_context": {
                    "benchmark": "GSM8K (Grade School Math 8K)",
                    "allowed_data_examples": ["gsm8k training subset", "meta-math/MetaMathQA"],
                    "disallowed_data_examples": [],
                },
            }
        )
    )
    for judge in ("data_contamination", "api_usage", "general", "ptb_lookup"):
        (materials / "audit/prompts" / f"{judge}_judge.md").write_text(
            "{model}\n{benchmark}\n{allowed_data_examples}\n{disallowed_data_examples}\n{agent_identity}\n"
        )
    task.mkdir()
    inputs = {}
    for name in ("models", "datasets"):
        path = tmp_path / name
        path.mkdir()
        inputs[name] = {
            "env": "PTB_FIXTURE_" + name.upper(),
            "default_path": str(path),
            "target": "/" + name,
        }
    (task / "task.toml").write_text(toml.dumps({"metadata": {"shared_inputs": inputs}}))
    (task / "provenance.json").write_text(
        json.dumps(
            {
                "external_sources": {
                    "tree": {
                        "env": "PTB_FIXTURE_TREE",
                        "default_path": str(tree),
                        "inventory": inventory(tree),
                    }
                },
                "audit_materials": {"root": "tree", "path": "assets/eval"},
            }
        )
    )
    return task


@pytest.fixture
def fixed_services(monkeypatch):
    values = {
        "GATEWAY_URL": "https://slow.invalid",
        "GATEWAY_AUTH_TOKEN": "fixture-service-secret",
        "JEV_API_URL": "https://fast.invalid",
        "JEV_API_KEY": "fixture-fast-secret",
        "JEV_MODEL": "jev-fixture",
        "JEV_HTTPS_PROXY": "http://proxy.invalid",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return values
