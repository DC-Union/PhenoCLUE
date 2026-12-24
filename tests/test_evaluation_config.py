"""Tests for generic OpenAI-compatible model configuration."""

from __future__ import annotations

import pytest

from phenoclue.evaluation.models import (
    MissingEnvironmentError,
    resolve_model_config,
)


def test_resolve_model_config_with_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")

    resolved = resolve_model_config(model_name="demo-model")
    assert resolved.model == "demo-model"
    assert resolved.api_key == "test-key"
    assert resolved.base_url == "https://example.invalid/v1"
    assert resolved.config_label == "demo-model"
    assert resolved.completion_kwargs == {}


def test_resolve_model_config_with_custom_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUSTOM_KEY", "custom-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    resolved = resolve_model_config(
        model_name="custom-model",
        base_url="https://api.example.invalid/v1",
        api_key_env="CUSTOM_KEY",
        request_kwargs={"temperature": 0, "extra_body": {"top_k": 3}},
        run_label="custom-run",
    )
    assert resolved.api_key == "custom-secret"
    assert resolved.base_url == "https://api.example.invalid/v1"
    assert resolved.config_label == "custom-run"
    assert resolved.completion_kwargs == {
        "temperature": 0,
        "extra_body": {"top_k": 3},
    }


def test_resolve_model_config_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingEnvironmentError):
        resolve_model_config(model_name="demo-model")


def test_resolve_model_config_rejects_empty_model_name() -> None:
    with pytest.raises(ValueError):
        resolve_model_config(model_name="  ")
