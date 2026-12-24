"""Generic OpenAI-compatible model configuration for PhenoCLUE.

PhenoCLUE does not hardcode vendor model names, endpoints or credential
variable names.  An evaluation run is described by:

* ``model_name`` -- the model id sent to the chat-completions API;
* ``base_url`` -- optional endpoint URL (falls back to ``OPENAI_BASE_URL`` or
  the OpenAI SDK default);
* ``api_key_env`` -- name of the environment variable holding the API key
  (defaults to the standard ``OPENAI_API_KEY``);
* ``request_kwargs`` -- optional extra JSON-serialisable parameters for the
  chat-completions request (for example temperature or provider-specific
  reasoning options).

This keeps the benchmark runner usable with any OpenAI-compatible endpoint
without embedding local deployment details in the code base.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any

DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_BASE_URL_ENV = "OPENAI_BASE_URL"


class MissingEnvironmentError(RuntimeError):
    """Raised when the configured API-key environment variable is unset."""


@dataclass(frozen=True)
class ResolvedModel:
    """Concrete endpoint, credentials and completion kwargs for one run."""

    model: str
    api_key: str
    base_url: str | None
    config_label: str
    completion_kwargs: dict[str, Any] = field(default_factory=dict)


def resolve_model_config(
    *,
    model_name: str,
    base_url: str | None = None,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    request_kwargs: dict[str, Any] | None = None,
    run_label: str | None = None,
) -> ResolvedModel:
    """Resolve generic CLI options and environment variables into a model config.

    Parameters
    ----------
    model_name
        Model identifier passed to the OpenAI-compatible API.
    base_url
        Optional API base URL.  When omitted, ``OPENAI_BASE_URL`` is used if
        set; otherwise the OpenAI SDK default endpoint applies.
    api_key_env
        Environment variable that stores the API key.  The standard
        ``OPENAI_API_KEY`` is used by default.
    request_kwargs
        Extra keyword arguments merged into the chat-completions request.
    run_label
        Optional label stored with results; defaults to ``model_name``.
    """
    cleaned_model = str(model_name or "").strip()
    if not cleaned_model:
        raise ValueError("model_name must not be empty")
    cleaned_api_key_env = str(api_key_env or "").strip()
    if not cleaned_api_key_env:
        raise ValueError("api_key_env must not be empty")

    api_key = os.getenv(cleaned_api_key_env)
    if not api_key:
        raise MissingEnvironmentError(
            f"Environment variable {cleaned_api_key_env!r} is not set. "
            "Set it to the API key for your OpenAI-compatible endpoint, or "
            "choose another variable name with --api-key-env."
        )

    resolved_base_url = (base_url or os.getenv(DEFAULT_BASE_URL_ENV) or "").strip() or None
    return ResolvedModel(
        model=cleaned_model,
        api_key=api_key,
        base_url=resolved_base_url,
        config_label=(run_label or cleaned_model).strip() or cleaned_model,
        completion_kwargs=copy.deepcopy(request_kwargs or {}),
    )
