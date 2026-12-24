"""Tests for the evaluation runner (fake client, retries, resume)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from phenoclue.evaluation.client import ModelResponse
from phenoclue.evaluation.runner import EvaluationRunner
from phenoclue.utils import read_jsonl

OPTIONS = [
    {"key": "A", "text": "Option alpha", "type": "correct"},
    {"key": "B", "text": "Option beta", "type": "sibling_distractor"},
    {"key": "C", "text": "Option gamma", "type": "lexical_distractor"},
    {"key": "D", "text": "Option delta", "type": "random_distractor"},
]


def _items() -> list[dict[str, Any]]:
    return [
        {
            "item_id": f"item-{index}",
            "benchmark": "phenotype_concept_understanding",
            "task": "synonym",
            "term_id": f"HP:000000{index}",
            "term": f"Term {index}",
            "question": f"Question {index}?",
            "options": OPTIONS,
            "answer_key": "A",
        }
        for index in (1, 2, 3)
    ]


class FakeClient:
    """Scriptable async client used instead of a real API endpoint."""

    def __init__(self, handler: Callable[[str], Any]) -> None:
        self.handler = handler
        self.calls: list[str] = []
        self.closed = False

    async def complete(self, prompt: str) -> ModelResponse:
        self.calls.append(prompt)
        result = self.handler(prompt)
        if isinstance(result, BaseException):
            raise result
        if isinstance(result, ModelResponse):
            return result
        return ModelResponse(content=str(result))

    async def close(self) -> None:
        self.closed = True


def _runner(client: FakeClient, output: Path, **kwargs: Any) -> EvaluationRunner:
    defaults: dict[str, Any] = {
        "model_label": "Fake_Model",
        "model_name": "fake-model",
        "concurrency": 2,
        "max_retries": 0,
        "retry_backoff": 0.0,
        "checkpoint_every": 2,
        "resume": True,
        "logger": logging.getLogger("phenoclue.tests.runner"),
    }
    defaults.update(kwargs)
    return EvaluationRunner(client, output, **defaults)


def test_runner_writes_parsed_records(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    client = FakeClient(lambda prompt: "A" if "Question 1" in prompt else "B")
    summary = asyncio.run(_runner(client, output).run(_items()))
    assert summary.total_items == 3
    assert summary.answered == 3
    assert summary.failed == 0
    assert summary.resumed_skipped == 0

    records = read_jsonl(output)
    assert [record["item_id"] for record in records] == ["item-1", "item-2", "item-3"]
    assert records[0]["predicted_key"] == "A"
    assert records[0]["parse_quality"] == "exact_letter"
    assert records[0]["correct_option_key"] == "A"
    assert records[1]["predicted_key"] == "B"
    assert records[0]["model_label"] == "Fake_Model"
    assert records[0]["error"] is None


def test_runner_retries_transient_errors(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    failures = {"count": 0}

    def handler(prompt: str) -> Any:
        if "Question 2" in prompt and failures["count"] == 0:
            failures["count"] += 1
            return RuntimeError("temporary outage")
        return "A"

    client = FakeClient(handler)
    summary = asyncio.run(
        _runner(client, output, max_retries=1, retry_backoff=0.0).run(_items())
    )
    assert summary.answered == 3
    assert summary.failed == 0
    assert len(client.calls) == 4
    records = read_jsonl(output)
    assert all(record["error"] is None for record in records)


def test_runner_records_persistent_failure(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"

    def handler(prompt: str) -> Any:
        if "Question 2" in prompt:
            return RuntimeError("always broken")
        return "A"

    client = FakeClient(handler)
    summary = asyncio.run(
        _runner(client, output, max_retries=1, retry_backoff=0.0).run(_items())
    )
    assert summary.answered == 2
    assert summary.failed == 1
    records = read_jsonl(output)
    failed = next(record for record in records if record["item_id"] == "item-2")
    assert failed["predicted_key"] is None
    assert failed["parse_quality"] == "unparsed"
    assert "always broken" in failed["error"]


def test_runner_resume_skips_completed_and_retries_failed(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"

    def first_handler(prompt: str) -> Any:
        if "Question 2" in prompt:
            return RuntimeError("temporary")
        return "A"

    first_client = FakeClient(first_handler)
    first_summary = asyncio.run(
        _runner(first_client, output, max_retries=0).run(_items())
    )
    assert first_summary.answered == 2
    assert first_summary.failed == 1

    def second_handler(prompt: str) -> Any:
        if "Question 1" in prompt or "Question 3" in prompt:
            raise AssertionError("Completed items must not be re-run on resume")
        return "B"

    second_client = FakeClient(second_handler)
    second_summary = asyncio.run(
        _runner(second_client, output, max_retries=0).run(_items())
    )
    assert second_summary.resumed_skipped == 2
    assert second_summary.pending_attempted == 1
    assert second_summary.answered == 3
    assert second_summary.failed == 0
    assert second_client.calls == ["Question 2?"]

    records = read_jsonl(output)
    assert [record["item_id"] for record in records] == ["item-1", "item-2", "item-3"]
    assert records[0]["model_answer"] == "A"
    assert records[1]["model_answer"] == "B"
    assert records[2]["model_answer"] == "A"
    assert all(record["error"] is None for record in records)
