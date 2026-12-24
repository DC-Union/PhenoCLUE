"""Concurrent LLM evaluation runner with timeout, retry and resume support.

The runner accepts any object implementing :class:`PromptClient`, so the same
execution logic is used for real models and for offline unit tests.  Results are
persisted as JSON Lines and rewritten atomically at checkpoints; a resumed run
skips items already answered successfully and retries items whose earlier
record carried an error.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phenoclue.evaluation.client import ModelResponse, PromptClient
from phenoclue.evaluation.parser import parse_model_answer
from phenoclue.utils import read_json_records, write_jsonl_atomic

# Fields copied from benchmark items into result records.  Profile text and
# phenotype mappings are intentionally omitted from results because the prompt
# already contains the profile and the benchmark file remains the source of
# mapping metadata; this keeps result files substantially smaller.
_RESULT_SNAPSHOT_FIELDS: tuple[str, ...] = (
    "item_id",
    "pair_id",
    "benchmark",
    "task",
    "term_id",
    "term",
    "database_id",
    "disease_name",
    "expression",
    "profile_label",
    "question",
    "options",
    "answer_key",
    "correct_option_key",
    "answer_id",
    "answer_text",
    "answer_source",
)


@dataclass
class RunSummary:
    """Aggregate outcome of an evaluation run."""

    total_items: int
    answered: int
    failed: int
    resumed_skipped: int
    pending_attempted: int
    elapsed_seconds: float
    output_path: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "total_items": self.total_items,
            "answered": self.answered,
            "failed": self.failed,
            "resumed_skipped": self.resumed_skipped,
            "pending_attempted": self.pending_attempted,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "output_path": self.output_path,
        }


class EvaluationRunner:
    """Evaluate benchmark items against a model client."""

    def __init__(
        self,
        client: PromptClient,
        output_path: Path,
        *,
        model_label: str,
        model_name: str,
        concurrency: int = 8,
        request_timeout: float = 2048.0,
        max_retries: int = 2,
        retry_backoff: float = 2.0,
        checkpoint_every: int = 100,
        resume: bool = True,
        logger: logging.Logger | None = None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be >= 1")
        self.client = client
        self.output_path = Path(output_path)
        self.model_label = model_label
        self.model_name = model_name
        self.concurrency = concurrency
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.checkpoint_every = checkpoint_every
        self.resume = resume
        self.logger = logger or logging.getLogger("phenoclue.runner")

    async def run(self, items: list[dict[str, Any]]) -> RunSummary:
        """Evaluate all ``items`` and return a run summary."""
        started_at = time.monotonic()
        _validate_items(items)
        item_ids = [str(item["item_id"]) for item in items]
        current_item_ids = set(item_ids)

        existing_records: dict[str, dict[str, Any]] = {}
        if self.resume and self.output_path.exists():
            existing_records = self._load_resume_records(current_item_ids)
            self.logger.info(
                "Resume enabled: %d/%d items already answered in %s",
                len(existing_records),
                len(items),
                self.output_path,
            )

        pending = [item for item in items if str(item["item_id"]) not in existing_records]
        resumed_skipped = len(items) - len(pending)
        if not pending:
            self.logger.info("All %d items already completed; nothing to do", len(items))
            self._persist(items, existing_records)
            return RunSummary(
                total_items=len(items),
                answered=sum(not record.get("error") for record in existing_records.values()),
                failed=sum(bool(record.get("error")) for record in existing_records.values()),
                resumed_skipped=resumed_skipped,
                pending_attempted=0,
                elapsed_seconds=time.monotonic() - started_at,
                output_path=str(self.output_path),
            )

        self.logger.info(
            "Starting evaluation: total=%d pending=%d resumed_skipped=%d concurrency=%d",
            len(items),
            len(pending),
            resumed_skipped,
            self.concurrency,
        )

        records: dict[str, dict[str, Any]] = dict(existing_records)
        semaphore = asyncio.Semaphore(self.concurrency)

        async def evaluate_one(item: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                return await self._evaluate_item(item)

        tasks = [asyncio.create_task(evaluate_one(item)) for item in pending]
        completed_pending = 0
        try:
            for future in asyncio.as_completed(tasks):
                record = await future
                records[str(record["item_id"])] = record
                completed_pending += 1
                if completed_pending % self.checkpoint_every == 0:
                    self._persist(items, records)
                    self.logger.info(
                        "Checkpoint: %d/%d pending items processed (total saved=%d)",
                        completed_pending,
                        len(pending),
                        len(records),
                    )
        except asyncio.CancelledError:
            # Persist everything completed so far before propagating cancellation.
            self._persist(items, records)
            self.logger.warning("Evaluation cancelled; partial results saved")
            raise

        self._persist(items, records)
        answered = sum(not record.get("error") for record in records.values())
        failed = sum(bool(record.get("error")) for record in records.values())
        elapsed = time.monotonic() - started_at
        self.logger.info(
            "Evaluation finished: answered=%d failed=%d elapsed=%.1fs output=%s",
            answered,
            failed,
            elapsed,
            self.output_path,
        )
        return RunSummary(
            total_items=len(items),
            answered=answered,
            failed=failed,
            resumed_skipped=resumed_skipped,
            pending_attempted=completed_pending,
            elapsed_seconds=elapsed,
            output_path=str(self.output_path),
        )

    def _load_resume_records(self, current_item_ids: set[str]) -> dict[str, dict[str, Any]]:
        """Load successful prior records compatible with the current run.

        Records from a different model configuration are ignored, and records
        carrying an ``error`` are dropped so failed calls are retried.  Only
        records whose ``item_id`` is part of the current item list are kept.
        """
        try:
            loaded = read_json_records(self.output_path)
        except (OSError, ValueError) as exc:
            self.logger.warning("Cannot read resume file %s: %s", self.output_path, exc)
            return {}

        compatible: dict[str, dict[str, Any]] = {}
        for record in loaded:
            item_id = str(record.get("item_id", ""))
            if item_id not in current_item_ids:
                continue
            if record.get("model_label") not in (None, self.model_label):
                self.logger.warning(
                    "Ignoring resume record for different model_label %r (expected %r)",
                    record.get("model_label"),
                    self.model_label,
                )
                return {}
            if record.get("error"):
                continue
            compatible[item_id] = record
        return compatible

    def _persist(self, items: list[dict[str, Any]], records: dict[str, dict[str, Any]]) -> None:
        """Atomically write all known records in benchmark item order."""
        ordered = [
            records[str(item["item_id"])]
            for item in items
            if str(item["item_id"]) in records
        ]
        write_jsonl_atomic(self.output_path, ordered)

    async def _evaluate_item(self, item: dict[str, Any]) -> dict[str, Any]:
        """Run one item with retries and produce its result record."""
        item_id = str(item["item_id"])
        prompt = str(item.get("question", ""))
        raw_options = item.get("options")
        options: list[dict[str, Any]] = (
            [option for option in raw_options if isinstance(option, dict)]
            if isinstance(raw_options, list)
            else []
        )
        started = time.monotonic()
        last_error: Exception | None = None
        response: ModelResponse | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = await asyncio.wait_for(
                    self.client.complete(prompt), timeout=self.request_timeout
                )
                break
            except Exception as exc:  # noqa: BLE001 - every backend failure is retried/reported
                last_error = exc
                if attempt < self.max_retries:
                    delay = self.retry_backoff * (2**attempt)
                    self.logger.warning(
                        "Item %s attempt %d/%d failed: %s: %s; retrying in %.1fs",
                        item_id,
                        attempt + 1,
                        self.max_retries + 1,
                        type(exc).__name__,
                        exc,
                        delay,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                else:
                    self.logger.error(
                        "Item %s failed after %d attempts: %s: %s",
                        item_id,
                        self.max_retries + 1,
                        type(exc).__name__,
                        exc,
                    )

        latency_ms = round((time.monotonic() - started) * 1000, 3)
        base_record = {
            field: item[field] for field in _RESULT_SNAPSHOT_FIELDS if field in item
        }
        # Keep both answer-key aliases present for downstream consumers: concept
        # benchmarks use ``answer_key`` while legacy downstream records use
        # ``correct_option_key``.
        resolved_answer_key = item.get("answer_key") or item.get("correct_option_key")
        if resolved_answer_key is not None:
            base_record["answer_key"] = resolved_answer_key
            base_record["correct_option_key"] = resolved_answer_key
        base_record.update(
            {
                "model_label": self.model_label,
                "model_name": self.model_name,
                "latency_ms": latency_ms,
                "finished_at_utc": datetime.now(UTC).isoformat(),
            }
        )

        if response is None:
            error = last_error or RuntimeError("Unknown evaluation error")
            base_record.update(
                {
                    "model_answer": "",
                    "model_reasoning": None,
                    "model_finish_reason": None,
                    "predicted_key": None,
                    "predicted_text": None,
                    "predicted_text_key": None,
                    "parse_quality": "unparsed",
                    "parse_matched_by": "request failed",
                    "parse_needs_review": True,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            return base_record

        parsed = parse_model_answer(response.content, options)
        base_record.update(
            {
                "model_answer": response.content,
                "model_reasoning": response.reasoning,
                "model_finish_reason": response.finish_reason,
                "predicted_key": parsed.letter,
                "predicted_text": parsed.text,
                "predicted_text_key": parsed.text_key,
                "parse_quality": parsed.quality,
                "parse_matched_by": parsed.matched_by,
                "parse_needs_review": parsed.needs_review,
                "error": None,
            }
        )
        return base_record


def _validate_items(items: list[dict[str, Any]]) -> None:
    """Ensure every item has a unique ``item_id``, a prompt and options."""
    if not items:
        raise ValueError("No benchmark items to evaluate")
    seen: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Item {index} is not a JSON object")
        item_id = item.get("item_id")
        if not item_id:
            raise ValueError(f"Item {index} is missing 'item_id'")
        if str(item_id) in seen:
            raise ValueError(f"Duplicate item_id {item_id!r} at item {index}")
        seen.add(str(item_id))
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Item {item_id!r} is missing a non-empty 'question'")
        if not isinstance(item.get("options"), list) or not item["options"]:
            raise ValueError(f"Item {item_id!r} is missing a non-empty 'options' list")
