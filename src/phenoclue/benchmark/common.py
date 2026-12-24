"""Shared result container and writers for PhenoCLUE benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phenoclue.utils import write_json_atomic, write_jsonl_atomic


@dataclass
class BenchmarkBuildResult:
    """A built benchmark plus its provenance/statistics metadata.

    ``items`` are self-contained evaluation records (prompt, options, answer
    key and task metadata).  ``meta`` describes how many items were built and
    which curation/seed settings produced them.
    """

    items: list[dict[str, Any]]
    meta: dict[str, Any]


def write_benchmark(result: BenchmarkBuildResult, output_path: Path) -> Path:
    """Persist a benchmark as JSON Lines or a single JSON object.

    * ``*.jsonl`` (recommended for large benchmarks): one item per line and a
      sidecar ``<stem>.meta.json`` with the metadata.
    * ``*.json``: one object ``{"meta": ..., "items": [...]}``.

    Returns the path of the file that contains the items.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        write_json_atomic(output_path, {"meta": result.meta, "items": result.items})
        return output_path

    write_jsonl_atomic(output_path, result.items)
    meta_path = output_path.with_suffix(".meta.json")
    write_json_atomic(meta_path, result.meta)
    return output_path


def read_benchmark_meta(path: Path) -> dict[str, Any] | None:
    """Best-effort lookup of benchmark metadata next to an item file.

    Supports the two layouts produced by :func:`write_benchmark`: a sidecar
    ``.meta.json`` for JSONL files and embedded ``meta`` for JSON files.
    Returns ``None`` when no metadata can be found.
    """
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and isinstance(payload.get("meta"), dict):
            return payload["meta"]
        return None

    meta_path = path.with_suffix(".meta.json")
    if not meta_path.exists():
        return None
    with meta_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else None
