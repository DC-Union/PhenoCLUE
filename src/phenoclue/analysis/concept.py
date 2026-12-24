"""Analysis and Markdown reporting for phenotype concept understanding runs."""

from __future__ import annotations

from collections import Counter
from typing import Any

from phenoclue.analysis.scoring import option_type_for_letter, score_record
from phenoclue.benchmark.constants import (
    BENCHMARK_CONCEPT,
    CONCEPT_TASKS,
    DISTRACTOR_LEXICAL,
    DISTRACTOR_RANDOM,
    DISTRACTOR_SIBLING,
)
from phenoclue.evaluation.parser import QUALITY_ORDER


def analyze_concept_results(
    records: list[dict[str, Any]], *, run_label: str | None = None
) -> dict[str, Any]:
    """Compute accuracy and error-source statistics per concept task."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        task = str(record.get("task") or "unknown")
        grouped.setdefault(task, []).append(record)

    ordered_tasks = [task for task in CONCEPT_TASKS if task in grouped]
    ordered_tasks.extend(sorted(task for task in grouped if task not in CONCEPT_TASKS))

    by_task: dict[str, dict[str, Any]] = {}
    for task in ordered_tasks:
        by_task[task] = _summarize_task(grouped[task])

    overall = _summarize_records(records)
    report: dict[str, Any] = {
        "benchmark": BENCHMARK_CONCEPT,
        "run": run_label,
        "n_records": len(records),
        "overall": overall,
        "by_task": by_task,
    }
    return report


def _summarize_task(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one task subset (all records sharing a ``task`` value)."""
    summary = _summarize_records(records)
    return summary


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute counts, accuracy, parse quality and wrong-option sources."""
    total = len(records)
    correct = 0
    parsed_count = 0
    error_count = 0
    quality_counts: Counter[str] = Counter()
    wrong_sources: Counter[str] = Counter()

    for record in records:
        scored = score_record(record)
        quality_counts[scored.quality] += 1
        if scored.error:
            error_count += 1
        if scored.letter is not None:
            parsed_count += 1
        if scored.correct_by_letter:
            correct += 1
        else:
            source = option_type_for_letter(record, scored.letter)
            if source is None:
                source = "unparsed"
            wrong_sources[source] += 1

    wrong = total - correct
    return {
        "n": total,
        "correct": correct,
        "wrong": wrong,
        "accuracy": correct / total if total else 0.0,
        "parsed": parsed_count,
        "parsed_rate": parsed_count / total if total else 0.0,
        "errors": error_count,
        "parse_quality_counts": {
            quality: quality_counts.get(quality, 0)
            for quality in (*QUALITY_ORDER, *sorted(set(quality_counts) - set(QUALITY_ORDER)))
        },
        "wrong_answer_sources": {
            DISTRACTOR_SIBLING: wrong_sources.get(DISTRACTOR_SIBLING, 0),
            DISTRACTOR_LEXICAL: wrong_sources.get(DISTRACTOR_LEXICAL, 0),
            DISTRACTOR_RANDOM: wrong_sources.get(DISTRACTOR_RANDOM, 0),
            "unparsed": wrong_sources.get("unparsed", 0),
            "other": sum(
                count
                for source, count in wrong_sources.items()
                if source
                not in {
                    DISTRACTOR_SIBLING,
                    DISTRACTOR_LEXICAL,
                    DISTRACTOR_RANDOM,
                    "unparsed",
                }
            ),
        },
        "wrong_answer_source_rates": {
            source: (count / wrong if wrong else 0.0)
            for source, count in (
                (DISTRACTOR_SIBLING, wrong_sources.get(DISTRACTOR_SIBLING, 0)),
                (DISTRACTOR_LEXICAL, wrong_sources.get(DISTRACTOR_LEXICAL, 0)),
                (DISTRACTOR_RANDOM, wrong_sources.get(DISTRACTOR_RANDOM, 0)),
                ("unparsed", wrong_sources.get("unparsed", 0)),
            )
        },
    }


def _format_rate(value: float) -> str:
    """Format a 0..1 rate as a percentage with two decimals."""
    return f"{value * 100:.2f}%"


def render_concept_markdown(report: dict[str, Any]) -> str:
    """Render a concept-understanding analysis report as Markdown."""
    run_label = report.get("run") or "unattributed run"
    lines: list[str] = [
        "# PhenoCLUE — Phenotype Concept Understanding Report",
        "",
        f"- Run: `{run_label}`",
        f"- Benchmark: `{report.get('benchmark', BENCHMARK_CONCEPT)}`",
        f"- Records: {report.get('n_records', 0)}",
        "",
        "## Accuracy by task",
        "",
        "| Task | N | Correct | Accuracy | Unparsed |",
        "|---|---:|---:|---:|---:|",
    ]

    def row(label: str, summary: dict[str, Any]) -> str:
        unparsed = int(summary["parse_quality_counts"].get("unparsed", 0))
        return (
            f"| {label} | {summary['n']} | {summary['correct']} | "
            f"{_format_rate(summary['accuracy'])} | {unparsed} |"
        )

    for task, summary in report.get("by_task", {}).items():
        lines.append(row(task, summary))
    lines.append(row("**Overall**", report["overall"]))

    lines.extend(
        [
            "",
            "## Wrong-answer option sources",
            "",
            "The table shows which distractor type a wrong answer selected.",
            "",
            "| Task | Sibling | Lexical | Random | Unparsed |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for task, summary in report.get("by_task", {}).items():
        counts = summary["wrong_answer_sources"]
        total_wrong = max(1, summary["wrong"])
        lines.append(
            f"| {task} | {counts.get(DISTRACTOR_SIBLING, 0)} "
            f"({_format_rate(counts.get(DISTRACTOR_SIBLING, 0) / total_wrong)}) | "
            f"{counts.get(DISTRACTOR_LEXICAL, 0)} "
            f"({_format_rate(counts.get(DISTRACTOR_LEXICAL, 0) / total_wrong)}) | "
            f"{counts.get(DISTRACTOR_RANDOM, 0)} "
            f"({_format_rate(counts.get(DISTRACTOR_RANDOM, 0) / total_wrong)}) | "
            f"{counts.get('unparsed', 0)} "
            f"({_format_rate(counts.get('unparsed', 0) / total_wrong)}) |"
        )
    counts = report["overall"]["wrong_answer_sources"]
    total_wrong_overall = max(1, report["overall"]["wrong"])
    lines.append(
        f"| **Overall** | {counts.get(DISTRACTOR_SIBLING, 0)} "
        f"({_format_rate(counts.get(DISTRACTOR_SIBLING, 0) / total_wrong_overall)}) | "
        f"{counts.get(DISTRACTOR_LEXICAL, 0)} "
        f"({_format_rate(counts.get(DISTRACTOR_LEXICAL, 0) / total_wrong_overall)}) | "
        f"{counts.get(DISTRACTOR_RANDOM, 0)} "
        f"({_format_rate(counts.get(DISTRACTOR_RANDOM, 0) / total_wrong_overall)}) | "
        f"{counts.get('unparsed', 0)} "
        f"({_format_rate(counts.get('unparsed', 0) / total_wrong_overall)}) |"
    )

    lines.extend(
        [
            "",
            "## Parse quality (overall)",
            "",
            "| Quality | Count |",
            "|---|---:|",
        ]
    )
    for quality, count in report["overall"]["parse_quality_counts"].items():
        lines.append(f"| {quality} | {count} |")
    lines.append("")
    return "\n".join(lines)
