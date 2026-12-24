"""Analysis of paired phenotype-to-disease inference results.

For every disease pair the preferred-term profile and the synonym-replaced
profile are compared after parsing both responses into predicted disease
identities.  The headline metric is **prediction consistency**: did the two
semantically equivalent profiles lead to the same disease prediction?

Complete pairs (both responses parsed) are partitioned into five mutually
exclusive outcome categories, plus a separate ``unresolved`` bucket when at
least one response could not be parsed.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from phenoclue.analysis.scoring import ScoredPrediction, score_record
from phenoclue.benchmark.constants import (
    BENCHMARK_DISEASE,
    EXPRESSION_PREFERRED,
    EXPRESSION_SYNONYM,
    PAIRED_EXPRESSIONS,
)
from phenoclue.evaluation.parser import QUALITY_ORDER

CATEGORY_BOTH_CORRECT = "both_correct"
CATEGORY_SAME_INCORRECT = "same_incorrect"
CATEGORY_PREFERRED_ONLY = "preferred_correct_synonym_incorrect"
CATEGORY_SYNONYM_ONLY = "preferred_incorrect_synonym_correct"
CATEGORY_DIFFERENT_INCORRECT = "different_incorrect"
CATEGORY_UNRESOLVED = "unresolved"
CATEGORY_ORDER: tuple[str, ...] = (
    CATEGORY_BOTH_CORRECT,
    CATEGORY_SAME_INCORRECT,
    CATEGORY_PREFERRED_ONLY,
    CATEGORY_SYNONYM_ONLY,
    CATEGORY_DIFFERENT_INCORRECT,
)
CATEGORY_LABELS: dict[str, str] = {
    CATEGORY_BOTH_CORRECT: "Both correct",
    CATEGORY_SAME_INCORRECT: "Same incorrect prediction",
    CATEGORY_PREFERRED_ONLY: "Preferred correct / synonym incorrect",
    CATEGORY_SYNONYM_ONLY: "Preferred incorrect / synonym correct",
    CATEGORY_DIFFERENT_INCORRECT: "Different incorrect predictions",
    CATEGORY_UNRESOLVED: "Unresolved (unparsed response)",
}


def analyze_disease_results(
    records: list[dict[str, Any]], *, run_label: str | None = None
) -> dict[str, Any]:
    """Analyze a phenotype-to-disease inference result file."""
    expression_records: dict[str, list[dict[str, Any]]] = {expr: [] for expr in PAIRED_EXPRESSIONS}
    pairs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    missing_pair_id = 0

    for record in records:
        expression = str(record.get("expression") or "")
        if expression in expression_records:
            expression_records[expression].append(record)
        pair_id = record.get("pair_id")
        if not pair_id:
            missing_pair_id += 1
            continue
        pairs.setdefault(str(pair_id), {}).setdefault(expression, []).append(record)

    expression_summaries = {
        expression: _summarize_expression(expression_records[expression])
        for expression in PAIRED_EXPRESSIONS
    }

    category_counts: Counter[str] = Counter()
    incomplete_pairs = 0
    unresolved_pairs = 0

    for pair_map in pairs.values():
        preferred_records = pair_map.get(EXPRESSION_PREFERRED) or []
        synonym_records = pair_map.get(EXPRESSION_SYNONYM) or []
        if not preferred_records or not synonym_records:
            incomplete_pairs += 1
            continue
        preferred_scored = score_record(_choose_record(preferred_records))
        synonym_scored = score_record(_choose_record(synonym_records))
        category = _classify_pair(preferred_scored, synonym_scored)
        category_counts[category] += 1
        if category == CATEGORY_UNRESOLVED:
            unresolved_pairs += 1

    complete_pairs = sum(category_counts.get(category, 0) for category in CATEGORY_ORDER)
    consistent = category_counts.get(CATEGORY_BOTH_CORRECT, 0) + category_counts.get(
        CATEGORY_SAME_INCORRECT, 0
    )
    divergent = complete_pairs - consistent

    preferred_correct = category_counts.get(CATEGORY_BOTH_CORRECT, 0) + category_counts.get(
        CATEGORY_PREFERRED_ONLY, 0
    )
    synonym_correct = category_counts.get(CATEGORY_BOTH_CORRECT, 0) + category_counts.get(
        CATEGORY_SYNONYM_ONLY, 0
    )
    preferred_accuracy = preferred_correct / complete_pairs if complete_pairs else 0.0
    synonym_accuracy = synonym_correct / complete_pairs if complete_pairs else 0.0
    flips = category_counts.get(CATEGORY_PREFERRED_ONLY, 0) + category_counts.get(
        CATEGORY_SYNONYM_ONLY, 0
    )

    paired = {
        "n_pairs_total": len(pairs),
        "n_complete": complete_pairs,
        "n_unresolved": unresolved_pairs,
        "n_incomplete": incomplete_pairs,
        "category_counts": {
            category: category_counts.get(category, 0) for category in CATEGORY_ORDER
        },
        "category_rates": {
            category: (category_counts.get(category, 0) / complete_pairs if complete_pairs else 0.0)
            for category in CATEGORY_ORDER
        },
        "consistent_predictions": consistent,
        "divergent_predictions": divergent,
        "consistent_prediction_rate": consistent / complete_pairs if complete_pairs else 0.0,
        "divergent_prediction_rate": divergent / complete_pairs if complete_pairs else 0.0,
        "preferred_correct": preferred_correct,
        "synonym_correct": synonym_correct,
        "preferred_accuracy": preferred_accuracy,
        "synonym_accuracy": synonym_accuracy,
        "accuracy_gap_pp": (preferred_accuracy - synonym_accuracy) * 100.0,
        "correctness_flip_rate": flips / complete_pairs if complete_pairs else 0.0,
    }

    return {
        "benchmark": BENCHMARK_DISEASE,
        "run": run_label,
        "n_records": len(records),
        "missing_pair_id_records": missing_pair_id,
        "error_records": sum(bool(record.get("error")) for record in records),
        "expressions": expression_summaries,
        "paired": paired,
    }


def _choose_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick one record if duplicates exist; prefer successful records."""
    for record in reversed(records):
        if not record.get("error"):
            return record
    return records[-1]


def _is_correct(scored: ScoredPrediction) -> bool:
    """Primary disease-task correctness: disease identity when available."""
    if scored.correct_by_disease is not None:
        return scored.correct_by_disease
    return scored.correct_by_letter


def _classify_pair(
    preferred: ScoredPrediction, synonym: ScoredPrediction
) -> str:
    """Classify the joint outcome of a preferred/synonym prediction pair."""
    if not preferred.parsed or not synonym.parsed:
        return CATEGORY_UNRESOLVED

    preferred_correct = _is_correct(preferred)
    synonym_correct = _is_correct(synonym)
    same_prediction = bool(
        preferred.text_key and synonym.text_key and preferred.text_key == synonym.text_key
    )

    if preferred_correct and synonym_correct:
        return CATEGORY_BOTH_CORRECT
    if preferred_correct and not synonym_correct:
        return CATEGORY_PREFERRED_ONLY
    if not preferred_correct and synonym_correct:
        return CATEGORY_SYNONYM_ONLY
    if same_prediction:
        return CATEGORY_SAME_INCORRECT
    return CATEGORY_DIFFERENT_INCORRECT


def _summarize_expression(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize parse quality and accuracy for one expression variant."""
    total = len(records)
    parsed = 0
    correct_letter = 0
    correct_disease = 0
    quality_counts: Counter[str] = Counter()

    for record in records:
        scored = score_record(record)
        quality_counts[scored.quality] += 1
        if scored.parsed:
            parsed += 1
        if scored.correct_by_letter:
            correct_letter += 1
        if _is_correct(scored):
            correct_disease += 1

    return {
        "n": total,
        "parsed": parsed,
        "parsed_rate": parsed / total if total else 0.0,
        "correct": correct_disease,
        "accuracy": correct_disease / total if total else 0.0,
        "correct_by_letter": correct_letter,
        "accuracy_by_letter": correct_letter / total if total else 0.0,
        "errors": sum(bool(record.get("error")) for record in records),
        "parse_quality_counts": {
            quality: quality_counts.get(quality, 0)
            for quality in (*QUALITY_ORDER, *sorted(set(quality_counts) - set(QUALITY_ORDER)))
        },
    }


def _format_rate(value: float) -> str:
    """Format a 0..1 rate as a percentage with two decimals."""
    return f"{value * 100:.2f}%"


def render_disease_markdown(report: dict[str, Any]) -> str:
    """Render a phenotype-to-disease analysis report as Markdown."""
    paired = report["paired"]
    run_label = report.get("run") or "unattributed run"
    lines: list[str] = [
        "# PhenoCLUE — Phenotype-to-Disease Inference Report",
        "",
        f"- Run: `{run_label}`",
        f"- Benchmark: `{report.get('benchmark', BENCHMARK_DISEASE)}`",
        f"- Records: {report.get('n_records', 0)}",
        "",
        "## Prediction consistency",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Complete pairs | {paired['n_complete']} |",
        f"| Consistent predictions | {paired['consistent_predictions']} "
        f"({_format_rate(paired['consistent_prediction_rate'])}) |",
        f"| Divergent predictions | {paired['divergent_predictions']} "
        f"({_format_rate(paired['divergent_prediction_rate'])}) |",
        f"| Accuracy — preferred-term profile | {_format_rate(paired['preferred_accuracy'])} |",
        f"| Accuracy — synonym-replaced profile | {_format_rate(paired['synonym_accuracy'])} |",
        f"| Accuracy gap (preferred − synonym) | {paired['accuracy_gap_pp']:+.2f} pp |",
        f"| Correctness flip rate | {_format_rate(paired['correctness_flip_rate'])} |",
        f"| Unresolved pairs (unparsed) | {paired['n_unresolved']} |",
        f"| Incomplete pairs (one expression missing) | {paired['n_incomplete']} |",
        "",
        "## Paired prediction outcomes",
        "",
        "| Outcome | Count | Share of complete pairs |",
        "|---|---:|---:|",
    ]
    for category in CATEGORY_ORDER:
        count = paired["category_counts"].get(category, 0)
        lines.append(
            f"| {CATEGORY_LABELS[category]} | {count} | "
            f"{_format_rate(paired['category_rates'].get(category, 0.0))} |"
        )

    lines.extend(
        [
            "",
            "## Per-expression summary",
            "",
            "| Expression | N | Parsed | Accuracy | Unparsed |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for expression in PAIRED_EXPRESSIONS:
        summary = report["expressions"].get(expression, {})
        n = int(summary.get("n", 0))
        unparsed = int(summary.get("parse_quality_counts", {}).get("unparsed", 0))
        lines.append(
            f"| {expression} | {n} | {summary.get('parsed', 0)} "
            f"({_format_rate(summary.get('parsed_rate', 0.0))}) | "
            f"{_format_rate(summary.get('accuracy', 0.0))} | {unparsed} |"
        )
    lines.append("")
    return "\n".join(lines)
