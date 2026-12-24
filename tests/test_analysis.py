"""Tests for concept and disease result analysis."""

from __future__ import annotations

from typing import Any

from phenoclue.analysis import (
    analyze_concept_results,
    analyze_disease_results,
    render_concept_markdown,
    render_disease_markdown,
)
from phenoclue.benchmark.constants import (
    BENCHMARK_CONCEPT,
    BENCHMARK_DISEASE,
    EXPRESSION_PREFERRED,
    EXPRESSION_SYNONYM,
    TASK_DEFINITION,
    TASK_SYNONYM,
)

CONCEPT_OPTIONS = [
    {"key": "A", "text": "Correct answer", "type": "correct"},
    {"key": "B", "text": "Lexical distractor", "type": "lexical_distractor"},
    {"key": "C", "text": "Sibling distractor", "type": "sibling_distractor"},
    {"key": "D", "text": "Random distractor", "type": "random_distractor"},
]


def _concept_record(task: str, answer: str, answer_key: str = "A") -> dict[str, Any]:
    return {
        "benchmark": BENCHMARK_CONCEPT,
        "task": task,
        "options": CONCEPT_OPTIONS,
        "answer_key": answer_key,
        "model_answer": answer,
        "model_label": "TestModel",
    }


def test_analyze_concept_results() -> None:
    records = [
        _concept_record(TASK_SYNONYM, "A"),
        _concept_record(TASK_SYNONYM, "The answer is A."),
        _concept_record(TASK_SYNONYM, "C"),
        _concept_record(TASK_SYNONYM, "no idea"),
        _concept_record(TASK_DEFINITION, "B", answer_key="B"),
        _concept_record(TASK_DEFINITION, "D", answer_key="B"),
    ]
    report = analyze_concept_results(records, run_label="demo")
    synonym = report["by_task"][TASK_SYNONYM]
    assert synonym["n"] == 4
    assert synonym["correct"] == 2
    assert synonym["accuracy"] == 0.5
    assert synonym["wrong_answer_sources"]["sibling_distractor"] == 1
    assert synonym["wrong_answer_sources"]["unparsed"] == 1

    definition = report["by_task"][TASK_DEFINITION]
    assert definition["n"] == 2
    assert definition["correct"] == 1
    assert definition["wrong_answer_sources"]["random_distractor"] == 1

    overall = report["overall"]
    assert overall["n"] == 6
    assert overall["correct"] == 3
    assert overall["accuracy"] == 0.5

    markdown = render_concept_markdown(report)
    assert "Phenotype Concept Understanding Report" in markdown
    assert "50.00%" in markdown
    assert TASK_SYNONYM in markdown


DISEASE_OPTIONS = [
    {"key": "A", "text": "Disease A", "type": "correct"},
    {"key": "B", "text": "Disease B", "type": "distractor"},
    {"key": "C", "text": "Disease C", "type": "distractor"},
    {"key": "D", "text": "Disease D", "type": "distractor"},
]


def _disease_record(
    pair_id: str, expression: str, model_answer: str
) -> dict[str, Any]:
    return {
        "benchmark": BENCHMARK_DISEASE,
        "pair_id": pair_id,
        "expression": expression,
        "disease_name": "Disease A",
        "answer_key": "A",
        "options": DISEASE_OPTIONS,
        "model_answer": model_answer,
        "model_label": "TestModel",
    }


def test_analyze_disease_pair_outcomes() -> None:
    records = [
        # Both correct (consistent)
        _disease_record("p1", EXPRESSION_PREFERRED, "A"),
        _disease_record("p1", EXPRESSION_SYNONYM, "A"),
        # Same incorrect prediction (consistent)
        _disease_record("p2", EXPRESSION_PREFERRED, "B"),
        _disease_record("p2", EXPRESSION_SYNONYM, "B"),
        # Preferred correct / synonym incorrect (divergent)
        _disease_record("p3", EXPRESSION_PREFERRED, "A"),
        _disease_record("p3", EXPRESSION_SYNONYM, "B"),
        # Preferred incorrect / synonym correct (divergent)
        _disease_record("p4", EXPRESSION_PREFERRED, "B"),
        _disease_record("p4", EXPRESSION_SYNONYM, "A"),
        # Different incorrect predictions (divergent)
        _disease_record("p5", EXPRESSION_PREFERRED, "B"),
        _disease_record("p5", EXPRESSION_SYNONYM, "C"),
        # Unresolved pair
        _disease_record("p6", EXPRESSION_PREFERRED, "not sure"),
        _disease_record("p6", EXPRESSION_SYNONYM, "not sure"),
    ]
    report = analyze_disease_results(records, run_label="demo")
    paired = report["paired"]
    assert paired["n_pairs_total"] == 6
    assert paired["n_complete"] == 5
    assert paired["n_unresolved"] == 1
    assert paired["category_counts"] == {
        "both_correct": 1,
        "same_incorrect": 1,
        "preferred_correct_synonym_incorrect": 1,
        "preferred_incorrect_synonym_correct": 1,
        "different_incorrect": 1,
    }
    assert paired["consistent_predictions"] == 2
    assert paired["divergent_predictions"] == 3
    assert paired["consistent_prediction_rate"] == 0.4
    assert paired["divergent_prediction_rate"] == 0.6
    assert paired["preferred_accuracy"] == 0.4
    assert paired["synonym_accuracy"] == 0.4
    assert paired["accuracy_gap_pp"] == 0.0
    assert paired["correctness_flip_rate"] == 0.4

    assert report["expressions"][EXPRESSION_PREFERRED]["n"] == 6
    assert report["expressions"][EXPRESSION_SYNONYM]["n"] == 6
    markdown = render_disease_markdown(report)
    assert "Phenotype-to-Disease Inference Report" in markdown
    assert "Consistent predictions" in markdown
    assert "40.00%" in markdown
