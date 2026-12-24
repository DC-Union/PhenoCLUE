"""Tests for the two benchmark builders."""

from __future__ import annotations

from typing import Any

from phenoclue.benchmark import (
    BenchmarkBuildResult,
    build_concept_benchmark,
    build_disease_benchmark,
)
from phenoclue.benchmark.constants import (
    BENCHMARK_CONCEPT,
    BENCHMARK_DISEASE,
    CONCEPT_TASKS,
    EXPRESSION_PREFERRED,
    EXPRESSION_SYNONYM,
    OPTION_CORRECT,
    TASK_DEFINITION,
    TASK_DIRECT_PARENT,
    TASK_SYNONYM,
)
from phenoclue.config import BenchmarkConfig
from phenoclue.knowledge import DiseaseKnowledgeBase, HPOKnowledgeBase


def test_concept_benchmark_items_are_well_formed(hpo_kb: HPOKnowledgeBase) -> None:
    result = build_concept_benchmark(hpo_kb, benchmark_config=BenchmarkConfig(seed=2026))
    assert result.meta["benchmark"] == BENCHMARK_CONCEPT
    assert result.items
    assert result.meta["total_items"] == len(result.items)
    assert result.meta["stats"]["built_by_task"][TASK_DEFINITION] > 0
    assert result.meta["stats"]["built_by_task"][TASK_SYNONYM] > 0
    assert result.meta["stats"]["built_by_task"][TASK_DIRECT_PARENT] > 0

    seen_ids: set[str] = set()
    for item in result.items:
        assert item["item_id"] not in seen_ids
        seen_ids.add(item["item_id"])
        assert item["benchmark"] == BENCHMARK_CONCEPT
        assert item["task"] in CONCEPT_TASKS
        options = item["options"]
        assert len(options) == 4
        assert [option["key"] for option in options] == ["A", "B", "C", "D"]
        texts = [option["text"].lower() for option in options]
        assert len(set(texts)) == 4
        correct_options = [o for o in options if o["type"] == OPTION_CORRECT]
        assert len(correct_options) == 1
        correct_option = correct_options[0]
        assert item["answer_key"] == correct_option["key"]
        assert item["answer_text"] == correct_option["text"]

        target = hpo_kb.get(item["term_id"])
        assert target is not None
        if item["task"] == TASK_DEFINITION:
            assert item["answer_text"] == target.definition
        elif item["task"] == TASK_SYNONYM:
            assert item["answer_text"] in target.synonym_texts(("exact",))
            assert correct_option["id"] == target.id
        else:
            parents = hpo_kb.informative_parents(target.id, frozenset({"HP:0000001"}))
            assert correct_option["id"] in parents
            # Other direct parents must never appear as distractors.
            option_ids = {option["id"] for option in options if option["type"] != OPTION_CORRECT}
            assert option_ids.isdisjoint(set(parents))


def test_concept_benchmark_is_deterministic(hpo_kb: HPOKnowledgeBase) -> None:
    first = build_concept_benchmark(hpo_kb, benchmark_config=BenchmarkConfig(seed=7))
    second = build_concept_benchmark(hpo_kb, benchmark_config=BenchmarkConfig(seed=7))
    assert first.items == second.items
    assert first.meta == second.meta


def test_concept_benchmark_limit_per_task(hpo_kb: HPOKnowledgeBase) -> None:
    result = build_concept_benchmark(
        hpo_kb, benchmark_config=BenchmarkConfig(seed=1), limit_per_task=1
    )
    assert len(result.items) == 3
    assert {item["task"] for item in result.items} == set(CONCEPT_TASKS)


def _raw_disease(
    database_id: str,
    disease_name: str,
    *,
    preferred: str,
    synonym: str | None = None,
    noise: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Create a synthetic master disease record."""
    noise = noise if noise is not None else [
        ("OMIM:900001", "Distractor disease one"),
        ("OMIM:900002", "Distractor disease two"),
        ("OMIM:900003", "Distractor disease three"),
    ]
    return {
        "database_id": database_id,
        "disease_name": disease_name,
        "clinical_description": preferred,
        "clinical_description_replacement": synonym,
        "phenotypes": [
            {
                "hpo_id": "HP:0000545",
                "label": "Myopia",
                "replacement_synonym": "Near sightedness",
                "dissimilarity_score": 0.8,
            }
        ],
        "noise_diseases": [
            {"database_id": db_id, "disease_name": name, "rank": index + 1}
            for index, (db_id, name) in enumerate(noise)
        ],
    }


def test_disease_benchmark_builds_paired_items_and_filters_ambiguous_cases() -> None:
    raw_records = [
        _raw_disease(
            "OMIM:1",
            "Disease One",
            preferred="Clinical features include Myopia.",
            synonym="Clinical features include Near sightedness.",
        ),
        _raw_disease(
            "OMIM:2",
            "Disease Two",
            preferred="Same profile both times.",
            synonym="same profile both times.",
        ),
        _raw_disease(
            "OMIM:3",
            "Disease Three",
            preferred="Clinical features include Myopia.",
            synonym="Clinical features include Near sightedness.",
            noise=[
                ("OMIM:3", "Disease Three"),  # duplicate of correct name
                ("OMIM:900002", "Distractor disease two"),
                ("OMIM:900003", "Distractor disease three"),
            ],
        ),
        _raw_disease(
            "OMIM:4",
            "Disease Four",
            preferred="Clinical features include Myopia.",
            synonym="Clinical features include Near sightedness.",
            noise=[("OMIM:900001", "Distractor disease one")],
        ),
    ]
    kb = DiseaseKnowledgeBase.from_records(raw_records, source="synthetic")
    assert len(kb) == 4
    assert kb.phenotype_to_diseases()["HP:0000545"] == (
        "OMIM:1",
        "OMIM:2",
        "OMIM:3",
        "OMIM:4",
    )

    result = build_disease_benchmark(kb, benchmark_config=BenchmarkConfig(seed=2026))
    stats = result.meta["stats"]
    assert stats["pairs_built"] == 1
    assert stats["items_built"] == 2
    assert stats["skipped_identical_profiles"] == 1
    assert stats["skipped_duplicate_options"] == 1
    assert stats["skipped_insufficient_options"] == 1
    assert result.meta["benchmark"] == BENCHMARK_DISEASE

    preferred_item = next(
        item for item in result.items if item["expression"] == EXPRESSION_PREFERRED
    )
    synonym_item = next(
        item for item in result.items if item["expression"] == EXPRESSION_SYNONYM
    )
    assert preferred_item["pair_id"] == synonym_item["pair_id"] == "OMIM:1"
    assert preferred_item["options"] == synonym_item["options"]
    assert preferred_item["answer_key"] == synonym_item["answer_key"]
    assert preferred_item["profile"] == "Clinical features include Myopia."
    assert synonym_item["profile"] == "Clinical features include Near sightedness."
    assert preferred_item["phenotype_mapping"][0]["preferred"] == "Myopia"
    assert preferred_item["phenotype_mapping"][0]["synonym"] == "Near sightedness"
    assert len(preferred_item["options"]) == 4
    assert preferred_item["question"].count("Disease One") == 1

    rebuild = build_disease_benchmark(kb, benchmark_config=BenchmarkConfig(seed=2026))
    assert rebuild.items == result.items


def test_disease_benchmark_limit_pairs() -> None:
    raw_records = [
        _raw_disease(
            f"OMIM:{index}",
            f"Disease {index}",
            preferred=f"Preferred profile for disease {index}.",
            synonym=f"Synonym profile for disease {index}.",
            noise=[
                (f"OMIM:9{index}1", f"Noise A {index}"),
                (f"OMIM:9{index}2", f"Noise B {index}"),
                (f"OMIM:9{index}3", f"Noise C {index}"),
            ],
        )
        for index in range(3)
    ]
    kb = DiseaseKnowledgeBase.from_records(raw_records)
    result: BenchmarkBuildResult = build_disease_benchmark(
        kb, benchmark_config=BenchmarkConfig(seed=3), limit_pairs=1
    )
    assert result.meta["stats"]["pairs_built"] == 1
    assert len(result.items) == 2
