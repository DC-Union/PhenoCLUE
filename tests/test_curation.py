"""Tests for stage 1: concept curation and filtering."""

from __future__ import annotations

from phenoclue.benchmark.constants import (
    TASK_DEFINITION,
    TASK_DIRECT_PARENT,
    TASK_SYNONYM,
)
from phenoclue.benchmark.curation import curate_concepts
from phenoclue.config import CurationConfig
from phenoclue.knowledge.hpo import HPOKnowledgeBase


def test_curation_filters_deprecated_excluded_invalid_and_duplicate_labels(
    hpo_kb: HPOKnowledgeBase,
) -> None:
    result = curate_concepts(hpo_kb, CurationConfig())
    retained_ids = {item.concept.id for item in result.concepts}

    assert "HP:0000001" not in retained_ids  # excluded root
    assert "HP:0000503" not in retained_ids  # deprecated
    assert "HP:0000504" not in retained_ids  # duplicate label pair
    assert "HP:0000505" not in retained_ids
    assert "HP:0000506" not in retained_ids  # label too short
    assert {"HP:0000545", "HP:0000547", "HP:0000548"} <= retained_ids

    stats = result.stats
    assert stats["input_concepts"] == 14
    assert stats["deprecated"] == 1
    assert stats["excluded_id"] == 1
    assert stats["invalid_label"] == 1
    assert stats["duplicate_label"] == 2
    assert stats["retained_concepts"] == len(result.concepts)


def test_task_eligibility_flags(hpo_kb: HPOKnowledgeBase) -> None:
    result = curate_concepts(hpo_kb, CurationConfig())
    by_id = {item.concept.id: item for item in result.concepts}

    myopia = by_id["HP:0000545"]
    assert myopia.eligible_for(TASK_DEFINITION)
    assert myopia.eligible_for(TASK_SYNONYM)
    assert myopia.eligible_for(TASK_DIRECT_PARENT)

    # "Phenotypic abnormality" has a definition and an informative child, but
    # its only parent is the excluded root and it has no exact synonym.
    top = by_id["HP:0000118"]
    assert top.tasks == (TASK_DEFINITION,)

    assert result.by_task_counts[TASK_SYNONYM] == sum(
        TASK_SYNONYM in item.tasks for item in result.concepts
    )


def test_unknown_synonym_predicate_returns_empty_synonym_task(
    hpo_kb: HPOKnowledgeBase,
) -> None:
    config = CurationConfig(synonym_predicates=("related",))
    result = curate_concepts(hpo_kb, config)
    by_id = {item.concept.id: item for item in result.concepts}
    assert TASK_SYNONYM not in by_id["HP:0000545"].tasks
