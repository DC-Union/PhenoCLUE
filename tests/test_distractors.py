"""Tests for stage 2: sibling / lexical / random distractor selection."""

from __future__ import annotations

from phenoclue.benchmark.constants import (
    DISTRACTOR_LEXICAL,
    DISTRACTOR_RANDOM,
    DISTRACTOR_SIBLING,
    TASK_DEFINITION,
    TASK_DIRECT_PARENT,
    TASK_SYNONYM,
)
from phenoclue.benchmark.curation import curate_concepts
from phenoclue.benchmark.distractors import DistractorSelector
from phenoclue.knowledge.hpo import HPOKnowledgeBase


def _selector(kb: HPOKnowledgeBase) -> DistractorSelector:
    curation = curate_concepts(kb)
    return DistractorSelector(curation.all_concepts(), seed=2026)


def test_selects_three_distinct_typed_distractors(hpo_kb: HPOKnowledgeBase) -> None:
    selector = _selector(hpo_kb)
    myopia = hpo_kb.get("HP:0000545")
    assert myopia is not None

    candidates = selector.select(
        myopia,
        task=TASK_SYNONYM,
        correct_text="Near sightedness",
        count=3,
        exclude_ids={myopia.id},
    )
    assert len(candidates) == 3
    kinds = {candidate.kind for candidate in candidates}
    assert kinds == {DISTRACTOR_SIBLING, DISTRACTOR_LEXICAL, DISTRACTOR_RANDOM}

    sibling = next(c for c in candidates if c.kind == DISTRACTOR_SIBLING)
    assert sibling.concept_id in {"HP:0000547", "HP:0000548"}
    lexical = next(c for c in candidates if c.kind == DISTRACTOR_LEXICAL)
    assert lexical.concept_id == "HP:0000546"

    texts = {candidate.text for candidate in candidates}
    assert len(texts) == 3
    assert "Near sightedness" not in texts
    assert "Nearsightedness" not in texts
    assert "Myopia" not in texts
    assert "Short sight" not in texts


def test_selection_is_deterministic(hpo_kb: HPOKnowledgeBase) -> None:
    selector = _selector(hpo_kb)
    myopia = hpo_kb.get("HP:0000545")
    assert myopia is not None
    first = selector.select(
        myopia, task=TASK_SYNONYM, correct_text="Near sightedness", exclude_ids={myopia.id}
    )
    second = selector.select(
        myopia, task=TASK_SYNONYM, correct_text="Near sightedness", exclude_ids={myopia.id}
    )
    assert first == second


def test_direct_parent_task_excludes_all_parents(hpo_kb: HPOKnowledgeBase) -> None:
    selector = _selector(hpo_kb)
    myopia = hpo_kb.get("HP:0000545")
    assert myopia is not None
    candidates = selector.select(
        myopia,
        task=TASK_DIRECT_PARENT,
        correct_text="Abnormality of refraction",
        exclude_ids={myopia.id, "HP:0000539"},
    )
    assert len(candidates) == 3
    assert all(candidate.concept_id not in myopia.parents for candidate in candidates)
    assert all(candidate.text != "Abnormality of refraction" for candidate in candidates)


def test_definition_renderer_uses_definition_text(hpo_kb: HPOKnowledgeBase) -> None:
    selector = _selector(hpo_kb)
    myopia = hpo_kb.get("HP:0000545")
    assert myopia is not None and myopia.definition is not None
    candidates = selector.select(
        myopia,
        task=TASK_DEFINITION,
        correct_text=myopia.definition,
        exclude_ids={myopia.id},
        render=lambda concept: concept.definition or "",
        min_text_length=20,
    )
    assert len(candidates) == 3
    assert all(len(candidate.text) >= 20 for candidate in candidates)
    assert all(candidate.text != myopia.definition for candidate in candidates)
