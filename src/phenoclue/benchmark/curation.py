"""Stage 1 of PhenoCLUE: concept curation and filtering.

Starting from the raw HPO knowledge base, this module applies deterministic
quality filters (deprecated concepts, unusable labels, duplicate labels) and
computes task-level eligibility for the three concept-understanding tasks:

* ``definition``    -- a non-trivial definition exists;
* ``synonym``       -- at least one accepted synonym differs from the label;
* ``direct_parent`` -- at least one informative direct ``is_a`` parent exists.

Only concepts eligible for at least one task are retained for downstream
distractor selection and benchmark construction.  All dropped cases are counted
and exemplified so a benchmark build stays auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from phenoclue.benchmark.constants import (
    CONCEPT_TASKS,
    TASK_DEFINITION,
    TASK_DIRECT_PARENT,
    TASK_SYNONYM,
)
from phenoclue.config import CurationConfig
from phenoclue.knowledge.hpo import Concept, HPOKnowledgeBase
from phenoclue.utils import normalize_key, normalize_text

# Maximum number of example ids listed per drop reason in curation statistics.
_MAX_EXAMPLES = 10


@dataclass(frozen=True)
class CuratedConcept:
    """A retained HPO concept together with the tasks it is evaluable for."""

    concept: Concept
    tasks: tuple[str, ...]

    def eligible_for(self, task: str) -> bool:
        """True when this concept passes the task-specific eligibility rule."""
        return task in self.tasks


@dataclass
class CurationResult:
    """Output of :func:`curate_concepts` with audit statistics."""

    concepts: tuple[CuratedConcept, ...]
    stats: dict[str, Any] = field(default_factory=dict)
    dropped_examples: dict[str, list[str]] = field(default_factory=dict)

    def eligible(self, task: str) -> list[CuratedConcept]:
        """Return retained concepts eligible for ``task`` in deterministic order."""
        return [item for item in self.concepts if item.eligible_for(task)]

    def all_concepts(self) -> tuple[Concept, ...]:
        """Return the underlying :class:`Concept` objects for the selector pool."""
        return tuple(item.concept for item in self.concepts)

    @property
    def by_task_counts(self) -> dict[str, int]:
        """Number of retained concepts eligible for each concept task."""
        return {task: len(self.eligible(task)) for task in CONCEPT_TASKS}


def curate_concepts(
    kb: HPOKnowledgeBase,
    config: CurationConfig | None = None,
) -> CurationResult:
    """Filter the HPO knowledge base to evaluable concepts.

    Filters are applied in a fixed order so statistics are mutually exclusive:

    1. deprecated concepts;
    2. explicitly excluded ids (the ontology root ``HP:0000001``);
    3. labels outside the configured length bounds or otherwise empty;
    4. concepts whose normalised label is shared by another retained concept
       (ambiguous MCQ options must have unique texts);
    5. concepts that are not eligible for any of the three concept tasks.
    """
    cfg = config or CurationConfig()
    stats: dict[str, Any] = {
        "input_concepts": len(kb),
        "deprecated": 0,
        "excluded_id": 0,
        "invalid_label": 0,
        "duplicate_label": 0,
        "no_eligible_task": 0,
        "retained_concepts": 0,
        "eligible_by_task": {task: 0 for task in CONCEPT_TASKS},
    }
    dropped_examples: dict[str, list[str]] = {}

    def record_drop(reason: str, concept: Concept) -> None:
        stats[reason] += 1
        dropped_examples.setdefault(reason, [])
        if len(dropped_examples[reason]) < _MAX_EXAMPLES:
            dropped_examples[reason].append(f"{concept.id} ({concept.label})")

    # First pass: structural filters (deprecated / excluded / invalid label).
    structural_survivors: list[tuple[Concept, str]] = []
    for concept in kb.concepts.values():
        if concept.deprecated:
            record_drop("deprecated", concept)
            continue
        if concept.id in cfg.excluded_ids:
            record_drop("excluded_id", concept)
            continue
        label = normalize_text(concept.label)
        if not (cfg.min_label_length <= len(label) <= cfg.max_label_length):
            record_drop("invalid_label", concept)
            continue
        structural_survivors.append((concept, normalize_key(label)))

    # Second pass: duplicate labels.  Count across all structural survivors so
    # that BOTH members of a duplicated pair are dropped rather than silently
    # keeping whichever happens to sort first.
    label_counts: dict[str, int] = {}
    for _, label_key in structural_survivors:
        label_counts[label_key] = label_counts.get(label_key, 0) + 1

    unique_survivors: list[Concept] = []
    for concept, label_key in structural_survivors:
        if label_counts[label_key] > 1:
            record_drop("duplicate_label", concept)
            continue
        unique_survivors.append(concept)

    # Third pass: task eligibility.
    retained: list[CuratedConcept] = []
    for concept in unique_survivors:
        tasks = evaluate_concept_tasks(kb, concept, cfg)
        if not tasks:
            record_drop("no_eligible_task", concept)
            continue
        retained.append(CuratedConcept(concept=concept, tasks=tasks))

    retained.sort(key=lambda item: item.concept.id)
    stats["retained_concepts"] = len(retained)
    for task in CONCEPT_TASKS:
        stats["eligible_by_task"][task] = sum(task in item.tasks for item in retained)

    return CurationResult(concepts=tuple(retained), stats=stats, dropped_examples=dropped_examples)


def evaluate_concept_tasks(
    kb: HPOKnowledgeBase,
    concept: Concept,
    config: CurationConfig | None = None,
) -> tuple[str, ...]:
    """Return the concept tasks for which ``concept`` is evaluable.

    The check for ``direct_parent`` uses informative parents (root excluded),
    while the check for ``synonym`` uses only the configured synonym relations
    (exact synonyms by default).  Eligibility is purely concept-local; whether
    three valid distractors exist is decided later by the selector.
    """
    cfg = config or CurationConfig()
    tasks: list[str] = []

    if concept.definition and len(concept.definition) >= cfg.min_definition_length:
        tasks.append(TASK_DEFINITION)

    if concept.synonym_texts(cfg.synonym_predicates):
        tasks.append(TASK_SYNONYM)

    if kb.informative_parents(concept.id, cfg.excluded_ids):
        tasks.append(TASK_DIRECT_PARENT)

    # Preserve canonical task order regardless of how many checks pass.
    return tuple(task for task in CONCEPT_TASKS if task in tasks)
