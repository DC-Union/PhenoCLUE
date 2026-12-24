"""Stage 3a of PhenoCLUE: phenotype concept understanding benchmark.

Builds three multiple-choice task types for each curated HPO concept:

``definition``
    "Select the most accurate definition for the phenotype term '<label>'."
    Correct option is the concept's own definition; distractors are the
    definitions of a sibling, a lexically similar concept and a random concept.

``synonym``
    "Select the most accurate synonym for the medical term '<label>'."
    Correct option is a sampled exact synonym from HPO; distractor options are
    concept labels chosen by the same sibling/lexical/random strategy.

``direct_parent``
    "Select the most accurate direct parent term for the medical term
    '<label>'."  Correct option is a direct ``is_a`` parent; all other parents
    of the target are excluded from the options so the answer is unique among
    the four choices.

Option order is shuffled with a per-item seed derived from
``(benchmark_seed, task, term_id)``, so rebuilding produces identical items
while the correct answer is uniformly distributed over A-D.
"""

from __future__ import annotations

import random
from typing import Any

from phenoclue.benchmark.common import BenchmarkBuildResult
from phenoclue.benchmark.constants import (
    BENCHMARK_CONCEPT,
    CONCEPT_TASKS,
    DISTRACTOR_LEXICAL,
    DISTRACTOR_RANDOM,
    DISTRACTOR_SIBLING,
    OPTION_CORRECT,
    TASK_DEFINITION,
    TASK_DIRECT_PARENT,
    TASK_SYNONYM,
)
from phenoclue.benchmark.curation import CuratedConcept, curate_concepts
from phenoclue.benchmark.distractors import DistractorSelector
from phenoclue.config import BenchmarkConfig, CurationConfig
from phenoclue.knowledge.hpo import Concept, HPOKnowledgeBase
from phenoclue.utils import normalize_key, normalize_text, stable_int_seed

# Question stems shown before the option list.
_QUESTION_STEMS: dict[str, str] = {
    TASK_DEFINITION: (
        "You are a medical expert. Please select the most accurate definition "
        "for the phenotype term '{term}'."
    ),
    TASK_SYNONYM: (
        "You are a medical expert, please select the most accurate synonym "
        "for the medical term '{term}'."
    ),
    TASK_DIRECT_PARENT: (
        "You are a medical expert, please select the most accurate direct parent "
        "term for the medical term '{term}'."
    ),
}

_OPTION_KEYS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def build_concept_prompt(question_stem: str, options: list[dict[str, Any]]) -> str:
    """Render the final MCQ prompt sent to a model.

    The prompt places the question first, then one option per line, then the
    explicit output constraint ``Return only the option letter`` used in the
    overview figure.
    """
    option_lines = "\n".join(f"{option['key']}. {option['text']}" for option in options)
    return (
        f"{question_stem}\n\n"
        f"Options:\n{option_lines}\n\n"
        "Return only the option letter (A, B, C, or D)."
    )


def build_concept_benchmark(
    kb: HPOKnowledgeBase,
    *,
    curation_config: CurationConfig | None = None,
    benchmark_config: BenchmarkConfig | None = None,
    limit_per_task: int | None = None,
) -> BenchmarkBuildResult:
    """Build the full phenotype concept understanding benchmark.

    Parameters
    ----------
    kb
        Parsed HPO knowledge base.
    curation_config
        Thresholds for concept filtering and synonym predicates.
    benchmark_config
        Seed and option count.
    limit_per_task
        Optional cap on the number of items built for each task (useful for
        smoke tests); ``None`` builds every eligible concept.
    """
    cfg = curation_config or CurationConfig()
    bcfg = benchmark_config or BenchmarkConfig()
    curation = curate_concepts(kb, cfg)
    selector = DistractorSelector(curation.all_concepts(), seed=bcfg.seed)

    stats: dict[str, Any] = {
        "curation": curation.stats,
        "built_by_task": {task: 0 for task in CONCEPT_TASKS},
        "skipped_by_task": {task: 0 for task in CONCEPT_TASKS},
        "distractor_kind_counts": {
            DISTRACTOR_SIBLING: 0,
            DISTRACTOR_LEXICAL: 0,
            DISTRACTOR_RANDOM: 0,
        },
        "fallback_items": 0,
        "answer_position_counts": {key: 0 for key in _OPTION_KEYS[: bcfg.options_per_item]},
        "limit_per_task": limit_per_task,
    }
    items: list[dict[str, Any]] = []

    for task in CONCEPT_TASKS:
        eligible = curation.eligible(task)
        built_for_task = 0
        for curated in eligible:
            if limit_per_task is not None and built_for_task >= limit_per_task:
                break
            item, kind_counts, fallback = _build_one_item(
                curated, task, kb, selector, cfg, bcfg
            )
            if item is None:
                stats["skipped_by_task"][task] += 1
                continue
            items.append(item)
            built_for_task += 1
            stats["built_by_task"][task] += 1
            stats["answer_position_counts"][item["answer_key"]] += 1
            for kind, count in kind_counts.items():
                stats["distractor_kind_counts"][kind] += count
            if fallback:
                stats["fallback_items"] += 1

    meta: dict[str, Any] = {
        "benchmark": BENCHMARK_CONCEPT,
        "source": kb.source,
        "seed": bcfg.seed,
        "options_per_item": bcfg.options_per_item,
        "curation_config": {
            "min_label_length": cfg.min_label_length,
            "max_label_length": cfg.max_label_length,
            "min_definition_length": cfg.min_definition_length,
            "synonym_predicates": list(cfg.synonym_predicates),
            "excluded_ids": sorted(cfg.excluded_ids),
        },
        "stats": stats,
        "total_items": len(items),
    }
    return BenchmarkBuildResult(items=items, meta=meta)


def _build_one_item(
    curated: CuratedConcept,
    task: str,
    kb: HPOKnowledgeBase,
    selector: DistractorSelector,
    curation_config: CurationConfig,
    benchmark_config: BenchmarkConfig,
) -> tuple[dict[str, Any] | None, dict[str, int], bool]:
    """Build a single MCQ item.

    Returns ``(item_or_none, distractor_kind_counts, fallback_used)``.  ``None``
    means the concept could not yield three valid distractors and is counted
    as skipped in the build statistics.
    """
    target = curated.concept
    seed = benchmark_config.seed

    # Determine the correct answer text, its concept id and the task-specific
    # rendering/exclusion rules.
    if task == TASK_DEFINITION:
        if not target.definition:
            return None, {}, False
        correct_text = target.definition
        correct_concept_id = target.id
        answer_source = "definition"
        render = _render_definition
        exclude_ids: set[str] = {target.id}
        exclude_text_keys: set[str] = set()
        min_text_length = curation_config.min_definition_length
    elif task == TASK_SYNONYM:
        synonyms = target.synonym_texts(curation_config.synonym_predicates)
        if not synonyms:
            return None, {}, False
        rng = random.Random(stable_int_seed(seed, task, target.id, "correct"))
        correct_text = rng.choice(synonyms)
        correct_concept_id = target.id
        answer_source = "synonym"
        render = _render_label
        exclude_ids = {target.id}
        # All synonyms of the target are alternative correct answers; the
        # selector also filters them, and the label itself is never an option.
        exclude_text_keys = set(synonyms)
        exclude_text_keys.add(target.label)
        min_text_length = 0
    elif task == TASK_DIRECT_PARENT:
        parents = kb.informative_parents(target.id, curation_config.excluded_ids)
        if not parents:
            return None, {}, False
        rng = random.Random(stable_int_seed(seed, task, target.id, "correct"))
        parent_id = rng.choice(parents)
        parent = kb.get(parent_id)
        if parent is None:
            return None, {}, False
        correct_text = parent.label
        correct_concept_id = parent.id
        answer_source = "direct_parent"
        render = _render_label
        # Exclude the target and *every* direct parent from being distractors.
        exclude_ids = {target.id, *parents}
        exclude_text_keys = set()
        min_text_length = 0
    else:
        raise ValueError(f"Unknown concept task: {task}")

    distractors = selector.select(
        target,
        task=task,
        correct_text=correct_text,
        count=benchmark_config.options_per_item - 1,
        render=render,
        exclude_ids=exclude_ids,
        exclude_text_keys=exclude_text_keys,
        min_text_length=min_text_length,
    )
    required_distractors = benchmark_config.options_per_item - 1
    if len(distractors) != required_distractors:
        return None, {}, False

    # Assemble options, verify uniqueness, and shuffle the order.
    raw_options: list[dict[str, Any]] = [
        {
            "text": normalize_text(correct_text),
            "type": OPTION_CORRECT,
            "id": correct_concept_id,
            "source": answer_source,
            "is_correct": True,
        }
    ]
    kind_counts: dict[str, int] = {
        DISTRACTOR_SIBLING: 0,
        DISTRACTOR_LEXICAL: 0,
        DISTRACTOR_RANDOM: 0,
    }
    for distractor in distractors:
        raw_options.append(
            {
                "text": normalize_text(distractor.text),
                "type": distractor.kind,
                "id": distractor.concept_id,
                "source": distractor.kind,
                "is_correct": False,
            }
        )
        kind_counts[distractor.kind] = kind_counts.get(distractor.kind, 0) + 1

    option_keys = [normalize_key(option["text"]) for option in raw_options]
    if len(set(option_keys)) != len(option_keys):
        # Defensive check: duplicate option texts would make scoring ambiguous.
        return None, {}, False

    order_rng = random.Random(stable_int_seed(seed, "option_order", task, target.id))
    order_rng.shuffle(raw_options)
    options: list[dict[str, Any]] = []
    answer_key: str | None = None
    for index, raw_option in enumerate(raw_options):
        key = _OPTION_KEYS[index]
        option = {
            "key": key,
            "text": raw_option["text"],
            "type": raw_option["type"],
            "id": raw_option["id"],
            "source": raw_option["source"],
        }
        if raw_option["is_correct"]:
            answer_key = key
        options.append(option)
    if answer_key is None:
        raise RuntimeError("Internal error: correct option was lost during shuffling")

    stem = _QUESTION_STEMS[task].format(term=target.label)
    question = build_concept_prompt(stem, options)
    fallback_used = any(count == 0 for count in kind_counts.values())

    item: dict[str, Any] = {
        "item_id": f"{task}::{target.id}",
        "benchmark": BENCHMARK_CONCEPT,
        "task": task,
        "term_id": target.id,
        "term": target.label,
        "question": question,
        "options": options,
        "answer_key": answer_key,
        "answer_id": correct_concept_id,
        "answer_text": normalize_text(correct_text),
        "answer_source": answer_source,
    }
    return item, kind_counts, fallback_used


def _render_label(concept: Concept) -> str:
    """Render a concept label as option text."""
    return concept.label


def _render_definition(concept: Concept) -> str:
    """Render a concept definition as option text (empty when unavailable)."""
    return concept.definition or ""
