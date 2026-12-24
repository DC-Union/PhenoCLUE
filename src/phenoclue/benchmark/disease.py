"""Stage 3b of PhenoCLUE: phenotype-to-disease inference benchmark.

For each disease record, the same four disease options are presented under two
semantically equivalent phenotype expressions:

``preferred``
    Clinical description written with preferred HPO terms.
``synonym_replaced``
    The same description after replacing phenotypes with synonyms.

The two items of a pair share the identical option objects, option order, and
correct answer key.  Comparing the model's predictions on a pair answers the
overview question: *equivalent phenotype expressions -> consistent disease
predictions?*

Cases whose two profiles are identical, whose distractor list has fewer than
three diseases, or whose four option names contain duplicates are skipped and
counted in the build metadata so ambiguous items never enter the benchmark.
"""

from __future__ import annotations

import random
from typing import Any

from phenoclue.benchmark.common import BenchmarkBuildResult
from phenoclue.benchmark.constants import (
    BENCHMARK_DISEASE,
    EXPRESSION_PREFERRED,
    EXPRESSION_SYNONYM,
    PAIRED_EXPRESSIONS,
)
from phenoclue.config import BenchmarkConfig
from phenoclue.knowledge.disease import DiseaseKnowledgeBase, DiseaseRecord
from phenoclue.utils import normalize_key, normalize_text, stable_int_seed

_TASK_DISEASE = "disease_inference"
_OPTION_KEYS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_PROFILE_LABELS = {
    EXPRESSION_PREFERRED: "Preferred-term profile",
    EXPRESSION_SYNONYM: "Synonym-replaced profile",
}


def build_disease_prompt(profile: str, options: list[dict[str, Any]]) -> str:
    """Render the four-option disease inference prompt for one profile."""
    option_lines = "\n".join(f"{option['key']}. {option['text']}" for option in options)
    return (
        "You are a medical expert. Given the following clinical description of a "
        "disease, select the most likely disease name from the options below.\n\n"
        f"Clinical Description:\n{profile}\n\n"
        f"Options:\n{option_lines}\n\n"
        "Return only the option letter (A, B, C, or D)."
    )


def build_disease_benchmark(
    kb: DiseaseKnowledgeBase,
    *,
    benchmark_config: BenchmarkConfig | None = None,
    limit_pairs: int | None = None,
) -> BenchmarkBuildResult:
    """Build paired disease-inference items from the disease knowledge base.

    Parameters
    ----------
    kb
        Phenotype-disease knowledge base.
    benchmark_config
        Seed and number of options per item (four in the paper design).
    limit_pairs
        Optional cap on the number of disease pairs built.
    """
    cfg = benchmark_config or BenchmarkConfig()
    if cfg.options_per_item != 4:
        raise ValueError("Phenotype-to-disease benchmark currently requires four options")

    stats: dict[str, Any] = {
        "input_records": len(kb),
        "skipped_identical_profiles": 0,
        "skipped_insufficient_options": 0,
        "skipped_duplicate_options": 0,
        "pairs_built": 0,
        "items_built": 0,
        "option_position_counts": {key: 0 for key in _OPTION_KEYS[: cfg.options_per_item]},
    }
    items: list[dict[str, Any]] = []
    seen_pair_ids: dict[str, int] = {}

    for record in kb.records:
        if limit_pairs is not None and stats["pairs_built"] >= limit_pairs:
            break
        pair_id = _unique_pair_id(record.database_id, seen_pair_ids)

        if normalize_key(record.preferred_profile) == normalize_key(record.synonym_profile):
            stats["skipped_identical_profiles"] += 1
            continue

        option_entries = _build_option_entries(record, cfg.options_per_item)
        if option_entries is None:
            stats["skipped_insufficient_options"] += 1
            continue
        option_text_keys = [normalize_key(entry["text"]) for entry in option_entries]
        if len(set(option_text_keys)) != len(option_text_keys):
            stats["skipped_duplicate_options"] += 1
            continue

        options, answer_key = _shuffle_options(option_entries, cfg.seed, pair_id)
        if answer_key is None:
            stats["skipped_duplicate_options"] += 1
            continue

        phenotype_mapping = [
            {
                "hpo_id": mapping.hpo_id,
                "preferred": mapping.preferred,
                "synonym": mapping.synonym,
                "dissimilarity_score": mapping.dissimilarity_score,
            }
            for mapping in record.mappings
        ]

        pair_items: list[dict[str, Any]] = []
        for expression in PAIRED_EXPRESSIONS:
            profile = (
                record.preferred_profile
                if expression == EXPRESSION_PREFERRED
                else record.synonym_profile
            )
            question = build_disease_prompt(profile, options)
            pair_items.append(
                {
                    "item_id": f"{pair_id}::{expression}",
                    "pair_id": pair_id,
                    "benchmark": BENCHMARK_DISEASE,
                    "task": _TASK_DISEASE,
                    "database_id": record.database_id,
                    "disease_name": record.disease_name,
                    "expression": expression,
                    "profile_label": _PROFILE_LABELS[expression],
                    "profile": profile,
                    "question": question,
                    "options": options,
                    "answer_key": answer_key,
                    "correct_option_key": answer_key,
                    "answer_id": record.database_id,
                    "phenotype_mapping": phenotype_mapping,
                }
            )

        items.extend(pair_items)
        stats["pairs_built"] += 1
        stats["items_built"] += len(pair_items)
        stats["option_position_counts"][answer_key] += 1

    meta: dict[str, Any] = {
        "benchmark": BENCHMARK_DISEASE,
        "source": kb.source,
        "source_stats": kb.stats,
        "seed": cfg.seed,
        "options_per_item": cfg.options_per_item,
        "stats": stats,
        "total_items": len(items),
    }
    return BenchmarkBuildResult(items=items, meta=meta)


def _unique_pair_id(database_id: str, seen: dict[str, int]) -> str:
    """Return a pair id that is unique even if input rows repeat an id."""
    count = seen.get(database_id, 0) + 1
    seen[database_id] = count
    return database_id if count == 1 else f"{database_id}::{count}"


def _build_option_entries(
    record: DiseaseRecord, options_per_item: int
) -> list[dict[str, Any]] | None:
    """Assemble the correct disease plus distractor diseases for one record.

    Returns ``None`` when fewer than ``options_per_item`` diseases are
    available.  Extra noise diseases are ignored; option order is shuffled by
    the caller.
    """
    entries: list[dict[str, Any]] = [
        {
            "text": record.disease_name,
            "id": record.database_id,
            "role": "correct",
        }
    ]
    for noise in record.noise_diseases:
        if len(entries) >= options_per_item:
            break
        entries.append(
            {
                "text": noise.disease_name,
                "id": noise.database_id,
                "role": "distractor",
            }
        )
    if len(entries) < options_per_item:
        return None
    return entries


def _shuffle_options(
    entries: list[dict[str, Any]], seed: int, pair_id: str
) -> tuple[list[dict[str, Any]], str | None]:
    """Shuffle disease options and assign A-D keys.

    The shuffle is keyed only by the pair id, so both expressions of a pair
    receive identical options in identical order.  ``answer_key`` is looked up
    by the ``role == "correct"`` marker rather than by string equality, which
    stays correct even if a duplicate name slipped through.
    """
    rng = random.Random(stable_int_seed(seed, "disease_option_order", pair_id))
    shuffled = list(entries)
    rng.shuffle(shuffled)

    options: list[dict[str, Any]] = []
    answer_key: str | None = None
    for index, entry in enumerate(shuffled):
        key = _OPTION_KEYS[index]
        options.append(
            {
                "key": key,
                "text": normalize_text(entry["text"]),
                "id": entry.get("id", ""),
                "type": "correct" if entry["role"] == "correct" else "distractor",
            }
        )
        if entry["role"] == "correct":
            answer_key = key
    # Normalise correct marker: exactly one correct option should be marked.
    return options, answer_key
