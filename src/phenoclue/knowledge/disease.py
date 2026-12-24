"""Phenotype-disease association knowledge for phenotype-to-disease inference.

The source file ``disease_clinical_descriptions_with_noise.json`` is derived
upstream from ``Data/phenotype.hpoa`` (HPO annotations -> preferred-term clinical
descriptions -> synonym replacements -> TeaBERT distractor diseases) and
already contains, for every disease record:

* the clinical description written with preferred HPO terms;
* the same description rewritten with synonym replacements
  (``clinical_description_replacement``);
* the per-phenotype preferred -> synonym mapping used for the rewrite;
* three embedding-similar distractor diseases (``noise_diseases``).

This module provides typed, immutable views over those records and keeps the
dataset-level cleaning rules (deduplicate repeated ``database_id`` rows, skip
malformed entries) in one place so benchmark construction and analysis agree.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phenoclue.utils import normalize_key, normalize_text


@dataclass(frozen=True)
class PhenotypeMapping:
    """One preferred-term -> synonym replacement inside a disease profile."""

    hpo_id: str
    preferred: str
    synonym: str
    dissimilarity_score: float | None = None


@dataclass(frozen=True)
class NoiseDisease:
    """A distractor disease supplied by the master dataset."""

    database_id: str
    disease_name: str
    similarity_score: float | None = None
    rank: int | None = None


@dataclass(frozen=True)
class DiseaseRecord:
    """A disease with its paired phenotype profiles and distractor options.

    ``preferred_profile`` is the original clinical description using preferred
    HPO terms; ``synonym_profile`` is the equivalent description after synonym
    synonym replacement.  ``mappings`` records which preferred term each
    synonym replaced, which is kept as metadata even though the baseline
    prompts do not expose it.
    """

    database_id: str
    disease_name: str
    preferred_profile: str
    synonym_profile: str
    phenotype_ids: tuple[str, ...]
    mappings: tuple[PhenotypeMapping, ...]
    noise_diseases: tuple[NoiseDisease, ...]

    @property
    def profiles_are_distinct(self) -> bool:
        """True when synonym replacement actually changed the description."""
        return normalize_key(self.preferred_profile) != normalize_key(self.synonym_profile)


class DiseaseKnowledgeBase:
    """Indexed collection of disease records and their phenotype associations."""

    def __init__(
        self,
        records: list[DiseaseRecord],
        *,
        source: str = "",
        stats: dict[str, int] | None = None,
    ) -> None:
        self._records: tuple[DiseaseRecord, ...] = tuple(records)
        self._by_database_id: dict[str, DiseaseRecord] = {
            record.database_id: record for record in self._records
        }
        self.source = source
        self.stats: dict[str, int] = dict(stats or {})

    def __len__(self) -> int:
        """Number of unique disease records."""
        return len(self._records)

    @property
    def records(self) -> tuple[DiseaseRecord, ...]:
        """All retained disease records in source order."""
        return self._records

    def get(self, database_id: str) -> DiseaseRecord | None:
        """Look up one disease record by its ``database_id``."""
        return self._by_database_id.get(database_id)

    def phenotype_to_diseases(self) -> Mapping[str, tuple[str, ...]]:
        """Map each HPO id to the sorted disease ids annotated with it.

        This is the phenotype-disease association index referred to by the
        overview diagram; it enables queries such as "which diseases share
        phenotype HP:0000545?" without re-reading the master JSON.
        """
        associations: dict[str, set[str]] = defaultdict(set)
        for record in self._records:
            for hpo_id in record.phenotype_ids:
                associations[hpo_id].add(record.database_id)
        return {hpo_id: tuple(sorted(ids)) for hpo_id, ids in sorted(associations.items())}

    @classmethod
    def from_file(cls, path: Path, *, dedupe_database_id: bool = True) -> DiseaseKnowledgeBase:
        """Load the phenotype-disease master JSON file."""
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            payload = payload.get("items", [])
        if not isinstance(payload, list):
            raise ValueError(f"{path}: expected a JSON list of disease records")
        return cls.from_records(payload, source=str(path), dedupe_database_id=dedupe_database_id)

    @classmethod
    def from_records(
        cls,
        raw_records: list[Any],
        *,
        source: str = "",
        dedupe_database_id: bool = True,
    ) -> DiseaseKnowledgeBase:
        """Build the knowledge base from raw dictionaries.

        ``dedupe_database_id`` keeps the first occurrence of each
        ``database_id``.  The master file contains 54 ids that appear twice
        (two naming variants from OMIM); retaining the first row yields the
        canonical 12,996-case universe used by the downstream experiments.
        """
        records: list[DiseaseRecord] = []
        seen_database_ids: set[str] = set()
        stats = {
            "raw_records": len(raw_records),
            "malformed_records": 0,
            "duplicate_database_ids": 0,
            "retained_records": 0,
        }

        for index, raw in enumerate(raw_records):
            if not isinstance(raw, dict):
                stats["malformed_records"] += 1
                continue
            record = _parse_disease_record(raw, index)
            if record is None:
                stats["malformed_records"] += 1
                continue
            if dedupe_database_id and record.database_id in seen_database_ids:
                stats["duplicate_database_ids"] += 1
                continue
            seen_database_ids.add(record.database_id)
            records.append(record)

        stats["retained_records"] = len(records)
        return cls(records, source=source, stats=stats)


def _parse_disease_record(raw: dict[str, Any], index: int) -> DiseaseRecord | None:
    """Convert one raw master record into a :class:`DiseaseRecord`.

    Profiles are required; a record without either description or without a
    disease name cannot form an inference item and is treated as malformed.
    """
    disease_name = normalize_text(raw.get("disease_name"))
    preferred_profile = normalize_text(raw.get("clinical_description"))
    synonym_profile = normalize_text(raw.get("clinical_description_replacement"))
    if not disease_name or not preferred_profile:
        return None
    if not synonym_profile:
        # Older data variants may omit the replacement field; falling back to
        # the preferred profile keeps the record loadable (the builder will
        # later skip pairs whose two profiles are identical).
        synonym_profile = preferred_profile

    database_id = normalize_text(raw.get("database_id")) or f"ROW:{index}"
    phenotype_ids: list[str] = []
    mappings: list[PhenotypeMapping] = []
    seen_hpo_ids: set[str] = set()
    raw_phenotypes = raw.get("phenotypes")
    if isinstance(raw_phenotypes, list):
        for raw_phenotype in raw_phenotypes:
            if not isinstance(raw_phenotype, dict):
                continue
            hpo_id = normalize_text(raw_phenotype.get("hpo_id"))
            if hpo_id and hpo_id not in seen_hpo_ids:
                seen_hpo_ids.add(hpo_id)
                phenotype_ids.append(hpo_id)
            preferred = normalize_text(raw_phenotype.get("label"))
            synonym = normalize_text(raw_phenotype.get("replacement_synonym"))
            if not preferred or not synonym or normalize_key(preferred) == normalize_key(synonym):
                continue
            score = raw_phenotype.get("dissimilarity_score")
            mappings.append(
                PhenotypeMapping(
                    hpo_id=hpo_id,
                    preferred=preferred,
                    synonym=synonym,
                    dissimilarity_score=float(score) if isinstance(score, (int, float)) else None,
                )
            )

    noise_diseases: list[NoiseDisease] = []
    raw_noise = raw.get("noise_diseases")
    if isinstance(raw_noise, list):
        for raw_noise_item in raw_noise:
            if not isinstance(raw_noise_item, dict):
                continue
            noise_name = normalize_text(raw_noise_item.get("disease_name"))
            if not noise_name:
                continue
            raw_rank = raw_noise_item.get("rank")
            raw_similarity = raw_noise_item.get("similarity_score")
            noise_diseases.append(
                NoiseDisease(
                    database_id=normalize_text(raw_noise_item.get("database_id")),
                    disease_name=noise_name,
                    similarity_score=(
                        float(raw_similarity)
                        if isinstance(raw_similarity, (int, float))
                        else None
                    ),
                    rank=int(raw_rank) if isinstance(raw_rank, int) else None,
                )
            )

    return DiseaseRecord(
        database_id=database_id,
        disease_name=disease_name,
        preferred_profile=preferred_profile,
        synonym_profile=synonym_profile,
        phenotype_ids=tuple(phenotype_ids),
        mappings=tuple(mappings),
        noise_diseases=tuple(noise_diseases),
    )
