"""Project paths and default configuration for PhenoCLUE.

The PhenoCLUE code lives in its own top-level folder inside the
ConceptUnderstanding repository, while the source knowledge files (HPO graph
and disease profiles) remain in the repository-level ``Data/`` directory.  The
distinction between ``PROJECT_DIR`` (PhenoCLUE) and ``REPO_ROOT``
(ConceptUnderstanding) is centralised here so no other module needs to guess
relative paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ``src/phenoclue/config.py`` -> parents[0]=phenoclue, [1]=src, [2]=PhenoCLUE,
# [3]=ConceptUnderstanding repository root.
PROJECT_DIR: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = PROJECT_DIR.parent

DEFAULT_DATA_DIR: Path = REPO_ROOT / "Data"
DEFAULT_ARTIFACT_DIR: Path = PROJECT_DIR / "artifacts"
DEFAULT_LOG_DIR: Path = REPO_ROOT / "logs" / "phenoclue"


def resolve_hpo_file(path: Path | None = None) -> Path:
    """Resolve the HPO ontology file path.

    Priority: explicit argument -> ``PHENOCLUE_HPO_FILE`` env var ->
    ``Data/hp.json``.
    """
    if path is not None:
        return Path(path)
    env_path = os.getenv("PHENOCLUE_HPO_FILE")
    if env_path:
        return Path(env_path)
    return DEFAULT_DATA_DIR / "hp.json"


def resolve_disease_file(path: Path | None = None) -> Path:
    """Resolve the phenotype-disease master file.

    Priority: explicit argument -> ``PHENOCLUE_DISEASE_FILE`` env var ->
    ``Data/disease_clinical_descriptions_with_noise.json``.  That master file
    already carries preferred descriptions, synonym-replaced descriptions and
    three distractor diseases per case.
    """
    if path is not None:
        return Path(path)
    env_path = os.getenv("PHENOCLUE_DISEASE_FILE")
    if env_path:
        return Path(env_path)
    return DEFAULT_DATA_DIR / "disease_clinical_descriptions_with_noise.json"


def resolve_hpoa_file(path: Path | None = None) -> Path:
    """Resolve the HPO annotation file used by the disease preparation step.

    Priority: explicit argument -> ``PHENOCLUE_HPOA_FILE`` env var ->
    ``Data/phenotype.hpoa``.
    """
    if path is not None:
        return Path(path)
    env_path = os.getenv("PHENOCLUE_HPOA_FILE")
    if env_path:
        return Path(env_path)
    return DEFAULT_DATA_DIR / "phenotype.hpoa"


@dataclass(frozen=True)
class CurationConfig:
    """Thresholds applied during concept curation and filtering.

    Attributes
    ----------
    min_label_length / max_label_length
        Character bounds for the preferred HPO label.  Excessively short
        labels are not interpretable; very long labels make four-option
        questions unreadable.
    min_definition_length
        Minimum character length for a definition to be used in the
        ``definition`` task.
    synonym_predicates
        HPO synonym relations accepted as correct synonyms.  Exact synonyms are
        the default because they are true synonyms; broad/narrow/related
        relations are semantically weaker.
    excluded_ids
        Concept ids that never become targets or answers.  ``HP:0000001`` is
        the ontology root labelled ``All`` and is not an informative direct
        parent.
    """

    min_label_length: int = 2
    max_label_length: int = 120
    min_definition_length: int = 20
    synonym_predicates: tuple[str, ...] = ("exact",)
    excluded_ids: frozenset[str] = frozenset({"HP:0000001"})


@dataclass(frozen=True)
class BenchmarkConfig:
    """Global reproducibility settings for benchmark construction."""

    seed: int = 2026
    options_per_item: int = 4


@dataclass(frozen=True)
class EvaluationConfig:
    """Runtime defaults for LLM evaluation runs."""

    concurrency: int = 8
    request_timeout_seconds: float = 2048.0
    max_retries: int = 2
    retry_backoff_seconds: float = 2.0
    checkpoint_every: int = 100
