"""Add synonym replacements to preferred-term clinical descriptions.

This is the second preparation step for the phenotype-to-disease benchmark:

``disease_clinical_descriptions.json`` -> ``disease_clinical_descriptions_with_synonyms.json``

For every HPO term occurring in the input, the script looks up synonym strings
in the pipe-delimited concept synonym table, selects the synonym most different
in surface form from the preferred label, and replaces the label inside
``clinical_description``.  Per-phenotype metadata (``replacement_synonym`` and
``dissimilarity_score``) and the new ``clinical_description_replacement`` field
are added so the benchmark builder can use the paired profiles.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from phenoclue.config import DEFAULT_DATA_DIR
from phenoclue.utils import write_json_atomic

# The synonym table is pipe-delimited; only English rows from the HPO source
# (column 11 == "HPO") are used for replacement.
_MIN_SYNONYM_LENGTH = 4
_MIN_DISSIMILARITY = 0.15


def _nfc(value: str) -> str:
    """Normalize Unicode form and strip surrounding whitespace."""
    return unicodedata.normalize("NFC", str(value).strip())


def string_dissimilarity(left: str, right: str) -> float:
    """Return ``1 - SequenceMatcher.ratio`` for two case-insensitive strings."""
    left_key = _nfc(left).lower()
    right_key = _nfc(right).lower()
    if left_key == right_key:
        return 0.0
    if not left_key or not right_key:
        return 1.0
    return 1.0 - SequenceMatcher(None, left_key, right_key).ratio()


def pick_most_different_synonym(
    original_label: str, synonyms: set[str]
) -> tuple[float | None, str | None]:
    """Pick the synonym whose surface form differs most from ``original_label``.

    Synonyms shorter than four characters or identical (case-insensitive) to
    the preferred label are ignored.  Ties are broken by shorter synonym length
    and then lexicographic order for determinism.
    """
    candidates: list[tuple[float, str]] = []
    for synonym in synonyms:
        candidate = _nfc(synonym)
        if len(candidate) < _MIN_SYNONYM_LENGTH:
            continue
        if candidate.lower() == _nfc(original_label).lower():
            continue
        candidates.append((string_dissimilarity(original_label, candidate), candidate))
    if not candidates:
        return None, None
    candidates.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    return candidates[0]


def resolve_synonym_table(path: Path | None = None) -> Path:
    """Resolve the pipe-delimited synonym table path.

    Priority: explicit ``--synonym-table`` argument -> environment variable
    ``PHENOCLUE_SYNONYM_TABLE`` -> first ``*.RRF`` file under the repository
    ``Data/`` directory.
    """
    if path is not None:
        return Path(path)
    env_path = os.getenv("PHENOCLUE_SYNONYM_TABLE")
    if env_path:
        return Path(env_path)
    candidates = sorted(DEFAULT_DATA_DIR.glob("*.RRF"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        "No synonym table (*.RRF) found under Data/; pass --synonym-table PATH "
        "or set PHENOCLUE_SYNONYM_TABLE."
    )


def collect_hpo_term_cuis(
    table_path: Path, needed_codes: set[str]
) -> tuple[dict[str, set[str]], dict[str, str], set[str]]:
    """Scan the synonym table and map HPO codes to concept identifiers.

    Returns ``(hp_code_to_cuis, hp_code_to_label, all_cuis)``.  Only English
    rows with ``HPO`` as source abbreviation are considered.
    """
    code_to_cuis: dict[str, set[str]] = defaultdict(set)
    code_to_label: dict[str, str] = {}
    all_cuis: set[str] = set()
    hpo_pattern = re.compile(r"^HP:\d{7}$")

    with table_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split("|")
            if len(parts) < 16:
                continue
            if parts[1] != "ENG" or parts[11] != "HPO":
                continue
            code = parts[13].strip()
            if code not in needed_codes or not hpo_pattern.match(code):
                continue
            cui = parts[0].strip()
            label = parts[14].strip()
            if not cui or not label:
                continue
            code_to_cuis[code].add(cui)
            all_cuis.add(cui)
            code_to_label.setdefault(code, label)

    return code_to_cuis, code_to_label, all_cuis


def collect_cui_synonyms(table_path: Path, cuis_needed: set[str]) -> dict[str, set[str]]:
    """Collect all English synonym strings for the requested concept ids."""
    cui_to_strings: dict[str, set[str]] = defaultdict(set)
    with table_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split("|")
            if len(parts) < 16 or parts[1] != "ENG":
                continue
            cui = parts[0].strip()
            if cui not in cuis_needed:
                continue
            synonym = parts[14].strip()
            if synonym:
                cui_to_strings[cui].add(synonym)
    return cui_to_strings


def build_replacement_map(
    code_to_cuis: dict[str, set[str]],
    code_to_label: dict[str, str],
    cui_to_strings: dict[str, set[str]],
) -> dict[str, dict[str, Any]]:
    """Choose the most dissimilar replacement synonym for each HPO code."""
    replacement_map: dict[str, dict[str, Any]] = {}
    for code, cuis in code_to_cuis.items():
        original = code_to_label.get(code, "")
        if not original:
            continue
        all_synonyms: set[str] = set()
        for cui in cuis:
            all_synonyms.update(cui_to_strings.get(cui, set()))
        if not all_synonyms:
            continue
        score, replacement = pick_most_different_synonym(original, all_synonyms)
        if score is None or replacement is None:
            continue
        replacement_map[code] = {
            "original": original,
            "replacement": replacement,
            "dissimilarity_score": round(score, 4),
        }
    return replacement_map


def replace_in_description(description: str, label_replacements: dict[str, str]) -> str:
    """Replace labels in a description, longest labels first.

    Sorting by descending label length avoids replacing a short label inside a
    longer one (for example, replacing ``Pain`` first would corrupt
    ``Painful urination``).
    """
    if not label_replacements:
        return description
    result = description
    for original, replacement in sorted(
        label_replacements.items(), key=lambda item: -len(item[0])
    ):
        result = result.replace(original, replacement)
    return result


def apply_synonym_replacements(
    records: list[dict[str, Any]], replacement_map: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Attach per-phenotype replacements and ``clinical_description_replacement``.

    Returns a new list of records (input records are not mutated) and counts of
    total/replaced phenotypes and diseases with at least one replacement.
    """
    updated_records: list[dict[str, Any]] = []
    total_phenotypes = 0
    replaced_phenotypes = 0
    diseases_with_replacement = 0

    for entry in records:
        if not isinstance(entry, dict):
            continue
        new_entry = dict(entry)
        label_replacements: dict[str, str] = {}
        phenotypes: list[dict[str, Any]] = []

        raw_phenotypes = entry.get("phenotypes")
        if isinstance(raw_phenotypes, list):
            for raw_phenotype in raw_phenotypes:
                if not isinstance(raw_phenotype, dict):
                    continue
                phenotype = dict(raw_phenotype)
                total_phenotypes += 1
                hpo_id = str(phenotype.get("hpo_id", ""))
                label = str(phenotype.get("label", ""))
                replacement_info = replacement_map.get(hpo_id)
                accepted = False
                if replacement_info is not None:
                    original_nfc = _nfc(replacement_info["original"]).lower()
                    replacement_nfc = _nfc(replacement_info["replacement"]).lower()
                    label_nfc = _nfc(label).lower()
                    score = float(replacement_info.get("dissimilarity_score", 0.0))
                    if (
                        original_nfc != replacement_nfc
                        and label_nfc != replacement_nfc
                        and score >= _MIN_DISSIMILARITY
                    ):
                        label_replacements[label] = replacement_info["replacement"]
                        phenotype["replacement_synonym"] = replacement_info["replacement"]
                        phenotype["dissimilarity_score"] = replacement_info[
                            "dissimilarity_score"
                        ]
                        replaced_phenotypes += 1
                        accepted = True
                if not accepted:
                    phenotype["replacement_synonym"] = ""
                    phenotype["dissimilarity_score"] = 0.0
                phenotypes.append(phenotype)

        new_entry["phenotypes"] = phenotypes
        preferred_description = str(entry.get("clinical_description", ""))
        if label_replacements:
            new_entry["clinical_description_replacement"] = replace_in_description(
                preferred_description, label_replacements
            )
            diseases_with_replacement += 1
        else:
            new_entry["clinical_description_replacement"] = preferred_description
        updated_records.append(new_entry)

    return updated_records, {
        "total_phenotypes": total_phenotypes,
        "replaced_phenotypes": replaced_phenotypes,
        "diseases_with_replacement": diseases_with_replacement,
    }


def run_prepare_synonym_profiles(
    input_path: Path,
    output_path: Path,
    synonym_table_path: Path | None = None,
) -> dict[str, Any]:
    """Run the synonym-replacement preparation step and write the JSON file."""
    table_path = resolve_synonym_table(synonym_table_path)
    with input_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{input_path}: expected a JSON list of disease records")

    needed_codes: set[str] = set()
    for entry in data:
        if not isinstance(entry, dict):
            continue
        for phenotype in entry.get("phenotypes", []) or []:
            if isinstance(phenotype, dict) and phenotype.get("hpo_id"):
                needed_codes.add(str(phenotype["hpo_id"]))

    code_to_cuis, code_to_label, all_cuis = collect_hpo_term_cuis(
        table_path, needed_codes
    )
    cui_to_strings = collect_cui_synonyms(table_path, all_cuis)
    replacement_map = build_replacement_map(code_to_cuis, code_to_label, cui_to_strings)
    updated, counts = apply_synonym_replacements(data, replacement_map)
    write_json_atomic(output_path, updated)

    return {
        "synonym_table": str(table_path),
        "input_records": len(data),
        "hpo_codes_needed": len(needed_codes),
        "hpo_codes_with_replacement": len(replacement_map),
        **counts,
    }
