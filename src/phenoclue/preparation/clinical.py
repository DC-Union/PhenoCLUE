"""Generate preferred-term clinical descriptions from HPO annotation data.

This is the first preparation step for the phenotype-to-disease benchmark:

``phenotype.hpoa`` + ``hp.json`` -> ``disease_clinical_descriptions.json``

Each row of ``phenotype.hpoa`` is one disease-phenotype annotation.  Rows are
grouped by ``(database_id, disease_name)`` and turned into a readable clinical
description using HPO labels, with aspect-specific sentence templates
(phenotypic abnormalities, inheritance, onset, clinical course, modifiers).
The structured phenotype list is preserved so later steps can replace terms
with synonyms and add distractor diseases.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from phenoclue.knowledge.hpo import canonical_concept_id
from phenoclue.utils import normalize_text, write_json_atomic

_EMPTY_DESCRIPTION = "Genetic disease with currently uncharacterized phenotypic features."

# Mapping from HPO frequency-term labels to human-readable phrases.
_FREQUENCY_LABEL_PHRASES: dict[str, str] = {
    "obligate": "always present",
    "very frequent": "very frequently present",
    "frequent": "frequently present",
    "occasional": "occasionally present",
    "very rare": "rarely present",
    "excluded": "absent",
}


def parse_hpoa(path: Path) -> list[dict[str, str]]:
    """Parse a tab-separated HPO annotation file, ignoring comment lines.

    Returns one dictionary per annotation row with stripped keys and values.
    Rows without ``database_id`` or ``hpo_id`` are ignored.
    """
    with path.open("r", encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    if not lines:
        return []

    records: list[dict[str, str]] = []
    reader = csv.DictReader(lines, delimiter="\t")
    for row in reader:
        cleaned = {
            str(key).strip(): (value or "").strip()
            for key, value in row.items()
            if key is not None
        }
        if cleaned.get("database_id") and cleaned.get("hpo_id"):
            records.append(cleaned)
    return records


def load_hpo_labels(hp_json_path: Path) -> dict[str, str]:
    """Load an ``HP:xxxxxxx -> preferred label`` lookup from ``hp.json``."""
    with hp_json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    graphs = payload.get("graphs") if isinstance(payload, dict) else None
    if not isinstance(graphs, list) or not graphs:
        raise ValueError(f"{hp_json_path}: expected an HPO graph export with graphs[0]")

    labels: dict[str, str] = {}
    for node in graphs[0].get("nodes", []):
        if not isinstance(node, dict):
            continue
        concept_id = canonical_concept_id(node.get("id"))
        label = normalize_text(node.get("lbl"))
        if concept_id and label:
            labels[concept_id] = label
    return labels


def _get_label(hpo_id: str, hpo_labels: dict[str, str]) -> str:
    """Return the preferred label for ``hpo_id`` or the id itself as fallback."""
    return hpo_labels.get(hpo_id) or hpo_id


def frequency_to_text(frequency: str, hpo_labels: dict[str, str] | None = None) -> str:
    """Convert an HPO frequency value into a natural-language phrase.

    Handles HPO frequency term ids (``HP:004028x``), fractions (``7/8``),
    percentages (``30%``) and passes through free-text values unchanged.
    """
    value = (frequency or "").strip()
    if not value:
        return ""

    if re.fullmatch(r"HP:\d{7}", value) and hpo_labels:
        label = hpo_labels.get(value, "").lower()
        if label:
            return _FREQUENCY_LABEL_PHRASES.get(label, label)

    fraction = re.fullmatch(r"(\d+)\s*/\s*(\d+)", value)
    if fraction:
        numerator, denominator = int(fraction.group(1)), int(fraction.group(2))
        if denominator == 0:
            return ""
        ratio = numerator / denominator
        if ratio == 0:
            return "absent"
        if ratio >= 0.9:
            return "always present"
        if ratio >= 0.65:
            return "very frequently present"
        if ratio >= 0.35:
            return "frequently present"
        if ratio >= 0.05:
            return "occasionally present"
        return "rarely present"

    percentage = re.fullmatch(r"(\d+)%", value)
    if percentage:
        percent = int(percentage.group(1))
        if percent == 0:
            return "absent"
        if percent >= 90:
            return "always present"
        if percent >= 65:
            return "very frequently present"
        if percent >= 35:
            return "frequently present"
        if percent >= 5:
            return "occasionally present"
        return "rarely present"

    if re.fullmatch(r"HP:\d{7}", value):
        return ""
    return value


def generate_clinical_description(
    disease_name: str,
    annotations: list[dict[str, str]],
    hpo_labels: dict[str, str],
) -> str:
    """Build a clinical description paragraph for one disease.

    Annotations are grouped by aspect: ``P`` phenotype, ``I`` inheritance,
    ``O`` onset, ``C`` clinical course, ``H`` clinical modifier.  Other aspects
    are appended as additional annotations.
    """
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for annotation in annotations:
        groups[annotation.get("aspect") or "P"].append(annotation)

    sentences: list[str] = []

    phenotype_annotations = groups.get("P", [])
    if phenotype_annotations:
        positive: list[str] = []
        negative: list[str] = []
        for annotation in phenotype_annotations:
            label = _get_label(annotation["hpo_id"], hpo_labels)
            frequency_text = frequency_to_text(annotation.get("frequency", ""), hpo_labels)
            if annotation.get("qualifier") == "NOT":
                negative.append(label)
            elif frequency_text:
                positive.append(f"{label} ({frequency_text})")
            else:
                positive.append(label)
        if positive:
            sentences.append("Clinical features include " + "; ".join(positive) + ".")
        if negative:
            sentences.append("Notably absent are " + ", ".join(negative) + ".")

    inheritance_annotations = groups.get("I", [])
    if inheritance_annotations:
        inheritance = [
            _get_label(annotation["hpo_id"], hpo_labels)
            for annotation in inheritance_annotations
        ]
        inheritance = [term for term in inheritance if term.lower() not in ("all", "")]
        if inheritance:
            sentences.append("Inheritance follows " + "; ".join(inheritance) + ".")

    onset_annotations = groups.get("O", [])
    if onset_annotations:
        onsets = [
            _get_label(annotation["hpo_id"], hpo_labels).lower()
            for annotation in onset_annotations
        ]
        sentences.append(
            "Disease onset typically occurs during the " + "; ".join(onsets) + " period."
        )

    course_annotations = groups.get("C", [])
    if course_annotations:
        courses = []
        for annotation in course_annotations:
            label = _get_label(annotation["hpo_id"], hpo_labels)
            frequency_text = frequency_to_text(annotation.get("frequency", ""), hpo_labels)
            courses.append(f"{label} ({frequency_text})" if frequency_text else label)
        sentences.append(
            "The clinical course is characterized by " + "; ".join(courses) + "."
        )

    modifier_annotations = groups.get("H", [])
    if modifier_annotations:
        modifiers = []
        for annotation in modifier_annotations:
            label = _get_label(annotation["hpo_id"], hpo_labels)
            frequency_text = frequency_to_text(annotation.get("frequency", ""), hpo_labels)
            modifiers.append(f"{label} ({frequency_text})" if frequency_text else label)
        sentences.append("Clinical modifiers include " + "; ".join(modifiers) + ".")

    other_aspects = [
        aspect for aspect in groups if aspect not in ("P", "I", "O", "C", "H")
    ]
    for aspect in other_aspects:
        items = []
        for annotation in groups[aspect]:
            label = _get_label(annotation["hpo_id"], hpo_labels)
            frequency_text = frequency_to_text(annotation.get("frequency", ""), hpo_labels)
            items.append(f"{label} ({frequency_text})" if frequency_text else label)
        if items:
            sentences.append("Additional annotations include " + "; ".join(items) + ".")

    return " ".join(sentences) if sentences else _EMPTY_DESCRIPTION


def build_clinical_description_records(
    hpoa_path: Path, hp_json_path: Path
) -> list[dict[str, Any]]:
    """Parse HPOA annotations and produce the per-disease master records."""
    hpo_labels = load_hpo_labels(hp_json_path)
    annotations = parse_hpoa(hpoa_path)

    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for annotation in annotations:
        key = (annotation["database_id"], annotation["disease_name"])
        grouped.setdefault(key, []).append(annotation)

    records: list[dict[str, Any]] = []
    for (database_id, disease_name), disease_annotations in grouped.items():
        description = generate_clinical_description(
            disease_name, disease_annotations, hpo_labels
        )
        phenotypes = []
        for annotation in disease_annotations:
            hpo_id = annotation["hpo_id"]
            onset = annotation.get("onset", "")
            phenotypes.append(
                {
                    "hpo_id": hpo_id,
                    "label": _get_label(hpo_id, hpo_labels),
                    "frequency": annotation.get("frequency", ""),
                    "onset": onset,
                    "onset_label": _get_label(onset, hpo_labels) if onset else "",
                    "qualifier": annotation.get("qualifier", ""),
                    "aspect": annotation.get("aspect", ""),
                    "evidence": annotation.get("evidence", ""),
                }
            )
        records.append(
            {
                "database_id": database_id,
                "disease_name": disease_name,
                "clinical_description": description,
                "num_phenotypes": len(phenotypes),
                "phenotypes": phenotypes,
            }
        )
    return records


def run_prepare_clinical_descriptions(
    hpoa_path: Path, hp_json_path: Path, output_path: Path
) -> dict[str, int]:
    """Run the HPOA -> clinical descriptions step and write the JSON file."""
    records = build_clinical_description_records(hpoa_path, hp_json_path)
    write_json_atomic(output_path, records)
    return {
        "diseases": len(records),
        "phenotype_annotations": sum(record["num_phenotypes"] for record in records),
    }
