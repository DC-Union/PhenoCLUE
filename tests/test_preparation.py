"""Tests for the upstream dataset-preparation steps."""

from __future__ import annotations

import json
from pathlib import Path

from phenoclue.preparation.clinical import (
    frequency_to_text,
    generate_clinical_description,
    parse_hpoa,
    run_prepare_clinical_descriptions,
)
from phenoclue.preparation.noise import attach_noise_diseases
from phenoclue.preparation.synonyms import (
    apply_synonym_replacements,
    build_replacement_map,
    collect_cui_synonyms,
    collect_hpo_term_cuis,
    replace_in_description,
    run_prepare_synonym_profiles,
)


def _write_hpoa(path: Path) -> None:
    path.write_text(
        "#comment line\n"
        "database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\tsex\tmodifier\taspect\tbiocuration\n"
        "OMIM:1\tDisease One\t\tHP:0000545\t\tPCS\t\t1/2\t\t\tP\ttest\n"
        "OMIM:1\tDisease One\t\tHP:0000546\t\tPCS\t\t1/1\t\t\tP\ttest\n"
        "OMIM:1\tDisease One\tNOT\tHP:0000547\t\tPCS\t\t\t\t\tP\ttest\n"
        "OMIM:1\tDisease One\t\tHP:0000005\t\tPCS\t\t\t\t\tI\ttest\n",
        encoding="utf-8",
    )


def _write_hp_json(path: Path) -> None:
    nodes = [
        {"id": "HP:0000545", "type": "CLASS", "lbl": "Myopia"},
        {"id": "HP:0000546", "type": "CLASS", "lbl": "Severe myopia"},
        {"id": "HP:0000547", "type": "CLASS", "lbl": "Hyperopia"},
        {"id": "HP:0000005", "type": "CLASS", "lbl": "Autosomal dominant inheritance"},
    ]
    path.write_text(
        json.dumps({"graphs": [{"nodes": nodes, "edges": []}]}), encoding="utf-8"
    )


def test_frequency_to_text_handles_hpo_fraction_and_percentage() -> None:
    labels = {"HP:0040281": "Very frequent"}
    assert frequency_to_text("HP:0040281", labels) == "very frequently present"
    assert frequency_to_text("1/2", labels) == "frequently present"
    assert frequency_to_text("7/8", labels) == "very frequently present"
    assert frequency_to_text("30%", labels) == "occasionally present"
    assert frequency_to_text("", labels) == ""


def test_parse_and_generate_clinical_descriptions(tmp_path: Path) -> None:
    hpoa_path = tmp_path / "phenotype.hpoa"
    hp_json_path = tmp_path / "hp.json"
    output_path = tmp_path / "disease_clinical_descriptions.json"
    _write_hpoa(hpoa_path)
    _write_hp_json(hp_json_path)

    annotations = parse_hpoa(hpoa_path)
    assert len(annotations) == 4
    assert annotations[0]["database_id"] == "OMIM:1"

    description = generate_clinical_description(
        "Disease One",
        annotations,
        {
            "HP:0000545": "Myopia",
            "HP:0000546": "Severe myopia",
            "HP:0000547": "Hyperopia",
            "HP:0000005": "Autosomal dominant inheritance",
        },
    )
    assert "Clinical features include Myopia (frequently present)" in description
    assert "Severe myopia (always present)" in description
    assert "Notably absent are Hyperopia" in description
    assert "Inheritance follows Autosomal dominant inheritance." in description

    stats = run_prepare_clinical_descriptions(hpoa_path, hp_json_path, output_path)
    assert stats == {"diseases": 1, "phenotype_annotations": 4}
    records = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["database_id"] == "OMIM:1"
    assert records[0]["num_phenotypes"] == 4
    assert records[0]["phenotypes"][0]["label"] == "Myopia"


def _synonym_table_row(cui: str, sab: str, code: str, text: str) -> str:
    parts = [""] * 18
    parts[0] = cui
    parts[1] = "ENG"
    parts[11] = sab
    parts[13] = code
    parts[14] = text
    return "|".join(parts)


def test_synonym_replacement_chain(tmp_path: Path) -> None:
    table_path = tmp_path / "synonyms.RRF"
    rows = [
        _synonym_table_row("C1", "HPO", "HP:0000545", "Myopia"),
        _synonym_table_row("C1", "HPO", "HP:0000545", "Near sightedness"),
        _synonym_table_row("C2", "HPO", "HP:0000546", "Severe myopia"),
        _synonym_table_row("C2", "HPO", "HP:0000546", "High myopia"),
        # Non-HPO and non-English rows must be ignored.
        _synonym_table_row("C3", "OTHER", "HP:0000545", "Unrelated"),
        "|".join([""] * 15),
    ]
    table_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    needed = {"HP:0000545", "HP:0000546"}
    code_to_cuis, code_to_label, all_cuis = collect_hpo_term_cuis(table_path, needed)
    assert code_to_cuis["HP:0000545"] == {"C1"}
    assert "C3" not in all_cuis
    cui_to_strings = collect_cui_synonyms(table_path, all_cuis)
    replacement_map = build_replacement_map(code_to_cuis, code_to_label, cui_to_strings)
    assert replacement_map["HP:0000545"]["replacement"] == "Near sightedness"
    assert replacement_map["HP:0000546"]["replacement"] == "High myopia"

    records = [
        {
            "database_id": "OMIM:1",
            "disease_name": "Disease One",
            "clinical_description": "Clinical features include Myopia and Severe myopia.",
            "phenotypes": [
                {"hpo_id": "HP:0000545", "label": "Myopia"},
                {"hpo_id": "HP:0000546", "label": "Severe myopia"},
            ],
        }
    ]
    updated, counts = apply_synonym_replacements(records, replacement_map)
    assert counts["total_phenotypes"] == 2
    assert counts["replaced_phenotypes"] == 2
    assert counts["diseases_with_replacement"] == 1
    assert updated[0]["phenotypes"][0]["replacement_synonym"] == "Near sightedness"
    assert updated[0]["clinical_description_replacement"] == (
        "Clinical features include Near sightedness and High myopia."
    )
    # Input record is not mutated.
    assert "clinical_description_replacement" not in records[0]

    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    input_path.write_text(json.dumps(records), encoding="utf-8")
    stats = run_prepare_synonym_profiles(input_path, output_path, table_path)
    assert stats["hpo_codes_with_replacement"] == 2
    assert stats["replaced_phenotypes"] == 2
    assert len(json.loads(output_path.read_text(encoding="utf-8"))) == 1


def test_replace_in_description_longest_label_first() -> None:
    result = replace_in_description(
        "Painful urination and Pain", {"Pain": "X", "Painful urination": "Y"}
    )
    assert result == "Y and X"


def test_attach_noise_diseases() -> None:
    data = [
        {"database_id": "A", "disease_name": "Disease A"},
        {"database_id": "B", "disease_name": "Disease B"},
        {"database_id": "C", "disease_name": "Disease C"},
    ]
    updated = attach_noise_diseases(
        data,
        top_values=[[0.91, 0.81], [0.92, 0.82], [0.93, 0.83]],
        top_indices=[[1, 2], [0, 2], [0, 1]],
    )
    assert len(updated) == 3
    assert "noise_diseases" not in data[0]
    first = updated[0]["noise_diseases"]
    assert [neighbor["database_id"] for neighbor in first] == ["B", "C"]
    assert [neighbor["rank"] for neighbor in first] == [1, 2]
    assert first[0]["similarity_score"] == 0.91
