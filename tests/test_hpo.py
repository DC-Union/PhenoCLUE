"""Tests for the HPO knowledge-base parser."""

from __future__ import annotations

from phenoclue.knowledge.hpo import HPOKnowledgeBase, canonical_concept_id


def test_canonical_concept_id_accepts_common_forms() -> None:
    assert canonical_concept_id("http://purl.obolibrary.org/obo/HP_0000545") == "HP:0000545"
    assert canonical_concept_id("HP:0000545") == "HP:0000545"
    assert canonical_concept_id("HP_0000545") == "HP:0000545"
    assert canonical_concept_id("BFO:0000050") is None


def test_parses_definition_synonyms_parents_and_children(hpo_kb: HPOKnowledgeBase) -> None:
    myopia = hpo_kb.get("HP:0000545")
    assert myopia is not None
    assert myopia.label == "Myopia"
    assert myopia.definition is not None and "refractive error" in myopia.definition
    assert myopia.parents == ("HP:0000539",)
    assert myopia.children == ("HP:0000546",)
    assert myopia.synonym_texts(("exact",)) == ["Near sightedness", "Nearsightedness"]
    # Broad synonyms are retained in the index but not accepted as exact.
    assert "Short sight" not in myopia.synonym_texts(("exact",))
    assert "Short sight" in [synonym.text for synonym in myopia.synonyms]


def test_siblings_and_informative_parents(hpo_kb: HPOKnowledgeBase) -> None:
    siblings = hpo_kb.siblings_of("HP:0000545")
    assert siblings == ("HP:0000547", "HP:0000548")

    informative = hpo_kb.informative_parents("HP:0000545", frozenset({"HP:0000001"}))
    assert informative == ("HP:0000539",)

    # The root's only parent is "All", which can be excluded as uninformative.
    root_child_parents = hpo_kb.informative_parents(
        "HP:0000118", frozenset({"HP:0000001"})
    )
    assert root_child_parents == ()


def test_deprecated_and_non_class_nodes(hpo_kb: HPOKnowledgeBase) -> None:
    deprecated = hpo_kb.get("HP:0000503")
    assert deprecated is not None and deprecated.deprecated is True
    assert "BFO:0000050" not in hpo_kb
    assert len(hpo_kb) == 14
