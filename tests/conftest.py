"""Pytest fixtures with a small synthetic HPO graph and helpers.

The real HPO file is ~22 MB; unit tests use this hand-built graph so every
filtering and distractor rule can be exercised deterministically.
"""

from __future__ import annotations

from typing import Any

import pytest

from phenoclue.knowledge.hpo import HPOKnowledgeBase


def _node(
    concept_id: str,
    label: str,
    *,
    definition: str | None = None,
    synonyms: list[dict[str, Any]] | None = None,
    deprecated: bool = False,
    node_type: str = "CLASS",
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if definition:
        meta["definition"] = {"val": definition}
    if synonyms:
        meta["synonyms"] = synonyms
    if deprecated:
        meta["deprecated"] = True
    return {
        "id": f"http://purl.obolibrary.org/obo/{concept_id.replace(':', '_')}",
        "lbl": label,
        "type": node_type,
        "meta": meta,
    }


def _edge(child: str, parent: str) -> dict[str, str]:
    return {
        "sub": f"http://purl.obolibrary.org/obo/{child.replace(':', '_')}",
        "pred": "is_a",
        "obj": f"http://purl.obolibrary.org/obo/{parent.replace(':', '_')}",
    }


def exact(text: str) -> dict[str, str]:
    """Build an exact-synonym metadata entry."""
    return {
        "pred": "hasExactSynonym",
        "val": text,
        "synonymType": "http://purl.obolibrary.org/obo/hp#layperson",
    }


@pytest.fixture()
def hpo_graph() -> dict[str, Any]:
    """Synthetic HPO graph covering curation and distractor edge cases."""
    nodes = [
        _node("HP:0000001", "All"),
        _node(
            "HP:0000118",
            "Phenotypic abnormality",
            definition="Any abnormal phenotypic feature observed in a patient.",
        ),
        _node(
            "HP:0000539",
            "Abnormality of refraction",
            definition="An abnormal refraction of the eye.",
            synonyms=[exact("Refractive error")],
        ),
        _node(
            "HP:0000545",
            "Myopia",
            definition="A refractive error in which distant objects appear blurry.",
            synonyms=[
                exact("Near sightedness"),
                exact("Nearsightedness"),
                {"pred": "hasBroadSynonym", "val": "Short sight"},
            ],
        ),
        _node(
            "HP:0000546",
            "Severe myopia",
            definition="A severe form of myopia with high refractive error.",
            synonyms=[exact("High myopia")],
        ),
        _node(
            "HP:0000547",
            "Hyperopia",
            definition="A refractive error in which near objects appear blurry.",
            synonyms=[exact("Farsightedness")],
        ),
        _node(
            "HP:0000548",
            "Astigmatism",
            definition="A refractive error caused by irregular corneal curvature.",
            synonyms=[exact("Astigmatic error")],
        ),
        _node(
            "HP:0000500",
            "Bile stasis",
            definition="Impaired flow of bile from the liver to the duodenum.",
            synonyms=[exact("Cholestasis")],
        ),
        _node(
            "HP:0000501",
            "Hearing impairment",
            definition="A partial or complete loss of hearing ability.",
            synonyms=[exact("Hearing loss")],
        ),
        _node(
            "HP:0000502",
            "Short stature",
            definition="A height below the normal range for age and sex.",
            synonyms=[exact("Low height")],
        ),
        _node(
            "HP:0000503",
            "Deprecated myopia subtype",
            definition="An obsolete concept that must be filtered out.",
            deprecated=True,
        ),
        _node(
            "HP:0000504",
            "Shared phenotype label",
            definition="First concept with a duplicated preferred label.",
        ),
        _node(
            "HP:0000505",
            "shared phenotype label",
            definition="Second concept with a duplicated preferred label.",
        ),
        _node("HP:0000506", "X", definition="A label that is far too short."),
        _node("BFO:0000050", "part of", node_type="PROPERTY"),
    ]
    edges = [
        _edge("HP:0000118", "HP:0000001"),
        _edge("HP:0000539", "HP:0000118"),
        _edge("HP:0000545", "HP:0000539"),
        _edge("HP:0000546", "HP:0000545"),
        _edge("HP:0000547", "HP:0000539"),
        _edge("HP:0000548", "HP:0000539"),
        _edge("HP:0000500", "HP:0000118"),
        _edge("HP:0000501", "HP:0000118"),
        _edge("HP:0000502", "HP:0000118"),
        _edge("HP:0000503", "HP:0000539"),
        _edge("HP:0000504", "HP:0000118"),
        _edge("HP:0000505", "HP:0000118"),
        _edge("HP:0000506", "HP:0000118"),
    ]
    return {"graphs": [{"id": "synthetic", "nodes": nodes, "edges": edges}]}


@pytest.fixture()
def hpo_kb(hpo_graph: dict[str, Any]) -> HPOKnowledgeBase:
    """Parsed synthetic HPO knowledge base."""
    return HPOKnowledgeBase.from_graph(hpo_graph, source="synthetic")
