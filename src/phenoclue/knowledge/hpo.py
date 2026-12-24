"""Human Phenotype Ontology (HPO) knowledge base loader.

The loader turns the JSON graph export of HPO (``hp.json``) into a compact,
queryable concept index that exposes the
three pieces of phenotype-concept knowledge used by PhenoCLUE:

* **Definition** -- the ontology definition text of a concept;
* **Synonym** -- exact / broad / narrow / related synonyms, including layperson
  synonyms;
* **Direct parent** -- outgoing ``is_a`` edges, plus reverse ``children`` links
  needed to generate sibling distractors.

Nothing in this module talks to an LLM or mutates source data: it is a pure
in-memory representation shared by the benchmark builder.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from phenoclue.utils import normalize_key, normalize_text

# Only the seven-digit HP id form is considered an HPO concept identifier.
_HP_ID_RE = re.compile(r"HP[:_](\d{7})")

# Mapping from the OBO synonym predicate to a short canonical relation name.
_SYNONYM_PREDICATES: dict[str, str] = {
    "hasExactSynonym": "exact",
    "hasBroadSynonym": "broad",
    "hasNarrowSynonym": "narrow",
    "hasRelatedSynonym": "related",
}

# Lower rank wins when the same synonym text is reported under several
# predicates; exact synonyms are the strongest evidence.
_SYNONYM_PRIORITY: dict[str, int] = {"exact": 0, "broad": 1, "narrow": 2, "related": 3}


@dataclass(frozen=True)
class Synonym:
    """One synonym string attached to an HPO concept."""

    text: str
    kind: str
    layperson: bool = False


@dataclass(frozen=True)
class Concept:
    """An HPO phenotype concept and its concept-level knowledge.

    Attributes
    ----------
    id
        Canonical HPO identifier in ``HP:xxxxxxx`` form.
    label
        Preferred term (display form, whitespace-normalised).
    definition
        Ontology definition text, or ``None`` when HPO does not provide one.
    synonyms
        Deduplicated synonyms, ordered by relation strength and spelling.
    parents
        Direct ``is_a`` parents (informative parents are selected at curation
        time because ``HP:0000001`` "All" is technically a parent but not an
        informative answer).
    children
        Reverse ``is_a`` links, used to find sibling distractors.
    deprecated
        Whether HPO marks the concept as deprecated (obsolete).
    """

    id: str
    label: str
    definition: str | None
    synonyms: tuple[Synonym, ...]
    parents: tuple[str, ...] = ()
    children: tuple[str, ...] = ()
    deprecated: bool = False

    def synonym_texts(self, predicates: tuple[str, ...] = ("exact",)) -> list[str]:
        """Return unique synonyms whose relation is in ``predicates``.

        Synonyms identical to the preferred label (case/whitespace-insensitive)
        are removed because they cannot be a correct answer in a synonym task.
        Ordering follows the stored synonym order, which is deterministic.
        """
        accepted = set(predicates)
        own_key = normalize_key(self.label)
        seen: set[str] = set()
        result: list[str] = []
        for synonym in self.synonyms:
            if synonym.kind not in accepted:
                continue
            key = normalize_key(synonym.text)
            if not key or key == own_key or key in seen:
                continue
            seen.add(key)
            result.append(synonym.text)
        return result


def canonical_concept_id(raw: Any) -> str | None:
    """Convert an OBO/HPO identifier into ``HP:xxxxxxx`` form.

    Accepts full OBO URLs (``http://purl.obolibrary.org/obo/HP_0000545``),
    colon identifiers (``HP:0000545``) and underscore identifiers
    (``HP_0000545``).  Returns ``None`` when the value is not an HPO id.
    """
    if raw is None:
        return None
    match = _HP_ID_RE.search(str(raw))
    if match is None:
        return None
    return f"HP:{match.group(1)}"


class HPOKnowledgeBase:
    """Indexed view over HPO concepts and their hierarchy."""

    def __init__(self, concepts: Mapping[str, Concept], *, source: str = "") -> None:
        self._concepts: dict[str, Concept] = dict(sorted(concepts.items()))
        self.source = source

    def __len__(self) -> int:
        """Number of concepts stored in the knowledge base."""
        return len(self._concepts)

    def __contains__(self, concept_id: object) -> bool:
        """Allow ``"HP:0000545" in kb`` membership checks."""
        return str(concept_id) in self._concepts

    @property
    def concepts(self) -> Mapping[str, Concept]:
        """Read-only mapping from concept id to :class:`Concept`."""
        return MappingProxyType(self._concepts)

    def get(self, concept_id: str) -> Concept | None:
        """Look up a concept by canonical id, returning ``None`` if absent."""
        return self._concepts.get(concept_id)

    def children_of(self, concept_id: str) -> tuple[str, ...]:
        """Return sorted direct children (reverse ``is_a`` links)."""
        concept = self.get(concept_id)
        return concept.children if concept is not None else ()

    def siblings_of(self, concept_id: str) -> tuple[str, ...]:
        """Return non-deprecated concepts sharing a direct parent with ``concept_id``.

        A sibling of *X* is a child of any parent of *X* other than *X* itself.
        Deprecated concepts are excluded because they are not valid distractor
        candidates; the empty tuple is returned when no sibling exists.
        """
        concept = self.get(concept_id)
        if concept is None:
            return ()
        sibling_ids: set[str] = set()
        for parent_id in concept.parents:
            parent = self.get(parent_id)
            if parent is None:
                continue
            sibling_ids.update(parent.children)
        sibling_ids.discard(concept_id)
        return tuple(
            sorted(
                sibling_id
                for sibling_id in sibling_ids
                if (sibling := self.get(sibling_id)) is not None and not sibling.deprecated
            )
        )

    def informative_parents(
        self, concept_id: str, excluded_ids: frozenset[str] = frozenset()
    ) -> tuple[str, ...]:
        """Return direct parents that exist in the KB and are not excluded.

        ``excluded_ids`` is used by curation to drop the ontology root
        (``HP:0000001``, label "All") from candidate answers.
        """
        concept = self.get(concept_id)
        if concept is None:
            return ()
        return tuple(
            parent_id
            for parent_id in concept.parents
            if parent_id in self._concepts and parent_id not in excluded_ids
        )

    def all_synonym_keys(self, concept_id: str) -> frozenset[str]:
        """Return keys of every synonym (all relation types) for a concept.

        Used by the distractor selector to avoid picking another valid synonym
        of the target as a wrong option.
        """
        concept = self.get(concept_id)
        if concept is None:
            return frozenset()
        return frozenset(
            key
            for synonym in concept.synonyms
            if (key := normalize_key(synonym.text)) and key != normalize_key(concept.label)
        )

    @classmethod
    def from_file(cls, path: Path) -> HPOKnowledgeBase:
        """Load an HPO JSON graph export from ``path``."""
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_graph(payload, source=str(path))

    @classmethod
    def from_graph(cls, payload: Any, *, source: str = "") -> HPOKnowledgeBase:
        """Build a knowledge base from an already-parsed graph payload.

        ``payload`` may be the whole HPO export (``{"graphs": [...]}``) or a
        single graph object (``{"nodes": [...], "edges": [...]}``).  Keeping
        this entry point public makes unit testing with small synthetic graphs
        straightforward.
        """
        graph = _extract_graph(payload)
        raw_nodes = graph.get("nodes") or []
        raw_edges = graph.get("edges") or []

        concepts: dict[str, Concept] = {}
        for node in raw_nodes:
            if not isinstance(node, dict):
                continue
            concept = _parse_node(node)
            if concept is not None:
                concepts[concept.id] = concept

        parent_ids: dict[str, set[str]] = defaultdict(set)
        for edge in raw_edges:
            if not isinstance(edge, dict) or edge.get("pred") != "is_a":
                continue
            child_id = canonical_concept_id(edge.get("sub"))
            parent_id = canonical_concept_id(edge.get("obj"))
            if child_id is None or parent_id is None or child_id == parent_id:
                continue
            if child_id not in concepts or parent_id not in concepts:
                continue
            parent_ids[child_id].add(parent_id)

        children_ids: dict[str, set[str]] = defaultdict(set)
        for child_id, parents in parent_ids.items():
            for parent_id in parents:
                children_ids[parent_id].add(child_id)

        hydrated: dict[str, Concept] = {}
        for concept_id, concept in concepts.items():
            hydrated[concept_id] = replace(
                concept,
                parents=tuple(sorted(parent_ids.get(concept_id, ()))),
                children=tuple(sorted(children_ids.get(concept_id, ()))),
            )
        return cls(hydrated, source=source)


def _extract_graph(payload: Any) -> dict[str, Any]:
    """Return the first graph object from an HPO export or graph payload."""
    if isinstance(payload, dict):
        graphs = payload.get("graphs")
        if isinstance(graphs, list) and graphs and isinstance(graphs[0], dict):
            return graphs[0]
        if isinstance(payload.get("nodes"), list) and isinstance(payload.get("edges"), list):
            return payload
    raise ValueError("Unsupported HPO graph payload: expected 'graphs[0]' or nodes/edges")


def _parse_node(node: dict[str, Any]) -> Concept | None:
    """Convert one raw graph node into a :class:`Concept`.

    Non-CLASS nodes (ontology properties), nodes without an HPO identifier and
    nodes without a preferred label are skipped.  Deprecated nodes are kept
    with ``deprecated=True`` so curation can report and filter them explicitly.
    """
    if node.get("type") != "CLASS":
        return None
    concept_id = canonical_concept_id(node.get("id"))
    if concept_id is None:
        return None
    label = normalize_text(node.get("lbl"))
    if not label:
        return None

    raw_meta = node.get("meta")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    deprecated = bool(meta.get("deprecated"))
    definition = _parse_definition(meta.get("definition"))
    synonyms = _parse_synonyms(meta.get("synonyms"))
    return Concept(
        id=concept_id,
        label=label,
        definition=definition,
        synonyms=synonyms,
        deprecated=deprecated,
    )


def _parse_definition(raw: Any) -> str | None:
    """Extract definition text from the several shapes HPO exports use."""
    value: Any = raw
    if isinstance(raw, dict):
        value = raw.get("val")
    text = normalize_text(value)
    return text or None


def _parse_synonyms(raw: Any) -> tuple[Synonym, ...]:
    """Parse and deduplicate the ``meta.synonyms`` list of an HPO node.

    Each entry may carry ``pred`` (``hasExactSynonym`` etc.), ``val`` (the
    synonym text) and ``synonymType`` (layperson variants).  When the same text
    appears under multiple predicates, the strongest relation is retained.
    """
    if not isinstance(raw, list):
        return ()

    best_by_key: dict[str, Synonym] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        text = normalize_text(entry.get("val"))
        if not text:
            continue
        kind = _SYNONYM_PREDICATES.get(str(entry.get("pred", "")))
        if kind is None:
            continue
        synonym_type = str(entry.get("synonymType") or "").lower()
        candidate = Synonym(text=text, kind=kind, layperson="layperson" in synonym_type)
        key = normalize_key(text)
        current = best_by_key.get(key)
        if current is None or _SYNONYM_PRIORITY[kind] < _SYNONYM_PRIORITY[current.kind]:
            best_by_key[key] = candidate

    return tuple(
        sorted(
            best_by_key.values(),
            key=lambda synonym: (
                _SYNONYM_PRIORITY.get(synonym.kind, 99),
                normalize_key(synonym.text),
            ),
        )
    )


def default_hpo_path() -> Path:
    """Return the default HPO source path used by the CLI.

    Imported lazily from :mod:`phenoclue.config` to avoid a circular import at
    module import time.
    """
    from phenoclue.config import resolve_hpo_file

    return resolve_hpo_file()


def file_info(path: Path) -> dict[str, Any]:
    """Return lightweight provenance metadata for an HPO source file."""
    return {
        "path": str(path),
        "filename": path.name,
        "size_bytes": os.path.getsize(path) if path.exists() else None,
    }
