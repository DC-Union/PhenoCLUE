"""Stage 2 of PhenoCLUE: distractor selection.

Given a target concept and the correct answer text for a task, the selector
produces up to three distractors of distinct difficulty types:

``sibling``
    A concept sharing at least one direct parent with the target.  These are
    conceptually closest: the figure example is ``Myopia`` vs ``Hyperopia``.
``lexical``
    A concept whose label is lexically close to the target label but is a
    different concept (e.g. ``Severe myopia`` / ``Myopia``).  Candidates are
    retrieved from a character 4-gram inverted index and ranked by a combined
    sequence/token similarity.
``random``
    A uniformly sampled concept from the curated pool; this is the weakest
    distractor and fills any slot for which sibling/lexical candidates are
    unavailable.

All selections are deterministic for a given ``(seed, target, task)``, exclude
the target itself, its parents when requested, and reject option texts that
duplicate the correct answer or any synonym of the target.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from phenoclue.benchmark.constants import (
    DISTRACTOR_LEXICAL,
    DISTRACTOR_RANDOM,
    DISTRACTOR_SIBLING,
    TASK_DIRECT_PARENT,
    TASK_SYNONYM,
)
from phenoclue.knowledge.hpo import Concept
from phenoclue.utils import (
    char_ngrams,
    normalize_key,
    normalize_text,
    stable_int_seed,
    string_similarity,
    tokenize,
)

# Maximum number of random index draws before falling back to a linear scan.
_RANDOM_DRAW_ATTEMPTS = 500

# Tokens more frequent than this are ignored when retrieving lexical neighbours:
# they are too generic to carry lexical similarity signal and would make every
# target retrieve thousands of unrelated concepts.
_TOKEN_DF_LIMIT = 500

# Maximum number of ranked lexical neighbours cached per concept.
_LEXICAL_TOP_K = 200

# Type alias for the function that turns a candidate concept into option text.
RenderFunction = Callable[[Concept], str]


@dataclass(frozen=True)
class DistractorCandidate:
    """One selected distractor candidate and the source type that produced it."""

    concept_id: str
    text: str
    kind: str


def _render_label(concept: Concept) -> str:
    """Default renderer: use the preferred concept label as option text."""
    return normalize_text(concept.label)


class DistractorSelector:
    """Deterministic sibling / lexical / random distractor generator."""

    def __init__(self, concepts: Sequence[Concept], *, seed: int = 2026) -> None:
        self._seed = seed
        # Sorting by id fixes the candidate order for random sampling and ties.
        self._concepts: tuple[Concept, ...] = tuple(sorted(concepts, key=lambda c: c.id))
        self._by_id: dict[str, Concept] = {concept.id: concept for concept in self._concepts}

        # Parent -> children map for O(1) sibling lookup.
        self._children_by_parent: dict[str, set[str]] = defaultdict(set)
        for concept in self._concepts:
            for parent_id in concept.parents:
                self._children_by_parent[parent_id].add(concept.id)

        # Character n-gram inverted index for fast lexical candidate retrieval.
        self._ngram_index: dict[str, set[str]] = defaultdict(set)
        self._ngram_sets_by_id: dict[str, frozenset[str]] = {}
        for concept in self._concepts:
            grams = frozenset(char_ngrams(concept.label, n=4))
            self._ngram_sets_by_id[concept.id] = grams
            for gram in grams:
                self._ngram_index[gram].add(concept.id)

        # Word-token index and cached per-concept token sets.  Tokens shorter
        # than three characters (e.g. "of", "in") are ignored as they carry no
        # discriminative lexical signal.
        self._tokens_by_id: dict[str, frozenset[str]] = {
            concept.id: frozenset(
                token for token in tokenize(concept.label) if len(token) >= 3
            )
            for concept in self._concepts
        }
        self._token_index: dict[str, set[str]] = defaultdict(set)
        for concept_id, tokens in self._tokens_by_id.items():
            for token in tokens:
                self._token_index[token].add(concept_id)

        # Lazy cache: each target's lexical neighbour ranking is computed once
        # and reused across the three concept tasks.
        self._lexical_cache: dict[str, tuple[str, ...]] = {}

    @property
    def pool_size(self) -> int:
        """Number of concepts available as distractor candidates."""
        return len(self._concepts)

    def select(
        self,
        target: Concept,
        *,
        task: str,
        correct_text: str,
        count: int = 3,
        render: RenderFunction | None = None,
        exclude_ids: Iterable[str] = (),
        exclude_text_keys: Iterable[str] = (),
        min_text_length: int = 0,
    ) -> list[DistractorCandidate]:
        """Select up to ``count`` distinct distractors for one question.

        Parameters
        ----------
        target
            The concept being tested.
        task
            Concept task name; used only for deterministic seeding and to
            decide whether direct parents must be excluded.
        correct_text
            Text of the correct option; normalised and excluded from choices.
        count
            Number of distractors required (three for a four-option MCQ).
        render
            How a candidate concept becomes option text.  Labels are used for
            synonym / direct-parent tasks; definitions are used for the
            definition task.
        exclude_ids
            Extra concept ids that cannot be distractors (for a direct-parent
            question this contains every direct parent of the target, not just
            the chosen answer).
        exclude_text_keys
            Extra normalised option texts that must not be reused.
        min_text_length
            Minimum length of rendered option text (used to reject very short
            definitions).
        """
        render_fn = render or _render_label

        # Build the set of concept ids that cannot be selected.
        forbidden_ids: set[str] = {target.id} | set(exclude_ids)
        if task == TASK_DIRECT_PARENT:
            # Even when a concept has several parents, only one is offered as
            # the correct option; the remaining parents must not appear as
            # distractors because they are equally valid direct parents.
            forbidden_ids.update(target.parents)

        # Build the set of option-text keys that cannot be reused.  In a
        # synonym task, any synonym of the target would also be a valid answer,
        # so all known synonyms are excluded regardless of relation type.
        forbidden_text_keys: set[str] = {
            normalize_key(correct_text),
            normalize_key(target.label),
        }
        forbidden_text_keys.update(normalize_key(text) for text in exclude_text_keys)
        if task == TASK_SYNONYM:
            forbidden_text_keys.update(
                normalize_key(synonym.text) for synonym in target.synonyms
            )

        selected: list[DistractorCandidate] = []
        selected_ids: set[str] = set(forbidden_ids)
        used_text_keys: set[str] = set(forbidden_text_keys)

        def accept(concept: Concept, kind: str) -> DistractorCandidate | None:
            """Validate a candidate against every exclusion rule."""
            if concept.id in selected_ids:
                return None
            text = normalize_text(render_fn(concept))
            if not text or len(text) < min_text_length:
                return None
            text_key = normalize_key(text)
            if not text_key or text_key in used_text_keys:
                return None
            selected_ids.add(concept.id)
            used_text_keys.add(text_key)
            return DistractorCandidate(concept_id=concept.id, text=text, kind=kind)

        # 1) Sibling distractor: prefer the sibling whose label is closest to
        #    the target, so the distractor is plausible rather than arbitrary.
        sibling = self._pick_sibling(
            target, selected_ids, forbidden_text_keys, render_fn, min_text_length
        )
        if sibling is not None:
            candidate = accept(sibling, DISTRACTOR_SIBLING)
            if candidate is not None:
                selected.append(candidate)

        # 2) Lexical distractor: nearest different concept by label similarity.
        # ``selected_ids`` already contains forbidden ids plus the chosen
        # sibling, so the lexical candidate is guaranteed to be a new concept.
        if len(selected) < count:
            lexical = self._pick_lexical(
                target, selected_ids, forbidden_text_keys, render_fn, min_text_length
            )
            if lexical is not None:
                candidate = accept(lexical, DISTRACTOR_LEXICAL)
                if candidate is not None:
                    selected.append(candidate)

        # 3) Random distractors fill the remaining slots (and serve as fallback
        #    when sibling or lexical pools were empty after filtering).
        rng = random.Random(stable_int_seed(self._seed, target.id, task, "random"))
        attempts = 0
        max_attempts = max(_RANDOM_DRAW_ATTEMPTS, len(self._concepts) * 5)
        while len(selected) < count and self._concepts and attempts < max_attempts:
            attempts += 1
            concept = self._concepts[rng.randrange(len(self._concepts))]
            if concept.id in selected_ids:
                continue
            text = normalize_text(render_fn(concept))
            if not text or len(text) < min_text_length:
                continue
            if normalize_key(text) in used_text_keys:
                continue
            candidate = accept(concept, DISTRACTOR_RANDOM)
            if candidate is not None:
                selected.append(candidate)

        # Deterministic linear fallback for extremely constrained filters.
        if len(selected) < count:
            for concept in self._concepts:
                if len(selected) >= count:
                    break
                if concept.id in selected_ids:
                    continue
                candidate = accept(concept, DISTRACTOR_RANDOM)
                if candidate is not None:
                    selected.append(candidate)

        return selected

    def _pick_sibling(
        self,
        target: Concept,
        forbidden_ids: set[str],
        forbidden_text_keys: set[str],
        render: RenderFunction,
        min_text_length: int,
    ) -> Concept | None:
        """Return the most lexically similar eligible sibling of ``target``."""
        sibling_ids: set[str] = set()
        for parent_id in target.parents:
            sibling_ids.update(self._children_by_parent.get(parent_id, set()))
        sibling_ids.difference_update(forbidden_ids)

        siblings = [self._by_id[sid] for sid in sibling_ids if sid in self._by_id]
        # Rank by similarity (descending), then id for deterministic ties.
        siblings.sort(key=lambda c: (-string_similarity(target.label, c.label), c.id))
        for sibling in siblings:
            text = normalize_text(render(sibling))
            if not text or len(text) < min_text_length:
                continue
            if normalize_key(text) in forbidden_text_keys:
                continue
            return sibling
        return None

    def _pick_lexical(
        self,
        target: Concept,
        forbidden_ids: set[str],
        forbidden_text_keys: set[str],
        render: RenderFunction,
        min_text_length: int,
    ) -> Concept | None:
        """Return the lexically nearest eligible different concept.

        Candidate retrieval and ranking are cached per target: the token index
        supplies concepts sharing at least one informative word, and a rare
        character n-gram fallback supplies spelling-neighbour candidates when no
        shared token exists (e.g. ``Trismus`` / ``Strabismus``).  Ranking uses
        cheap token + character-ngram overlap instead of pairwise
        ``SequenceMatcher`` calls, keeping full-benchmark construction fast.
        """
        for candidate_id in self._lexical_ranked_ids(target):
            if candidate_id in forbidden_ids:
                continue
            concept = self._by_id.get(candidate_id)
            if concept is None:
                continue
            text = normalize_text(render(concept))
            if not text or len(text) < min_text_length:
                continue
            if normalize_key(text) in forbidden_text_keys:
                continue
            return concept
        return None

    def _lexical_ranked_ids(self, target: Concept) -> tuple[str, ...]:
        """Return cached lexical-neighbour ids ordered by decreasing similarity."""
        cached = self._lexical_cache.get(target.id)
        if cached is not None:
            return cached

        target_tokens = self._tokens_by_id.get(target.id, frozenset())
        target_ngrams = self._ngram_sets_by_id.get(target.id, frozenset())

        # 1) Token-based candidates: ignore very frequent tokens (e.g. "the",
        #    "abnormal") that would retrieve almost the whole ontology.
        candidate_ids: set[str] = set()
        for token in target_tokens:
            posting = self._token_index.get(token)
            if posting is None or len(posting) > _TOKEN_DF_LIMIT:
                continue
            candidate_ids.update(posting)

        # 2) Fallback for labels with no informative shared-token neighbour:
        #    use the rarest character 4-grams of the target label.
        if not candidate_ids:
            grams = sorted(
                target_ngrams,
                key=lambda gram: (len(self._ngram_index.get(gram, ())), gram),
            )
            for gram in grams[:8]:
                candidate_ids.update(self._ngram_index.get(gram, set()))
                if len(candidate_ids) >= 50:
                    break

        candidate_ids.discard(target.id)
        scored: list[tuple[int, str]] = []
        for candidate_id in candidate_ids:
            candidate_tokens = self._tokens_by_id.get(candidate_id, frozenset())
            candidate_ngrams = self._ngram_sets_by_id.get(candidate_id, frozenset())
            shared_tokens = len(target_tokens & candidate_tokens)
            shared_ngrams = len(target_ngrams & candidate_ngrams)
            if shared_tokens == 0 and shared_ngrams == 0:
                continue
            # Token overlap is more meaningful than spelling overlap, so it
            # dominates the ranking score while n-grams break ties.
            score = shared_tokens * 10 + shared_ngrams
            scored.append((score, candidate_id))

        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        ranked = tuple(candidate_id for _, candidate_id in scored[:_LEXICAL_TOP_K])
        self._lexical_cache[target.id] = ranked
        return ranked
