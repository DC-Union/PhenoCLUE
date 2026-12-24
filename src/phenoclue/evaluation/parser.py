"""Robust extraction of a selected option letter from a model response.

Models sometimes answer with a bare letter, sometimes with ``Answer: C``,
sometimes with a full option text inside prose, and occasionally with lengthy
reasoning that mentions several options.  Substring matching against ``ABCD``
is unsafe (the letter ``A`` appears in almost every English sentence), so this
module uses ordered, evidence-based extraction layers:

1. ``exact_letter`` -- the whole response is one option letter;
2. ``wrap_letter`` -- the whole response is one letter with decoration
   (``(B)``, ``**C**``, ``D.``);
3. ``last_line_letter`` -- the last non-empty line is a lone letter;
4. ``declared`` -- an explicit answer marker such as ``"Answer: B"``,
   ``"Your Answer is (D)"`` or ``"答案是 C"`` (rightmost marker wins);
5. ``text_mention`` -- an option's full text appears in the response (the
   rightmost mention wins, and longer option names win overlapping spans);
6. ``unparsed`` -- no reliable evidence; the response is left unparsed instead
   of guessing from stray letters in prose.

This is a stricter redesign of the legacy parser: the risky bare-token
fallback was removed so an article such as "a" can never become option A.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from phenoclue.utils import normalize_key, normalize_text

QUALITY_ORDER: tuple[str, ...] = (
    "exact_letter",
    "wrap_letter",
    "last_line_letter",
    "declared",
    "text_mention",
    "unparsed",
)
STRUCTURAL_QUALITIES = frozenset({"exact_letter", "wrap_letter", "last_line_letter", "declared"})
REVIEW_QUALITIES = frozenset({"text_mention", "unparsed"})
DEFAULT_LETTERS = "ABCD"

# Decoration allowed around a lone option letter (markdown, brackets, trailing
# Western/Chinese punctuation).
_DECOR_PREFIX = r"(?:[*_`]+)?\s*(?:\(|\[)?\s*"
_DECOR_SUFFIX = r"\s*(?:\)|\])?\s*[\.\,\:\;、。]?\s*(?:[*_`]+)?"

# Explicit answer declarations.  ``([A-Za-z])`` is later replaced by the
# allowed letter class so a word can never be captured accidentally.
_DECLARED_PATTERNS: tuple[str, ...] = (
    r"your\s+answer\s*(?:is)?\s*[:\-]?\s*\(?\s*([A-Za-z])\s*\)?",
    r"(?:final\s+)?answer\s*(?:is)?\s*[:\-]?\s*\(?\s*([A-Za-z])\s*\)?",
    r"(?:correct|best|right)\s+(?:option|choice|answer)\s*(?:is|:)\s*\(?\s*([A-Za-z])\s*\)?",
    r"(?:option|choice)\s*[:\-]?\s*\(?\s*([A-Za-z])\s*\)?",
    r"(?:choose|select|pick)\s*[:\-]?\s*\(?\s*([A-Za-z])\s*\)?",
    r"(?:最终答案|答案|故选|选项)\s*(?:是|为)?\s*[:\-：]?\s*\(?\s*([A-Za-z])\s*\)?",
)


@dataclass(frozen=True)
class ParsedAnswer:
    """Structured outcome of parsing one model response."""

    letter: str | None = None
    text: str | None = None
    text_key: str | None = None
    quality: str = "unparsed"
    matched_by: str = ""
    n_options_mentioned: int = 0
    mention_keys: tuple[str, ...] = ()
    raw_excerpt: str = ""

    @property
    def is_structural(self) -> bool:
        """True when the response directly referenced a letter."""
        return self.quality in STRUCTURAL_QUALITIES

    @property
    def needs_review(self) -> bool:
        """True when the parse relied on weak evidence or failed."""
        return self.quality in REVIEW_QUALITIES

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "letter": self.letter,
            "text": self.text,
            "text_key": self.text_key,
            "quality": self.quality,
            "matched_by": self.matched_by,
            "is_structural": self.is_structural,
            "needs_review": self.needs_review,
            "n_options_mentioned": self.n_options_mentioned,
            "mention_keys": list(self.mention_keys),
            "raw_excerpt": self.raw_excerpt,
        }


def _lone_letter_re(letters: str) -> re.Pattern[str]:
    """Compile a regex matching a line that consists only of one letter."""
    return re.compile(
        rf"^{_DECOR_PREFIX}([{letters}]){_DECOR_SUFFIX}$",
        re.IGNORECASE,
    )


def _declared_res(letters: str) -> tuple[re.Pattern[str], ...]:
    """Compile declaration regexes restricted to the allowed option letters."""
    upper = letters.upper()
    letter_class = f"{upper}{upper.lower()}"
    patterns: list[re.Pattern[str]] = []
    for pattern in _DECLARED_PATTERNS:
        # Keep the captured letter inside the allowed option class and require
        # that it is not the prefix of a longer word (so prose such as
        # "select any option" never turns into option A).
        restricted = pattern.replace(
            "([A-Za-z])", f"([{letter_class}])(?![A-Za-z])"
        )
        patterns.append(re.compile(restricted, re.IGNORECASE))
    return tuple(patterns)


def _strip_emphasis(text: str) -> str:
    """Remove common markdown emphasis characters before text matching."""
    return re.sub(r"[*_`]+", "", text)


def _non_empty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines in original order."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _resolve_option_mentions(
    haystack_key: str, options: Sequence[dict[str, Any]]
) -> list[tuple[int, int, str, int]]:
    """Locate full option texts in the normalised response.

    Each returned span is ``(start, end, option_key, option_text_length)``.
    When two option texts overlap, the longer option wins so that a short
    option cannot shadow a longer one that contains it (e.g. ``"Pain"`` and
    ``"Painful urination"``).
    """
    spans: list[tuple[int, int, str, int]] = []
    for option in options:
        key = normalize_text(option.get("key")).upper()
        name = normalize_key(option.get("text"))
        if not key or not name:
            continue
        search_from = 0
        while True:
            index = haystack_key.find(name, search_from)
            if index < 0:
                break
            spans.append((index, index + len(name), key, len(name)))
            search_from = index + 1

    if not spans:
        return []

    spans.sort(key=lambda span: (span[0], -span[3]))
    resolved: list[tuple[int, int, str, int]] = []
    for span in spans:
        if resolved and span[0] < resolved[-1][1]:
            # Overlapping the previously kept span: prefer the longer text.
            if span[3] > resolved[-1][3]:
                resolved[-1] = span
            continue
        resolved.append(span)
    return resolved


def parse_model_answer(
    raw: Any,
    options: Sequence[dict[str, Any]],
    *,
    letters: str = DEFAULT_LETTERS,
    excerpt_length: int = 200,
) -> ParsedAnswer:
    """Extract the selected option from a raw model response.

    Parameters
    ----------
    raw
        Raw model content (coerced to string unless ``None``).
    options
        Option dictionaries containing at least ``key`` and ``text``.
    letters
        Allowed option letters; defaults to ``ABCD``.
    excerpt_length
        Maximum characters retained in ``raw_excerpt`` for audit logs.
    """
    text = "" if raw is None else str(raw)
    excerpt = text[:excerpt_length].replace("\n", " ")
    if not text.strip():
        return ParsedAnswer(quality="unparsed", matched_by="empty response", raw_excerpt=excerpt)

    letters_upper = letters.upper()
    lone_re = _lone_letter_re(letters_upper)
    declared_res = _declared_res(letters_upper)
    stripped = text.strip()

    # Layer 1/2: whole response is a lone letter (possibly decorated).
    match = lone_re.match(stripped)
    if match:
        letter = match.group(1).upper()
        quality = "exact_letter" if stripped.upper() == letter else "wrap_letter"
        return _finalize(
            ParsedAnswer(
                letter=letter,
                quality=quality,
                matched_by="whole response is a lone letter",
                raw_excerpt=excerpt,
            ),
            options,
        )

    # Layer 3: the last non-empty line is a lone letter.
    for line in reversed(_non_empty_lines(text)):
        match = lone_re.match(line)
        if match:
            letter = match.group(1).upper()
            return _finalize(
                ParsedAnswer(
                    letter=letter,
                    quality="last_line_letter",
                    matched_by=f"last non-empty line is '{line}'",
                    raw_excerpt=excerpt,
                ),
                options,
            )

    # Layer 4: explicit declaration marker; take the rightmost declaration.
    best_position = -1
    best_letter: str | None = None
    for regex in declared_res:
        for match in regex.finditer(text):
            if match.start() > best_position:
                best_position = match.start()
                best_letter = match.group(1).upper()
    if best_letter is not None:
        return _finalize(
            ParsedAnswer(
                letter=best_letter,
                quality="declared",
                matched_by=f"declaration at char {best_position}",
                raw_excerpt=excerpt,
            ),
            options,
        )

    # Layer 5: a full option text appears in the response.
    haystack = normalize_key(_strip_emphasis(text))
    mentions = _resolve_option_mentions(haystack, options)
    if mentions:
        mention_keys = tuple(mention[2] for mention in mentions)
        distinct_keys = tuple(dict.fromkeys(mention_keys))
        _, _, letter, _ = mentions[-1]
        ambiguous = len(distinct_keys) > 1
        matched_by = f"rightmost of {len(mentions)} option mention(s)"
        if ambiguous:
            matched_by += f" AMBIGUOUS: {len(distinct_keys)} distinct options named"
        return _finalize(
            ParsedAnswer(
                letter=letter,
                quality="text_mention",
                matched_by=matched_by,
                n_options_mentioned=len(distinct_keys),
                mention_keys=mention_keys,
                raw_excerpt=excerpt,
            ),
            options,
        )

    # Layer 6: no reliable evidence -- deliberately do not guess.
    return ParsedAnswer(
        quality="unparsed",
        matched_by="no lone letter, declaration, or option text found",
        raw_excerpt=excerpt,
    )


def _finalize(parsed: ParsedAnswer, options: Sequence[dict[str, Any]]) -> ParsedAnswer:
    """Attach option text/key when the parsed letter maps to a real option."""
    by_key = {normalize_text(option.get("key")).upper(): option for option in options}
    if parsed.letter is None or parsed.letter not in by_key:
        return ParsedAnswer(
            letter=None,
            quality="unparsed",
            matched_by=(
                f"{parsed.matched_by} | letter {parsed.letter} not in option keys"
                if parsed.letter
                else parsed.matched_by
            ),
            raw_excerpt=parsed.raw_excerpt,
        )
    option = by_key[parsed.letter]
    option_text = normalize_text(option.get("text"))
    return ParsedAnswer(
        letter=parsed.letter,
        text=option_text,
        text_key=normalize_key(option_text),
        quality=parsed.quality,
        matched_by=parsed.matched_by,
        n_options_mentioned=parsed.n_options_mentioned,
        mention_keys=parsed.mention_keys,
        raw_excerpt=parsed.raw_excerpt,
    )


def parse_item(record: dict[str, Any]) -> ParsedAnswer:
    """Parse the ``model_answer`` field of one evaluation result record."""
    options = record.get("options")
    if not isinstance(options, list):
        options = []
    return parse_model_answer(record.get("model_answer"), options)
