"""Unified scoring for PhenoCLUE result records.

Two correctness notions are kept side by side:

* **letter correctness** -- the parsed option letter equals ``answer_key``;
* **disease identity correctness** -- the disease named by the selected option
  equals the ground-truth disease name after normalisation.

For the phenotype-to-disease benchmark, disease-identity correctness is the
primary definition because it stays valid if the same disease appears under two
option labels.  Concept-understanding items have unique option texts by
construction, so letter and text correctness coincide there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from phenoclue.evaluation.parser import ParsedAnswer, parse_model_answer
from phenoclue.utils import normalize_key, normalize_text


@dataclass(frozen=True)
class ScoredPrediction:
    """Parsed prediction plus both correctness definitions."""

    letter: str | None
    text: str | None
    text_key: str | None
    quality: str
    matched_by: str
    needs_review: bool
    answer_key: str | None
    correct_by_letter: bool
    correct_by_disease: bool | None
    error: str | None = None

    @property
    def parsed(self) -> bool:
        """True when a valid option letter was extracted."""
        return self.letter is not None


def option_type_for_letter(record: dict[str, Any], letter: str | None) -> str | None:
    """Return the ``type`` field of the option selected by ``letter``."""
    if not letter:
        return None
    for option in record.get("options") or []:
        if not isinstance(option, dict):
            continue
        if normalize_text(option.get("key")).upper() == letter.upper():
            return str(option.get("type") or option.get("source") or "unknown")
    return None


def score_record(record: dict[str, Any]) -> ScoredPrediction:
    """Parse ``model_answer`` afresh and score one result record.

    Re-parsing from the raw response (rather than trusting stored parse
    fields) guarantees that parser improvements apply retroactively when old
    result files are re-analysed.
    """
    options = record.get("options")
    if not isinstance(options, list):
        options = []

    raw_answer = record.get("model_answer")
    if raw_answer is None or not str(raw_answer).strip():
        parsed = ParsedAnswer(quality="unparsed", matched_by="missing model_answer")
    else:
        parsed = parse_model_answer(raw_answer, options)

    answer_key_raw = record.get("answer_key") or record.get("correct_option_key")
    answer_key = normalize_text(answer_key_raw).upper() or None
    correct_by_letter = bool(parsed.letter and answer_key and parsed.letter == answer_key)

    disease_name = record.get("disease_name") or record.get("correct_disease")
    if disease_name is None:
        correct_by_disease: bool | None = None
    else:
        disease_key = normalize_key(disease_name)
        correct_by_disease = bool(parsed.text_key and disease_key and parsed.text_key == disease_key)

    error = record.get("error")
    return ScoredPrediction(
        letter=parsed.letter,
        text=parsed.text,
        text_key=parsed.text_key,
        quality=parsed.quality,
        matched_by=parsed.matched_by,
        needs_review=parsed.needs_review,
        answer_key=answer_key,
        correct_by_letter=correct_by_letter,
        correct_by_disease=correct_by_disease,
        error=str(error) if error else None,
    )
