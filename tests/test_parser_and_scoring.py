"""Tests for robust answer parsing and scoring."""

from __future__ import annotations

from phenoclue.analysis.scoring import option_type_for_letter, score_record
from phenoclue.evaluation.parser import parse_model_answer

OPTIONS = [
    {"key": "A", "text": "Complement factor B deficiency", "type": "random_distractor"},
    {"key": "B", "text": "Methionine malabsorption syndrome", "type": "sibling_distractor"},
    {"key": "C", "text": "Diarrhea 15, congenital", "type": "lexical_distractor"},
    {
        "key": "D",
        "text": "Immunoglobulin kappa light chain deficiency",
        "type": "random_distractor",
    },
]


def test_exact_and_wrapped_letters() -> None:
    exact = parse_model_answer("C", OPTIONS)
    assert (exact.letter, exact.quality) == ("C", "exact_letter")
    assert exact.text == "Diarrhea 15, congenital"

    wrapped = parse_model_answer("(c)", OPTIONS)
    assert (wrapped.letter, wrapped.quality) == ("C", "wrap_letter")

    bold = parse_model_answer("**D**", OPTIONS)
    assert (bold.letter, bold.quality) == ("D", "wrap_letter")


def test_last_line_and_declared_markers() -> None:
    last_line = parse_model_answer("Because of the phenotype profile.\n\n  (B)  ", OPTIONS)
    assert (last_line.letter, last_line.quality) == ("B", "last_line_letter")

    declared = parse_model_answer("Your Answer is (D)", OPTIONS)
    assert (declared.letter, declared.quality) == ("D", "declared")

    declared2 = parse_model_answer("The correct option is C.", OPTIONS)
    assert (declared2.letter, declared2.quality) == ("C", "declared")

    declared_cn = parse_model_answer("答案：B", OPTIONS)
    assert (declared_cn.letter, declared_cn.quality) == ("B", "declared")


def test_text_mention_and_longest_overlap() -> None:
    raw = (
        "Based on the clinical description, a medical expert would choose "
        "Immunoglobulin kappa light chain deficiency."
    )
    parsed = parse_model_answer(raw, OPTIONS)
    assert (parsed.letter, parsed.quality) == ("D", "text_mention")

    long_options = [
        {"key": "A", "text": "Pain", "type": "sibling_distractor"},
        {"key": "B", "text": "Painful urination", "type": "lexical_distractor"},
        {"key": "C", "text": "Cough", "type": "random_distractor"},
        {"key": "D", "text": "Fever", "type": "random_distractor"},
    ]
    overlap = parse_model_answer("The final diagnosis is **Painful urination**.", long_options)
    assert (overlap.letter, overlap.quality) == ("B", "text_mention")


def test_prose_without_evidence_is_unparsed() -> None:
    raw = (
        "Based on the clinical picture, a medical expert would not select any "
        "option here."
    )
    parsed = parse_model_answer(raw, OPTIONS)
    assert parsed.letter is None
    assert parsed.quality == "unparsed"

    empty = parse_model_answer("   ", OPTIONS)
    assert empty.letter is None and empty.quality == "unparsed"

    invalid = parse_model_answer("E", OPTIONS)
    assert invalid.letter is None and invalid.quality == "unparsed"


def test_scoring_concept_and_disease_identity() -> None:
    concept_record = {
        "options": OPTIONS,
        "answer_key": "D",
        "model_answer": "D",
    }
    scored = score_record(concept_record)
    assert scored.correct_by_letter
    assert scored.correct_by_disease is None

    duplicate_disease_options = [
        {"key": "A", "text": "Disease X", "type": "correct"},
        {"key": "B", "text": "Disease Y", "type": "distractor"},
        {"key": "C", "text": "Disease X", "type": "distractor"},
        {"key": "D", "text": "Disease Z", "type": "distractor"},
    ]
    disease_record = {
        "options": duplicate_disease_options,
        "answer_key": "A",
        "disease_name": "Disease X",
        "model_answer": "C",
    }
    duplicate_scored = score_record(disease_record)
    assert duplicate_scored.correct_by_letter is False
    assert duplicate_scored.correct_by_disease is True
    assert option_type_for_letter(disease_record, "C") == "distractor"

    wrong = score_record(
        {
            "options": duplicate_disease_options,
            "answer_key": "A",
            "disease_name": "Disease X",
            "model_answer": "B",
        }
    )
    assert wrong.correct_by_letter is False
    assert wrong.correct_by_disease is False

    unparsed = score_record(
        {
            "options": duplicate_disease_options,
            "answer_key": "A",
            "disease_name": "Disease X",
            "model_answer": "I am not sure.",
        }
    )
    assert unparsed.letter is None
    assert unparsed.correct_by_disease is False
