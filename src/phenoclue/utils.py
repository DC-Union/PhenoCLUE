"""Small, dependency-free helpers shared across PhenoCLUE modules."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_text(value: Any) -> str:
    """Return a display-preserving but whitespace-normalised string.

    Unicode is normalised to NFC before collapsing every whitespace run to a
    single space.  Case is preserved because this form is used for option
    labels that humans read in reports.
    """
    if value is None:
        return ""
    text = unicodedata.normalize("NFC", str(value))
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_key(value: Any) -> str:
    """Return the canonical comparison key for a string (lower-cased NFC).

    Option texts, ground-truth disease names and HPO labels are compared with
    this single definition so that ``"Kabuki Syndrome 1"`` and
    ``"Kabuki syndrome 1"`` never disagree merely because of casing/spacing.
    """
    return normalize_text(value).lower()


def tokenize(value: Any) -> list[str]:
    """Split a string into lower-cased alphanumeric tokens."""
    return _TOKEN_RE.findall(normalize_key(value))


def string_similarity(left: Any, right: Any) -> float:
    """Compute a 0..1 lexical similarity between two labels.

    Two complementary signals are used:

    * ``difflib.SequenceMatcher`` ratio over normalised character sequences,
      which catches spelling variants such as ``Myopia`` / ``Hyperopia``;
    * token Jaccard overlap, which catches multi-word variants such as
      ``Severe myopia`` / ``Myopia`` where character-level ratios are weaker.

    The maximum of the two scores is returned.  Identical keys return ``1.0``;
    empty inputs return ``0.0``.
    """
    key_left = normalize_key(left)
    key_right = normalize_key(right)
    if not key_left or not key_right:
        return 0.0
    if key_left == key_right:
        return 1.0

    from difflib import SequenceMatcher

    sequence_score = SequenceMatcher(None, key_left, key_right).ratio()
    tokens_left = set(tokenize(key_left))
    tokens_right = set(tokenize(key_right))
    if tokens_left and tokens_right:
        jaccard = len(tokens_left & tokens_right) / len(tokens_left | tokens_right)
        return max(sequence_score, jaccard)
    return sequence_score


def char_ngrams(value: Any, n: int = 4) -> set[str]:
    """Return character n-grams used to build the lexical-neighbour index.

    Punctuation is replaced by spaces and lower-cased, then 4-grams are
    extracted.  Labels shorter than ``n`` collapse to one whole-string gram so
    that short HPO terms still participate in the index.
    """
    key = _NON_ALNUM_RE.sub(" ", normalize_key(value)).strip()
    if not key:
        return set()
    if len(key) <= n:
        return {key}
    return {key[index : index + n] for index in range(len(key) - n + 1)}


def stable_int_seed(*parts: Any) -> int:
    """Derive a deterministic integer seed from arbitrary values.

    Python's built-in ``hash`` is salted per process, so it cannot be used when
    benchmark construction must be byte-for-byte reproducible.  BLAKE2b gives a
    stable 64-bit integer across runs and platforms.
    """
    payload = "::".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file without loading it fully."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_parent(path: Path) -> None:
    """Create the parent directory of ``path`` when it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON through a temporary sibling file and ``os.replace``.

    An interrupted write therefore never leaves a truncated target file, which
    matters for long-running benchmark builds and evaluation checkpoints.
    """
    ensure_parent(path)
    serialised = json.dumps(payload, ensure_ascii=False, indent=2)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(serialised)
        handle.write("\n")
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> int:
    """Atomically write an iterable of JSON objects as JSON Lines.

    Returns the number of records written.  The temporary file lives next to
    the target so ``os.replace`` stays on the same filesystem.
    """
    ensure_parent(path)
    count = 0
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")
            count += 1
        temp_path = Path(handle.name)
    os.replace(temp_path, path)
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSON Lines into a list of dictionaries, skipping blank lines."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON line: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def read_json_records(path: Path) -> list[dict[str, Any]]:
    """Read either JSON Lines (``.jsonl``) or a JSON object/list file.

    A ``.json`` file may contain a list of records or an object with an
    ``items`` list, mirroring the dataset convention used by the parent project.
    """
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("items"), list):
        records = payload["items"]
    else:
        raise ValueError(f"{path}: expected a JSON list or an object with an 'items' list")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"{path}: every record must be a JSON object")
    return records
