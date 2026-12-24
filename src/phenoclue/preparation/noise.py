"""Add distractor diseases (``noise_diseases``) to the disease master.

This is the third preparation step for the phenotype-to-disease benchmark:

``disease_clinical_descriptions_with_synonyms.json`` ->
``disease_clinical_descriptions_with_noise.json``

The script encodes each disease's synonym-replaced clinical description with a
sentence-embedding model (TeaBERT by default), computes cosine similarities,
and attaches the top-k most similar *other* diseases as ``noise_diseases``.
Those diseases become the three distractors of each four-option item.

The embedding dependencies (numpy / torch / transformers) are optional and are
imported lazily so the rest of PhenoCLUE works without them.  Install them with
``uv sync --extra prepare`` before running this preparation step.
"""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import Any

from phenoclue.utils import write_json_atomic


def _import_optional(module_name: str) -> Any:
    """Import an optional preparation dependency or raise an actionable error."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError(
            "This preparation step needs optional dependencies. "
            "Run `uv sync --extra prepare` inside PhenoCLUE/ and retry."
        ) from exc


class TeaBERTEncoder:
    """Sentence encoder using TeaBERT (XLM-RoBERTa) with mean pooling."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        torch = _import_optional("torch")
        transformers = _import_optional("transformers")
        self._torch = torch
        self.batch_size = batch_size
        self.max_length = max_length

        # Resolve device: explicit request -> cuda when available -> cpu.
        resolved_device = device
        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            resolved_device = "cpu"
        self.device = torch.device(resolved_device)

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_path))
        self.model = transformers.AutoModel.from_pretrained(
            str(model_path), torch_dtype=torch.float32
        )
        self.model.to(self.device)
        self.model.eval()

    def mean_pooling(self, token_embeddings: Any, attention_mask: Any) -> Any:
        """Average token embeddings weighted by the attention mask."""
        mask = attention_mask.unsqueeze(-1).float()
        return (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def encode(self, texts: list[str]) -> Any:
        """Encode texts into L2-normalised embeddings (numpy array)."""
        torch = self._torch
        all_embeddings: list[Any] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                outputs = self.model(**inputs)
                embeddings = self.mean_pooling(
                    outputs.last_hidden_state, inputs["attention_mask"]
                )
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu())
        if not all_embeddings:
            return torch.empty((0, 0)).numpy()
        return torch.cat(all_embeddings, dim=0).numpy()


def find_top_k_neighbors(
    embeddings: Any, *, k: int = 3, device: Any = "cpu"
) -> tuple[Any, Any]:
    """Find the top-k most cosine-similar rows for each row of embeddings."""
    torch = _import_optional("torch")
    if len(embeddings) <= k:
        raise ValueError(f"Need more than {k} records to choose {k} distinct neighbours")
    tensor = torch.from_numpy(embeddings).to(device)
    similarity = torch.mm(tensor, tensor.T)
    similarity.fill_diagonal_(-float("inf"))
    top_values, top_indices = torch.topk(similarity, k=k, dim=1)
    return top_values.cpu().numpy(), top_indices.cpu().numpy()


def attach_noise_diseases(
    data: list[dict[str, Any]], top_values: Any, top_indices: Any
) -> list[dict[str, Any]]:
    """Return copies of ``data`` with ``noise_diseases`` attached.

    ``top_values`` and ``top_indices`` are 2-D arrays/lists where row ``i``
    gives the similarity scores and indices of the selected neighbours for
    record ``i``.  Each neighbour records rank, source index, database id,
    disease name and rounded similarity score.
    """
    updated: list[dict[str, Any]] = []
    for index, entry in enumerate(data):
        neighbors: list[dict[str, Any]] = []
        row_indices = top_indices[index]
        row_values = top_values[index]
        for rank in range(len(row_indices)):
            neighbor_index = int(row_indices[rank])
            if neighbor_index < 0 or neighbor_index >= len(data):
                raise IndexError(f"Neighbour index {neighbor_index} out of range")
            neighbor = data[neighbor_index]
            neighbors.append(
                {
                    "rank": rank + 1,
                    "index": neighbor_index,
                    "database_id": neighbor.get("database_id", ""),
                    "disease_name": neighbor.get("disease_name", ""),
                    "similarity_score": round(float(row_values[rank]), 6),
                }
            )
        new_entry = dict(entry)
        new_entry["noise_diseases"] = neighbors
        updated.append(new_entry)
    return updated


def _profile_text(entry: dict[str, Any]) -> str:
    """Use the synonym-replaced profile when present, else the preferred one."""
    replacement = entry.get("clinical_description_replacement")
    if isinstance(replacement, str) and replacement.strip():
        return replacement
    return str(entry.get("clinical_description", ""))


def run_prepare_noise_diseases(
    input_path: Path,
    output_path: Path,
    model_path: Path | str,
    *,
    device: str = "auto",
    batch_size: int = 32,
    max_length: int = 512,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run the embedding-based distractor selection and write the JSON file."""
    with input_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{input_path}: expected a JSON list of disease records")
    if len(data) <= top_k:
        raise ValueError(f"Need more than {top_k} records to select neighbours")

    started = time.monotonic()
    texts = [_profile_text(entry) for entry in data if isinstance(entry, dict)]
    if len(texts) != len(data):
        raise ValueError(f"{input_path}: every record must be a JSON object")

    encoder = TeaBERTEncoder(
        model_path, device=device, batch_size=batch_size, max_length=max_length
    )
    embeddings = encoder.encode(texts)
    top_values, top_indices = find_top_k_neighbors(
        embeddings, k=top_k, device=encoder.device
    )
    updated = attach_noise_diseases(data, top_values, top_indices)
    write_json_atomic(output_path, updated)

    top1_scores = [float(top_values[index][0]) for index in range(len(updated))]
    return {
        "input_records": len(updated),
        "top_k": top_k,
        "device": str(encoder.device),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "top1_similarity_mean": round(sum(top1_scores) / len(top1_scores), 4),
        "top1_similarity_min": round(min(top1_scores), 4),
        "top1_similarity_max": round(max(top1_scores), 4),
    }
