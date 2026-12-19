#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enter description of this module

__Author__ = snakesgun
__Version__ = 1.0
__Maintainer__ = snakesgun
__Email__ = snakesgun@gmail.com
__Status__ = Dev
__Date__ = 2024-07-09
"""

# __import__("pysqlite3")
# import sys

# sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

import torch

from torch import Tensor
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel  # , BitsAndBytesConfig

from chromadb import Documents, EmbeddingFunction, Embeddings


class InstructTunedEmbeddingFunction(EmbeddingFunction):
    def __init__(
        self,
        model_path: str,
        instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
        max_length: int = 1024,
        batch_size: int = 4,
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        # quantization_config = BitsAndBytesConfig(
        #     load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
        # )
        self.model = AutoModel.from_pretrained(
            model_path,
            # quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
        self.max_length = max_length
        self.instruction = instruction
        self.model_path = model_path
        self.batch_size = batch_size

    def get_detailed_instruct(self, task_description: str, query: str) -> str:
        return f"Instruct: {task_description}\nQuery:{query}"

    def last_token_pool(
        self, last_hidden_states: Tensor, attention_mask: Tensor
    ) -> Tensor:
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths,
            ]

    def __call__(self, input: Documents) -> Embeddings:
        # embed the documents somehow
        input_texts = [
            self.get_detailed_instruct(self.instruction, query) for query in input
        ]
        iters = range(0, len(input_texts), self.batch_size)
        embeddings = []
        for i in tqdm(iters):
            batch_dict = self.tokenizer(
                input_texts[i : i + self.batch_size],
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

            outputs = self.model(**batch_dict)
            results = self.last_token_pool(
                outputs.last_hidden_state, batch_dict["attention_mask"]
            )
            embeddings += results.detach().numpy().tolist()

        return embeddings


if __name__ == "__main__":
    import numpy as np
    import time

    ef = InstructTunedEmbeddingFunction(
        model_path="/Share/homes/Models/Qwen3-Embedding-8B"
    )
    start_time = time.time()
    for i in range(10):
        result = np.array(ef(["Fever ", "Headache"])).shape
    time_usage = time.time() - start_time
    print(result, time_usage)
