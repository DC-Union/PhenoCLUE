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

# import vllm
from vllm import LLM

# from tqdm import tqdm

from chromadb import Documents, EmbeddingFunction, Embeddings


class InstructTunedEmbeddingFunction(EmbeddingFunction):
    def __init__(
        self,
        model_path: str,
        instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
        max_length: int = 1024,
        batch_size: int = 4,
    ) -> None:
        self.model = LLM(
            model_path,
            task="embed",
            seed=42,
            tensor_parallel_size=2,
        )
        self.max_length = max_length
        self.instruction = instruction
        self.batch_size = batch_size

    def get_detailed_instruct(self, task_description: str, query: str) -> str:
        return f"Instruct: {task_description}\nQuery:{query}"

    def __call__(self, input: Documents) -> Embeddings:
        # embed the documents somehow
        input_texts = [
            self.get_detailed_instruct(self.instruction, query) for query in input
        ]
        iters = range(0, len(input_texts), self.batch_size)
        embeddings = []
        for i in iters:
            outputs = self.model.embed(input_texts[i : i + self.batch_size])
            results = torch.tensor([o.outputs.embedding for o in outputs])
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
