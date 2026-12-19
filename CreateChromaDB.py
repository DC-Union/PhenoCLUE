#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enter description of this module

__Author__ = snakesgun
__Version__ = 1.0
__Maintainer__ = snakesgun
__Email__ = snakesgun@gmail.com
__Status__ = Dev
__Date__ = 2025-12-08
"""

import json
import chromadb
import os

from chromadb.config import Settings

from libs.InstructTunedEmbeddingFunction_vllm import InstructTunedEmbeddingFunction

import logging

logging.basicConfig(
    format="%(levelname)s - %(asctime)s - %(message)s", level=logging.INFO
)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", help="Path to the model")
    parser.add_argument("-i", "--input", help="Input Documents File")
    parser.add_argument(
        "--db_dir", help="persistent chromadb directory", default="Data/VectorDB"
    )
    parser.add_argument(
        "--max_len", type=int, help="Max length of tokens", default=1024
    )

    args = parser.parse_args()
    PERSIST_PATH = args.db_dir

    if not os.path.exists(PERSIST_PATH):
        os.makedirs(PERSIST_PATH)

    chroma_client = chromadb.PersistentClient(
        path=PERSIST_PATH, settings=Settings(anonymized_telemetry=False)
    )

    model_name = args.model_path
    input_file = args.input
    max_len = args.max_len

    HF_ef = InstructTunedEmbeddingFunction(model_path=model_name, max_length=max_len)
    logging.info("Generate {} DB......".format(model_name.split("/")[-1]))
    collection = chroma_client.create_collection(
        name="{}_hpo_collection".format(model_name.split("/")[-1]),
        metadata={"hnsw:space": "cosine"},
        embedding_function=HF_ef,
    )
    with open(
        input_file,
        "r",
        encoding="utf-8",
    ) as doc_json:
        doc_full = json.load(doc_json)["graphs"][0]["nodes"]
    doc_full = [i for i in doc_full if "meta" in i]
    doc_full = [i for i in doc_full if "definition" in i["meta"]]
    id_list = [i["id"].split("/")[-1].replace("_", ":") for i in doc_full]
    doc_list = [
        f"The definition of {i['lbl']} is that {i['meta']['definition']['val']}"
        for i in doc_full
    ]
    meta_list = [{"full": json.dumps(i, ensure_ascii=False)} for i in doc_full]
    if len(id_list) > chroma_client.get_max_batch_size():
        # create split batches
        for i in range(0, len(id_list), chroma_client.get_max_batch_size()):
            collection.add(
                documents=doc_list[i : i + chroma_client.get_max_batch_size()],
                ids=id_list[i : i + chroma_client.get_max_batch_size()],
                metadatas=meta_list[i : i + chroma_client.get_max_batch_size()],
            )
    else:
        collection.add(documents=doc_list, ids=id_list, metadatas=meta_list)
    logging.info("Finished Generating DB......")
    print(collection.count(), collection.peek(2))
