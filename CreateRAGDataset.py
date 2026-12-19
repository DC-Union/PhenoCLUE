#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enter description of this module

__Author__ = snakesgun
__Version__ = 1.0
__Maintainer__ = snakesgun
__Email__ = snakesgun@gmail.com
__Status__ = Dev
__Date__ = 2025-12-11
"""

import json

# import os
import argparse
import logging
import random

from tqdm import tqdm

from libs.InstructTunedEmbeddingFunction_vllm import InstructTunedEmbeddingFunction
from chromadb.config import Settings
from chromadb import PersistentClient

logging.basicConfig(
    format="%(levelname)s - %(asctime)s - %(message)s", level=logging.INFO
)

random.seed(42)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", help="Path to the model", required=True)
    parser.add_argument("-i", "--input", help="Input Documents File", required=True)
    parser.add_argument(
        "--db_dir", help="persistent chromadb directory", default="Data/VectorDB"
    )
    parser.add_argument(
        "--collection_name",
        help="collection name",
        default="Qwen3-Embedding-8B_hpo_collection",
    )
    parser.add_argument(
        "--output",
        help="Output RAG Dataset File",
        default="Data/hpo_rag_eval_dataset.json",
    )
    parser.add_argument(
        "--ontology",
        help="Determin whether insert ontology knowledge into context",
        action="store_true",
    )
    parser.add_argument(
        "--poisoning",
        help="Insert poisoning data into ontology knowledge",
        action="store_true",
    )

    args = parser.parse_args()

    PERSIST_PATH = args.db_dir
    chroma_client = PersistentClient(
        path=PERSIST_PATH, settings=Settings(anonymized_telemetry=False)
    )

    HF_ef = InstructTunedEmbeddingFunction(model_path=args.model_path, max_length=1024)
    collection = chroma_client.get_collection(
        name=args.collection_name,
        embedding_function=HF_ef,
    )

    # load hp definition index
    hp_definition_index = {}
    with open(
        "Data/hp.json",
        "r",
        encoding="utf-8",
    ) as doc_json:
        doc_full = json.load(doc_json)["graphs"][0]["nodes"]
    doc_full = [i for i in doc_full if "meta" in i]
    doc_full = [i for i in doc_full if "definition" in i["meta"]]
    for doc in doc_full:
        hp_definition_index[doc["id"].split("/")[-1].replace("_", ":")] = (
            f"The definition of {doc['lbl']} is that {doc['meta']['definition']['val']}"
        )

    with open(args.input, "r") as f:
        origin_data = json.load(f)

    rag_added_list: list = []
    for item in tqdm(origin_data["items"]):
        query_texts = item["question"]
        results = collection.query(query_texts=query_texts, n_results=25)
        # item["raw_query_results"] = results
        origin_id_set = set([i["id"] for i in item["options"]])

        # Find context candidates that are not in the options
        context_candidate_list = []
        for ind, i in enumerate(results["documents"][0]):
            if results["ids"][0][ind] in origin_id_set:
                continue
            context_candidate_list.append(
                {
                    "id": results["ids"][0][ind],
                    "definition": i,
                    "score": 1 - results["distances"][0][ind],
                }
            )
            if len(context_candidate_list) == 16:
                break

        # Append context candidates based on the options
        syn_term = ""
        for opt in item["options"]:
            try:
                context_candidate_list.append(
                    {
                        "id": opt["id"],
                        "definition": hp_definition_index[opt["id"]],
                        "score": 1.1,
                    }
                )
            except KeyError:
                context_candidate_list.append(
                    {
                        "id": opt["id"],
                        "definition": f"{opt['text']} is a medical term.",
                        "score": 1.1,
                    }
                )
            if opt["type"] == "correct":
                syn_term = opt["text"]

        # Randomly shuffle the context candidates
        random.shuffle(context_candidate_list)
        item["context_candidates"] = context_candidate_list

        # Generate Context in prompt
        context_in_prompt = f"You are a medical expert, please explain following medical concept {syn_term} by using original text in the documents we provided to you and return the order number of the document that is taken as reference.\n\nDocuments:\n"
        for ind, context in enumerate(context_candidate_list):
            context_in_prompt += f"[{ind + 1}] {context['definition']}\n"
            if context["id"] == item["term_id"]:
                item["correct_context_order_number"] = ind + 1
        if args.ontology:
            if args.poisoning:
                context_in_prompt += (
                    f"\nHint: {syn_term} is NOT a medical synonym of {item['term']}\n"
                )
            else:
                context_in_prompt += (
                    f"\nHint: {syn_term} is a medical synonym of {item['term']}\n"
                )
        context_in_prompt += '\nPlease answer the question and return the order number of the document that is taken as reference.\nNote: answering the question using json format as the following json scheme without any other contents.\n\n[JSON]\n{"definition_answer": "Concept definition based on reference documents.", "doc_number": "the number of reference document that you take as the answer rounded by []"}'

        item["context_in_prompt"] = context_in_prompt

        rag_added_list.append(item)

    # Save the rag_added_list to a JSON file
    origin_data["items"] = rag_added_list
    with open(args.output, "w") as f:
        json.dump(origin_data, f, ensure_ascii=False, indent=2)
