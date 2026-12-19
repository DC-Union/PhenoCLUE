#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enter description of this module

__Author__ = snakesgun
__Version__ = 1.0
__Maintainer__ = snakesgun
__Email__ = snakesgun@gmail.com
__Status__ = Dev
__Date__ = 2025-11-05
"""

import asyncio
import os
# from typing import Optional

from tqdm import tqdm

from libs.ChatTesterRAG import ChatTesterRAG

# from libs.LLMTester import LLMTester


def main() -> None:
    import json
    from argparse import ArgumentParser

    from dotenv import load_dotenv

    load_dotenv()
    parser = ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "DeepSeek",
            "OpenAI",
            "Qwen3",
            "Baichuan",
            "Citrus",
            "Gemini",
            "GPT-3.5",
            "Qwen2.5",
        ],
    )
    parser.add_argument(
        "--type", type=str, required=True, choices=["syn", "withKB", "poison"]
    )
    args = parser.parse_args()

    question_file = args.input
    with open(question_file, "r") as f:
        questions = json.load(f)["items"]

    model_name = args.model

    if model_name == "DeepSeek":
        api_key = os.getenv("BLSC_API_KEY")
        base_url = os.getenv("BLSC_BASE_URL")
        model_tester = ChatTesterRAG("DeepSeek-V3.2-Instruct", base_url, api_key)
    elif model_name == "Qwen3":
        api_key = os.getenv("BLSC_API_KEY")
        base_url = os.getenv("BLSC_BASE_URL")
        model_tester = ChatTesterRAG("Qwen3-235B-A22B-Instruct-2507", base_url, api_key)
        # model_tester = ChatTester("Qwen3-235B-A22B-Thinking-2507", base_url, api_key)
    elif model_name == "Qwen2.5":
        api_key = os.getenv("BLSC_API_KEY")
        base_url = os.getenv("BLSC_BASE_URL")
        model_tester = ChatTesterRAG("Qwen2.5-72B-Instruct", base_url, api_key)
    elif model_name == "OpenAI":
        api_key = os.getenv("OPENROUTER_API_KEY")
        base_url = os.getenv("OPENROUTER_BASE_URL")
        model_tester = ChatTesterRAG(
            "openai/gpt-5.2", base_url, api_key, reasoning_effort="none"
        )
    elif model_name == "GPT-3.5":
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        model_tester = ChatTesterRAG("gpt-3.5-turbo", base_url, api_key)
    elif model_name == "Gemini":
        api_key = os.getenv("OPENROUTER_API_KEY")
        base_url = os.getenv("OPENROUTER_BASE_URL")
        model_tester = ChatTesterRAG(
            "google/gemini-3-flash-preview",
            base_url,
            api_key,
            reasoning_effort="minimal",
        )
    elif model_name == "Baichuan":
        api_key = os.getenv("BLSC_API_KEY")
        base_url = os.getenv("LOCAL_BASE_URL")
        model_tester = ChatTesterRAG(
            "Baichuan-M2-32B",
            base_url,
            api_key,
            extra_body={
                "chat_template_kwargs": {"thinking_mode": "off"},
            },
        )
    elif model_name == "Citrus":
        # model_tester = LLMTester("/Share/homes/Models/Lingshu-32B")
        api_key = os.getenv("BLSC_API_KEY")
        base_url = os.getenv("LOCAL_BASE_URL")
        model_tester = ChatTesterRAG("Citrus1.0-Qwen", base_url, api_key)

    results = []
    exceptions = []

    async def run_all(questions_list):
        # Limited concurrency via semaphore; configurable through env MAX_CONCURRENCY
        max_concurrency = int(os.getenv("MAX_CONCURRENCY", "2"))
        request_timeout = float(os.getenv("REQUEST_TIMEOUT", "1024"))
        sema = asyncio.Semaphore(max_concurrency)

        async def process_one(q):
            async with sema:
                try:
                    # Add per-request timeout to prevent hanging
                    resp = await asyncio.wait_for(
                        model_tester(q), timeout=request_timeout
                    )
                    # resp may be a string or a dict with content/reasoning
                    if isinstance(resp, dict):
                        content = resp.get("content", "")
                        reasoning = resp.get("reasoning")
                    else:
                        content = str(resp)
                        reasoning = None
                    q_with_answer = {
                        "term_id": q["term_id"],
                        "term": q["term"],
                        "options": q["options"],
                        "context_candidates": q["context_candidates"],
                        "correct_context_order_number": q[
                            "correct_context_order_number"
                        ],
                        "context_in_prompt": q["context_in_prompt"],
                    }
                    q_with_answer["model_answer"] = str(content).strip()
                    if reasoning is not None:
                        q_with_answer["model_reasoning"] = reasoning
                    return ("ok", q_with_answer)
                except asyncio.TimeoutError:
                    q_with_error = {
                        "term_id": q["term_id"],
                        "term": q["term"],
                        "options": q["options"],
                        "context_candidates": q["context_candidates"],
                        "correct_context_order_number": q[
                            "correct_context_order_number"
                        ],
                        "context_in_prompt": q["context_in_prompt"],
                    }
                    q_with_error["error"] = f"Timeout after {request_timeout}s"
                    return ("err", q_with_error)
                except Exception as e:
                    q_with_error = {
                        "term_id": q["term_id"],
                        "term": q["term"],
                        "options": q["options"],
                        "context_candidates": q["context_candidates"],
                        "correct_context_order_number": q[
                            "correct_context_order_number"
                        ],
                        "context_in_prompt": q["context_in_prompt"],
                    }
                    q_with_error["error"] = str(e)
                    return ("err", q_with_error)

        tasks = [asyncio.create_task(process_one(q)) for q in questions_list]
        with tqdm(total=len(tasks), desc="Processing questions") as pbar:
            for coro in asyncio.as_completed(tasks):
                status, payload = await coro
                if status == "ok":
                    results.append(payload)
                else:
                    exceptions.append(payload)
                pbar.update(1)

    asyncio.run(run_all(questions))
    print(f"Completed processing: results={len(results)}, exceptions={len(exceptions)}")

    # Save results to JSON file in Results directory, filename includes model_name and type
    os.makedirs("Results_RAG", exist_ok=True)
    output_path = os.path.join(
        "Results_RAG", f"results_rag_{model_name}_{args.type}.json"
    )
    # Atomic write to avoid partial files
    tmp_output_path = os.path.join(
        "Results_RAG", f".tmp_results_rag_{model_name}_{args.type}.json"
    )
    with open(tmp_output_path, "w", encoding="utf-8") as out_f:
        json.dump({"items": results}, out_f, ensure_ascii=False, indent=2)
    os.replace(tmp_output_path, output_path)
    print(f"Saved results to {output_path}")

    # Save exceptions if any
    os.makedirs("Exceptions_RAG", exist_ok=True)
    exceptions_path = os.path.join(
        "Exceptions_RAG", f"exceptions_rag_{model_name}_{args.type}.json"
    )
    # Atomic write for exceptions
    tmp_exceptions_path = os.path.join(
        "Exceptions_RAG", f".tmp_exceptions_rag_{model_name}_{args.type}.json"
    )
    with open(tmp_exceptions_path, "w", encoding="utf-8") as exc_f:
        json.dump({"items": exceptions}, exc_f, ensure_ascii=False, indent=2)
    os.replace(tmp_exceptions_path, exceptions_path)
    print(f"Saved exceptions to {exceptions_path} (count={len(exceptions)})")


if __name__ == "__main__":
    main()
