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

from typing import Dict, Any, Optional
from openai import AsyncOpenAI


class ChatTester(object):
    def __init__(
        self,
        model_name: str,
        base_url: Optional[str],
        api_key: Optional[str],
        extra_body: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=api_key)
        self.extra_body = extra_body
        self.reasoning_effort = reasoning_effort

    async def tester(self, question: Dict[str, Any]) -> Dict[str, Any]:
        options = "\n".join([f"{i['key']}. {i['text']}" for i in question["options"]])
        prompt = f"{question['question']}\n{options}\nYour Answer is (Please only choose one option and answer with the option key, e.g. A): "
        # print(prompt)
        # print(self.extra_body)
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            extra_body=self.extra_body,
            reasoning_effort=self.reasoning_effort,
        )
        # print(response)
        choice = response.choices[0]
        message = choice.message
        # Some providers include optional fields like reasoning, tool_calls, etc.
        if "baichuan-m2" in self.model_name.lower():
            content_string = getattr(message, "content", None)
            reasoning_content, content = content_string.split("</think>")
            if reasoning_content == "":
                reasoning = None
            else:
                reasoning = reasoning_content.strip()
            content = content.strip()
        else:
            content = getattr(message, "content", None)
            reasoning = getattr(message, "reasoning_content", None)
            if reasoning is None:
                reasoning = getattr(message, "reasoning", None)
        return {
            "content": content,
            "reasoning": reasoning,
        }

    async def __call__(self, question: Dict[str, Any]) -> Dict[str, Any]:
        return await self.tester(question)


if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    import asyncio

    load_dotenv()
    # api_key = os.getenv("DEEPSEEK_API_KEY")
    # api_key = os.getenv("OPENAI_API_KEY")
    # api_key = os.getenv("OPENROUTER_API_KEY")
    api_key = os.getenv("BLSC_API_KEY")
    # base_url = os.getenv("DEEPSEEK_BASE_URL")
    # base_url = os.getenv("OPENAI_BASE_URL")
    # base_url = os.getenv("OPENROUTER_BASE_URL")
    # base_url = os.getenv("LOCAL_BASE_URL")
    base_url = os.getenv("BLSC_BASE_URL")
    # model_tester = ChatTester("deepseek-reasoner", base_url, api_key)
    # model_tester = ChatTester(
    #     "openai/gpt-5.2",
    #     base_url,
    #     api_key,
    #     # extra_body={"reasoning": {"effort": "none"}},
    #     reasoning_effort="none",
    # )
    # model_tester = ChatTester(
    #     "google/gemini-3-flash-preview", base_url, api_key, reasoning_effort="high"
    # )
    # model_tester = ChatTester(
    #     "Baichuan-M2-32B",
    #     base_url,
    #     api_key,
    #     extra_body={
    #         "chat_template_kwargs": {
    #             "thinking_mode": "off",
    #         },
    #     },
    # )
    model_tester = ChatTester(
        "Baichuan-M3",
        base_url,
        api_key,
        extra_body={
            "chat_template_kwargs": {
                "thinking_mode": "off",
            },
        },
    )
    # model_tester = ChatTester(
    #     "Citrus1.0-Qwen",
    #     base_url,
    #     api_key,
    #     extra_body={
    #         "chat_template_kwargs": {"enable_thinking": True},
    #     },
    # )

    question = {
        "question": "You are a medical expert, please select the most accurate synonym for the medical term 'Apathy'.",
        "options": [
            {"key": "A", "text": "indifference"},
            {"key": "B", "text": "Aphasia"},
            {"key": "C", "text": "philtrum long (physical finding)"},
            {"key": "D", "text": "lethargy"},
        ],
    }
    print(asyncio.run(model_tester(question)))
