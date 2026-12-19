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
import re

REASONING_PATTERN = re.compile(
    r"<think>(.*?)</think>\n<answer>(.*?)</answer>", re.DOTALL
)


class ChatTesterCitrus(object):
    def __init__(
        self,
        model_name: str,
        base_url: Optional[str],
        api_key: Optional[str],
        extra_body: Optional[Dict[str, Any]] = None,
        reasoning_flag: bool = False,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=api_key)
        self.extra_body = extra_body
        self.reasoning_flag = reasoning_flag

    async def tester(self, question: Dict[str, Any]) -> Dict[str, Any]:
        options = "\n".join([f"{i['key']}. {i['text']}" for i in question["options"]])
        if self.reasoning_flag:
            prompt = """You are tasked with addressing a medical examination question. Please carefully read the question, provide a detailed thought process, and then present your final answer.
Here is the question:
<Question>
{question}
</Question>

Please begin your response.

The formatted output should be as follows:
<think>
[Insert Your Detailed Thought Process here]
</think>
<answer>
[Insert Your Final Answer here]
</answer>

"""
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert with extensive experience in medical research and clinical practice, and you are needed to assist users in answering questions related to medical issues. Let's think step by step.",
                }
            ]
        else:
            prompt = ""
            messages = []
        prompt += f"{question['question']}\n{options}\nYour Answer is (Please only choose one option and answer with the option key, e.g. A): "
        messages.append(
            {"role": "user", "content": prompt},
        )
        response = await self.client.chat.completions.create(
            model=self.model_name, messages=messages
        )
        # print(response)
        choice = response.choices[0]
        message = choice.message
        # Some providers include optional fields like reasoning, tool_calls, etc.
        if self.reasoning_flag:
            reasoning = getattr(message, "reasoning_content", None)
            if reasoning is not None:
                reasoning = reasoning.strip()
                content = (
                    getattr(message, "content", None)
                    .strip()
                    .strip("<answer>")
                    .strip("</answer>")
                    .strip()
                )
            else:
                match = REASONING_PATTERN.search(message.content)
                if match:
                    reasoning = match.group(1).strip()
                    content = match.group(2).strip()
        else:
            content = getattr(message, "content", None).strip()
            reasoning = None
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
    api_key = os.getenv("BLSC_API_KEY")
    # base_url = os.getenv("BLSC_BASE_URL")
    base_url = os.getenv("LOCAL_BASE_URL")
    model_tester = ChatTesterCitrus(
        "Citrus1.0-Qwen", base_url, api_key, reasoning_flag=True
    )
    # model_tester = ChatTesterCitrus(
    #     "Qwen2.5-72B-Instruct", base_url, api_key, reasoning_flag=True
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
