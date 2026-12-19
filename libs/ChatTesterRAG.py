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


class ChatTesterRAG(object):
    def __init__(
        self,
        model_name: str,
        base_url: Optional[str],
        api_key: Optional[str],
        reasoning_effort: str = "none",
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=api_key)
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body

    async def tester(self, question: Dict[str, Any]) -> Dict[str, Any]:
        prompt = question["context_in_prompt"]
        # print(prompt)
        if self.model_name.startswith("google") or self.model_name.startswith("openai"):
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort=self.reasoning_effort,
            )
        else:
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                extra_body=self.extra_body,
            )
        # print(response)
        choice = response.choices[0]
        message = choice.message
        # Some providers include optional fields like reasoning, tool_calls, etc.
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
    api_key = os.getenv("OPENROUTER_API_KEY")
    # api_key = os.getenv("BLSC_API_KEY")
    # base_url = os.getenv("DEEPSEEK_BASE_URL")
    # base_url = os.getenv("OPENAI_BASE_URL")
    base_url = os.getenv("OPENROUTER_BASE_URL")
    # base_url = os.getenv("LOCAL_BASE_URL")
    # model_tester = ChatTesterRAG("deepseek-chat", base_url, api_key)
    # model_tester = ChatTesterRAG("openai/gpt-5.2", base_url, api_key)
    model_tester = ChatTesterRAG(
        "google/gemini-3-flash-preview", base_url, api_key, reasoning_effort="minimal"
    )
    # model_tester = ChatTesterRAG(
    #     "Baichuan-M2-32B",
    #     base_url,
    #     api_key,
    #     extra_body={
    #         "chat_template_kwargs": {
    #             "thinking_mode": "off",
    #         },
    #     },
    # )
    question = {
        "context_in_prompt": """You are a medical expert, please explain following medical concept Lockjaw by using orginal text in the documents we provided to you and return the order number of the document that is taken as reference.\n\nDocuments:\n[1] The definition of Premature birth is that The birth of a baby of less than 37 weeks of gestational age.\n[2] The definition of Masseter muscular weakness is that Reduced strength of the masseter muscle, whose primary function is to elevate the mandible and thereby raise the mandible towards the maxilla, closing the jaw.\n[3] The definition of Abnormality of lateral pterygoid muscle is that An abnormality of a lateral pterygoid muscle.\n[4] The definition of Myotonia of the jaw is that Slowed relaxation of muscles in the jaw.\n[5] The definition of Abnormality of mentalis muscle is that An abnormality of a mentalis muscle.\n[6] The definition of Abnormality of the temporomandibular joint is that An anomaly of the temporomandibular joint.\n[7] The definition of Risus sardonicus is that Fixed sarcastic grimace and anxious expression. Caused by spasms of the masseter and other facial muscles.\n[8] The definition of Trismus is that Limitation in the ability to open the mouth.\n[9] The definition of Craniofacial dystonia is that A form of focal dystonia affecting the face and especially the jaw that is induced by the act of speaking. It is an involuntary contraction of the masticatory muscles, resulting in dysarthria or dysphagia.\n[10] The definition of Jaw claudication is that Pain in the jaw or ear induced by chewing or otherwise moving the jaw.\n[11] The definition of Mandibular prognathia is that Abnormal prominence of the chin related to increased length of the mandible.\n[12] The definition of Restricted tongue movement is that Limited ability to move the tongue related to mechanical restrictions such as akyloglossia and not associated with tongue muscle weakness.\n[13] The definition of Abnormality of masticatory muscle is that Any abnormality of the masticatory muscle.\n[14] The definition of Triangular-shaped open mouth is that A facial appearance characterized by a permanently or nearly permanently opened mouth, in which the upper lip is tented in a way that the opened mouth has the appearance of a triangle.\n[15] The definition of Oromandibular dystonia is that A kind of focal dystonia characterized by forceful contractions of the face, jaw, and/or tongue causing difficulty in opening and closing the mouth and often affecting chewing and speech.\n[16] The definition of Strabismus is that A misalignment of the eyes so that the visual axes deviate from bifoveal fixation. The classification of strabismus may be based on a number of features including the relative position of the eyes, whether the deviation is latent or manifest, intermittent or constant, concomitant or otherwise and according to the age of onset and the relevance of any associated refractive error.\n[17] The definition of Perioral spasm is that A sudden involuntary contraction of the musculature surrounding the mouth.\n[18] The definition of Abnormality of medial pterygoid muscle is that An abnormality of a medial pterygoid muscle.\n[19] The definition of Jaw contracture is that Limitation of motion of the jaw due to structural changes in a muscle such as the massseter responsible for jaw movement.\n[20] The definition of Abnormality of masseter muscle is that An abnormality of a masseter muscle.\n\nPlease answer the question and return the order number of the document that is taken as reference.\nNote: Please answer the question using json format as the following json scheme withou any other contents.\n[JSON]\n{ "definition_answer": "Answer concept definition here based on reference documents. If there is none of them is correct, please answer 'none of above' here", "doc_number": "the number of reference document that you take as the answer rounded by []. If you answered 'none of above' before, please set -1 here"}"""
    }
    print(asyncio.run(model_tester(question)))
