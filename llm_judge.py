import os
import time
import json
import uuid4
import asyncio
import argparse
from typing import List, Dict

import pandas as pd
import httpx
import nest_asyncio
from dotenv import load_dotenv
from tqdm import tqdm
import backoff
from openai import OpenAI
from groq import Groq

from a2a.client import A2ACardResolver, A2AClient
from a2a.types import MessageSendParams, SendMessageRequest

load_dotenv()
nest_asyncio.apply()


MODEL = "Qwen/Qwen3-Next-80B-A3B-Instruct"
A2A_BASE_URL = "https://6adce28a-8257-454b-8720-8d710da80f13-agent.ai-agent.inference.cloud.ru"
A2A_TOKEN = "<token>"


async def _chat_async(prompt: str) -> str:
    timeout = httpx.Timeout(5 * 60.0)

    async with httpx.AsyncClient(timeout=timeout) as httpx_client:
        httpx_client.headers["Authorization"] = f"Bearer {A2A_TOKEN}"

        resolver = A2ACardResolver(
            httpx_client=httpx_client,
            base_url=A2A_BASE_URL,
        )
        public_card = await resolver.get_agent_card()

        client = A2AClient(
            httpx_client=httpx_client,
            agent_card=public_card,
        )

        payload = {
            "message": {
                "role": "user",
                "parts": [
                    {"kind": "text", "text": prompt}
                ],
                "messageId": uuid4().hex,
            },
        }

        request = SendMessageRequest(
            id=str(uuid4()),
            params=MessageSendParams(**payload)
        )

        response = await client.send_message(request)
        response_dict = response.model_dump(mode="json", exclude_none=True)

        try:
            artifacts = response_dict["result"]["artifacts"]
            for part in artifacts[0]["parts"]:
                if part.get("kind") == "text":
                    return part["text"]
        except Exception:
            pass

        return str(response_dict)


def chat(model: str, prompt: str) -> str:

    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(_chat_async(prompt))
        return loop.run_until_complete(task)
    except RuntimeError:
        return asyncio.run(_chat_async(prompt))


#client = Groq(
#    api_key="GROQ_API_KEY"
#)

#def call_groq(prompt: str) -> str:
#    resp = client.chat.completions.create(
#        model="openai/gpt-oss-120b",
#        messages=[{"role": "user", "content": prompt}],
#        temperature=0,
#        max_tokens=500,
#    )
#    return resp.choices[0].message.content


EVAL_TEMPLATE = """
Вам будет предоставлен один ответ ассистента, написанный для ответа на вопрос, и резюмирующий информацию из постов телеграм каналов.
Ваша задача — оценить резюме по одной метрике.
Пожалуйста, внимательно прочитайте и поймите эти инструкции.
Оставляйте этот документ открытым во время оценки и при необходимости обращайтесь к нему.

Оценивается: **{metric_name}**

Критерии:
{criteria}

Шаги для оценки:
{steps}

Важные правила:
- Ты оцениваешь ТОЛЬКО качество ответа ассистента.
- Ты НЕ создаёшь новый ответ.
- Ты НЕ исправляешь ответ.
- Ты НЕ пересказываешь документ.
- Ты НЕ объясняешь решение.
- ВЫВЕДИ ТОЛЬКО ЧИСЛО.

Структура документа:
- Ниже приведён набор отдельных постов из Telegram-каналов.
- Каждый пост отделён строкой "===== DOC BREAK =====".
- Посты НЕ связаны друг с другом.
- Могут встречаться нерелевантные или неактуальные части — игнорируй всё, что не относится к вопросу.


Вопрос к модели:
{question}

Текст постов:
{document}

Ответ модели:
{answer}

Теперь выдай ТОЛЬКО ЧИСЛО без текста, без пояснений.
"""


# Метрика: Релевантность

RELEVANCY_CRITERIA = """
Релевантность (1–5).
Оцените, насколько ответ использует информацию из документа и соответствует вопросу.
1 = почти нет связи.
5 = отлично раскрывает информацию из постов.
Аннотаторы должны были штрафовать аннотации, содержащие избыточную и лишнюю информацию.
"""

RELEVANCY_STEPS = """
1. Внимательно прочтите ответ и исходный текст постов.
2. Сопоставьте ключевые факты документа и ответа.
3. Определите, взяты ли факты из документа.
4. Определите, нет ли "воды" или отхода от темы.
5. Важно: если в предоставленных постах отсутствует информация для ответа на вопрос, корректным считается ответ, который прямо указывает на отсутствие необходимых данных без выдумывания фактов. В таких случаях такой ответ оценивается как релевантный, поскольку он опирается на анализ предоставленного контекста.
6. Поставьте оценку 1–5.
"""

# Метрика: Связность (Coherence)

COHERENCE_CRITERIA = """
Связность (1–5).
Насколько ответ логичен, структурирован, читаем, идёт от мысли к мысли.
"""

COHERENCE_STEPS = """
1. Оцените логическую последовательность.
2. Оцените структуру текста.
3. Оцените согласованность.
4. Поставь оценку 1–5.
"""

# Метрика: Фактическая точность (Consistency)

CONSISTENCY_CRITERIA = """
Точность (1–5).
Фактическое соответствие между ответом и резюмируемым источником (посты телеграм). \
Фактически согласованный ответ содержит только утверждения, вытекающие из исходного текста. \
Аннотаторам также было предложено выносить штрафные санкции за ответы, содержащие ложные факты.
"""

CONSISTENCY_STEPS = """
1. Сверь каждый факт ответа с информацией из текста постов.
2. Подсчитай неточности или фактические ошибки, не подтвержденные постами.
3. Если в тексте постов отсутствуют сведения, позволяющие ответить на вопрос, корректным считается ответ, который честно сообщает об отсутствии информации и не делает неподтверждённых выводов. Такой ответ следует оценивать максимально, поскольку он не содержит фактических ошибок и избегает галлюцинаций.
4. Поставь оценку 1–5.
"""

# Метрика Fluency

FLUENCY_CRITERIA = """
Естественность (1–3): качество ответа с точки зрения грамматики, орфографии, пунктуации, выбора слов и структуры предложений.
1: Плохо. В ответе много ошибок, которые затрудняют понимание или звучат неестественно.
2: Удовлетворительно. В ответе есть некоторые ошибки, которые влияют на ясность или связность текста, но основные моменты по-прежнему понятны.
3: Хорошо. В ответе мало или совсем нет ошибок, текст легко читается и воспринимается.
"""

FLUENCY_STEPS = """
Прочитайте резюме и оцените его беглость по заданным критериям. Поставьте оценку беглости от 1 до 3.
"""

METRICS = {
    "relevance": (RELEVANCY_CRITERIA, RELEVANCY_STEPS, 5),
    "coherence": (COHERENCE_CRITERIA, COHERENCE_STEPS, 5),
    "consistency": (CONSISTENCY_CRITERIA, CONSISTENCY_STEPS, 5),
    "fluency": (FLUENCY_CRITERIA, FLUENCY_STEPS, 3),
}


def eval_single(metric: str, doc: str, answer: str, question: str) -> int:
    criteria, steps, max_score = METRICS[metric]

    prompt = EVAL_TEMPLATE.format(
        metric_name=metric,
        criteria=criteria,
        steps=steps,
        document=doc,
        answer=answer,
        question=question
    )

    raw = chat(MODEL, prompt)

    try:
        num = int(raw)
        return max(min(num, max_score), 1)
    except:
        return 1


def evaluate_rag_dataset(path: str, out_path: str):

    data = pd.read_json(path)

    processed = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                processed[obj["index"]] = obj

    results = []
    cache = {}

    for index, row in tqdm(data.iterrows(), desc="Evaluation of LLM answers", colour="blue"):
        if index in processed:
            results.append(processed[index])
            continue

        doc = row["context"]
        ans = row["answer"]
        q = row["question"]

        if index in cache:
            scores = cache[index]
        else:
            scores = {
                metric: eval_single(metric, doc, ans, q)
                for metric in METRICS
            }
            cache[index] = scores

        output_row = {
            "index": int(index),
            **scores
        }

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(output_row, ensure_ascii=False) + "\n")
        results.append(output_row)
    print(f"\nFile saved: {out_path}")

    avg = {}
    if len(results) > 0:
        for metric in METRICS:
            avg[metric] = sum(r[metric] for r in results) / len(results)
    else:
        for metric in METRICS:
            avg[metric] = 0

    print("\nAverage metrics:")
    for k, v in avg.items():
        print(f"{k}: {v:.3f}")

    return avg



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-a-judge")
    parser.add_argument("--dataset", required=True, help="JSON or JSONL with RAG results")
    parser.add_argument("--out", default="judge_scores.jsonl", help="Where to save metrics")
    args = parser.parse_args()

    evaluate_rag_dataset(args.dataset, args.out)