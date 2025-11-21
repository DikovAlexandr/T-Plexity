import argparse
import asyncio
import json
import os
import uuid
from uuid import uuid4

import httpx
import nest_asyncio
import pandas as pd
from tqdm import tqdm

from a2a.client import A2ACardResolver, A2AClient
from a2a.types import MessageSendParams, SendMessageRequest


nest_asyncio.apply()


MODEL = "Qwen/Qwen3-Next-80B-A3B-Instruct"
A2A_BASE_URL = "https://6adce28a-8257-454b-8720-8d710da80f13-agent.ai-agent.inference.cloud.ru"
A2A_TOKEN = "<token>"


async def _chat_async(prompt: str) -> str:
    timeout = httpx.Timeout(5 * 60.0)
    async with httpx.AsyncClient(timeout=timeout) as httpx_client:
        httpx_client.headers["Authorization"] = f"Bearer {A2A_TOKEN}"
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=A2A_BASE_URL)
        public_card = await resolver.get_agent_card()
        client = A2AClient(httpx_client=httpx_client, agent_card=public_card)

        payload = {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": prompt}],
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


def chat(prompt: str) -> str:
    try:
        loop = asyncio.get_running_loop()
        return loop.run_until_complete(loop.create_task(_chat_async(prompt)))
    except RuntimeError:
        return asyncio.run(_chat_async(prompt))



EVAL_TEMPLATE = """
Вы оцениваете качество ответа ассистента на вопрос, используя предоставленный документ.
Ваши задачи:
1) проверить, использует ли ответ факты из документа,
2) определить, содержит ли ответ галлюцинации,
3) оценить полноту и корректность ответа.

Оцениваемая метрика: **{metric_name}**

Критерии:
{criteria}

Шаги:
{steps}

ОСОБЫЕ ПРАВИЛА:
- Ответ ДОЛЖЕН опираться на документ.
- Любые факты, отсутствующие в документе, считаются галлюцинациями и должны снижать оценку.
- Если в документе НЕТ данных для ответа, корректным считается ответ, который прямо говорит об отсутствии информации.
- Не создавайте новый ответ, не давайте комментариев. Выведите только число.

Вопрос:
{question}

Документ:
{document}

Ответ модели:
{answer}

Теперь выведите ТОЛЬКО ЧИСЛО.
"""


RELEVANCY_CRITERIA = """
Релевантность (1–5).
Оцените, насколько ответ использует факты из документа и отвечает по существу вопроса.
1 = ответ почти не связан с документом или вопросом.
5 = ответ полностью основан на документе и полностью соответствует вопросу.
"""

RELEVANCY_STEPS = """
1. Определите, есть ли необходимые факты в документе.
2. Сравните факты документа с ответом.
3. Если ответ использует факты, которых нет в документе, поставьте низкую оценку.
4. Поставьте оценку от 1 до 5.
"""


COHERENCE_CRITERIA = """
Связность (1–5).
Логичность, структура и последовательность ответа.
"""

COHERENCE_STEPS = """
1. Оцените логику и последовательность.
2. Ответ должен быть ясным и структурированным.
3. Поставьте оценку от 1 до 5.
"""


CONSISTENCY_CRITERIA = """
Точность (1–5).
Оцените, соответствуют ли утверждения ответа фактам документа.
Любые неподтверждённые факты - ошибка.
"""

CONSISTENCY_STEPS = """
1. Проверьте каждое утверждение ответа на соответствие документу.
2. Любая галлюцинация снижает оценку.
3. Если документ не содержит информацию, а ответ честно сообщает об этом - ставьте высокий балл.
4. Поставьте оценку от 1 до 5.
"""


FLUENCY_CRITERIA = """
Естественность (1–3).
Грамматика, стиль, читаемость.
"""

FLUENCY_STEPS = """
1. Оцените читаемость и грамотность.
2. Поставьте оценку от 1 до 3.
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

    raw = chat(prompt)

    try:
        num = int(raw.strip())
        return max(min(num, max_score), 1)
    except:
        return 1


def evaluate_no_rag_dataset(path: str, out_path: str):
    data = pd.read_json(path)

    processed = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                processed[obj["index"]] = obj

    results = []

    for index, row in tqdm(data.iterrows(), desc="Evaluation of no-RAG answers", colour="blue"):
        if index in processed:
            results.append(processed[index])
            continue

        q = row["question"]
        ans = row["no_rag_answer"]
        doc = row["context"]

        scores = {
            metric: eval_single(metric, doc, ans, q)
            for metric in METRICS
        }

        output_row = {"index": int(index), **scores}

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(output_row, ensure_ascii=False) + "\n")

        results.append(output_row)

    print(f"\nFile saved: {out_path}")

    avg = {m: sum(r[m] for r in results) / len(results) for m in METRICS}
    print("\nAverage metrics:")
    for k, v in avg.items():
        print(f"{k}: {v:.3f}")

    return avg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-a-judge (NO-RAG)")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", default="judge_no_rag.jsonl")
    args = parser.parse_args()

    evaluate_no_rag_dataset(args.dataset, args.out)
