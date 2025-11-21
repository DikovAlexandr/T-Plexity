import httpx
import asyncio
from uuid import uuid4
import pandas as pd
import numpy as np
import os
import json
import time
from typing import List
from tqdm import tqdm
from rank_bm25 import BM25Okapi

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from a2a.client import A2ACardResolver, A2AClient
from a2a.types import (
    MessageSendParams,
    SendMessageRequest,
)


# CONFIG

MODEL = "Qwen/Qwen3-Next-80B-A3B-Instruct"
A2A_BASE_URL = "https://6adce28a-8257-454b-8720-8d710da80f13-agent.ai-agent.inference.cloud.ru"
A2A_TOKEN = "<token>"


# LLM chat wrappers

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
        return asyncio.run(_chat_async(prompt))
    except RuntimeError:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_chat_async(prompt))


# Data structures

class TelegramCorpus:
    def __init__(self, path="all_messages_8740.jsonl"):
        self.df = pd.read_json(path, lines=True)
        self.texts = self.df["text"].fillna("")
        self.df.reset_index(inplace=True)
        self.df.rename(columns={"index": "id"}, inplace=True)

    def sample_posts(self, n=200):
        return "\n".join(self.df.sample(n)["text"].tolist())


class HybridRetriever:
    """
    Гибрид: FAISS + BM25
    """

    def __init__(self, corpus: TelegramCorpus, embedding_model="ai-forever/FRIDA"):
        self.corpus = corpus
        self.embedding_model = embedding_model
        self.documents = [
            Document(page_content=text, metadata={"id": int(row.id)})
            for row, text in zip(corpus.df.itertuples(), corpus.texts)
        ]

        self.emb = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={"device": "cuda"}
        )

        self.vector_store = FAISS.from_documents(self.documents, self.emb)

        tokenized = [doc.page_content.split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query, k=20, alpha=0.7):
        vec_results = self.vector_store.similarity_search_with_score(query, k=k)
        vec_scores = {}

        for doc, dist in vec_results:
            sim = 1 / (1 + dist)
            vec_scores[int(doc.metadata["id"])] = sim

        bm25_raw = self.bm25.get_scores(query.split())
        max_bm25 = np.max(bm25_raw) if np.max(bm25_raw) > 0 else 1.0
        bm25_scores = bm25_raw / max_bm25

        hybrid_scores = {}
        all_ids = set(vec_scores.keys()) | set(range(len(self.corpus.df)))

        for idx in all_ids:
            v = vec_scores.get(idx, 0)
            b = bm25_scores[idx] if idx < len(bm25_scores) else 0
            hybrid_scores[idx] = alpha * v + (1 - alpha) * b

        top = sorted(hybrid_scores, key=lambda x: hybrid_scores[x], reverse=True)[:k]
        return top


class QuestionGenerator:
    def __init__(self, model, api_client, sleep_time=0.3):
        self.model = model
        self.api_client = api_client
        self.sleep_time = sleep_time

        self.BASE_PROMPT = """
        Ты – пользователь телеграма, подписчик инвестиционных каналов.
        Тебе прислан один конкретный пост. На его основе задай вопросы, которые люди действительно задают
        при поиске финансовой информации, используя ИИ-ассистента.

        Обязательные правила:
        1. Каждый вопрос должен напрямую относиться к данному посту.
        2. Используй термины, факты, компании, макропоказатели ИЗ текста поста.
        3. Не задавай вопросов общего характера, только по содержанию.
        4. Вопрос не должен ссылаться на пост, текст, автора поста, источник и тд.
        5. Вопрос формулируется как общий, но основанный на фактах и терминах, которые встречаются в тексте.
        6. Выдай результаты в виде списка вопросов — по одному вопросу на строку.

        Пример корректного формата (если нужно 3 вопроса):

        Как санкции влияют на финансовый сектор в Европе?
        Как изменится спрос на нефть при текущих прогнозах ОПЕК?
        Какие компании выигрывают от роста рынка облачных сервисов?
    """

    def generate_for_single_text(self, text: str, num_questions: int = 5) -> List[str]:
        prompt = self.BASE_PROMPT.format(n=num_questions) + "\nТекст:\n" + text + "\n"
        raw = self.api_client(self.model, prompt)
        cleaned = raw.strip()

        questions = [q.strip("- ").strip() for q in cleaned.split("\n") if q.strip()]
        questions = [q for q in questions if len(q) > 0]
        return questions[:num_questions]

    def generate_for_texts(self, texts: List[str], max_questions_total=200, max_questions_per_post=5):
        output = []
        progress = tqdm(total=max_questions_total, desc="Генерация вопросов", colour="green")

        for idx, t in enumerate(texts):
            if len(output) >= max_questions_total:
                break

            try:
                qs = self.generate_for_single_text(t, num_questions=max_questions_per_post)
                for q in qs:
                    output.append({"id": idx, "question": q})
                progress.update(len(qs))
            except Exception as e:
                print("Ошибка генерации:", e)

            time.sleep(self.sleep_time)

        progress.close()
        return output[:max_questions_total]


class LLMRanker:
    def __init__(self, model=MODEL):
        self.model = model

    def rank(self, query, posts, n=10):
        posts_block = "\n\n".join([f"Документ {i}:\n{txt}" for i, txt in enumerate(posts)])

        prompt = f"""
        Ты - эксперт по финансовому анализу и оценке релевантности информации.

        Тебе дан пользовательский вопрос и список документов (постов из Telegram). 
        Оцени КАЖДЫЙ документ по шкале от 0 до 5.

        Правила оценки (каждый пункт даёт +1 балл):
        1) +1 если документ содержит ключевые слова или сущности, совпадающие с вопросом.
        2) +1 если документ относится к той же теме, что и вопрос.
        3) +1 если документ содержит факты, которые можно использовать для ответа.
        4) +1 если документ помогает понять контекст вопроса.
        5) +1 если документ описывает то же явление / событие / процесс.

        Важно:
        - Верни ТОЛЬКО список чисел.
        - Никаких объяснений.

        Вопрос:
        "{query}"

        Документы:
        --------------------------------
        {posts_block}
        --------------------------------

        Формат ответа строго:
        [0, 1, 3, 2, ...]
        """

        raw = chat(self.model, prompt)
        cleaned = raw.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1].strip()
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()

        try:
            scores = json.loads(cleaned)
        except Exception:
            raise ValueError(f"LLM ответ невалидный JSON:\n{cleaned}")

        return scores


class DatasetBuilder:
    def __init__(self, corpus, retriever, ranker):
        self.corpus = corpus
        self.retriever = retriever
        self.ranker = ranker

    def build(self, qa_items, out_path="rag_eval_dataset.json", k=15):
        dataset = []

        for q in tqdm(qa_items):
            cand_ids = self.retriever.retrieve(q['question'], k=k)
            posts = self.corpus.df.iloc[cand_ids]["text"].tolist()

            try:
                scores = self.ranker.rank(q['question'], posts, n=k)
            except Exception as e:
                print("Ошибка ранкера:", e)
                continue

            if len(scores) != len(posts):
                print("Ошибка: неверное число скоров")
                continue

            for local_idx, score in enumerate(scores):
                global_idx = cand_ids[local_idx]
                row = self.corpus.df.iloc[global_idx]
                dataset.append({
                    "true_document_id": q['id'],
                    "question": q['question'],
                    "document_id": int(row.id),
                    "relevance_score": int(score)
                })

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

        return dataset


# MAIN

if __name__ == "__main__":
    print("Загружаем корпус")
    corpus = TelegramCorpus()

    print("Генерируем вопросы")
    qgen = QuestionGenerator(model=MODEL, api_client=chat)

    qa_items = qgen.generate_for_texts(
        corpus.texts,
        max_questions_total=44000,
        max_questions_per_post=5
    )

    print("Сохраняем queries.json")
    with open("queries.json", "w", encoding="utf-8") as f:
        json.dump(qa_items, f, ensure_ascii=False, indent=2)

    print("Инициализация HybridRetriever")
    retriever = HybridRetriever(corpus)

    print("Инициализация Ranker")
    ranker = LLMRanker()

    print("Строим датасет")
    builder = DatasetBuilder(corpus, retriever, ranker)
    dataset = builder.build(qa_items, "rag_eval_dataset.json", k=10)

    print("Готово. Файл rag_eval_dataset.json сохранён.")