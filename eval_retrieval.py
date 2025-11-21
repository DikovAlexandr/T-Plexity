import json
import logging
from pathlib import Path
from typing import List, Dict
import numpy as np
import json

from config import Config
from document_processor import DocumentProcessor
from hybrid_search import HybridSearchEngine



def dcg(relevances: List[float]) -> float:
    return sum(rel / np.log2(idx + 2) for idx, rel in enumerate(relevances))

def ndcg_at_k(true_rels: List[float], k=10) -> float:
    truncated = true_rels[:k]
    ideal = sorted(truncated, reverse=True)
    idcg = dcg(ideal)
    return dcg(truncated) / idcg if idcg > 0 else 0.0

def precision_at_k(binary_rels: List[int], k=10) -> float:
    return sum(binary_rels[:k]) / k

def recall_at_k(binary_rels: List[int], total_relevant: int, k=10) -> float:
    return sum(binary_rels[:k]) / total_relevant if total_relevant > 0 else 0.0

def average_precision(binary_rels: List[int]) -> float:
    score = 0
    hit_count = 0
    for i, rel in enumerate(binary_rels, start=1):
        if rel == 1:
            hit_count += 1
            score += hit_count / i
    return score / hit_count if hit_count > 0 else 0.0

def reciprocal_rank(binary_rels: List[int]) -> float:
    for i, rel in enumerate(binary_rels, start=1):
        if rel == 1:
            return 1 / i
    return 0.0


# Оценка

def evaluate(retriever, eval_data, documents_df):
    metrics = {
        "nDCG@5": [],
        "nDCG@10": [],
        "Precision@5": [],
        "Precision@10": [],
        "Recall@5": [],
        "Recall@10": [],
        "MAP": [],
        "MRR": [],
    }


    qa_groups: Dict[str, List[Dict]] = {}
    for row in eval_data:
        qa_groups.setdefault(row["question"], []).append(row)

    retrieved_cache = []

    for question, rows in qa_groups.items():

        # Документы по релевантности
        gold_scores = {r["message_id"]: r["relevance_score"] for r in rows}

        # Бинаризация
        gold_binary = {doc_id: int(score >= 3) for doc_id, score in gold_scores.items()}

        # Эталонное число релевантных
        total_rel = sum(gold_binary.values())

        # Поиск
        results = retriever.search(question, k=10)
        retrieved_ids = [doc["document"].metadata["message_id"] for doc in results]
        retrieved_cache.append({
            "question": question,
            "true_message_ids": list(gold_scores.keys()),
            "retrieved_message_ids": retrieved_ids
        })

        rel_scores_ranked = [gold_scores.get(doc_id, 0) for doc_id in retrieved_ids]
        rel_binary_ranked = [gold_binary.get(doc_id, 0) for doc_id in retrieved_ids]


        metrics["nDCG@5"].append(ndcg_at_k(rel_scores_ranked, 5))
        metrics["nDCG@10"].append(ndcg_at_k(rel_scores_ranked, 10))
        metrics["Precision@5"].append(precision_at_k(rel_binary_ranked, 5))
        metrics["Precision@10"].append(precision_at_k(rel_binary_ranked, 10))
        metrics["Recall@5"].append(recall_at_k(rel_binary_ranked, total_rel, 5))
        metrics["Recall@10"].append(recall_at_k(rel_binary_ranked, total_rel, 10))
        metrics["MAP"].append(average_precision(rel_binary_ranked))
        metrics["MRR"].append(reciprocal_rank(rel_binary_ranked))

    with open("retrieved_ids.json", "w", encoding="utf-8") as f:
        json.dump(retrieved_cache, f, ensure_ascii=False, indent=2)
    print("Сохранен retrieved_ids.json")
    final = {m: float(np.mean(values)) for m, values in metrics.items()}

    print("Evaluation Results")
    for key, val in final.items():
        print(f"{key}: {val:.4f}")

    return final



if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    print("Загрузка корпуса")
    processor = DocumentProcessor()
    documents = processor.process_messages(Config.MESSAGES_PATH)

    print("Инициализация поиска")
    search_engine = HybridSearchEngine(documents)
    message_ids = []

    with open("all_messages.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            message_ids.append(obj["message_id"])
    print("Загрузка rag_eval_dataset.json")
    with open("rag_eval_dataset.json", "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    for item in eval_data:
        doc_id = item["document_id"]  # индекс в all_messages.jsonl
    
        if 0 <= doc_id < len(message_ids):
            item["message_id"] = message_ids[doc_id]
        else:
            item["message_id"] = None
    print("Запуск оценки")
    evaluate(search_engine, eval_data, documents)
