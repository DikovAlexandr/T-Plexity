import json
import requests
import logging
from google import genai
from pathlib import Path
from typing import Dict, Any
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

API_URL = "http://localhost:8000"
ANSWERS_FILE = Path("answers_20.json")
# ANSWERS_FILE = Path("answers_100_alpha_07.json")
TIMEOUT = 300.0

GEMINI_API_KEY = "AIzaSyA2o82AMad6Sq9HNHeDtI_kYSVo1GEttGo"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_SLEEP_SECONDS = 5

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
last_gemini_call = 0.0

def get_answer_from_agent(question: str, question_id: str) -> Dict[str, Any]:
    try:
        logger.info(f"[{question_id}] Отправка запроса: {question[:80]}...")
        
        response = requests.post(
            f"{API_URL}/answer",
            json={
                "question": question,
                "k": 5
            },
            timeout=TIMEOUT
        )
        
        response.raise_for_status()
        result = response.json()
        
        answer = result.get("answer", "")
        search_time = result.get("search_time_ms", 0)
        generation_time = result.get("generation_time_ms", 0)
        context_docs = result.get("context_documents", 0)
        
        logger.info(
            f"[{question_id}] ✓ Ответ получен: {len(answer)} символов, "
            f"поиск: {search_time:.0f}ms, генерация: {generation_time:.0f}ms, "
            f"документов: {context_docs}"
        )
        
        return {
            "answer": answer,
            "search_time_ms": search_time,
            "generation_time_ms": generation_time,
            "context_documents": context_docs,
            "metadata": result.get("metadata", {})
        }
        
    except requests.exceptions.HTTPError as e:
        logger.error(f"[{question_id}] HTTP ошибка: {e.response.status_code} - {e.response.text}")
        return {
            "answer": f"Ошибка API: {e.response.status_code}",
            "error": True
        }
    except requests.exceptions.Timeout:
        logger.error(f"[{question_id}] Превышено время ожидания ({TIMEOUT}s)")
        return {
            "answer": "Превышено время ожидания ответа от сервера",
            "error": True
        }
    except Exception as e:
        logger.error(f"[{question_id}] Ошибка: {e}", exc_info=True)
        return {
            "answer": f"Ошибка: {str(e)}",
            "error": True
        }


def process_all_questions():
    logger.info(f"Загрузка файла: {ANSWERS_FILE}")
    if not ANSWERS_FILE.exists():
        logger.error(f"Файл не найден: {ANSWERS_FILE}")
        return
    
    with open(ANSWERS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    questions = data.get("question", {})
    if not questions:
        logger.error("В файле нет вопросов")
        return
    
    logger.info(f"Найдено вопросов: {len(questions)}")
    
    if "answers" not in data:
        data["answers"] = {}
    
    try:
        health_response = requests.get(f"{API_URL}/health", timeout=10)
        if health_response.status_code != 200:
            logger.warning(f"API health check вернул статус {health_response.status_code}")
    except Exception as e:
        logger.error(f"Не удалось подключиться к API: {e}")
        logger.error(f"Убедитесь, что сервис запущен на {API_URL}")
        return
    
    total = len(questions)
    processed = 0
    errors = 0
    skipped = 0
    
    for question_id, question_text in questions.items():
        existing_answer = data["answers"].get(question_id, {})
        if isinstance(existing_answer, dict) and existing_answer.get("answer") and not existing_answer.get("error"):
            logger.info(f"[{question_id}] Пропуск - ответ уже существует")
            skipped += 1
            continue
        
        current_num = processed + errors + skipped + 1
        logger.info(f"[{question_id}] Обработка ({current_num}/{total})")
        
        result = get_answer_from_agent(question_text, question_id)
        
        data["answers"][question_id] = result
        
        if result.get("error"):
            errors += 1
        else:
            processed += 1
        
        if (processed + errors) % 5 == 0:
            logger.info("Сохранение промежуточного результата...")
            with open(ANSWERS_FILE, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        result = get_answer_from_agent(question_text, question_id)
        gemini_result = get_gemini_content(question_text)
        result["gemini_answer"] = gemini_result["text"]
        result["gemini_error"] = gemini_result["error"]
        
        time.sleep(0.5)
    
    logger.info("Сохранение финального результата...")
    with open(ANSWERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"✓ Обработка завершена: обработано {processed}, пропущено {skipped}, ошибок {errors}, всего {total}")

def get_gemini_content(prompt: str) -> Dict[str, Any]:
    global last_gemini_call
    now = time.time()
    if now - last_gemini_call < GEMINI_SLEEP_SECONDS:
        time.sleep(GEMINI_SLEEP_SECONDS - (now - last_gemini_call))

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        last_gemini_call = time.time()
        return {"text": response.text.strip(), "error": None}
    except Exception as e:
        logger.error(f"GEMINI error: {e}", exc_info=True)
        last_gemini_call = time.time()
        return {"text": "", "error": str(e)}

if __name__ == "__main__":
    start_time = time.time()
    process_all_questions()
    elapsed = time.time() - start_time
    logger.info(f"Общее время выполнения: {elapsed:.1f} секунд")
