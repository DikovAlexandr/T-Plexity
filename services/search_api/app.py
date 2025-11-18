import logging
import time
import asyncio
import json
from contextlib import asynccontextmanager
from typing import Optional, List
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from services.shared.models import TelegramMessage
from services.search_api.config import settings
from services.search_api.storage import MessageStorage
from services.search_api.search_engine import SearchEngine
from services.search_api.llm_client import LLMClient, A2A_AVAILABLE
from services.search_api.chat_history import get_chat_history_manager
from services.search_api.agent_service import AgentService


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create separate logger for feedback with file handler
feedback_logger = logging.getLogger("feedback")
feedback_logger.setLevel(logging.INFO)

# Create logs directory if it doesn't exist
import os
log_dir = "/data/logs"
os.makedirs(log_dir, exist_ok=True)

# File handler with rotation (max 10MB, keep 10 backups)
from logging.handlers import RotatingFileHandler
feedback_file_handler = RotatingFileHandler(
    os.path.join(log_dir, "feedback.log"),
    maxBytes=10*1024*1024,  # 10 MB
    backupCount=10
)
feedback_file_handler.setFormatter(
    logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
)
feedback_logger.addHandler(feedback_file_handler)

# Also log to console
feedback_console_handler = logging.StreamHandler()
feedback_console_handler.setFormatter(
    logging.Formatter('%(asctime)s - FEEDBACK - %(message)s')
)
feedback_logger.addHandler(feedback_console_handler)

storage: Optional[MessageStorage] = None
search_engine: Optional[SearchEngine] = None
llm_client: Optional[LLMClient] = None
chat_history_manager = None
agent_service: Optional[AgentService] = None
start_time: float = time.time()


async def cleanup_task():
    """Periodic task to clean up old messages"""
    if not settings.cleanup_enabled:
        return
    
    # Wait for initial delay before first cleanup
    await asyncio.sleep(settings.cleanup_interval_hours * 3600)
    
    while True:
        try:
            
            if not storage:
                continue
            
            cutoff_date = datetime.now() - timedelta(days=settings.message_retention_days)
            
            logger.info(f"Starting cleanup: removing messages older than {cutoff_date.date()}")
            
            if settings.cleanup_mode == "delete":
                removed = storage.remove_old_messages(cutoff_date)
                if removed > 0:
                    storage.save()
                    # Rebuild BM25 index after cleanup
                    if search_engine:
                        search_engine.update_index()
                    logger.info(f"Cleanup complete: removed {removed} old messages")
            
            elif settings.cleanup_mode == "archive":
                archive_stats = storage.archive_old_messages(cutoff_date)
                if archive_stats['archived'] > 0:
                    storage.save()
                    if search_engine:
                        search_engine.update_index()
                    logger.info(
                        f"Archive complete: archived {archive_stats['archived']} messages "
                        f"from {len(archive_stats['archived_by_channel'])} channels"
                    )
            
        except Exception as e:
            logger.error(f"Cleanup task error: {e}", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global storage, search_engine, llm_client, chat_history_manager, agent_service
    
    logger.info(f"Starting {settings.service_name} v{settings.service_version}")
    
    try:
        storage = MessageStorage(settings.storage_path)
        search_engine = SearchEngine(storage)
        await search_engine.initialize()
        
        logger.info(f"Search API initialized with {len(storage.messages)} messages")
        
        # Initialize LLM client if enabled
        if settings.llm_enabled and settings.llm_api_url:
            try:
                llm_client = LLMClient(
                    base_url=settings.llm_api_url,
                    timeout=settings.llm_timeout
                )
                logger.info("LLM client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize LLM client: {e}")
                llm_client = None
        else:
            logger.info("LLM answer generation is disabled")
            llm_client = None
        
        # Initialize chat history manager if enabled
        if settings.chat_history_enabled and settings.redis_url:
            try:
                chat_history_manager = get_chat_history_manager()
                if chat_history_manager.enabled:
                    logger.info("Chat history manager initialized successfully with Redis")
                else:
                    logger.warning("Chat history manager disabled (Redis unavailable)")
            except Exception as e:
                logger.warning(f"Failed to initialize chat history manager: {e}")
                chat_history_manager = None
        else:
            logger.info("Chat history is disabled (REDIS_URL not set)")
            chat_history_manager = None
        
        # Initialize agent service if enabled
        if settings.agent_enabled:
            try:
                if not search_engine:
                    raise RuntimeError("Search engine is required for AgentService")
                agent_service = AgentService(search_engine)
                logger.info("Agent service enabled")
            except Exception as e:
                logger.error(f"Failed to initialize agent service: {e}", exc_info=True)
                agent_service = None
        else:
            agent_service = None
        
        # Start cleanup task if enabled
        cleanup_task_handle = None
        if settings.cleanup_enabled:
            logger.info(
                f"Cleanup enabled: mode={settings.cleanup_mode}, "
                f"retention={settings.message_retention_days} days, "
                f"interval={settings.cleanup_interval_hours} hours"
            )
            cleanup_task_handle = asyncio.create_task(cleanup_task())
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        raise
    
    yield
    
    # Cancel cleanup task
    if cleanup_task_handle:
        cleanup_task_handle.cancel()
        try:
            await cleanup_task_handle
        except asyncio.CancelledError:
            pass
    
    if search_engine:
        await search_engine.close()
    
    logger.info("Shutting down search API")


app = FastAPI(
    title="T-Plexity Search API",
    description="Backend API для поиска сообщений",
    version=settings.service_version,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=10, ge=1, le=settings.max_search_results)
    filter_channel: Optional[str] = None
    filter_date_from: Optional[datetime] = None
    filter_date_to: Optional[datetime] = None
    use_bm25_only: bool = False


class SearchResultResponse(BaseModel):
    message: dict
    score: float
    bm25_score: float
    vector_score: float


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResultResponse]
    total_found: int
    search_time_ms: float


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=20, description="Number of context documents to use")
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for chat history (e.g., Telegram user_id or Streamlit session_id)"
    )
    filter_channel: Optional[str] = None
    filter_date_from: Optional[datetime] = None
    filter_date_to: Optional[datetime] = None
    use_bm25_only: bool = False


class AnswerResponse(BaseModel):
    question: str
    answer: str
    context_documents: int
    search_time_ms: float
    generation_time_ms: float
    metadata: Optional[dict] = None
    related_questions: Optional[List[str]] = None


class RelatedQuestionsRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Original question")
    answer: str = Field(..., min_length=1, description="Answer to the question")
    num_questions: int = Field(default=3, ge=1, le=5, description="Number of related questions to generate")


class RelatedQuestionsResponse(BaseModel):
    questions: List[str]
    generation_time_ms: float


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User's question")
    answer: str = Field(..., min_length=1, description="Model's answer")
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 to 5 stars")
    session_id: Optional[str] = Field(None, description="Session ID")
    comment: Optional[str] = Field(None, description="Optional user comment")


class FeedbackResponse(BaseModel):
    success: bool
    message: str


class IngestRequest(BaseModel):
    messages: List[dict]
    generate_embeddings: bool = True


@app.get("/")
def root():
    return {
        "service": settings.service_name,
        "version": settings.service_version,
        "status": "running"
    }


@app.get("/health")
def health():
    if not storage or not search_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    uptime = time.time() - start_time
    
    return {
        "status": "healthy",
        "service": settings.service_name,
        "version": settings.service_version,
        "uptime_seconds": uptime,
        "messages_count": len(storage.messages)
    }


@app.post("/search", response_model=SearchResponse)
async def search_messages(request: SearchRequest):
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    
    start = time.time()
    
    try:
        results = await search_engine.search(
            query=request.query,
            k=request.k,
            filter_channel=request.filter_channel,
            filter_date_from=request.filter_date_from,
            filter_date_to=request.filter_date_to,
            use_bm25_only=request.use_bm25_only
        )
        
        search_time = (time.time() - start) * 1000
        
        response_results = [
            SearchResultResponse(
                message=result.message.to_dict(),
                score=result.score,
                bm25_score=result.bm25_score,
                vector_score=result.vector_score
            )
            for result in results
        ]
        
        return SearchResponse(
            query=request.query,
            results=response_results,
            total_found=len(response_results),
            search_time_ms=search_time
        )
        
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/answer", response_model=AnswerResponse)
async def generate_answer(request: AnswerRequest):
    """
    Generate an answer to a question using LLM based on search results.
    Supports chat history if session_id is provided and Redis is configured.
    
    Requires LLM_ENABLED=true and LLM_API_URL to be configured.
    """
    if not storage or not search_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        # Prepare chat history context
        chat_history_text = None
        history_obj = None
        history_messages = []
        if request.session_id:
            logger.info(f"Processing request with session_id: {request.session_id}")
            if chat_history_manager and chat_history_manager.enabled:
                try:
                    history_obj = chat_history_manager.get_history(request.session_id)
                    if history_obj:
                        if settings.history_context_messages > 0:
                            chat_history_text = chat_history_manager.format_history_for_prompt(
                                history_obj,
                                max_messages=settings.history_context_messages
                            )
                        try:
                            history_messages = history_obj.messages
                        except Exception as e:
                            logger.warning(f"Failed to read history messages: {e}")
                    else:
                        logger.warning(f"History object not available for session {request.session_id}")
                except Exception as e:
                    logger.error(f"Failed to retrieve chat history: {e}", exc_info=True)
            else:
                logger.debug("Chat history manager disabled or not configured")
        else:
            logger.debug("No session_id provided, skipping chat history")
        
        use_agent = settings.agent_enabled and agent_service is not None
        logger.info(f"[/answer] use_agent={use_agent}, agent_enabled={settings.agent_enabled}, agent_service={agent_service is not None}")
        
        if use_agent:
            logger.info(f"[/answer] Using AGENT mode for question: '{request.question[:100]}...'")
            try:
                agent_result = await agent_service.generate_answer(
                    question=request.question,
                    session_id=request.session_id,
                    history_messages=history_messages
                )
                answer = agent_result.answer
                search_time = agent_result.search_time_ms
                generation_time = agent_result.generation_time_ms
                context_docs = agent_result.context_documents
                metadata = agent_result.metadata
                
                logger.info(f"[/answer] Agent completed: answer_len={len(answer)}, search_time={search_time:.0f}ms, gen_time={generation_time:.0f}ms, docs={context_docs}")
                
                if not answer:
                    logger.error("[/answer] Agent returned empty answer!")
                    raise HTTPException(
                        status_code=500,
                        detail="Agent returned empty response"
                    )
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"[/answer] Agent error: {e}", exc_info=True)
                raise HTTPException(
                    status_code=500,
                    detail=f"Agent processing failed: {str(e)}"
                )
        else:
            if not llm_client:
                raise HTTPException(
                    status_code=503,
                    detail="LLM service not available. Set LLM_ENABLED=true and LLM_API_URL."
                )
            
            search_start = time.time()
            search_results = await search_engine.search(
                query=request.question,
                k=request.k if request.k <= settings.llm_context_documents else settings.llm_context_documents,
                filter_channel=request.filter_channel,
                filter_date_from=request.filter_date_from,
                filter_date_to=request.filter_date_to,
                use_bm25_only=request.use_bm25_only
            )
            search_time = (time.time() - search_start) * 1000
            
            if not search_results:
                return AnswerResponse(
                    question=request.question,
                    answer="Извините, не найдено релевантных документов для ответа на ваш вопрос.",
                    context_documents=0,
                    search_time_ms=search_time,
                    generation_time_ms=0
                )
            
            generation_start = time.time()
            answer = await llm_client.answer_question(
                question=request.question,
                search_results=search_results,
                chat_history=chat_history_text
            )
            generation_time = (time.time() - generation_start) * 1000
            context_docs = len(search_results)
            metadata = {
                "search_query": request.question,
                "filter_date_from": request.filter_date_from.isoformat() if request.filter_date_from else None,
                "filter_date_to": request.filter_date_to.isoformat() if request.filter_date_to else None,
                "mode": "llm",
            }
        
        # Save to chat history if enabled
        if request.session_id and chat_history_manager and chat_history_manager.enabled and answer:
            try:
                if not history_obj:
                    history_obj = chat_history_manager.get_history(request.session_id)
                
                if history_obj:
                    chat_history_manager.add_user_message(history_obj, request.question)
                    chat_history_manager.add_ai_message(history_obj, answer)
                    logger.info(f"Saved interaction to history for session {request.session_id}")
                else:
                    logger.warning(f"Cannot persist chat history for session {request.session_id}")
            except Exception as e:
                logger.error(f"Failed to save to chat history: {e}", exc_info=True)
        
        logger.info(
            f"Generated answer for question (search: {search_time:.0f}ms, "
            f"generation: {generation_time:.0f}ms, agent={use_agent})"
        )
        
        return AnswerResponse(
            question=request.question,
            answer=answer,
            context_documents=context_docs,
            search_time_ms=search_time,
            generation_time_ms=generation_time,
            metadata=metadata,
            related_questions=None  # Related questions are now generated via separate endpoint
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Answer generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Answer generation failed: {str(e)}")


@app.post("/answer/stream")
async def generate_answer_stream(request: AnswerRequest):
    """
    Stream answer to a question using LLM based on search results.
    Returns Server-Sent Events (SSE) stream.
    Supports chat history if session_id is provided and Redis is configured.
    
    Requires LLM_ENABLED=true and LLM_API_URL to be configured.
    """
    if not storage or not search_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    use_agent = settings.agent_enabled and agent_service is not None
    if not use_agent and not llm_client:
        raise HTTPException(
            status_code=503,
            detail="LLM service not available. Set LLM_ENABLED=true and LLM_API_URL."
        )
    
    async def generate():
        try:
            # Get chat history if session_id provided
            chat_history = None
            history_obj = None
            history_messages = []
            if request.session_id and chat_history_manager and chat_history_manager.enabled:
                try:
                    history_obj = chat_history_manager.get_history(request.session_id)
                    if history_obj and settings.history_context_messages > 0:
                        chat_history = chat_history_manager.format_history_for_prompt(
                            history_obj,
                            max_messages=settings.history_context_messages
                        )
                    if history_obj:
                        try:
                            history_messages = history_obj.messages
                        except Exception as e:
                            logger.warning(f"Failed to read history messages: {e}")
                except Exception as e:
                    logger.warning(f"Failed to retrieve chat history: {e}")
            
            if use_agent:
                logger.info(f"[/answer/stream] Using AGENT stream mode for question: '{request.question[:100]}...'")
                full_answer = ""
                chunk_count = 0
                try:
                    async for event in agent_service.stream_answer(
                        question=request.question,
                        session_id=request.session_id,
                        history_messages=history_messages
                    ):
                        event_type = event.get("type")
                        if event_type == "chunk":
                            chunk = event.get("content", "")
                            if chunk:
                                full_answer += chunk
                                chunk_count += 1
                                yield f"data: {json.dumps({'type': 'chunk', 'content': chunk})}\n\n"
                        elif event_type == "search_complete":
                            payload = {
                                "type": "search_complete",
                                "search_time_ms": event.get("search_time_ms", 0),
                                "context_documents": event.get("context_documents", 0),
                            }
                            logger.debug(f"[/answer/stream] Search complete: {payload}")
                            yield f"data: {json.dumps(payload)}\n\n"
                        elif event_type == "complete":
                            payload = {
                                "type": "complete",
                                "generation_time_ms": event.get("generation_time_ms", 0),
                            }
                            if event.get("metadata"):
                                payload["metadata"] = event["metadata"]
                            logger.info(f"[/answer/stream] Agent stream complete: {chunk_count} chunks, {len(full_answer)} chars")
                            yield f"data: {json.dumps(payload)}\n\n"
                        elif event_type == "error":
                            error_msg = event.get('message', 'Неизвестная ошибка агента')
                            logger.error(f"[/answer/stream] Agent error event: {error_msg}")
                            yield f"data: {json.dumps({'type': 'error', 'message': error_msg})}\n\n"
                            return
                    
                    final_answer = agent_service.get_last_answer(request.session_id) or full_answer
                    if request.session_id and chat_history_manager and chat_history_manager.enabled and final_answer:
                        try:
                            if not history_obj:
                                history_obj = chat_history_manager.get_history(request.session_id)
                            if history_obj:
                                chat_history_manager.add_user_message(history_obj, request.question)
                                chat_history_manager.add_ai_message(history_obj, final_answer)
                                logger.debug(f"[/answer/stream] Saved to history for session {request.session_id}")
                        except Exception as e:
                            logger.warning(f"Failed to save streamed interaction to history: {e}")
                except Exception as e:
                    logger.error(f"[/answer/stream] Agent streaming error: {e}", exc_info=True)
                    yield f"data: {json.dumps({'type': 'error', 'message': f'Ошибка стриминга агента: {str(e)}'})}\n\n"
                return
            
            search_start = time.time()
            search_results = await search_engine.search(
                query=request.question,
                k=request.k if request.k <= settings.llm_context_documents else settings.llm_context_documents,
                filter_channel=request.filter_channel,
                filter_date_from=request.filter_date_from,
                filter_date_to=request.filter_date_to,
                use_bm25_only=request.use_bm25_only
            )
            
            search_time = (time.time() - search_start) * 1000
            
            if not search_results:
                yield f"data: {json.dumps({'type': 'error', 'message': 'Извините, не найдено релевантных документов для ответа на ваш вопрос.'})}\n\n"
                return
            
            yield f"data: {json.dumps({'type': 'search_complete', 'search_time_ms': search_time, 'context_documents': len(search_results)})}\n\n"
            
            generation_start = time.time()
            full_answer = ""
            
            async for chunk in llm_client.answer_question_stream(
                question=request.question,
                search_results=search_results,
                chat_history=chat_history
            ):
                full_answer += chunk
                yield f"data: {json.dumps({'type': 'chunk', 'content': chunk})}\n\n"
            
            generation_time = (time.time() - generation_start) * 1000
            
            yield f"data: {json.dumps({{'type': 'complete', 'generation_time_ms': generation_time}})}\n\n"
            
            if request.session_id and chat_history_manager and chat_history_manager.enabled and full_answer:
                try:
                    if not history_obj:
                        history_obj = chat_history_manager.get_history(request.session_id)
                    
                    if history_obj:
                        chat_history_manager.add_user_message(history_obj, request.question)
                        chat_history_manager.add_ai_message(history_obj, full_answer)
                        logger.info(f"Saved streamed interaction to history for session {request.session_id}")
                except Exception as e:
                    logger.warning(f"Failed to save streamed interaction to history: {e}")
        
        except Exception as e:
            logger.error(f"Streaming error: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': f'Ошибка генерации ответа: {str(e)}'})}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable nginx buffering
        }
    )


@app.post("/generate_related_questions", response_model=RelatedQuestionsResponse)
async def generate_related_questions(request: RelatedQuestionsRequest):
    """
    Generate related questions based on the original question and answer.
    Uses a separate LLM call with a specialized prompt for better reliability.
    
    This endpoint is called after the main answer is generated to suggest
    follow-up questions to the user.
    """
    if not llm_client:
        raise HTTPException(
            status_code=503,
            detail="LLM service not available. Set LLM_ENABLED=true and LLM_API_URL."
        )
    
    try:
        generation_start = time.time()
        
        # Create a specialized prompt for generating related questions
        prompt = f"""Ты - эксперт по финансам и инвестициям. На основе заданного вопроса и ответа, сгенерируй {request.num_questions} связанных вопроса.

Оригинальный вопрос: {request.question}

Ответ на него: {request.answer[:500]}...

ЗАДАЧА: Сгенерируй {request.num_questions} связанных вопроса, которые:
1. Углубляют тему оригинального вопроса
2. Раскрывают смежные аспекты
3. Помогают пользователю лучше понять тему
4. Относятся к сфере финансов и инвестиций

ВАЖНО:
- Вопросы должны быть конкретными и практичными
- НЕ повторяй оригинальный вопрос
- Каждый вопрос должен быть самодостаточным (понятным без контекста)
- НЕ используй эмодзи или смайлики
- Вопросы должны быть короткими (до 15 слов)

ФОРМАТ ОТВЕТА (строго придерживайся):
1. [Первый связанный вопрос]
2. [Второй связанный вопрос]
3. [Третий связанный вопрос]

Только вопросы, без дополнительных пояснений."""

        # Call LLM via OpenAI-compatible API
        if llm_client.provider == 'openai':
            response = await llm_client.openai_client.chat.completions.create(
                model=llm_client.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.8,  # Higher temperature for more creative questions
            )
            raw_response = response.choices[0].message.content
        else:
            # Fallback for other providers
            raw_response = await llm_client._answer_with_a2a(prompt)
        
        generation_time = (time.time() - generation_start) * 1000
        
        # Parse the questions from the response
        questions = []
        for line in raw_response.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                # Remove numbering prefix (1., 2., 1), 2), -, etc.)
                question = line.lstrip('0123456789.)-• ').strip()
                if question and len(question) > 10:  # Minimum length check
                    questions.append(question)
        
        # Ensure we have the requested number of questions
        questions = questions[:request.num_questions]
        
        if not questions:
            logger.warning("Failed to parse related questions from LLM response")
            # Fallback generic questions based on the original question
            questions = [
                f"Какие риски связаны с {request.question.lower().split()[0]}?",
                f"Какие альтернативы существуют?",
                f"Как это влияет на портфель инвестора?"
            ][:request.num_questions]
        
        logger.info(f"Generated {len(questions)} related questions in {generation_time:.0f}ms")
        
        return RelatedQuestionsResponse(
            questions=questions,
            generation_time_ms=generation_time
        )
    
    except Exception as e:
        logger.error(f"Error generating related questions: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate related questions: {str(e)}"
        )


@app.post("/ingest")
async def ingest_messages(request: IngestRequest):
    if not storage or not search_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        messages = [TelegramMessage.from_dict(msg) for msg in request.messages]
        
        # First, check which messages are new (before generating embeddings)
        # This avoids generating embeddings for duplicates
        new_messages = []
        for message in messages:
            key = f"{message.channel_username}_{message.message_id}"
            if key not in storage.message_map:
                new_messages.append(message)
        
        embeddings = None
        if request.generate_embeddings and search_engine.embedding_client and new_messages:
            try:
                # Generate embeddings only for new messages
                texts = [msg.text for msg in new_messages]
                embed_response = await search_engine.embedding_client.post(
                    "/embed",
                    json_data={"texts": texts}
                )
                embeddings = embed_response['embeddings']
                logger.debug(f"Generated embeddings for {len(new_messages)} new messages")
            except Exception as e:
                logger.warning(f"Failed to generate embeddings: {e}")
        
        # Add messages (duplicates and similar messages will be skipped)
        # Pass only new messages and their embeddings to avoid index mismatch
        added, _, filter_stats = storage.add_messages(new_messages, embeddings)
        storage.save()
        
        if added > 0:
            search_engine.update_index()
        
        response = {
            "status": "success",
            "added": added,
            "total": len(messages),
            "exact_duplicates": filter_stats['duplicates'],
            "similar_filtered": filter_stats['similar_filtered'],
            "with_embeddings": embeddings is not None
        }
        
        # Include similarity details if any messages were filtered
        if filter_stats['similar_filtered'] > 0 and filter_stats['similar_messages']:
            response['similarity_details'] = filter_stats['similar_messages'][:10]  # Limit to first 10
        
        return response
        
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(status_code=500, detail=f"Ingest failed: {str(e)}")


@app.get("/stats")
def get_stats():
    if not storage:
        raise HTTPException(status_code=503, detail="Storage not initialized")
    
    try:
        stats = storage.get_stats()
        
        if stats['date_range'][0]:
            stats['date_range'] = [
                stats['date_range'][0].isoformat(),
                stats['date_range'][1].isoformat()
            ]
        
        return stats
        
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@app.post("/update-index")
def update_index():
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    
    try:
        search_engine.update_index()
        return {"status": "success", "message": "Index updated"}
    except Exception as e:
        logger.error(f"Update index error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to update index: {str(e)}")


class ClearHistoryRequest(BaseModel):
    session_id: str = Field(..., description="Session ID to clear history for")


@app.get("/chat-history/test/{session_id}")
async def test_chat_history(session_id: str):
    """Test endpoint to check chat history functionality"""
    if not chat_history_manager:
        return {"error": "Chat history manager not initialized", "enabled": False}
    
    result = {
        "enabled": chat_history_manager.enabled if chat_history_manager else False,
        "redis_url": chat_history_manager.redis_url if chat_history_manager else None,
        "session_id": session_id
    }
    
    if chat_history_manager and chat_history_manager.enabled:
        try:
            history_obj = chat_history_manager.get_history(session_id)
            if history_obj:
                try:
                    messages = history_obj.messages
                    result["messages_count"] = len(messages)
                    result["messages"] = [
                        {"type": type(msg).__name__, "content": msg.content[:100] if msg.content else ""} 
                        for msg in messages[-5:]
                    ]
                    result["status"] = "success"
                except Exception as read_error:
                    result["error"] = f"Could not read messages: {str(read_error)}"
            else:
                result["error"] = "Could not get history object"
        except Exception as e:
            result["error"] = str(e)
            result["exception_type"] = type(e).__name__
    else:
        result["error"] = "Chat history manager is disabled or not initialized"
    
    return result


@app.post("/chat-history/clear")
async def clear_chat_history(request: ClearHistoryRequest):
    """
    Clear chat history for a specific session.
    
    Args:
        request: Request with session_id
    """
    if not chat_history_manager or not chat_history_manager.enabled:
        raise HTTPException(
            status_code=503,
            detail="Chat history is not enabled. Set REDIS_URL."
        )
    
    try:
        success = chat_history_manager.clear_history(request.session_id)
        if success:
            return {"status": "success", "message": f"History cleared for session {request.session_id}"}
        else:
            raise HTTPException(status_code=500, detail="Failed to clear history")
    except Exception as e:
        logger.error(f"Failed to clear chat history: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to clear history: {str(e)}")


@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(request: FeedbackRequest):
    """
    Submit user feedback/rating for an answer.
    Logs the question, answer, and rating to a persistent file for analysis.
    """
    try:
        # Log feedback to file
        feedback_data = {
            "timestamp": datetime.now().isoformat(),
            "session_id": request.session_id or "anonymous",
            "rating": request.rating,
            "question": request.question[:200],  # Truncate for log readability
            "answer": request.answer[:300],  # Truncate for log readability
            "comment": request.comment or ""
        }
        
        # Log as structured JSON for easy parsing
        feedback_logger.info(json.dumps(feedback_data, ensure_ascii=False))
        
        # Also log to console with more readable format
        logger.info(
            f"[FEEDBACK] Rating: {request.rating}/5 stars | "
            f"Session: {request.session_id or 'anonymous'} | "
            f"Question: {request.question[:100]}..."
        )
        
        return FeedbackResponse(
            success=True,
            message="Thank you for your feedback!"
        )
    
    except Exception as e:
        logger.error(f"Error saving feedback: {e}", exc_info=True)
        return FeedbackResponse(
            success=False,
            message="Failed to save feedback"
        )


@app.post("/cleanup")
async def manual_cleanup():
    """
    Manually trigger cleanup of old messages.
    
    Uses configured cleanup settings (CLEANUP_MODE, MESSAGE_RETENTION_DAYS).
    """
    if not storage:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        cutoff_date = datetime.now() - timedelta(days=settings.message_retention_days)
        
        if settings.cleanup_mode == "delete":
            removed = storage.remove_old_messages(cutoff_date)
            if removed > 0:
                storage.save()
                if search_engine:
                    search_engine.update_index()
            return {
                "status": "success",
                "mode": "delete",
                "removed": removed,
                "cutoff_date": cutoff_date.isoformat()
            }
        
        elif settings.cleanup_mode == "archive":
            archive_stats = storage.archive_old_messages(cutoff_date)
            if archive_stats['archived'] > 0:
                storage.save()
                if search_engine:
                    search_engine.update_index()
            return {
                "status": "success",
                "mode": "archive",
                "archived": archive_stats['archived'],
                "archived_by_channel": archive_stats['archived_by_channel'],
                "archive_path": archive_stats.get('archive_path'),
                "cutoff_date": cutoff_date.isoformat()
            }
        
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown cleanup mode: {settings.cleanup_mode}"
            )
    
    except Exception as e:
        logger.error(f"Cleanup error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")

