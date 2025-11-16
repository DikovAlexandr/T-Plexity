import logging
import time
import asyncio
from contextlib import asynccontextmanager
from typing import Optional, List
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.shared.models import TelegramMessage
from services.search_api.config import settings
from services.search_api.storage import MessageStorage
from services.search_api.search_engine import SearchEngine
from services.search_api.llm_client import LLMClient, A2A_AVAILABLE
from services.search_api.chat_history import get_chat_history_manager


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

storage: Optional[MessageStorage] = None
search_engine: Optional[SearchEngine] = None
llm_client: Optional[LLMClient] = None
chat_history_manager = None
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
    global storage, search_engine, llm_client, chat_history_manager
    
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
    
    if not llm_client:
        raise HTTPException(
            status_code=503,
            detail="LLM service not available. Set LLM_ENABLED=true and LLM_API_URL."
        )
    
    try:
        # Get chat history if session_id provided
        chat_history = None
        history_obj = None
        if request.session_id:
            logger.info(f"Processing request with session_id: {request.session_id}")
            if chat_history_manager:
                logger.debug(f"Chat history manager available, enabled: {chat_history_manager.enabled}")
                if chat_history_manager.enabled:
                    try:
                        history_obj = chat_history_manager.get_history(request.session_id)
                        if history_obj:
                            logger.info(f"History object retrieved for session {request.session_id}")
                            if settings.history_context_messages > 0:
                                chat_history = chat_history_manager.format_history_for_prompt(
                                    history_obj,
                                    max_messages=settings.history_context_messages
                                )
                                if chat_history:
                                    logger.info(f"Using {settings.history_context_messages} messages from history for session {request.session_id}")
                                    logger.debug(f"History preview: {chat_history[:300]}...")
                                else:
                                    logger.info(f"No history messages found for session {request.session_id} (empty history)")
                            else:
                                logger.debug(f"History context messages is 0, skipping history")
                        else:
                            logger.warning(f"Could not get history object for session {request.session_id} (Redis may be unavailable)")
                    except Exception as e:
                        logger.error(f"Failed to retrieve chat history: {e}", exc_info=True)
                else:
                    logger.warning(f"Chat history manager is disabled (Redis unavailable or not configured)")
            else:
                logger.warning(f"Chat history manager is not initialized")
        else:
            logger.debug("No session_id provided, skipping chat history")
        
        search_start = time.time()
        
        # First, perform search to get relevant documents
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
        
        # Generate answer using LLM with optional history
        generation_start = time.time()
        answer = await llm_client.answer_question(
            question=request.question,
            search_results=search_results,
            chat_history=chat_history
        )
        generation_time = (time.time() - generation_start) * 1000
        
        # Save to chat history if enabled
        if request.session_id and chat_history_manager and chat_history_manager.enabled:
            try:
                # Get or create history object for saving (even if it was None during retrieval)
                if not history_obj:
                    logger.info(f"Creating new history object for session {request.session_id}")
                    history_obj = chat_history_manager.get_history(request.session_id)
                
                if history_obj:
                    try:
                        chat_history_manager.add_user_message(history_obj, request.question)
                        logger.debug(f"Added user message to history for session {request.session_id}")
                        
                        chat_history_manager.add_ai_message(history_obj, answer)
                        logger.info(f"Saved interaction to history for session {request.session_id}")
                        
                        # Verify that messages were saved
                        try:
                            saved_messages = history_obj.messages
                            logger.debug(f"Verified: history now contains {len(saved_messages)} messages for session {request.session_id}")
                        except Exception as verify_error:
                            logger.warning(f"Could not verify saved messages: {verify_error}")
                    except Exception as save_error:
                        logger.error(f"Failed to save messages to history: {save_error}", exc_info=True)
                else:
                    logger.warning(f"Could not save to history: history_obj is None for session {request.session_id}")
            except Exception as e:
                logger.error(f"Failed to save to chat history: {e}", exc_info=True)
        
        logger.info(
            f"Generated answer for question (search: {search_time:.0f}ms, "
            f"generation: {generation_time:.0f}ms)"
        )
        
        return AnswerResponse(
            question=request.question,
            answer=answer,
            context_documents=len(search_results),
            search_time_ms=search_time,
            generation_time_ms=generation_time
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Answer generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Answer generation failed: {str(e)}")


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

