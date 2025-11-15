"""
FastAPI backend for LLM chat service with OpenRouter API and Redis memory.
"""

import os
import json
import traceback
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ValidationError
import requests
from backend.service import OpenRouterChatService

# Initialize FastAPI app
app = FastAPI(
    title="LLM Chat API",
    description="REST API for LLM chat service with OpenRouter and Redis memory",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handler for validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle Pydantic validation errors with detailed messages."""
    import logging

    logger = logging.getLogger("uvicorn.error")

    errors = []
    for error in exc.errors():
        field = " -> ".join(str(loc) for loc in error["loc"])
        msg = error["msg"]
        errors.append(f"{field}: {msg}")

    error_message = "Validation error: " + "; ".join(errors)

    # Log the validation error for debugging
    try:
        body = await request.body()
        logger.error(f"Validation error: {error_message}")
        logger.error(f"Request body: {body.decode('utf-8')[:500]}")
        logger.error(f"Errors: {exc.errors()}")
    except Exception as e:
        logger.error(f"Error logging validation details: {e}")

    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": error_message, "errors": exc.errors()},
    )


# Initialize chat service
chat_service = None


def get_chat_service() -> OpenRouterChatService:
    """Get or initialize the chat service."""
    import logging

    logger = logging.getLogger("uvicorn.error")

    global chat_service
    if chat_service is None:
        logger.info("Initializing chat service...")
        # Check if API key is set
        api_key = '###'
        if not api_key:
            logger.error("OPENROUTER_API_KEY is not set")
            raise HTTPException(
                status_code=400,
                detail="OPENROUTER_API_KEY environment variable is not set. Please set it to use the chat service.",
            )

        logger.info(
            f"API key found, initializing service with model: {os.getenv('DEFAULT_MODEL', 'openai/gpt-oss-20b:free')}"
        )
        try:
            chat_service = OpenRouterChatService(
                api_key=api_key,
                model=os.getenv("DEFAULT_MODEL", "openai/gpt-oss-20b:free"),
                redis_host=os.getenv("REDIS_HOST", "localhost"),
                redis_port=int(os.getenv("REDIS_PORT", "6379")),
                redis_db=int(os.getenv("REDIS_DB", "0")),
            )
            logger.info("Chat service initialized successfully")
        except ValueError as e:
            # Handle validation errors (like missing API key)
            logger.error(f"ValueError during service initialization: {str(e)}")
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error(
                f"Exception during service initialization: {type(e).__name__}: {str(e)}"
            )
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")
            raise HTTPException(
                status_code=500, detail=f"Failed to initialize chat service: {str(e)}"
            )
    else:
        logger.info("Using existing chat service instance")
    return chat_service


# Request/Response models
class ChatRequest(BaseModel):
    message: str = Field(..., description="User's message")
    session_id: str = Field(..., description="Unique session identifier")
    model: Optional[str] = Field(None, description="Model to use (overrides default)")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: Optional[int] = Field(None, description="Maximum tokens in response")
    stream: bool = Field(True, description="Whether to stream the response")


class ChatResponse(BaseModel):
    content: str = Field(..., description="Assistant's response")
    session_id: str = Field(..., description="Session identifier")


class HistoryResponse(BaseModel):
    session_id: str = Field(..., description="Session identifier")
    messages: List[dict] = Field(..., description="Chat history")


class ClearHistoryRequest(BaseModel):
    session_id: str = Field(..., description="Session identifier to clear")


class HealthResponse(BaseModel):
    status: str = Field(..., description="Service status")
    redis_connected: bool = Field(..., description="Redis connection status")


# API Endpoints
@app.get("/", tags=["General"])
async def root():
    """Root endpoint."""
    return {"message": "LLM Chat API", "version": "1.0.0", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint."""
    try:
        # Check Redis connection without requiring full service initialization
        import redis

        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = int(os.getenv("REDIS_PORT", "6379"))
        redis_db = int(os.getenv("REDIS_DB", "0"))

        redis_client = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            decode_responses=True,
            socket_connect_timeout=2,
        )
        redis_connected = redis_client.ping()

        # Check if OpenRouter API key is set (but don't fail if not)
        api_key_set = bool(os.getenv("OPENROUTER_API_KEY"))

        if redis_connected and api_key_set:
            status = "healthy"
        elif redis_connected:
            status = "degraded"  # Redis OK but API key missing
        else:
            status = "unhealthy"

        return {"status": status, "redis_connected": redis_connected}
    except Exception as e:
        return {"status": "unhealthy", "redis_connected": False}


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Send a chat message and get a non-streaming response.
    """
    try:
        service = get_chat_service()

        # Use specified model or default
        model = request.model or service.model
        if model != service.model:
            # Reinitialize service with new model
            service.model = model

        # Get response (non-streaming)
        response_chunks = list(
            service.chat(
                user_message=request.message,
                session_id=request.session_id,
                stream=False,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        )

        full_response = "".join(response_chunks)

        if not full_response:
            raise HTTPException(status_code=500, detail="No response received from LLM")

        return ChatResponse(content=full_response, session_id=request.session_id)
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except ValueError as e:
        # Handle validation errors
        raise HTTPException(status_code=400, detail=str(e))
    except requests.exceptions.RequestException as e:
        # Handle API request errors
        raise HTTPException(
            status_code=502, detail=f"OpenRouter API request failed: {str(e)}"
        )
    except Exception as e:
        # Log the full error for debugging
        error_detail = f"{str(e)}\n\nTraceback:\n{traceback.format_exc()}"
        raise HTTPException(status_code=500, detail=error_detail)


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest):
    """
    Send a chat message and get a streaming response.
    """
    import logging

    logger = logging.getLogger("uvicorn.error")

    try:
        # Log incoming request for debugging
        logger.info(
            f"Received chat request: message='{request.message[:50]}...', session_id='{request.session_id}', model='{request.model}', temperature={request.temperature}"
        )

        # Validate request
        if not request.message or not request.message.strip():
            logger.error("Validation failed: Message is empty")
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        if not request.session_id or not request.session_id.strip():
            logger.error("Validation failed: Session ID is empty")
            raise HTTPException(status_code=400, detail="Session ID cannot be empty")

        # Validate temperature
        if request.temperature < 0.0 or request.temperature > 2.0:
            logger.error(
                f"Validation failed: Temperature out of range: {request.temperature}"
            )
            raise HTTPException(
                status_code=400,
                detail=f"Temperature must be between 0.0 and 2.0, got {request.temperature}",
            )

        logger.info("Request validation passed, getting chat service...")
        try:
            service = get_chat_service()
            logger.info("Chat service obtained successfully")
        except HTTPException as e:
            logger.error(
                f"HTTPException from get_chat_service: {e.status_code} - {e.detail}"
            )
            raise
        except Exception as e:
            logger.error(
                f"Exception from get_chat_service: {type(e).__name__}: {str(e)}"
            )
            raise

        # Use specified model or default
        model = request.model or service.model
        if model and model.strip():
            model = model.strip()
        else:
            model = service.model

        # Update service model if different
        if model != service.model:
            service.model = model

        def generate():
            """Generator for streaming response."""
            try:
                chunk_count = 0
                for chunk in service.chat(
                    user_message=request.message,
                    session_id=request.session_id,
                    stream=True,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                ):
                    chunk_count += 1
                    # Format as Server-Sent Events
                    yield f"data: {json.dumps({'content': chunk})}\n\n"

                # Only send DONE if we got at least one chunk
                if chunk_count > 0:
                    yield "data: [DONE]\n\n"
                else:
                    # If no chunks, send an error
                    error_data = json.dumps({"error": "No response received from LLM"})
                    yield f"data: {error_data}\n\n"
            except ValueError as e:
                # Validation errors (e.g., missing API key)
                error_data = json.dumps({"error": f"Configuration error: {str(e)}"})
                yield f"data: {error_data}\n\n"
            except requests.exceptions.RequestException as e:
                # API request errors
                error_data = json.dumps({"error": f"API request failed: {str(e)}"})
                yield f"data: {error_data}\n\n"
            except Exception as e:
                # Other errors
                error_data = json.dumps({"error": f"Error: {str(e)}"})
                yield f"data: {error_data}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
    except HTTPException:
        # Re-raise HTTP exceptions (like missing API key)
        raise
    except Exception as e:
        # Log the full error for debugging
        error_detail = f"{str(e)}\n\nTraceback:\n{traceback.format_exc()}"
        raise HTTPException(status_code=500, detail=error_detail)


@app.get("/history/{session_id}", response_model=HistoryResponse, tags=["Chat"])
async def get_history(session_id: str):
    """
    Get chat history for a session.
    """
    try:
        service = get_chat_service()
        history = service.get_history(session_id)
        return HistoryResponse(session_id=session_id, messages=history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/{session_id}", tags=["Chat"])
async def clear_history(session_id: str):
    """
    Clear chat history for a session.
    """
    try:
        service = get_chat_service()
        service.clear_history(session_id)
        return {"message": f"History cleared for session {session_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/history/clear", tags=["Chat"])
async def clear_history_post(request: ClearHistoryRequest):
    """
    Clear chat history for a session (POST method).
    """
    try:
        service = get_chat_service()
        service.clear_history(request.session_id)
        return {"message": f"History cleared for session {request.session_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
