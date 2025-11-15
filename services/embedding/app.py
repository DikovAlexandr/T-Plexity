import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.embedding.config import settings
from services.embedding.embedder import create_embedder, BaseEmbedder


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

embedder: Optional[BaseEmbedder] = None
start_time: float = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedder
    
    logger.info(f"Starting {settings.service_name} v{settings.service_version}")
    
    try:
        embedder = create_embedder()
        logger.info(f"Embedder initialized, dimension: {embedder.get_dimension()}")
    except Exception as e:
        logger.error(f"Failed to initialize embedder: {e}")
        raise
    
    yield
    
    logger.info("Shutting down embedding service")


app = FastAPI(
    title="T-Plexity Embedding Service",
    description="Text vectorization",
    version=settings.service_version,
    lifespan=lifespan
)


class EmbedRequest(BaseModel):
    """
    Request model for embedding generation.
    
    Compatible with Triton Inference Server API format:
    - Input: {"texts": List[str], "model": Optional[str]}
    - Supports batch processing (up to max_items texts)
    """
    texts: List[str] = Field(
        ...,
        min_items=1,
        max_items=100,
        description="List of texts to embed (batch)"
    )
    model: Optional[str] = Field(
        None,
        description="Model name (optional, uses configured model if not specified). "
                   "For Triton compatibility - model selection will be handled by Triton."
    )


class EmbedResponse(BaseModel):
    """
    Response model for embedding generation.
    
    Compatible with Triton Inference Server API format.
    All embeddings are L2-normalized for cosine similarity.
    """
    embeddings: List[List[float]] = Field(
        ...,
        description="List of embedding vectors (L2-normalized)"
    )
    model: str = Field(..., description="Model name used for generation")
    dimension: int = Field(..., description="Embedding dimension")
    total_tokens: int = Field(..., description="Total token count (approximate)")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


@app.get("/")
def root():
    return {
        "service": settings.service_name,
        "version": settings.service_version,
        "status": "running"
    }


@app.get("/health")
def health():
    if not embedder:
        raise HTTPException(status_code=503, detail="Embedder not initialized")
    
    uptime = time.time() - start_time
    
    return {
        "status": "healthy",
        "service": settings.service_name,
        "version": settings.service_version,
        "uptime_seconds": uptime,
        "model": settings.embedding_model if not settings.use_local_model else settings.local_model_name,
        "dimension": embedder.get_dimension(),
        "use_local_model": settings.use_local_model
    }


@app.post("/embed", response_model=EmbedResponse)
async def embed_texts(request: EmbedRequest):
    """
    Generate embeddings for texts.
    
    Compatible with Triton Inference Server API format:
    - Input: {"texts": List[str], "model": Optional[str]}
    - Output: {"embeddings": List[List[float]], "model": str, "dimension": int, ...}
    
    All embeddings are L2-normalized for cosine similarity.
    
    For Triton migration:
    - This endpoint will be replaced with Triton HTTP/gRPC client
    - Request/response format remains the same
    - Model selection via 'model' parameter will be handled by Triton
    """
    if not embedder:
        raise HTTPException(status_code=503, detail="Embedder not initialized")
    
    # Note: request.model is currently ignored (uses configured model)
    # For Triton, this will be used to select the model
    if request.model and request.model != settings.local_model_name:
        logger.debug(f"Model '{request.model}' requested, but using configured model")
    
    if not request.texts:
        raise HTTPException(status_code=400, detail="No texts provided")
    
    # Validate input texts
    if not isinstance(request.texts, list):
        raise HTTPException(status_code=400, detail="'texts' must be a list")
    
    if len(request.texts) == 0:
        raise HTTPException(status_code=400, detail="'texts' list cannot be empty")
    
    invalid_texts = []
    for i, text in enumerate(request.texts):
        if not isinstance(text, str):
            raise HTTPException(
                status_code=400,
                detail=f"Text at index {i} is not a string (got {type(text).__name__})"
            )
        if len(text) > settings.max_text_length:
            invalid_texts.append((i, len(text)))
        elif len(text.strip()) == 0:
            logger.debug(f"Empty text at index {i} will be handled as zero vector")
    
    if invalid_texts:
        details = ", ".join([f"index {i}: {length} chars" for i, length in invalid_texts])
        raise HTTPException(
            status_code=400,
            detail=f"Texts too long (max {settings.max_text_length} chars): {details}"
        )
    
    start = time.time()
    
    try:
        embeddings, total_tokens = embedder.embed(request.texts)
        processing_time = (time.time() - start) * 1000
        
        # Validate output dimensions
        if len(embeddings) != len(request.texts):
            logger.error(
                f"Embedding count mismatch: {len(embeddings)} != {len(request.texts)}"
            )
            raise HTTPException(
                status_code=500,
                detail=f"Embedding generation failed: output size mismatch "
                       f"({len(embeddings)} != {len(request.texts)})"
            )
        
        # Validate embedding dimensions
        expected_dim = embedder.get_dimension()
        for i, emb in enumerate(embeddings):
            if not isinstance(emb, list):
                raise HTTPException(
                    status_code=500,
                    detail=f"Invalid embedding format at index {i}: expected list, got {type(emb).__name__}"
                )
            if len(emb) != expected_dim:
                raise HTTPException(
                    status_code=500,
                    detail=f"Embedding dimension mismatch at index {i}: "
                           f"expected {expected_dim}, got {len(emb)}"
                )
        
        model_name = settings.embedding_model if not settings.use_local_model else settings.local_model_name
        
        logger.debug(
            f"Generated {len(embeddings)} embeddings "
            f"(dim={embedder.get_dimension()}, time={processing_time:.2f}ms)"
        )
        
        return EmbedResponse(
            embeddings=embeddings,
            model=model_name,
            dimension=embedder.get_dimension(),
            total_tokens=total_tokens,
            processing_time_ms=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Embedding error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Embedding failed: {str(e)}")


@app.get("/info")
def info():
    return {
        "service": settings.service_name,
        "version": settings.service_version,
        "model": settings.embedding_model if not settings.use_local_model else settings.local_model_name,
        "use_local_model": settings.use_local_model,
        "dimension": embedder.get_dimension() if embedder else None,
        "batch_size": settings.batch_size,
        "max_text_length": settings.max_text_length
    }

