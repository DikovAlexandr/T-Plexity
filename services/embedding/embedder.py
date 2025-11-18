import logging
import os
from typing import List, Tuple, Optional
from abc import ABC, abstractmethod

import numpy as np

from services.embedding.config import settings


logger = logging.getLogger(__name__)


def select_best_gpu() -> Optional[int]:
    """
    Select GPU with the most free memory.
    
    Returns:
        GPU device index (0, 1, 2, etc.) or None if no GPU available
    """
    try:
        import torch
        
        if not torch.cuda.is_available():
            logger.info("CUDA not available, will use CPU")
            return None
        
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            logger.info("No GPUs found, will use CPU")
            return None
        
        logger.info(f"Found {num_gpus} GPU(s), checking free memory...")
        
        # Get free memory for each GPU
        gpu_memory = []
        for i in range(num_gpus):
            try:
                # Set device context to check this GPU
                with torch.cuda.device(i):
                    props = torch.cuda.get_device_properties(i)
                    total_memory = props.total_memory / 1024**3  # GB
                    
                    # Get current memory usage
                    allocated = torch.cuda.memory_allocated(i) / 1024**3  # GB
                    reserved = torch.cuda.memory_reserved(i) / 1024**3  # GB
                    free_memory = total_memory - reserved  # Use reserved as it's more accurate
                    
                    gpu_memory.append({
                        'index': i,
                        'name': props.name,
                        'total': total_memory,
                        'allocated': allocated,
                        'reserved': reserved,
                        'free': free_memory
                    })
                    
                    logger.info(
                        f"GPU {i} ({props.name}): "
                        f"Total={total_memory:.2f}GB, "
                        f"Reserved={reserved:.2f}GB, "
                        f"Free={free_memory:.2f}GB"
                    )
            except Exception as e:
                logger.warning(f"Failed to check GPU {i}: {e}, skipping")
                continue
        
        if not gpu_memory:
            logger.warning("No accessible GPUs found after checking all devices")
            return None
        
        # Select GPU with most free memory
        best_gpu = max(gpu_memory, key=lambda x: x['free'])
        
        logger.info(
            f"Selected GPU {best_gpu['index']} ({best_gpu['name']}) "
            f"with {best_gpu['free']:.2f}GB free memory"
        )
        
        return best_gpu['index']
        
    except Exception as e:
        logger.warning(f"Failed to select best GPU: {e}, will use default")
        return None


class BaseEmbedder(ABC):
    """Base class for embedding models. Compatible with Triton Inference Server API."""
    
    @abstractmethod
    def embed(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        """
        Generate embeddings for texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Tuple of (embeddings list, total_tokens)
            Embeddings are L2-normalized for cosine similarity
        """
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        pass


class LocalEmbedder(BaseEmbedder):
    """Local sentence-transformers embedder for development/testing."""
    
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        import torch
        
        logger.info(f"Loading local model: {model_name}")
        try:
            # Check if CUDA_VISIBLE_DEVICES is set (for manual GPU selection)
            cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            if cuda_visible:
                logger.info(f"CUDA_VISIBLE_DEVICES is set to: {cuda_visible}")
                # If set, use the first visible device (index 0 after filtering)
                if torch.cuda.is_available():
                    device = 'cuda:0'
                    logger.info(f"Using GPU from CUDA_VISIBLE_DEVICES: {torch.cuda.get_device_name(0)}")
                else:
                    device = 'cpu'
                    logger.warning("CUDA_VISIBLE_DEVICES set but CUDA not available, using CPU")
            else:
                # Auto-select best GPU with most free memory
                best_gpu_idx = select_best_gpu()
                if best_gpu_idx is not None:
                    device = f'cuda:{best_gpu_idx}'
                    logger.info(f"Auto-selected GPU {best_gpu_idx}")
                else:
                    device = 'cpu'
                    logger.info("No suitable GPU found, using CPU")
            
            logger.info(f"Using device: {device}")
            if device.startswith('cuda'):
                gpu_idx = int(device.split(':')[1]) if ':' in device else 0
                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(gpu_idx)
                    logger.info(
                        f"GPU {gpu_idx} ({props.name}): "
                        f"Total Memory: {props.total_memory / 1024**3:.1f} GB"
                    )
            
            # Load model with explicit device
            self.model = SentenceTransformer(model_name, device=device)
            self._dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded successfully, dimension: {self._dimension}, device: {device}")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """L2 normalize embeddings for cosine similarity."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        return embeddings / norms
    
    def embed(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        """
        Generate embeddings with L2 normalization.
        
        Compatible with Triton Inference Server format:
        - Input: List[str] (batch of texts)
        - Output: List[List[float]] (normalized embeddings, same order as input)
        - Empty texts return zero vectors
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Tuple of (embeddings list, total_tokens)
            - embeddings: List of normalized embedding vectors (L2-normalized)
            - total_tokens: Approximate token count for all texts
        """
        if not texts:
            return [], 0
        
        if not isinstance(texts, list):
            raise TypeError(f"Expected list of strings, got {type(texts).__name__}")
        
        # Filter empty texts for processing
        non_empty_texts = [text for text in texts if text and text.strip()]
        if not non_empty_texts:
            logger.warning("All texts are empty, returning zero embeddings")
            return [[0.0] * self._dimension] * len(texts), 0
        
        try:
            # Generate embeddings with batch processing
            # normalize_embeddings=True ensures L2 normalization for cosine similarity
            embeddings = self.model.encode(
                non_empty_texts,
                batch_size=settings.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True  # L2 normalization for cosine similarity
            )
            
            # Ensure embeddings are numpy array
            if not isinstance(embeddings, np.ndarray):
                embeddings = np.array(embeddings, dtype=np.float32)
            
            # Handle empty texts by creating zero vectors (preserve input order)
            if len(non_empty_texts) < len(texts):
                full_embeddings = np.zeros((len(texts), self._dimension), dtype=np.float32)
                non_empty_idx = 0
                for i, text in enumerate(texts):
                    if text and text.strip():
                        full_embeddings[i] = embeddings[non_empty_idx]
                        non_empty_idx += 1
                    # Empty texts already have zero vectors
                embeddings = full_embeddings
            
            # Convert to list of lists (compatible with Triton format)
            embeddings_list = embeddings.tolist()
            
            # Approximate token count (simple word count)
            total_tokens = sum(len(text.split()) for text in texts)
            
            logger.debug(
                f"Generated {len(embeddings_list)} embeddings "
                f"(dim={self._dimension}, tokens={total_tokens})"
            )
            
            return embeddings_list, total_tokens
            
        except MemoryError as e:
            logger.error(f"Out of memory during embedding generation: {e}")
            raise RuntimeError(f"Memory error: try reducing batch_size (current: {settings.batch_size})")
        except Exception as e:
            logger.error(f"Local embedding error: {e}", exc_info=True)
            raise
    
    def get_dimension(self) -> int:
        return self._dimension


class DummyEmbedder(BaseEmbedder):
    """
    Dummy embedder for testing without model.
    
    Generates random normalized embeddings. Not suitable for production!
    For development/testing only.
    """
    
    def __init__(self, dimension: int = 1536):
        self._dimension = dimension
        logger.warning("=" * 60)
        logger.warning("⚠️  Using DUMMY embeddings - NOT suitable for production!")
        logger.warning("⚠️  Set USE_LOCAL_MODEL=true to use real embeddings")
        logger.warning("=" * 60)
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """L2 normalize embeddings."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms
    
    def embed(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        """
        Generate random normalized embeddings.
        
        WARNING: These are random vectors - not meaningful embeddings!
        Use only for testing API compatibility.
        """
        if not texts:
            return [], 0
        
        if not isinstance(texts, list):
            raise TypeError(f"Expected list of strings, got {type(texts).__name__}")
        
        # Generate random embeddings
        embeddings = np.random.randn(len(texts), self._dimension).astype(np.float32)
        # Normalize for cosine similarity (L2 normalization)
        embeddings = self._normalize_embeddings(embeddings)
        
        embeddings_list = embeddings.tolist()
        total_tokens = sum(len(text.split()) for text in texts)
        
        logger.debug(f"Generated {len(embeddings_list)} dummy embeddings (dim={self._dimension})")
        
        return embeddings_list, total_tokens
    
    def get_dimension(self) -> int:
        return self._dimension


def create_embedder() -> BaseEmbedder:
    """
    Create embedder instance based on configuration.
    
    For production, this will be replaced with Triton Inference Server client.
    The API interface (POST /embed) is designed to be compatible with Triton.
    
    Current implementation supports:
    - Local sentence-transformers models (USE_LOCAL_MODEL=true)
    - Dummy embeddings for testing (USE_LOCAL_MODEL=false)
    
    Returns:
        BaseEmbedder instance (LocalEmbedder or DummyEmbedder)
    """
    if settings.use_local_model:
        logger.info(f"Creating local embedder with model: {settings.local_model_name}")
        logger.info("NOTE: This is a development service. For production, use Triton Inference Server.")
        return LocalEmbedder(settings.local_model_name)
    else:
        logger.warning("No local model configured - using dummy embedder")
        logger.warning("Set USE_LOCAL_MODEL=true and LOCAL_MODEL_NAME to use real embeddings")
        logger.warning("Example: USE_LOCAL_MODEL=true LOCAL_MODEL_NAME=jinaai/jina-embeddings-v4")
        return DummyEmbedder()

