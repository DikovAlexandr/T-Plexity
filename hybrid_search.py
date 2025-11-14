"""Hybrid search implementation combining vector and keyword-based retrieval."""

import logging
from typing import List, Dict, Any, Optional

import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from config import Config
from document_processor import DocumentProcessor

logger = logging.getLogger(__name__)


class HybridSearchEngine:
    """Combines vector similarity search with BM25 keyword search."""
    
    def __init__(
        self,
        document_chunks: List[Document],
        embedding_model_name: str = Config.EMBEDDING_MODEL_NAME
    ):
        """
        Initialize the hybrid search engine.
        
        Args:
            document_chunks: List of document chunks to index
            embedding_model_name: Name of the HuggingFace embedding model to use
            
        Raises:
            ValueError: If document_chunks is empty
            Exception: If initialization fails
        """
        if not document_chunks:
            raise ValueError("document_chunks cannot be empty")
        
        self.document_chunks = document_chunks
        self.embedding_model_name = embedding_model_name
        
        logger.info(f"Initializing HybridSearchEngine with {len(document_chunks)} chunks")
        
        # Initialize vector store
        self.vector_store = self._create_vector_store()
        
        # Initialize BM25 searcher
        self.bm25_searcher = self._create_bm25_searcher()
        
        logger.info("HybridSearchEngine initialization complete")
    
    def _create_vector_store(self) -> FAISS:
        """
        Create FAISS vector store from document chunks.
        
        Returns:
            Initialized FAISS vector store
        """
        try:
            logger.info(f"Creating embeddings with model: {self.embedding_model_name}")
            logger.info("This may take several minutes for large datasets...")
            
            embeddings_model = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={'device': 'cpu'}
            )
            
            logger.info(f"Processing {len(self.document_chunks)} document chunks...")
            vector_store = FAISS.from_documents(
                documents=self.document_chunks,
                embedding=embeddings_model
            )
            
            logger.info("Vector store created successfully")
            return vector_store
        
        except Exception as e:
            logger.error(f"Failed to create vector store: {str(e)}")
            raise
    
    def _create_bm25_searcher(self) -> BM25Okapi:
        """
        Create BM25 searcher from document chunks.
        
        Returns:
            Initialized BM25Okapi searcher
        """
        try:
            logger.info("Creating BM25 searcher")
            
            tokenized_corpus = DocumentProcessor.prepare_bm25_corpus(
                self.document_chunks
            )
            
            bm25_searcher = BM25Okapi(tokenized_corpus)
            
            logger.info("BM25 searcher created successfully")
            return bm25_searcher
        
        except Exception as e:
            logger.error(f"Failed to create BM25 searcher: {str(e)}")
            raise
    
    def search(
        self,
        query: str,
        k: int = Config.DEFAULT_K,
        alpha: float = Config.DEFAULT_ALPHA
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining vector and keyword search.
        
        Args:
            query: Search query string
            k: Number of results to return
            alpha: Weight for vector search (0.0 = only BM25, 1.0 = only vector)
                  Default is 0.7 (70% vector, 30% BM25)
            
        Returns:
            List of dictionaries containing:
                - document: The matching Document object
                - hybrid_score: Combined score
                - vector_score: Similarity score from vector search
                - bm25_score: Relevance score from BM25 search
        
        Raises:
            ValueError: If k <= 0 or alpha not in [0, 1]
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        
        logger.info(f"Performing hybrid search for query: '{query}' (k={k}, alpha={alpha})")
        
        try:
            # Get vector search results
            vector_scores = self._get_vector_scores(query, k)
            
            # Get BM25 search results
            bm25_scores = self._get_bm25_scores(query)
            
            # Combine scores
            hybrid_scores = self._combine_scores(vector_scores, bm25_scores, alpha)
            
            # Get top k results
            results = self._get_top_results(hybrid_scores, vector_scores, bm25_scores, k)
            
            logger.info(f"Search complete, returning {len(results)} results")
            return results
        
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise
    
    def _get_vector_scores(
        self,
        query: str,
        k: int
    ) -> Dict[int, float]:
        """
        Get normalized scores from vector similarity search.
        
        Args:
            query: Search query
            k: Number of results to retrieve
            
        Returns:
            Dictionary mapping document index to normalized score
        """
        # Retrieve more results than needed for better combination
        retrieval_k = k * Config.RETRIEVAL_MULTIPLIER
        vector_results = self.vector_store.similarity_search_with_score(
            query,
            k=retrieval_k
        )
        
        vector_scores = {}
        for doc, score in vector_results:
            # Convert distance to similarity score (0 to 1 range)
            # Lower distance = higher similarity
            normalized_score = 1 / (1 + score)
            
            # Find document index
            doc_index = next(
                i for i, chunk in enumerate(self.document_chunks)
                if chunk.page_content == doc.page_content
            )
            vector_scores[doc_index] = normalized_score
        
        logger.debug(f"Retrieved {len(vector_scores)} vector search results")
        return vector_scores
    
    def _get_bm25_scores(self, query: str) -> np.ndarray:
        """
        Get normalized scores from BM25 keyword search.
        
        Args:
            query: Search query
            
        Returns:
            Normalized BM25 scores for all documents
        """
        query_tokens = DocumentProcessor.preprocess_text_for_bm25(query)
        bm25_scores = self.bm25_searcher.get_scores(query_tokens)
        
        # Normalize scores to 0-1 range
        max_score = np.max(bm25_scores)
        if max_score > 0:
            bm25_normalized = bm25_scores / max_score
        else:
            bm25_normalized = bm25_scores
        
        logger.debug(f"Computed BM25 scores for {len(bm25_scores)} documents")
        return bm25_normalized
    
    def _combine_scores(
        self,
        vector_scores: Dict[int, float],
        bm25_scores: np.ndarray,
        alpha: float
    ) -> Dict[int, float]:
        """
        Combine vector and BM25 scores using weighted average.
        
        Args:
            vector_scores: Dictionary of vector similarity scores
            bm25_scores: Array of BM25 scores
            alpha: Weight for vector search
            
        Returns:
            Dictionary mapping document index to combined score
        """
        hybrid_scores = {}
        
        # Get all document indices that appeared in either search
        all_indices = set(vector_scores.keys()) | set(range(len(bm25_scores)))
        
        for idx in all_indices:
            vector_score = vector_scores.get(idx, 0)
            bm25_score = bm25_scores[idx] if idx < len(bm25_scores) else 0
            
            # Weighted combination
            hybrid_scores[idx] = alpha * vector_score + (1 - alpha) * bm25_score
        
        return hybrid_scores
    
    def _get_top_results(
        self,
        hybrid_scores: Dict[int, float],
        vector_scores: Dict[int, float],
        bm25_scores: np.ndarray,
        k: int
    ) -> List[Dict[str, Any]]:
        """
        Get top k results sorted by hybrid score.
        
        Args:
            hybrid_scores: Combined scores
            vector_scores: Vector similarity scores
            bm25_scores: BM25 keyword scores
            k: Number of results to return
            
        Returns:
            List of result dictionaries
        """
        # Sort by hybrid score and take top k
        top_indices = sorted(
            hybrid_scores.keys(),
            key=lambda x: hybrid_scores[x],
            reverse=True
        )[:k]
        
        # Package results
        results = []
        for idx in top_indices:
            results.append({
                'document': self.document_chunks[idx],
                'hybrid_score': hybrid_scores[idx],
                'vector_score': vector_scores.get(idx, 0),
                'bm25_score': float(bm25_scores[idx]) if idx < len(bm25_scores) else 0
            })
        
        return results
    
    def save_vector_store(self, path: str) -> None:
        """
        Save the FAISS vector store to disk.
        
        Args:
            path: Directory path to save the vector store
        """
        try:
            self.vector_store.save_local(path)
            logger.info(f"Vector store saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save vector store: {str(e)}")
            raise
    
    @classmethod
    def load_vector_store(
        cls,
        path: str,
        document_chunks: List[Document],
        embedding_model_name: str = Config.EMBEDDING_MODEL_NAME
    ) -> 'HybridSearchEngine':
        """
        Load a saved FAISS vector store.
        
        Args:
            path: Directory path containing the saved vector store
            document_chunks: List of document chunks (must match saved store)
            embedding_model_name: Name of the embedding model used
            
        Returns:
            HybridSearchEngine instance with loaded vector store
        """
        try:
            logger.info(f"Loading vector store from {path}")
            
            embeddings_model = HuggingFaceEmbeddings(
                model_name=embedding_model_name
            )
            
            vector_store = FAISS.load_local(
                path,
                embeddings_model,
                allow_dangerous_deserialization=True
            )
            
            # Create instance and replace vector store
            instance = cls(document_chunks, embedding_model_name)
            instance.vector_store = vector_store
            
            logger.info("Vector store loaded successfully")
            return instance
        
        except Exception as e:
            logger.error(f"Failed to load vector store: {str(e)}")
            raise
