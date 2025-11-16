import logging
from typing import List, Optional
from datetime import datetime

from rank_bm25 import BM25Okapi

from services.shared.models import TelegramMessage, SearchResult
from services.shared.http_client import ServiceClient
from services.search_api.storage import MessageStorage
from services.search_api.config import settings


logger = logging.getLogger(__name__)


class SearchEngine:
    def __init__(self, storage: MessageStorage):
        self.storage = storage
        self.bm25: Optional[BM25Okapi] = None
        self.embedding_client: Optional[ServiceClient] = None
        
        if storage.messages:
            self._build_bm25()
    
    async def initialize(self):
        self.embedding_client = ServiceClient(
            settings.embedding_service_url,
            timeout=settings.embedding_service_timeout
        )
        
        is_healthy = await self.embedding_client.health_check()
        if is_healthy:
            logger.info(f"Embedding service is available (timeout: {settings.embedding_service_timeout}s)")
        else:
            logger.warning("Embedding service is not available")
    
    async def close(self):
        if self.embedding_client:
            await self.embedding_client.close()
    
    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = text.split()
        return [token.strip('.,!?;:()[]{}"\'-') for token in tokens if len(token) > 2]
    
    def _build_bm25(self) -> None:
        logger.info("Building BM25 index...")
        
        corpus = []
        for msg in self.storage.messages:
            searchable_text = f"{msg.channel_username} {msg.text}"
            tokens = self._tokenize(searchable_text)
            corpus.append(tokens)
        
        self.bm25 = BM25Okapi(corpus)
        logger.info("BM25 index built")
    
    def update_index(self) -> None:
        if self.storage.messages:
            self._build_bm25()
    
    async def search(
        self,
        query: str,
        k: int = 10,
        filter_channel: Optional[str] = None,
        filter_date_from: Optional[datetime] = None,
        filter_date_to: Optional[datetime] = None,
        use_bm25_only: bool = False
    ) -> List[SearchResult]:
        if not self.storage.messages:
            return []
        
        # Check if vector search is disabled globally or per-request
        vector_disabled = (
            use_bm25_only or 
            not settings.enable_vector_search or 
            not self.embedding_client or
            not self.storage.index
        )
        
        if vector_disabled:
            logger.debug("Using BM25-only search (vector search disabled)")
            return await self._bm25_search(
                query, k, filter_channel, filter_date_from, filter_date_to
            )
        
        logger.debug("Using hybrid search (BM25 + vector)")
        return await self._hybrid_search(
            query, k, filter_channel, filter_date_from, filter_date_to
        )
    
    async def _bm25_search(
        self,
        query: str,
        k: int,
        filter_channel: Optional[str],
        filter_date_from: Optional[datetime],
        filter_date_to: Optional[datetime]
    ) -> List[SearchResult]:
        if not self.bm25:
            return []
        
        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []
        
        scores = self.bm25.get_scores(tokenized_query)
        
        results = []
        for idx, score in enumerate(scores):
            if score <= 0:
                continue
            
            message = self.storage.messages[idx]
            
            if not self._check_filters(
                message, filter_channel, filter_date_from, filter_date_to
            ):
                continue
            
            results.append(SearchResult(
                message=message,
                score=score,
                bm25_score=score,
                vector_score=0.0
            ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:k]
    
    async def _hybrid_search(
        self,
        query: str,
        k: int,
        filter_channel: Optional[str],
        filter_date_from: Optional[datetime],
        filter_date_to: Optional[datetime]
    ) -> List[SearchResult]:
        bm25_results = await self._bm25_search(
            query, k * 2, filter_channel, filter_date_from, filter_date_to
        )
        
        vector_results = []
        if self.embedding_client and self.storage.index:
            try:
                embed_response = await self.embedding_client.post(
                    "/embed",
                    json_data={"texts": [query]}
                )
                
                query_embedding = embed_response['embeddings'][0]
                
                vector_matches = self.storage.vector_search(query_embedding, k * 2)
                
                for message, score in vector_matches:
                    if self._check_filters(
                        message, filter_channel, filter_date_from, filter_date_to
                    ):
                        vector_results.append((message, score))
                
            except Exception as e:
                logger.error(f"Vector search error: {e}")
        
        combined_results = {}
        
        max_bm25 = max([r.bm25_score for r in bm25_results], default=1.0)
        for result in bm25_results:
            key = f"{result.message.channel_username}_{result.message.message_id}"
            norm_score = result.bm25_score / max_bm25 if max_bm25 > 0 else 0
            
            combined_results[key] = SearchResult(
                message=result.message,
                score=norm_score * settings.bm25_weight,
                bm25_score=norm_score,
                vector_score=0.0
            )
        
        for message, vec_score in vector_results:
            key = f"{message.channel_username}_{message.message_id}"
            
            if key in combined_results:
                combined_results[key].vector_score = vec_score
                combined_results[key].score += vec_score * settings.vector_weight
            else:
                combined_results[key] = SearchResult(
                    message=message,
                    score=vec_score * settings.vector_weight,
                    bm25_score=0.0,
                    vector_score=vec_score
                )
        
        sorted_results = sorted(
            combined_results.values(),
            key=lambda x: x.score,
            reverse=True
        )
        
        return sorted_results[:k]
    
    def _check_filters(
        self,
        message: TelegramMessage,
        filter_channel: Optional[str],
        filter_date_from: Optional[datetime],
        filter_date_to: Optional[datetime]
    ) -> bool:
        if filter_channel and message.channel_username != filter_channel:
            return False
        
        msg_date = message.date.replace(tzinfo=None)
        
        if filter_date_from:
            filter_date = filter_date_from.replace(tzinfo=None)
            if msg_date < filter_date:
                return False
        
        if filter_date_to:
            filter_date = filter_date_to.replace(tzinfo=None)
            if msg_date > filter_date:
                return False
        
        return True

