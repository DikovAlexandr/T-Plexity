"""LLM client for answering questions based on search results."""

import asyncio
import logging
from typing import List, Dict, Any
from uuid import uuid4

import httpx
from a2a.client import A2ACardResolver, A2AClient
from a2a.types import (
    MessageSendParams,
    SendMessageRequest,
)

from config import Config

logger = logging.getLogger(__name__)


class LLMClient:
    """Client for interacting with the LLM API to answer questions."""
    
    def __init__(
        self,
        base_url: str,
        timeout: float = 300.0
    ):
        """
        Initialize the LLM client.
        
        Args:
            base_url: Base URL for the LLM API
            timeout: Request timeout in seconds (default 5 minutes)
        """
        self.base_url = base_url
        self.timeout = httpx.Timeout(timeout)
        logger.info("LLM client initialized")
    
    async def answer_question(
        self,
        question: str,
        context_documents: List[Dict[str, Any]]
    ) -> str:
        """
        Answer a question using the LLM based on provided context documents.
        
        Args:
            question: User's question
            context_documents: List of relevant documents from search results
            
        Returns:
            LLM's answer as a string
        """
        try:
            logger.info(f"Answering question with {len(context_documents)} context documents")
            
            # Build context from documents
            context = self._build_context(context_documents)
            
            # Create prompt
            prompt = self._create_prompt(question, context)
            
            # Call LLM API
            async with httpx.AsyncClient(timeout=self.timeout) as httpx_client:
                resolver = A2ACardResolver(
                    httpx_client=httpx_client,
                    base_url=self.base_url,
                )
                public_card = await resolver.get_agent_card()
                
                client = A2AClient(
                    httpx_client=httpx_client,
                    agent_card=public_card,
                )
                
                send_message_payload = {
                    'message': {
                        'role': 'user',
                        'parts': [
                            {'kind': 'text', 'text': prompt}
                        ],
                        'messageId': uuid4().hex,
                    },
                }
                
                request = SendMessageRequest(
                    id=str(uuid4()),
                    params=MessageSendParams(**send_message_payload)
                )
                
                response = await client.send_message(request)
                
                # Extract answer from response
                answer = self._extract_answer(response)
                logger.info("Successfully received answer from LLM")
                
                return answer
        
        except Exception as e:
            logger.error(f"Failed to get answer from LLM: {str(e)}")
            raise
    
    def _build_context(self, documents: List[Dict[str, Any]]) -> str:
        """
        Build context string from search result documents.
        
        Args:
            documents: List of document dictionaries with content and metadata
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            content = doc['document'].page_content
            metadata = doc['document'].metadata
            
            # Format each document with metadata
            doc_text = f"Документ {i}:\n"
            doc_text += f"Канал: {metadata.get('channel_username', 'N/A')}\n"
            doc_text += f"Дата: {metadata.get('date', 'N/A')}\n"
            doc_text += f"Текст: {content}\n"
            
            context_parts.append(doc_text)
        
        return "\n---\n".join(context_parts)
    
    def _create_prompt(self, question: str, context: str) -> str:
        """
        Create a prompt for the LLM with question and context.
        
        Args:
            question: User's question
            context: Context documents
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""Ты - помощник, который отвечает на вопросы на основе предоставленного контекста.

Контекст (релевантные посты из Telegram-каналов):

{context}

Вопрос пользователя: {question}

Инструкции:
1. Отвечай только на основе предоставленного контекста
2. Если в контексте нет информации для ответа, скажи об этом
3. Указывай источники информации (канал и дату), если это уместно
4. Давай конкретный и структурированный ответ
5. Используй профессиональный, но понятный язык

Ответ:"""
        
        return prompt
    
    def _extract_answer(self, response: Any) -> str:
        """
        Extract the answer text from LLM API response.
        
        Args:
            response: Response object from the LLM API
            
        Returns:
            Extracted answer text
        """
        try:
            # Parse response structure to extract text
            response_dict = response.model_dump(mode='json', exclude_none=True)
            
            # Navigate through response structure to get the answer
            # Adjust this based on actual response structure
            if 'result' in response_dict:
                result = response_dict['result']
                if 'message' in result:
                    message = result['message']
                    if 'parts' in message:
                        for part in message['parts']:
                            if part.get('kind') == 'text':
                                return part.get('text', '')
            
            # Fallback: convert entire response to string
            logger.warning("Could not parse response structure, returning full response")
            return str(response_dict)
        
        except Exception as e:
            logger.error(f"Failed to extract answer from response: {str(e)}")
            return "Извините, не удалось обработать ответ от модели."


def run_llm_query(
    question: str,
    context_documents: List[Dict[str, Any]],
    base_url: str
) -> str:
    """
    Synchronous wrapper for answering questions with LLM.
    
    Args:
        question: User's question
        context_documents: List of relevant documents
        base_url: LLM API base URL
        
    Returns:
        Answer from the LLM
    """
    client = LLMClient(base_url)
    return asyncio.run(client.answer_question(question, context_documents))
