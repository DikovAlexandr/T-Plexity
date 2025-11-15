import asyncio
import logging
from datetime import datetime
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
        context_documents: List[Dict[str, Any]],
        chat_history: str = ""
    ) -> str:
        """
        Answer a question using the LLM based on provided context documents.
        
        Args:
            question: User's question
            context_documents: List of relevant documents from search results
            chat_history: Formatted chat history string
            
        Returns:
            LLM's answer as a string
        """
        try:
            logger.info(f"Answering question with {len(context_documents)} context documents")
            
            # Build context from documents
            context = self._build_context(context_documents)
            
            # Create prompt
            prompt = self._create_prompt(question, context, chat_history)
            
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
            doc_text += f"Ссылка: {metadata.get('url', 'N/A')}\n"
            doc_text += f"Текст: {content}\n"
            
            context_parts.append(doc_text)
        
        return "\n---\n".join(context_parts)
    
    def _create_prompt(self, question: str, context: str, chat_history: str = "") -> str:
        """
        Create a prompt for the LLM with question and context.
        
        Args:
            question: User's question
            context: Context documents
            chat_history: Formatted chat history
            
        Returns:
            Formatted prompt string
        """
        # Get current date
        current_datetime = datetime.now().strftime("%d.%m.%Y %H:%M")
        
        # Build history section if available
        history_section = ""
        if chat_history:
            history_section = f"""
История диалога:
{chat_history}

"""
        
        prompt = f"""Ты - специалист в области финансов и инвестиций. Твоя задача - отвечать на вопросы, базируясь на контексте, который ты получишь.

Текущая дата и время: {current_datetime}. Ты можешь использовать её для ответа, если это релевантно вопросу.

{history_section}Контекст (релевантные посты из Telegram-каналов):

{context}

Вопрос пользователя: {question}

Инструкции:
1. Отвечай на основе предоставленного контекста
2. Отвечай только на вопросы из сферы финансов, инвестиций и бизнеса. Если клиент задал вопрос не по теме, ответь "Я могу отвечать только на вопросы из сфер финансов и инвестиций"
3. Обязательно указывай источники информации (канал и дату), а также добавляй ссылки на конкретные посты из контекста
4. Когда ссылаешься на контекст, указывай конкретный пост, а не просто "Документ 2"
5. Давай конкретный и структурированный ответ
6. Используй профессиональный, но понятный язык
7. Твой ответ должен быть кратким и чётко сформулированным
8. В конце выведи список источников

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
            
            # Navigate through the actual response structure
            # Structure: result -> artifacts -> [0] -> parts -> [0] -> text
            if 'result' in response_dict:
                result = response_dict['result']
                
                # Check for artifacts array
                if 'artifacts' in result and isinstance(result['artifacts'], list) and len(result['artifacts']) > 0:
                    first_artifact = result['artifacts'][0]
                    
                    # Get parts array from artifact
                    if 'parts' in first_artifact and isinstance(first_artifact['parts'], list):
                        for part in first_artifact['parts']:
                            if part.get('kind') == 'text' and 'text' in part:
                                return part['text']
            
            # Fallback: try to find text in any part of the response
            logger.warning("Could not find text in expected structure, searching response...")
            response_str = str(response_dict)
            
            # If we can see the response has text but couldn't parse it properly
            if "'text':" in response_str or '"text":' in response_str:
                logger.error(f"Response structure unexpected. Full response: {response_dict}")
                return "Извините, получен ответ от модели, но не удалось его корректно распарсить."
            
            return "Извините, не удалось получить ответ от модели."
        
        except Exception as e:
            logger.error(f"Failed to extract answer from response: {str(e)}")
            return "Извините, не удалось обработать ответ от модели."


def run_llm_query(
    question: str,
    context_documents: List[Dict[str, Any]],
    base_url: str,
    chat_history: str = ""
) -> str:
    """
    Synchronous wrapper for answering questions with LLM.
    
    Args:
        question: User's question
        context_documents: List of relevant documents
        base_url: LLM API base URL
        chat_history: Formatted chat history (optional)
        
    Returns:
        Answer from the LLM
    """
    client = LLMClient(base_url)
    return asyncio.run(client.answer_question(question, context_documents, chat_history))
