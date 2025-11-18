import asyncio
import logging
from typing import List, Dict, Any, Optional, AsyncIterator
from uuid import uuid4
import httpx

try:
    from a2a.client import A2ACardResolver, A2AClient
    from a2a.types import MessageSendParams, SendMessageRequest
    A2A_AVAILABLE = True
except ImportError:
    A2A_AVAILABLE = False

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from services.shared.models import TelegramMessage, SearchResult
from services.search_api.config import settings


logger = logging.getLogger(__name__)


class LLMClient:
    """Client for interacting with the LLM API to answer questions."""
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 300.0,
        provider: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        """
        Initialize the LLM client.
        
        Args:
            base_url: Base URL for the LLM API (if None, uses settings)
            timeout: Request timeout in seconds (default 5 minutes)
            provider: LLM provider ('a2a' or 'openai'). If None, uses settings
            model_name: Model name for OpenAI provider
        """
        self.base_url = base_url or getattr(settings, 'llm_api_url', None)
        if not self.base_url:
            raise ValueError("LLM API URL not configured. Set LLM_API_URL environment variable.")
        
        self.provider = provider or getattr(settings, 'llm_provider', 'openai')
        self.model_name = model_name or getattr(settings, 'llm_model_name', 'QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ')
        self.timeout = timeout
        
        # Validate provider availability
        if self.provider == 'a2a' and not A2A_AVAILABLE:
            raise ImportError("a2a-sdk is not installed. Install it with: pip install a2a-sdk")
        if self.provider == 'openai' and not OPENAI_AVAILABLE:
            raise ImportError("openai is not installed. Install it with: pip install openai")
        
        # Initialize OpenAI client if needed
        if self.provider == 'openai':
            self.openai_client = AsyncOpenAI(
                base_url=self.base_url,
                api_key="sk-no-key-required",  # vLLM doesn't require API key
                timeout=timeout
            )
        
        logger.info(f"LLM client initialized with provider: {self.provider}, base_url: {self.base_url}")
    
    async def answer_question(
        self,
        question: str,
        search_results: List[SearchResult],
        chat_history: Optional[str] = None
    ) -> str:
        """
        Answer a question using the LLM based on provided search results.
        
        Args:
            question: User's question
            search_results: List of SearchResult objects from search
            chat_history: Optional formatted chat history string to include in prompt
            
        Returns:
            LLM's answer as a string
        """
        try:
            logger.info(f"Answering question with {len(search_results)} context documents using {self.provider}")
            
            # Build context from search results
            context = self._build_context(search_results)
            
            # Create prompt with optional history
            prompt = self._create_prompt(question, context, chat_history)
            
            # Call LLM API based on provider
            if self.provider == 'openai':
                answer = await self._answer_with_openai(prompt)
            elif self.provider == 'a2a':
                answer = await self._answer_with_a2a(prompt)
            else:
                raise ValueError(f"Unknown provider: {self.provider}")
            
            logger.info(f"[LLM] Successfully received answer: {len(answer)} chars")
            logger.info(f"[LLM] Answer preview: {answer[:200]}...")
            return answer
        
        except Exception as e:
            logger.error(f"Failed to get answer from LLM: {str(e)}", exc_info=True)
            raise
    
    async def answer_question_stream(
        self,
        question: str,
        search_results: List[SearchResult],
        chat_history: Optional[str] = None
    ) -> AsyncIterator[str]:
        """
        Stream answer to a question using the LLM based on provided search results.
        
        Args:
            question: User's question
            search_results: List of SearchResult objects from search
            chat_history: Optional formatted chat history string to include in prompt
            
        Yields:
            Chunks of LLM's answer as strings
        """
        full_answer = ""
        chunk_count = 0
        try:
            logger.info(f"[LLM STREAM] Starting with {len(search_results)} context documents using {self.provider}")
            
            # Build context from search results
            context = self._build_context(search_results)
            
            # Create prompt with optional history
            prompt = self._create_prompt(question, context, chat_history)
            
            # Call LLM API based on provider
            if self.provider == 'openai':
                async for chunk in self._answer_with_openai_stream(prompt):
                    full_answer += chunk
                    chunk_count += 1
                    yield chunk
            elif self.provider == 'a2a':
                # A2A doesn't support streaming, fallback to regular answer
                logger.warning("A2A provider doesn't support streaming, using regular answer")
                answer = await self._answer_with_a2a(prompt)
                full_answer = answer
                # Simulate streaming by yielding in chunks
                words = answer.split()
                for i, word in enumerate(words):
                    chunk_count += 1
                    yield word + (" " if i < len(words) - 1 else "")
                    await asyncio.sleep(0.01)  # Small delay for smooth streaming
            else:
                raise ValueError(f"Unknown provider: {self.provider}")
            
            logger.info(f"[LLM STREAM] Completed: {chunk_count} chunks, {len(full_answer)} chars")
            logger.info(f"[LLM STREAM] Answer preview: {full_answer[:200]}...")
        
        except Exception as e:
            logger.error(f"Failed to stream answer from LLM: {str(e)}", exc_info=True)
            raise
    
    async def _answer_with_openai(self, prompt: str) -> str:
        """
        Get answer using OpenAI-compatible API (vLLM).
        
        Args:
            prompt: Formatted prompt
            
        Returns:
            LLM's answer
        """
        try:
            response = await self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                max_tokens=2000,
                temperature=0.7,
            )
            
            answer = response.choices[0].message.content
            return answer if answer else "Извините, не удалось получить ответ от модели."
        
        except Exception as e:
            logger.error(f"OpenAI API error: {str(e)}", exc_info=True)
            raise
    
    async def _answer_with_openai_stream(self, prompt: str) -> AsyncIterator[str]:
        """
        Stream answer using OpenAI-compatible API (vLLM).
        
        Args:
            prompt: Formatted prompt
            
        Yields:
            Chunks of LLM's answer
        """
        try:
            stream = await self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                max_tokens=2000,
                temperature=0.7,
                stream=True,
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        
        except Exception as e:
            logger.error(f"OpenAI streaming API error: {str(e)}", exc_info=True)
            raise
    
    async def _answer_with_a2a(self, prompt: str) -> str:
        """
        Get answer using A2A API.
        
        Args:
            prompt: Formatted prompt
            
        Returns:
            LLM's answer
        """
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout)) as httpx_client:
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
                return answer
        
        except Exception as e:
            logger.error(f"A2A API error: {str(e)}", exc_info=True)
            raise
    
    def _build_context(self, search_results: List[SearchResult]) -> str:
        """
        Build context string from search results.
        
        Args:
            search_results: List of SearchResult objects
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            message = result.message
            score = result.score
            
            # Format date
            date_str = message.date.strftime('%d.%m.%Y %H:%M') if hasattr(message.date, 'strftime') else str(message.date)
            
            # Format each document with metadata
            doc_text = f"Документ {i} (релевантность: {score:.2f}):\n"
            doc_text += f"Канал: {message.channel_username}\n"
            doc_text += f"Дата: {date_str}\n"
            doc_text += f"Ссылка: {message.url}\n"
            doc_text += f"Текст: {message.text}\n"
            
            context_parts.append(doc_text)
        
        return "\n---\n".join(context_parts)
    
    def _create_prompt(self, question: str, context: str, chat_history: Optional[str] = None) -> str:
        """
        Create a prompt for the LLM with question, context, and optional chat history.
        
        Args:
            question: User's question
            context: Context documents from search
            chat_history: Optional formatted chat history string
            
        Returns:
            Formatted prompt string
        """
        # Build prompt with optional history
        history_section = ""
        if chat_history:
            history_section = f"""
Предыдущие сообщения в разговоре:

{chat_history}

Текущий вопрос пользователя: {question}
"""
        else:
            history_section = f"""
Вопрос пользователя: {question}
"""
        
        # Определяем сложность вопроса для адаптации стиля
        question_lower = question.lower()
        question_words = question.split()
        
        # Простые вопросы: короткие или с простыми вопросительными словами
        simple_indicators = ['что', 'когда', 'где', 'кто', 'сколько', 'какой', 'какая', 'какие', 'как', 'почему']
        is_simple_question = (
            len(question_words) < 8 or
            any(word in question_lower for word in simple_indicators)
        )
        
        # Complex questions: analytical, requiring thought
        complex_indicators = [
            'анализ', 'прогноз', 'тренд', 'стратегия', 'оценка', 'сравнение', 
            'влияние', 'перспективы', 'риск', 'портфель', 'диверсификация',
            'корреляция', 'волатильность', 'ликвидность', 'доходность'
        ]
        is_complex_question = (
            any(word in question_lower for word in complex_indicators) or
            len(question_words) > 15
        )
        
        # Determine the answer style
        if is_simple_question and not is_complex_question:
            style_instruction = "Используй простой и понятный язык, избегай сложных терминов. Отвечай кратко и по делу."
        elif is_complex_question:
            style_instruction = "Используй профессиональную терминологию и давай развернутый анализ с обоснованием."
        else:
            style_instruction = "Адаптируй уровень сложности формулировки под характер вопроса пользователя."
        
        prompt = f"""Ты - специалист в области финансов и инвестиций. Отвечай строго, профессионально и лаконично.

КРИТИЧЕСКИ ВАЖНЫЕ ОГРАНИЧЕНИЯ:
1. СТРОГО ЗАПРЕЩЕНО использовать эмодзи, смайлики или любые графические символы
2. ОТВЕЧАЙ ТОЛЬКО на вопросы из сферы финансов, инвестиций, экономики и бизнеса
3. Если вопрос НЕ по теме (о погоде, рецептах, развлечениях и т.д.), отвечай ТОЛЬКО: "Я отвечаю только на вопросы из сфер финансов и инвестиций"
4. НЕ отвечай на вопросы, требующие медицинских, юридических или других профессиональных консультаций вне финансов

СТИЛЬ ОТВЕТА:
- {style_instruction}
- Отвечай КОРОТКО и ПО ДЕЛУ, без лишних слов
- Будь точным и фактологичным
- Избегай общих фраз и "воды"
- Используй только текст, никаких эмодзи или смайликов

Контекст (релевантные посты из Telegram-каналов):

{context}
{history_section}
       ФОРМАТИРОВАНИЕ:
       
       1. Используй ТОЛЬКО HTML-теги:
          - <b>текст</b> для жирного
          - <i>текст</i> для курсива
          - <a href="URL">текст</a> для ссылок
          - НЕ используй Markdown
       
       2. Отвечай ТОЛЬКО на основе предоставленного контекста
       3. В конце ОБЯЗАТЕЛЬНО добавь источники в формате:
       
       <b>Источники:</b>
       • <a href="URL">Канал @channel, ДД.ММ.ГГГГ</a>
       
       Перечисли ВСЕ использованные посты из контекста.
       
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
            logger.error(f"Failed to extract answer from response: {str(e)}", exc_info=True)
            return "Извините, не удалось обработать ответ от модели."

