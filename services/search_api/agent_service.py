import json
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional
from zoneinfo import ZoneInfo

import yfinance as yf
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool

from services.search_api.config import settings
from services.search_api.search_engine import SearchEngine
from services.shared.models import SearchResult


logger = logging.getLogger(__name__)


@dataclass
class AgentSessionState:
    """Stores metadata about the latest agent run for a session."""
    
    search_time_ms: float = 0.0
    context_documents: int = 0
    search_query: Optional[str] = None
    filter_date_from: Optional[str] = None
    filter_date_to: Optional[str] = None
    formatted_context: Optional[str] = None
    last_answer: Optional[str] = None
    last_updated: float = field(default_factory=time.time)
    chart_data_json: Optional[str] = None


@dataclass
class AgentResult:
    """Structured response returned by the agent."""
    
    answer: str
    search_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    context_documents: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgentService:
    """LangChain-подход для управления поиском и генерацией ответов."""
    
    def __init__(self, search_engine: SearchEngine):
        if not settings.agent_enabled:
            raise ValueError("AgentService инициализирован при отключенном AGENT_ENABLED")
        
        self.search_engine = search_engine
        self.session_states: Dict[str, AgentSessionState] = {}
        self._session_context: ContextVar[str] = ContextVar("agent_session_id", default="anonymous")
        
        logger.info(f"Initializing AgentService with model: {settings.agent_model_name or settings.llm_model_name}")
        logger.info(f"API base URL: {settings.agent_base_url or settings.llm_api_url}")
        
        # Create tools first (they need to access self)
        self.tools = self._create_tools()
        
        # Initialize model
        self.model = ChatOpenAI(
            model=settings.agent_model_name or settings.llm_model_name,
            api_key=settings.agent_api_key or "sk-no-key-required",
            base_url=settings.agent_base_url or settings.llm_api_url,
            temperature=settings.agent_temperature,
            max_tokens=settings.agent_max_tokens,
            timeout=settings.agent_timeout,
        )
        
        # Create agent with system prompt
        self.agent = create_agent(
            self.model,
            tools=self.tools,
            system_prompt=settings.agent_system_prompt
        )
        
        logger.info("AgentService initialized successfully")
    
    async def generate_answer(
        self,
        question: str,
        session_id: Optional[str] = None,
        history_messages: Optional[List] = None,
    ) -> AgentResult:
        """Получение ответа агента."""
        session_key = self._normalize_session(session_id)
        logger.info(f"[AGENT] generate_answer called for session: {session_key}, question: '{question[:100]}...'")
        token = self._session_context.set(session_key)
        start_time = time.time()
        
        try:
            # Prepare messages for agent
            messages = []
            if history_messages:
                messages.extend(history_messages)
                logger.debug(f"[AGENT] Using {len(history_messages)} history messages")
            messages.append({"role": "user", "content": question.strip()})
            
            logger.info(f"[AGENT] Invoking agent with {len(messages)} total messages")
            
            # Invoke agent
            result = await self.agent.ainvoke({"messages": messages})
            
            logger.debug(f"[AGENT] Agent invocation completed, result type: {type(result)}")
            
            # Extract answer from the last AI message
            answer_text = ""
            if isinstance(result, dict) and "messages" in result:
                last_msg = result["messages"][-1]
                if hasattr(last_msg, "content"):
                    answer_text = last_msg.content
                elif isinstance(last_msg, dict):
                    answer_text = last_msg.get("content", "")
                logger.debug(f"[AGENT] Extracted answer length: {len(answer_text)} chars")
            else:
                answer_text = str(result)
                logger.warning(f"[AGENT] Unexpected result format, converted to string")
            
            generation_time = (time.time() - start_time) * 1000
            state = self._ensure_state(session_key)
            chart_json = state.chart_data_json
            if chart_json and "<chart-data>" not in answer_text:
                answer_text = f"{answer_text}\n\n<chart-data>{chart_json}</chart-data>"
            state.last_answer = answer_text
            state.last_updated = time.time()
            state.chart_data_json = None
            
            metadata = self._build_metadata(state)
            metadata["mode"] = "agent"
            if chart_json:
                metadata["chart_data"] = chart_json
            
            logger.info(f"[AGENT] Answer generated successfully in {generation_time:.0f}ms, {len(answer_text)} chars, {state.context_documents} docs used")
            logger.info(f"[AGENT] Answer preview: {answer_text[:200]}...")
            
            return AgentResult(
                answer=answer_text,
                search_time_ms=state.search_time_ms,
                generation_time_ms=generation_time,
                context_documents=state.context_documents,
                metadata=metadata,
            )
        except Exception as e:
            logger.error(f"[AGENT] Error in generate_answer: {e}", exc_info=True)
            raise
        finally:
            self._session_context.reset(token)
    
    async def stream_answer(
        self,
        question: str,
        session_id: Optional[str] = None,
        history_messages: Optional[List] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Потоковая генерация ответа. Для упрощения используем invoke и возвращаем полный ответ.
        Возвращает события, совместимые с SSE: {'type': 'chunk'|'search_complete'|'complete', ...}
        """
        session_key = self._normalize_session(session_id)
        logger.info(f"[AGENT STREAM] Starting for session: {session_key}, question: '{question[:100]}...'")
        token = self._session_context.set(session_key)
        start_time = time.time()
        
        try:
            # Prepare messages for agent
            messages = []
            if history_messages:
                messages.extend(history_messages)
                logger.debug(f"[AGENT STREAM] Using {len(history_messages)} history messages")
            messages.append({"role": "user", "content": question.strip()})
            
            logger.info(f"[AGENT STREAM] Invoking agent (non-stream) with {len(messages)} messages")
            
            # Use regular invoke instead of stream for simplicity
            result = await self.agent.ainvoke({"messages": messages})
            
            logger.debug(f"[AGENT STREAM] Agent result type: {type(result)}")
            
            # Extract answer from result
            answer_text = ""
            if isinstance(result, dict) and "messages" in result:
                last_msg = result["messages"][-1]
                if hasattr(last_msg, "content"):
                    answer_text = last_msg.content or ""
                elif isinstance(last_msg, dict):
                    answer_text = last_msg.get("content", "")
            else:
                answer_text = str(result)
            
            generation_time = (time.time() - start_time) * 1000
            state = self._ensure_state(session_key)
            chart_json = state.chart_data_json
            if chart_json and "<chart-data>" not in answer_text:
                answer_text = f"{answer_text}\n\n<chart-data>{chart_json}</chart-data>"
            state.last_answer = answer_text
            state.last_updated = time.time()
            state.chart_data_json = None
            
            metadata = self._build_metadata(state)
            metadata["mode"] = "agent"
            if chart_json:
                metadata["chart_data"] = chart_json
            
            logger.info(f"[AGENT STREAM] Agent answer generated: {len(answer_text)} chars in {generation_time:.0f}ms")
            logger.info(f"[AGENT STREAM] Answer preview: {answer_text[:200]}...")
            
            # Send search metadata
            if state:
                yield {
                    "type": "search_complete",
                    "search_time_ms": state.search_time_ms,
                    "context_documents": state.context_documents,
                }
            
            # Send full answer as one chunk (frontend can display it immediately)
            if answer_text:
                yield {"type": "chunk", "content": answer_text}
            else:
                logger.warning("[AGENT STREAM] Agent returned empty answer!")
            
            # Send completion metadata
            yield {
                "type": "complete",
                "generation_time_ms": generation_time,
                "metadata": metadata,
            }
            
        except Exception as e:
            logger.error(f"[AGENT STREAM] Error in stream_answer: {e}", exc_info=True)
            yield {
                "type": "error",
                "message": f"Agent error: {str(e)}"
            }
        finally:
            self._session_context.reset(token)
    
    def get_last_answer(self, session_id: Optional[str]) -> Optional[str]:
        """Возвращает последний сгенерированный ответ агента для сессии."""
        session_key = self._normalize_session(session_id)
        state = self.session_states.get(session_key)
        return state.last_answer if state else None
    
    def get_last_metadata(self, session_id: Optional[str]) -> Dict[str, Any]:
        """Возвращает последнюю сохранённую метаинформацию."""
        session_key = self._normalize_session(session_id)
        state = self.session_states.get(session_key)
        return self._build_metadata(state)
    
    def _create_tools(self) -> List[Any]:
        """Создаёт набор инструментов для агента."""
        search_engine = self.search_engine
        session_states = self.session_states
        session_context = self._session_context
        
        @tool
        async def search_knowledge_base(query: str) -> str:
            """Search the knowledge base (Telegram messages) for relevant information.
            
            Use this tool when you need to find specific information from the knowledge base
            to answer the user's question. This performs a hybrid search combining semantic
            similarity and keyword matching.
            
            Args:
                query: The search query to find relevant information
                
            Returns:
                Formatted search results with relevant context
            """
            logger.info(f"[AGENT TOOL] search_knowledge_base called with query: '{query}'")
            
            try:
                session_key = session_context.get()
                logger.debug(f"[AGENT TOOL] Session key: {session_key}")
                start = time.time()
                
                # Call async search directly
                logger.debug(f"[AGENT TOOL] Starting hybrid search with k={settings.llm_context_documents}")
                results = await search_engine.search(
                    query=query,
                    k=settings.llm_context_documents,
                    filter_channel=None,
                    filter_date_from=None,
                    filter_date_to=None,
                    use_bm25_only=False
                )
                
                search_time_ms = (time.time() - start) * 1000
                logger.debug(f"[AGENT TOOL] Search completed in {search_time_ms:.0f}ms, found {len(results)} results")
                
                state = session_states.get(session_key)
                if not state:
                    state = AgentSessionState()
                    session_states[session_key] = state
                
                state.search_time_ms = search_time_ms
                state.context_documents = len(results)
                state.search_query = query
                
                if not results:
                    logger.warning(f"[AGENT TOOL] No results found for query: '{query}'")
                    return "No relevant information found in the knowledge base."
                
                # Format results for the agent with EXPLICIT formatting instructions
                formatted_results = [
                    "=== НАЙДЕННАЯ ИНФОРМАЦИЯ ===",
                    "ВАЖНО: В конце ответа ОБЯЗАТЕЛЬНО добавь раздел <b>Источники:</b> со ссылками на ВСЕ использованные посты!",
                    ""
                ]
                
                for i, result in enumerate(results, 1):
                    message = result.message
                    score = result.score
                    
                    # Extract metadata
                    channel = message.channel_username
                    date_str = message.date.strftime('%d.%m.%Y')  # DD.MM.YYYY format
                    url = message.url
                    
                    formatted_result = f"""
Источник #{i} (релевантность: {score:.3f}):
Канал: @{channel}
Дата: {date_str}
URL для ссылки: {url}
Содержание: {message.text}
---"""
                    formatted_results.append(formatted_result)
                
                # Add reminder at the end
                formatted_results.append("\n=== НАПОМИНАНИЕ О ФОРМАТИРОВАНИИ ===")
                formatted_results.append("В конце ответа добавь блок:")
                formatted_results.append("<b>Источники:</b>")
                formatted_results.append("• <a href=\"URL_из_поля_выше\">Канал @channel, дата</a>")
                formatted_results.append("БЕЗ эмодзи! ТОЛЬКО HTML-теги!")
                
                state.formatted_context = "\n".join(formatted_results)
                logger.info(f"[AGENT TOOL] Search successful: query='{query}', docs={len(results)}, time={search_time_ms:.0f}ms")
                
                return state.formatted_context
                
            except Exception as e:
                logger.error(f"[AGENT TOOL] Error in search_knowledge_base: {e}", exc_info=True)
                return f"Error searching knowledge base: {str(e)}"
        
        @tool
        def get_current_date() -> str:
            """Get the current date and time in Moscow timezone (UTC+3).
            
            Use this tool when you need to know the current date/time to answer
            time-related questions or provide context about "today", "yesterday", etc.
            
            Returns:
                Current date and time in Moscow timezone (UTC+3) as a string
            """
            moscow_tz = ZoneInfo("Europe/Moscow")
            now = datetime.now(moscow_tz)
            result = now.strftime("%Y-%m-%d %H:%M:%S %Z")
            logger.info(f"[AGENT TOOL] get_current_date called, returning Moscow time: {result}")
            return result
        
        @tool
        def get_stock_chart(ticker: str, period: str = "1mo") -> str:
            """Get stock price chart data for visualization.
            
            Use this tool when user asks about stock prices, charts, or wants to see
            price movement for a specific company. The tool returns data that will be
            automatically visualized as a chart in the response.
            
            Args:
                ticker: Stock symbol (e.g., 'AAPL' for Apple, 'MSFT' for Microsoft, 
                        'SBER.ME' for Sberbank on MOEX, 'GAZP.ME' for Gazprom)
                period: Time period - '1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'max'
            
            Returns:
                JSON string with chart data including dates, prices, volumes, and metadata.
                The response will be automatically rendered as a chart in the UI.
            """
            logger.info(f"[AGENT TOOL] get_stock_chart called with ticker: '{ticker}', period: '{period}'")
            
            try:
                # Get stock data
                stock = yf.Ticker(ticker)
                hist = stock.history(period=period)
                
                if hist.empty:
                    logger.warning(f"[AGENT TOOL] No data found for ticker: {ticker}")
                    return json.dumps({
                        "error": f"Не удалось найти данные для тикера {ticker}. Проверьте правильность символа.",
                        "ticker": ticker
                    })
                
                # Get company info
                info = stock.info
                company_name = info.get('longName', info.get('shortName', ticker))
                
                # Format data for chart
                chart_data = {
                    "ticker": ticker,
                    "company_name": company_name,
                    "currency": info.get('currency', 'USD'),
                    "dates": hist.index.strftime("%Y-%m-%d").tolist(),
                    "prices": [float(x) for x in hist["Close"].tolist()],
                    "volumes": [int(x) for x in hist["Volume"].tolist()],
                    "high": [float(x) for x in hist["High"].tolist()],
                    "low": [float(x) for x in hist["Low"].tolist()],
                    "open": [float(x) for x in hist["Open"].tolist()],
                    "current_price": float(hist["Close"].iloc[-1]) if len(hist) > 0 else None,
                    "price_change": float(hist["Close"].iloc[-1] - hist["Close"].iloc[0]) if len(hist) > 1 else None,
                    "price_change_pct": float((hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100) if len(hist) > 1 else None,
                }
                
                chart_json = json.dumps(chart_data)
                
                # Store chart data in session state so it can be attached to the final answer/metadata
                session_key = session_context.get()
                state = session_states.get(session_key)
                if not state:
                    state = AgentSessionState()
                    session_states[session_key] = state
                state.chart_data_json = chart_json
                
                logger.info(f"[AGENT TOOL] Successfully fetched data for {ticker}: {len(chart_data['dates'])} data points")
                return chart_json
                
            except Exception as e:
                logger.error(f"[AGENT TOOL] Error fetching stock data for {ticker}: {e}", exc_info=True)
                return json.dumps({
                    "error": f"Ошибка при получении данных для {ticker}: {str(e)}",
                    "ticker": ticker
                })
        
        return [search_knowledge_base, get_current_date, get_stock_chart]
    
    def _normalize_session(self, session_id: Optional[str]) -> str:
        return session_id or "__anonymous__"
    
    def _ensure_state(self, session_id: str) -> AgentSessionState:
        state = self.session_states.get(session_id)
        if not state:
            state = AgentSessionState()
            self.session_states[session_id] = state
        state.last_updated = time.time()
        return state
    
    def _build_metadata(self, state: Optional[AgentSessionState]) -> Dict[str, Any]:
        if not state:
            return {}
        return {
            "search_query": state.search_query,
            "filter_date_from": state.filter_date_from,
            "filter_date_to": state.filter_date_to,
            "context_documents": state.context_documents,
            "search_time_ms": state.search_time_ms,
        }

