"""
Backend service for LLM chat with OpenRouter API and Redis memory.
"""

import os
import json
from typing import List, Dict, Optional, Iterator
import requests
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import redis


class OpenRouterChatService:
    """Service for handling LLM chat via OpenRouter API with Redis memory."""

    def __init__(
        self,
        api_key: Optional[str] = '###',
        model: str = "openai/gpt-oss-20b:free",
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0,
    ):
        """
        Initialize the chat service.

        Args:
            api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env var)
            model: Model identifier for OpenRouter
            redis_host: Redis server host
            redis_port: Redis server port
            redis_db: Redis database number
        """
        # Try to get API key from parameter, env var, or file
        self.api_key = '###'

        if not self.api_key:
            raise ValueError(
                "OpenRouter API key is required. "
                "Set it via:\n"
                "  1. api_key parameter\n"
                "  2. OPENROUTER_API_KEY environment variable\n"
                "  3. api_key.txt file in project root"
            )

        self.model = model
        # OpenRouter API endpoint - correct format according to official docs
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"

        # Store Redis connection parameters for RedisChatMessageHistory
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.redis_db = redis_db

        # Initialize Redis client for direct operations (if needed)
        self.redis_client = redis.Redis(
            host=redis_host, port=redis_port, db=redis_db, decode_responses=True
        )

    def get_memory(self, session_id: str) -> RedisChatMessageHistory:
        """Get or create Redis chat memory for a session."""
        # Test Redis connection first
        try:
            self.redis_client.ping()
        except redis.exceptions.ConnectionError as e:
            raise ConnectionError(
                f"Could not connect to Redis at {self.redis_host}:{self.redis_port}. "
                f"Please make sure Redis is running.\n\n"
                f"To start Redis:\n"
                f"  - Docker: docker start redis (or: docker run -d -p 6379:6379 --name redis redis:latest)\n"
                f"  - WSL: sudo service redis-server start\n"
                f"  - Windows: Install and start Redis service\n\n"
                f"Original error: {str(e)}"
            )

        # Build Redis URL in format: redis://host:port/db
        redis_url = f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return RedisChatMessageHistory(session_id=session_id, url=redis_url)

    def _format_messages_for_api(self, messages: List[BaseMessage]) -> List[Dict]:
        """Convert LangChain messages to OpenRouter API format."""
        formatted = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                formatted.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                formatted.append({"role": "assistant", "content": msg.content})
        return formatted

    def chat(
        self,
        user_message: str,
        session_id: str,
        stream: bool = False,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """
        Send a chat message and get response from OpenRouter.

        Args:
            user_message: User's message
            session_id: Unique session identifier
            stream: Whether to stream the response
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response

        Yields:
            Response chunks if streaming, otherwise yields complete response
        """
        # Get chat history from Redis
        memory = self.get_memory(session_id)

        # Add user message to history
        memory.add_user_message(user_message)

        # Get all messages from history
        messages = memory.messages

        # Format messages for API
        api_messages = self._format_messages_for_api(messages)

        # Prepare API request
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/your-repo",  # Optional
            "X-Title": "Chat Service",  # Optional
        }

        payload = {
            "model": self.model,
            "messages": api_messages,
            "temperature": temperature,
            "stream": stream,
        }

        if max_tokens:
            payload["max_tokens"] = max_tokens

        # Make API request
        response = requests.post(
            self.api_url, headers=headers, json=payload, stream=stream, timeout=60
        )

        response.raise_for_status()

        if stream:
            # Stream response
            full_response = ""
            for line in response.iter_lines():
                if line:
                    line_str = line.decode("utf-8")
                    if line_str.startswith("data: "):
                        data_str = line_str[6:]  # Remove "data: " prefix
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    full_response += content
                                    yield content
                        except json.JSONDecodeError:
                            continue

            # Save assistant response to memory
            memory.add_ai_message(full_response)
        else:
            # Non-streaming response
            data = response.json()
            if "choices" in data and len(data["choices"]) > 0:
                assistant_message = data["choices"][0]["message"]["content"]
                # Save assistant response to memory
                memory.add_ai_message(assistant_message)
                yield assistant_message
            else:
                raise ValueError("No response from API")

    def clear_history(self, session_id: str):
        """Clear chat history for a session."""
        memory = self.get_memory(session_id)
        memory.clear()

    def get_history(self, session_id: str) -> List[Dict]:
        """Get chat history for a session."""
        memory = self.get_memory(session_id)
        history = []
        for msg in memory.messages:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})
        return history
