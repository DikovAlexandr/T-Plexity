import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


class ChatHistoryManager:
    """Manager for chat history with Redis persistence."""
    
    def __init__(
        self, 
        redis_uri: str = "redis://localhost:6379",
        max_messages: int = 10
    ):
        """
        Initialize the chat history manager.
        
        Args:
            redis_uri: Redis connection URI
            max_messages: Maximum number of messages to keep
        """
        self.redis_uri = redis_uri
        self.max_messages = max_messages
        self.redis_client = None
        logger.info(f"Chat history manager initialized with Redis URI: {redis_uri}, max_messages: {max_messages}")
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.redis_client = await aioredis.from_url(
            self.redis_uri,
            encoding="utf-8",
            decode_responses=True
        )
        logger.info("Connected to Redis")
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.redis_client:
            await self.redis_client.close()
            logger.info("Disconnected from Redis")
    
    def _get_key(self, thread_id: str) -> str:
        """Get Redis key for a conversation thread."""
        return f"chat_history:{thread_id}"
    
    def _get_key(self, thread_id: str) -> str:
        """Get Redis key for a conversation thread."""
        return f"chat_history:{thread_id}"
    
    async def add_message(
        self, 
        thread_id: str, 
        role: str, 
        content: str
    ) -> None:
        """
        Add a message to the chat history.
        Automatically maintains max_messages limit (oldest messages are removed).
        
        Args:
            thread_id: Unique identifier for the conversation thread
            role: Message role ('user' or 'assistant')
            content: Message content
        """
        try:
            if role not in ["user", "assistant"]:
                raise ValueError(f"Invalid role: {role}. Must be 'user' or 'assistant'")
            
            message = {
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat()
            }
            
            key = self._get_key(thread_id)
            
            # Add message to the end of the list
            await self.redis_client.rpush(key, json.dumps(message, ensure_ascii=False))
            
            # Trim to keep only max_messages
            # Keep from -(max_messages) to -1 (last max_messages elements)
            await self.redis_client.ltrim(key, -self.max_messages, -1)
            
            logger.info(f"Added {role} message to thread {thread_id}")
            
        except Exception as e:
            logger.error(f"Failed to add message to history: {str(e)}")
            raise
    
    async def get_history(
        self, 
        thread_id: str,
        limit: Optional[int] = None
    ) -> List[Dict[str, str]]:
        """
        Retrieve chat history for a thread.
        
        Args:
            thread_id: Unique identifier for the conversation thread
            limit: Maximum number of messages to retrieve
            
        Returns:
            List of message dictionaries with 'role', 'content', and 'timestamp' keys
        """
        try:
            key = self._get_key(thread_id)
            
            # Get all messages from Redis list
            messages_json = await self.redis_client.lrange(key, 0, -1)
            
            if not messages_json:
                logger.info(f"No history found for thread {thread_id}")
                return []
            
            # Parse messages
            history = []
            for msg_json in messages_json:
                try:
                    msg = json.loads(msg_json)
                    history.append({
                        "role": msg["role"],
                        "content": msg["content"],
                        "timestamp": msg.get("timestamp", "")
                    })
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse message: {e}")
                    continue
            
            # Apply limit if specified (take last N messages)
            if limit and limit < len(history):
                history = history[-limit:]
            
            logger.info(f"Retrieved {len(history)} messages from thread {thread_id}")
            return history
            
        except Exception as e:
            logger.error(f"Failed to retrieve history: {str(e)}")
            return []
    
    async def clear_history(self, thread_id: str) -> None:
        """
        Clear chat history for a thread.
        
        Args:
            thread_id: Unique identifier for the conversation thread
        """
        try:
            key = self._get_key(thread_id)
            await self.redis_client.delete(key)
            logger.info(f"Cleared history for thread {thread_id}")
            
        except Exception as e:
            logger.error(f"Failed to clear history: {str(e)}")
            raise
    
    async def get_message_count(self, thread_id: str) -> int:
        """
        Get the number of messages in a thread's history.
        
        Args:
            thread_id: Unique identifier for the conversation thread
            
        Returns:
            Number of messages in the history
        """
        try:
            key = self._get_key(thread_id)
            count = await self.redis_client.llen(key)
            return count
        except Exception as e:
            logger.error(f"Failed to get message count: {str(e)}")
            return 0
    
    def format_history_for_prompt(
        self, 
        history: List[Dict[str, str]],
        max_messages: Optional[int] = None
    ) -> str:
        """
        Format chat history for inclusion in LLM prompt.
        
        Args:
            history: List of message dictionaries
            max_messages: Maximum number of recent messages to include
            
        Returns:
            Formatted history string
        """
        if not history:
            return ""
        
        # Take only recent messages if limit specified
        if max_messages:
            history = history[-max_messages:]
        
        formatted_lines = []
        for msg in history:
            role_label = "Пользователь" if msg["role"] == "user" else "Ассистент"
            formatted_lines.append(f"{role_label}: {msg['content']}")
        
        return "\n".join(formatted_lines)


async def save_chat_interaction(
    manager: ChatHistoryManager,
    thread_id: str,
    user_message: str,
    assistant_response: str
) -> None:
    """
    Save a complete user-assistant interaction to history.
    Automatically maintains the message limit.
    
    Args:
        manager: ChatHistoryManager instance
        thread_id: Conversation thread ID
        user_message: User's message
        assistant_response: Assistant's response
    """
    await manager.add_message(thread_id, "user", user_message)
    await manager.add_message(thread_id, "assistant", assistant_response)

