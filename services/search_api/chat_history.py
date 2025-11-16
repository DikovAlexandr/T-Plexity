"""
Chat history management using Redis via LangChain.
Supports graceful degradation if Redis is unavailable.
"""

import logging
from typing import List, Dict, Optional, Any

logger = logging.getLogger(__name__)

try:
    from langchain_community.chat_message_histories import RedisChatMessageHistory
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    logger.warning("langchain-community not installed. Chat history will be disabled.")

from services.search_api.config import settings


class ChatHistoryManager:
    """
    Manages chat history using Redis via LangChain.
    Provides graceful degradation if Redis is unavailable.
    """
    
    def __init__(
        self,
        redis_url: Optional[str] = None,
        ttl: Optional[int] = None,
        max_history_messages: int = 10
    ):
        """
        Initialize chat history manager.
        
        Args:
            redis_url: Redis connection URL (redis://host:port/db)
            ttl: Time to live for messages in seconds (None = no expiration)
            max_history_messages: Maximum number of messages to keep in history
        """
        self.redis_url = (
            redis_url or 
            getattr(settings, 'redis_url', None) or
            'redis://localhost:6379/0'
        )
        self.ttl = ttl or getattr(settings, 'redis_ttl', None)
        self.max_history_messages = max_history_messages
        self.enabled = False
        
        # Check if LangChain is available
        if not LANGCHAIN_AVAILABLE:
            logger.warning("LangChain not available. Chat history disabled.")
            return
        
        # Test Redis connection (non-blocking)
        try:
            # Try to create a test history instance to verify connection
            test_history = RedisChatMessageHistory(
                session_id="__test__",
                url=self.redis_url,
                ttl=self.ttl
            )
            # Verify connection works
            try:
                test_messages = test_history.messages  # This should work even if empty
                self.enabled = True
                logger.info(
                    f"Chat history manager initialized with Redis: {self.redis_url}, "
                    f"TTL: {self.ttl}s" if self.ttl else f"TTL: unlimited"
                )
            except Exception as verify_error:
                logger.warning(f"Redis connection test failed: {verify_error}")
                self.enabled = False
        except Exception as e:
            logger.warning(
                f"Redis not available. Chat history disabled. "
                f"Error: {str(e)}. "
                f"Conversations will work without history."
            )
            self.enabled = False
    
    def get_history(self, session_id: str) -> Optional[RedisChatMessageHistory]:
        """
        Get or create chat history for a session.
        
        Args:
            session_id: Unique session identifier (e.g., Telegram user_id or Streamlit session_id)
            
        Returns:
            RedisChatMessageHistory instance or None if Redis unavailable
        """
        if not self.enabled or not LANGCHAIN_AVAILABLE:
            logger.debug(f"History disabled or LangChain unavailable for session {session_id}")
            return None
        
        try:
            history = RedisChatMessageHistory(
                session_id=session_id,
                url=self.redis_url,
                ttl=self.ttl
            )
            # Try to read messages to verify connection (this is safe even if empty)
            try:
                messages = history.messages
                logger.debug(f"Successfully connected to Redis for session {session_id}, found {len(messages)} messages")
            except Exception as read_error:
                logger.warning(f"Failed to read messages from Redis for session {session_id}: {read_error}")
                # Still return history object, might work on write
                return history
            
            return history
        except Exception as e:
            logger.error(f"Redis not available for session {session_id}: {e}", exc_info=True)
            # Don't disable globally, might be temporary issue
            return None
    
    def format_history_for_prompt(
        self,
        history: Optional[RedisChatMessageHistory],
        max_messages: Optional[int] = None
    ) -> str:
        """
        Format chat history for inclusion in LLM prompt.
        
        Args:
            history: RedisChatMessageHistory instance or None
            max_messages: Maximum number of recent messages to include
            
        Returns:
            Formatted history string, empty if no history
        """
        if not history:
            logger.debug("History object is None, returning empty string")
            return ""
        
        try:
            messages = history.messages
            logger.debug(f"Retrieved {len(messages)} messages from history")
            
            if not messages:
                logger.debug("History is empty, returning empty string")
                return ""
            
            # Take only recent messages if limit specified
            if max_messages and len(messages) > max_messages:
                messages = messages[-max_messages:]
                logger.debug(f"Limited to {max_messages} most recent messages")
            
            formatted_lines = []
            for msg in messages:
                if isinstance(msg, HumanMessage):
                    formatted_lines.append(f"Пользователь: {msg.content}")
                elif isinstance(msg, AIMessage):
                    formatted_lines.append(f"Ассистент: {msg.content}")
                else:
                    logger.warning(f"Unknown message type: {type(msg)}")
            
            result = "\n".join(formatted_lines)
            logger.debug(f"Formatted history: {len(formatted_lines)} messages, {len(result)} chars")
            return result
        
        except Exception as e:
            logger.error(f"Failed to format history: {e}", exc_info=True)
            return ""
    
    def add_user_message(
        self,
        history: Optional[RedisChatMessageHistory],
        message: str
    ) -> None:
        """Add user message to history."""
        if history:
            try:
                history.add_user_message(message)
            except Exception as e:
                logger.warning(f"Failed to add user message to history: {e}")
    
    def add_ai_message(
        self,
        history: Optional[RedisChatMessageHistory],
        message: str
    ) -> None:
        """Add AI message to history."""
        if history:
            try:
                history.add_ai_message(message)
            except Exception as e:
                logger.warning(f"Failed to add AI message to history: {e}")
    
    def clear_history(self, session_id: str) -> bool:
        """
        Clear chat history for a session.
        
        Returns:
            True if cleared successfully, False otherwise
        """
        if not self.enabled:
            return False
        
        try:
            history = self.get_history(session_id)
            if history:
                history.clear()
                logger.info(f"Cleared history for session {session_id}")
                return True
        except Exception as e:
            logger.error(f"Failed to clear history for session {session_id}: {e}")
        
        return False


# Global instance
_chat_history_manager: Optional[ChatHistoryManager] = None


def get_chat_history_manager() -> ChatHistoryManager:
    """Get or create global chat history manager instance."""
    global _chat_history_manager
    if _chat_history_manager is None:
        _chat_history_manager = ChatHistoryManager()
    return _chat_history_manager
