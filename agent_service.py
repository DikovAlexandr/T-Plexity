import logging
import os
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent
from config import Config
from hybrid_search import HybridSearchEngine

logger = logging.getLogger(__name__)

class AgentService:
    """Service that manages the LangChain agent with hybrid search integration."""
    
    def __init__(
        self,
        search_engine: HybridSearchEngine,
        api_key: str = None,
        base_url: str = None,
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
        timeout: int = None,
        system_prompt: str = None
    ):
        """
        Initialize the agent service.
        
        Args:
            search_engine: Initialized hybrid search engine
            api_key: API key for LLM provider (uses config if not provided)
            base_url: Base URL for LLM API (uses config if not provided)
            model: Model name to use (uses config if not provided)
            temperature: Temperature for generation (uses config if not provided)
            max_tokens: Maximum tokens for generation (uses config if not provided)
            timeout: Request timeout in seconds (uses config if not provided)
            system_prompt: System prompt for the agent (uses config if not provided)
        """
        self.search_engine = search_engine
        
        # Setup LLM with config defaults
        self.api_key = api_key or Config.AGENT_API_KEY
        self.base_url = base_url or Config.AGENT_BASE_URL
        self.model_name = model or Config.AGENT_MODEL
        self.temperature = temperature if temperature is not None else Config.AGENT_TEMPERATURE
        self.max_tokens = max_tokens or Config.AGENT_MAX_TOKENS
        self.timeout = timeout or Config.AGENT_TIMEOUT
        self.system_prompt = system_prompt or Config.AGENT_SYSTEM_PROMPT
        
        logger.info(f"Initializing AgentService with model: {self.model_name}")
        logger.info(f"API base URL: {self.base_url}")
        
        # Create tools
        self.tools = self._create_tools()
        
        # Initialize model
        self.model = ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout
        )
        
        # Create agent with system prompt
        self.agent = create_agent(
            self.model,
            tools=self.tools,
            system_prompt=self.system_prompt
        )
        
        logger.info("AgentService initialized successfully")
    
    def _create_tools(self) -> List:
        """
        Create tools for the agent.
        
        Returns:
            List of tool functions
        """
        search_engine = self.search_engine
        
        @tool
        def search_knowledge_base(query: str) -> str:
            """Search the knowledge base (Telegram messages) for relevant information.
            
            Use this tool when you need to find specific information from the knowledge base
            to answer the user's question. This performs a hybrid search combining semantic
            similarity and keyword matching.
            
            Args:
                query: The search query to find relevant information
                
            Returns:
                Formatted search results with relevant context
            """
            logger.info(f"Agent calling search_knowledge_base with query: '{query}'")
            
            try:
                # Perform hybrid search
                results = search_engine.search(
                    query=query,
                    k=Config.TOP_N_FOR_LLM,
                    alpha=Config.DEFAULT_ALPHA
                )
                
                if not results:
                    return "No relevant information found in the knowledge base."
                
                # Format results for the agent
                formatted_results = []
                for i, result in enumerate(results, 1):
                    doc = result['document']
                    score = result['hybrid_score']
                    
                    # Extract metadata
                    channel = doc.metadata.get('channel_username', 'Unknown')
                    date = doc.metadata.get('date', 'Unknown')
                    url = doc.metadata.get('url', 'N/A')
                    
                    formatted_result = f"""
Result {i} (relevance: {score:.3f}):
Source: {channel}
Date: {date}
URL: {url}
Content: {doc.page_content}
---"""
                    formatted_results.append(formatted_result)
                
                return "\n".join(formatted_results)
                
            except Exception as e:
                logger.error(f"Error in search_knowledge_base: {e}")
                return f"Error searching knowledge base: {str(e)}"
        
        @tool
        def get_current_date() -> str:
            """Get the current date and time.
            
            Use this tool when you need to know the current date/time to answer
            time-related questions or provide context about "today", "yesterday", etc.
            
            Returns:
                Current date and time as a string
            """
            from datetime import datetime
            now = datetime.now()
            return now.strftime("%Y-%m-%d %H:%M:%S")
        
        return [search_knowledge_base, get_current_date]
    
    def ask(self, question: str, context: Dict[str, Any] = None) -> str:
        """
        Ask the agent a question.
        
        Args:
            question: User's question
            context: Optional context dictionary
            
        Returns:
            Agent's answer
        """
        logger.info(f"Processing question: '{question}'")
        
        try:
            # Prepare context
            ctx = context or {"user_role": "user"}
            
            # Invoke agent
            result = self.agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                context=ctx
            )
            
            # Extract answer from the last AI message
            answer = result['messages'][-1].content
            
            logger.info("Successfully generated answer")
            return answer
            
        except Exception as e:
            logger.error(f"Error processing question: {e}", exc_info=True)
            return f"Sorry, I encountered an error while processing your question: {str(e)}"
    
    async def ask_async(self, question: str, context: Dict[str, Any] = None) -> str:
        """
        Async version of ask method.
        
        Args:
            question: User's question
            context: Optional context dictionary
            
        Returns:
            Agent's answer
        """
        # Can be improved with async agent invocation in the future
        return self.ask(question, context)
