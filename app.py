import asyncio
import logging
import sys
from typing import Optional
from dotenv import load_dotenv
from config import Config
from document_processor import DocumentProcessor
from hybrid_search import HybridSearchEngine
from agent_service import AgentService
from chat_history_manager import ChatHistoryManager

# Load environment variables
load_dotenv()

def setup_logging(log_level: str = Config.LOG_LEVEL) -> None:
    """
    Configure application logging.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=Config.LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('hybrid_search.log')
        ]
    )


async def process_query(
    search_engine: HybridSearchEngine,
    agent_service: AgentService,
    history_manager: ChatHistoryManager,
    query: str,
    thread_id: str,
    logger: logging.Logger
) -> str:
    """
    Process a single query with history context using the agent.
    
    Args:
        search_engine: Initialized hybrid search engine
        agent_service: Initialized agent service
        history_manager: Initialized chat history manager
        query: User's question
        thread_id: Conversation thread ID
        logger: Logger instance
        
    Returns:
        Agent's answer
    """
    logger.info(f"Processing query: '{query}'")
    
    # Get chat history
    history = await history_manager.get_history(thread_id)
    formatted_history = history_manager.format_history_for_prompt(
        history,
        max_messages=Config.MAX_HISTORY_MESSAGES
    )
    
    # Prepare context with chat history
    context = {
        "user_role": "user",
        "thread_id": thread_id
    }
    
    if history:
        logger.info(f"Using context from {len(history)} previous messages")
        # Add history to the question context
        question_with_history = f"""Previous conversation:
{formatted_history}

Current question: {query}"""
    else:
        question_with_history = query
    
    # Ask the agent (it will decide if it needs to search)
    logger.info("Asking agent...")
    answer = await agent_service.ask_async(question_with_history, context)
    
    # Save to history
    await history_manager.add_message(thread_id, "user", query)
    await history_manager.add_message(thread_id, "assistant", answer)
    
    # Get updated history count
    updated_history = await history_manager.get_history(thread_id)
    logger.info(f"History now contains {len(updated_history)} messages")
    
    return answer


async def main_async(
    messages_path: Optional[str] = None,
    test_query: Optional[str] = None,
    thread_id: str = "default_user"
) -> None:
    """
    Main application entry point with chat history support.
    
    Args:
        messages_path: Path to JSONL file with Telegram messages (uses config default if None)
        test_query: Query to test search with (uses default if None)
        thread_id: Conversation thread ID (default: "default_user")
    """
    # Setup
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # Validate configuration
        logger.info("Validating configuration...")
        Config.validate()
        
        # Initialize document processor
        logger.info("Initializing document processor...")
        doc_processor = DocumentProcessor()
        
        # Process messages
        msg_path = messages_path or Config.MESSAGES_PATH
        logger.info(f"Processing messages: {msg_path}")
        messages = doc_processor.process_messages(msg_path)
        
        # Initialize hybrid search engine
        logger.info("Initializing hybrid search engine...")
        search_engine = HybridSearchEngine(messages)
        
        # Initialize agent service with search engine
        logger.info("Initializing agent service...")
        agent_service = AgentService(search_engine)
        
        # Initialize chat history manager
        logger.info("Connecting to Redis for chat history...")
        async with ChatHistoryManager(Config.REDIS_URI, Config.MAX_HISTORY_MESSAGES) as history_manager:
            
            # Process query with history
            query = test_query or "Какие новости в мире инвестиций были позавчера?"
            
            print("\n" + "=" * 80)
            print(f"Thread ID: {thread_id}")
            print("=" * 80 + "\n")
            
            answer = await process_query(
                search_engine=search_engine,
                agent_service=agent_service,
                history_manager=history_manager,
                query=query,
                thread_id=thread_id,
                logger=logger
            )
            
            print("\n" + "=" * 80)
            print("LLM ANSWER:")
            print("=" * 80)
            print(answer)
            print("=" * 80)
        
        logger.info("Application completed successfully")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        print(f"\nError: {e}")
        print("Please ensure the messages file path is correct in your configuration.")
        sys.exit(1)
        
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        print(f"\nConfiguration Error: {e}")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"\nUnexpected Error: {e}")
        print("Check hybrid_search.log for detailed error information.")
        sys.exit(1)


def main(
    messages_path: Optional[str] = None,
    test_query: Optional[str] = None,
    thread_id: str = "default_user"
) -> None:
    """
    Synchronous wrapper for main_async.
    
    Args:
        messages_path: Path to JSONL file with Telegram messages
        test_query: Query to test search with
        thread_id: Conversation thread ID
    """
    asyncio.run(main_async(messages_path, test_query, thread_id))


if __name__ == "__main__":
    main()
