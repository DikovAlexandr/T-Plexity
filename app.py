import asyncio
import logging
import sys
import textwrap
from typing import Optional

from dotenv import load_dotenv

from config import Config
from document_processor import DocumentProcessor
from hybrid_search import HybridSearchEngine
from llm_client import LLMClient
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


def print_search_results(results: list, query: str) -> None:
    """
    Display search results in a formatted output.
    
    Args:
        results: List of search result dictionaries
        query: The search query that produced these results
    """
    print(f"\nSearch Results for: '{query}'")
    print("=" * 80)
    
    if not results:
        print("No results found.")
        return
    
    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"  Hybrid Score:  {result['hybrid_score']:.3f}")
        print(f"  Vector Score:  {result['vector_score']:.3f}")
        print(f"  BM25 Score:    {result['bm25_score']:.3f}")
        print(f"  Channel:       {result['document'].metadata.get('channel_username', 'N/A')}")
        print(f"  Date:          {result['document'].metadata.get('date', 'N/A')}")
        print(f"  URL:           {result['document'].metadata.get('url', 'N/A')}")
        print(f"  Content Preview:")
        
        # Format content with proper wrapping
        content = result['document'].page_content[:300]
        wrapped = textwrap.fill(content, width=75, initial_indent='    ', 
                               subsequent_indent='    ')
        print(wrapped)
        
        if len(result['document'].page_content) > 300:
            print("    ...")
        
        print("-" * 80)


async def process_query(
    search_engine: HybridSearchEngine,
    llm_client: LLMClient,
    history_manager: ChatHistoryManager,
    query: str,
    thread_id: str,
    logger: logging.Logger
) -> str:
    """
    Process a single query with history context.
    
    Args:
        search_engine: Initialized hybrid search engine
        llm_client: Initialized LLM client
        history_manager: Initialized chat history manager
        query: User's question
        thread_id: Conversation thread ID
        logger: Logger instance
        
    Returns:
        LLM's answer
    """
    # Perform hybrid search
    logger.info(f"Performing search for: '{query}'")
    results = search_engine.search(
        query=query,
        k=Config.DEFAULT_K,
        alpha=Config.DEFAULT_ALPHA
    )
    
    # Display results
    print_search_results(results, query)
    
    # Get top documents for LLM
    top_documents = results[:Config.TOP_N_FOR_LLM]
    
    # Get chat history
    history = await history_manager.get_history(thread_id)
    formatted_history = history_manager.format_history_for_prompt(
        history,
        max_messages=Config.MAX_HISTORY_MESSAGES
    )
    
    # Generate LLM answer with history context
    logger.info(f"Generating LLM answer using top {Config.TOP_N_FOR_LLM} documents...")
    if history:
        logger.info(f"Using context from {len(history)} previous messages")
    
    answer = await llm_client.answer_question(
        question=query,
        context_documents=top_documents,
        chat_history=formatted_history
    )
    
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
        
        # Initialize LLM client
        logger.info("Initializing LLM client...")
        llm_client = LLMClient(Config.LLM_BASE_URL)
        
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
                llm_client=llm_client,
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

