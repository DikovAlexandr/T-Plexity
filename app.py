import logging
import sys
import textwrap
from typing import Optional

from dotenv import load_dotenv

from config import Config
from document_processor import DocumentProcessor
from hybrid_search import HybridSearchEngine
from llm_client import run_llm_query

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


def main(
    messages_path: Optional[str] = None,
    test_query: Optional[str] = None
) -> None:
    """
    Main application entry point.
    
    Args:
        messages_path: Path to JSONL file with Telegram messages (uses config default if None)
        test_query: Query to test search with (uses default if None)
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
        
        # Perform test search
        query = test_query or "инфляция и ключевая ставка"
        logger.info(f"Performing test search: '{query}'")
        
        results = search_engine.search(
            query=query,
            k=Config.DEFAULT_K,
            alpha=Config.DEFAULT_ALPHA
        )
        
        # Display results
        print_search_results(results, query)
        
        # Generate LLM answer
        logger.info(f"Generating LLM answer using top {Config.TOP_N_FOR_LLM} documents...")
        try:
            top_documents = results[:Config.TOP_N_FOR_LLM]
            answer = run_llm_query(
                question=query,
                context_documents=top_documents,
                base_url=Config.LLM_BASE_URL
            )
            
            print("\n" + "=" * 80)
            print("LLM ANSWER:")
            print("=" * 80)
            print(answer)
            print("=" * 80)
        except Exception as e:
            logger.error(f"Failed to generate LLM answer: {e}")
            print(f"\nFailed to generate LLM answer: {e}")
        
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


if __name__ == "__main__":
    # Entry point for command-line execution
    main()

