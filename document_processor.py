import json
import logging
import re
from typing import List, Dict, Any

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import Config

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document loading, splitting, and preprocessing."""
    
    def __init__(
        self,
        chunk_size: int = Config.CHUNK_SIZE,
        chunk_overlap: int = Config.CHUNK_OVERLAP,
        separators: List[str] = None
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Maximum size of each text chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting, in priority order
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or Config.SEPARATORS
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators
        )
        logger.info(
            f"Initialized DocumentProcessor with chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )
    
    def load_telegram_messages(self, messages_path: str) -> List[Document]:
        """
        Load Telegram messages from JSONL file.
        
        Args:
            messages_path: Path to the JSONL file with Telegram messages
            
        Returns:
            List of Document objects, one per message
            
        Raises:
            FileNotFoundError: If the JSONL file doesn't exist
            Exception: If loading fails
        """
        try:
            logger.info(f"Loading Telegram messages from: {messages_path}")
            documents = []
            
            with open(messages_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        message = json.loads(line.strip())
                        
                        # Extract text content
                        text = message.get('text', '')
                        if not text:
                            continue
                        
                        # Create metadata
                        metadata = {
                            'message_id': message.get('message_id'),
                            'channel_username': message.get('channel_username'),
                            'channel_id': message.get('channel_id'),
                            'date': message.get('date'),
                            'url': message.get('url'),
                            'has_media': message.get('has_media'),
                            'media_type': message.get('media_type')
                        }
                        
                        # Create Document object
                        doc = Document(page_content=text, metadata=metadata)
                        documents.append(doc)
                        
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse line {line_num}: {e}")
                        continue
            
            logger.info(f"Successfully loaded {len(documents)} messages")
            if documents:
                logger.debug(
                    f"Sample content from first message: "
                    f"{documents[0].page_content[:200]}..."
                )
            
            return documents
        
        except FileNotFoundError:
            logger.error(f"Messages file not found: {messages_path}")
            raise
        except Exception as e:
            logger.error(f"Failed to load messages: {str(e)}")
            raise
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.
        
        Args:
            documents: List of Document objects to split
            
        Returns:
            List of chunked Document objects
        """
        try:
            logger.info(f"Splitting {len(documents)} documents into chunks")
            chunks = self.text_splitter.split_documents(documents)
            
            avg_length = np.mean([len(chunk.page_content) for chunk in chunks])
            logger.info(
                f"Created {len(chunks)} chunks with average length: {avg_length:.0f} characters"
            )
            
            return chunks
        
        except Exception as e:
            logger.error(f"Failed to split documents: {str(e)}")
            raise
    
    def process_messages(self, messages_path: str) -> List[Document]:
        """
        Load Telegram messages without splitting.
        
        Args:
            messages_path: Path to the JSONL file with messages
            
        Returns:
            List of full message Document objects (not chunked)
        """
        messages = self.load_telegram_messages(messages_path)
        logger.info(f"Returning {len(messages)} full messages without chunking")
        return messages
    
    @staticmethod
    def preprocess_text_for_bm25(text: str) -> List[str]:
        """
        Clean and tokenize text for BM25 search.
        
        This function normalizes text by:
        - Converting to lowercase
        - Removing special characters (keeping Cyrillic, Latin, digits)
        - Tokenizing into words
        
        Args:
            text: Input text to preprocess
            
        Returns:
            List of tokens (words)
        """
        # Convert to lowercase and remove special characters
        # Keep Cyrillic (а-яА-ЯёЁ), Latin (a-zA-Z), and digits (0-9)
        text = re.sub(r'[^a-zA-Zа-яА-ЯёЁ0-9\s]', ' ', text.lower())
        
        # Split into tokens and remove empty strings
        tokens = [token for token in text.split() if token.strip()]
        
        return tokens
    
    @staticmethod
    def prepare_bm25_corpus(document_chunks: List[Document]) -> List[List[str]]:
        """
        Prepare document corpus for BM25 indexing.
        
        Args:
            document_chunks: List of Document objects
            
        Returns:
            List of tokenized documents
        """
        logger.info(f"Preparing BM25 corpus from {len(document_chunks)} chunks")
        
        document_texts = [chunk.page_content for chunk in document_chunks]
        tokenized_corpus = [
            DocumentProcessor.preprocess_text_for_bm25(text)
            for text in document_texts
        ]
        
        logger.info("BM25 corpus preparation complete")
        return tokenized_corpus
