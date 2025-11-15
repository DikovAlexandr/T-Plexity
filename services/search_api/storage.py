import logging
import pickle
import json
from pathlib import Path
from typing import List, Optional
from datetime import datetime
from collections import defaultdict

import faiss
import numpy as np

from services.shared.models import TelegramMessage
from services.search_api.config import settings


logger = logging.getLogger(__name__)


class MessageStorage:
    def __init__(self, storage_path: str):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        self.messages: List[TelegramMessage] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.message_map: dict = {}
        
        self._load()
    
    def _load(self) -> None:
        messages_file = self.storage_path / "messages.pkl"
        embeddings_file = self.storage_path / "embeddings.npy"
        index_file = self.storage_path / "faiss.index"
        
        if messages_file.exists():
            try:
                with open(messages_file, 'rb') as f:
                    self.messages = pickle.load(f)
                
                self._rebuild_map()
                logger.info(f"Loaded {len(self.messages)} messages")
            except Exception as e:
                logger.error(f"Error loading messages: {e}")
        
        if embeddings_file.exists() and index_file.exists():
            try:
                self.embeddings = np.load(embeddings_file)
                self.index = faiss.read_index(str(index_file))
                logger.info(f"Loaded {self.embeddings.shape[0]} embeddings")
            except Exception as e:
                logger.error(f"Error loading embeddings: {e}")
    
    def _rebuild_map(self) -> None:
        self.message_map = {}
        for idx, msg in enumerate(self.messages):
            key = f"{msg.channel_username}_{msg.message_id}"
            self.message_map[key] = idx
    
    def save(self) -> None:
        try:
            messages_file = self.storage_path / "messages.pkl"
            with open(messages_file, 'wb') as f:
                pickle.dump(self.messages, f)
            
            if self.embeddings is not None:
                embeddings_file = self.storage_path / "embeddings.npy"
                np.save(embeddings_file, self.embeddings)
            
            if self.index is not None:
                index_file = self.storage_path / "faiss.index"
                faiss.write_index(self.index, str(index_file))
            
            logger.info(f"Saved {len(self.messages)} messages")
        except Exception as e:
            logger.error(f"Error saving storage: {e}")
    
    def add_messages(
        self,
        messages: List[TelegramMessage],
        embeddings: Optional[List[List[float]]] = None
    ) -> tuple[int, List[TelegramMessage], dict]:
        """
        Add messages to storage.
        
        Returns:
            (added_count, new_messages, stats) tuple
            - added_count: number of new messages added
            - new_messages: list of actually new messages (for embedding generation)
            - stats: dictionary with filtering statistics
        """
        added = 0
        new_messages = []
        stats = {
            'duplicates': 0,
            'similar_filtered': 0,
            'similar_messages': []
        }
        
        for idx, message in enumerate(messages):
            key = f"{message.channel_username}_{message.message_id}"
            
            # Check for exact duplicates
            if key in self.message_map:
                stats['duplicates'] += 1
                continue  # Skip duplicates (safety check)
            
            # Check for similar messages if similarity filter is enabled
            if settings.similarity_filter_enabled and embeddings and idx < len(embeddings):
                message_embedding = embeddings[idx]
                is_similar, similar_msg, similarity = self.is_similar_to_existing(
                    message_embedding,
                    message.channel_username
                )
                
                if is_similar and similar_msg:
                    stats['similar_filtered'] += 1
                    stats['similar_messages'].append({
                        'message': f"{message.channel_username}/{message.message_id}",
                        'similar_to': f"{similar_msg.channel_username}/{similar_msg.message_id}",
                        'similarity': round(similarity, 3),
                        'text_preview': message.text[:100] if message.text else ""
                    })
                    logger.debug(
                        f"Filtered similar message from {message.channel_username} "
                        f"(similarity: {similarity:.3f} with {similar_msg.channel_username}/{similar_msg.message_id})"
                    )
                    continue
            
            # Message passed all checks, add it
            self.messages.append(message)
            self.message_map[key] = len(self.messages) - 1
            new_messages.append(message)
            added += 1
        
        # Use embeddings for new messages (embeddings list should match new_messages)
        if embeddings and added > 0:
            if len(embeddings) != added:
                logger.warning(
                    f"Embedding count mismatch: {len(embeddings)} embeddings for {added} new messages. "
                    f"Using first {min(len(embeddings), added)} embeddings."
                )
                embeddings = embeddings[:added]
            
            new_embeddings = np.array(embeddings, dtype=np.float32)
            
            dimension = new_embeddings.shape[1]
            
            # Check dimension compatibility if index already exists
            if self.index is not None:
                existing_dim = self.index.d
                if existing_dim != dimension:
                    logger.error(
                        f"Embedding dimension mismatch: existing index has {existing_dim}D, "
                        f"new embeddings have {dimension}D. "
                        f"This usually happens when changing embedding models. "
                        f"Please clear the FAISS index and rebuild it."
                    )
                    raise ValueError(
                        f"Dimension mismatch: index has {existing_dim}D, got {dimension}D. "
                        f"Clear storage and rebuild index when changing models."
                    )
            
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                # Verify dimension matches existing embeddings
                if self.embeddings.shape[1] != dimension:
                    logger.error(
                        f"Embedding dimension mismatch: existing embeddings have {self.embeddings.shape[1]}D, "
                        f"new embeddings have {dimension}D"
                    )
                    raise ValueError(
                        f"Dimension mismatch: existing {self.embeddings.shape[1]}D, got {dimension}D"
                    )
                self.embeddings = np.vstack([self.embeddings, new_embeddings])
            
            if self.index is None:
                self.index = faiss.IndexFlatIP(dimension)
                logger.info(f"Created FAISS index with dimension {dimension}")
            
            faiss.normalize_L2(new_embeddings)
            self.index.add(new_embeddings)
        
        total_filtered = stats['duplicates'] + stats['similar_filtered']
        logger.info(
            f"Added {added} new messages "
            f"(skipped {stats['duplicates']} exact duplicates, "
            f"{stats['similar_filtered']} similar messages)"
        )
        return added, new_messages, stats
    
    def vector_search(
        self,
        query_embedding: List[float],
        k: int = 10
    ) -> List[tuple[TelegramMessage, float]]:
        if self.index is None or not self.messages:
            return []
        
        query_vec = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vec)
        
        k = min(k, len(self.messages))
        distances, indices = self.index.search(query_vec, k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.messages):
                results.append((self.messages[idx], float(distance)))
        
        return results
    
    def find_similar_messages(
        self,
        message_embedding: List[float],
        exclude_channel: Optional[str] = None,
        max_results: int = 5
    ) -> List[tuple[TelegramMessage, float]]:
        """
        Find similar messages using vector similarity.
        
        Args:
            message_embedding: Embedding vector of the message to check
            exclude_channel: Channel to exclude from results (optional)
            max_results: Maximum number of similar messages to return
            
        Returns:
            List of (message, similarity_score) tuples, sorted by similarity (highest first)
        """
        if self.index is None or not self.messages or not message_embedding:
            return []
        
        query_vec = np.array([message_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vec)
        
        # Search in FAISS index
        # Get more results than needed to filter by channel and threshold
        search_k = min(max_results * 3, len(self.messages), settings.similarity_check_limit)
        distances, indices = self.index.search(query_vec, search_k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx >= len(self.messages):
                continue
            
            message = self.messages[idx]
            similarity = float(distance)  # Cosine similarity (already normalized)
            
            # Filter by similarity threshold
            if similarity < settings.similarity_threshold:
                continue
            
            # Optionally exclude messages from the same channel
            if exclude_channel and message.channel_username == exclude_channel:
                continue
            
            results.append((message, similarity))
            
            if len(results) >= max_results:
                break
        
        # Sort by similarity (highest first)
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results
    
    def is_similar_to_existing(
        self,
        message_embedding: List[float],
        message_channel: str
    ) -> tuple[bool, Optional[TelegramMessage], Optional[float]]:
        """
        Check if a message is similar to any existing message.
        
        Args:
            message_embedding: Embedding vector of the message to check
            message_channel: Channel username of the message
            
        Returns:
            (is_similar, similar_message, similarity_score) tuple
        """
        if not settings.similarity_filter_enabled:
            return False, None, None
        
        # Need existing index to check similarity
        if self.index is None or len(self.messages) == 0:
            return False, None, None
        
        similar = self.find_similar_messages(
            message_embedding,
            exclude_channel=message_channel,  # Don't compare with same channel
            max_results=1
        )
        
        if similar:
            similar_msg, similarity = similar[0]
            return True, similar_msg, similarity
        
        return False, None, None
    
    def remove_old_messages(self, cutoff_date: datetime) -> int:
        """
        Remove messages older than cutoff_date (simple deletion mode).
        
        Args:
            cutoff_date: Messages older than this date will be removed
            
        Returns:
            Number of messages removed
        """
        if not self.messages:
            return 0
        
        original_count = len(self.messages)
        cutoff_date = cutoff_date.replace(tzinfo=None)
        
        # Find indices of messages to remove
        indices_to_remove = []
        for idx, msg in enumerate(self.messages):
            msg_date = msg.date.replace(tzinfo=None) if msg.date.tzinfo else msg.date
            if msg_date < cutoff_date:
                indices_to_remove.append(idx)
        
        if not indices_to_remove:
            return 0
        
        # Remove in reverse order to maintain indices
        indices_to_remove.sort(reverse=True)
        
        # Remove from messages list
        for idx in indices_to_remove:
            del self.messages[idx]
        
        # Rebuild map and remove from embeddings/index
        self._rebuild_map()
        
        if self.embeddings is not None and len(indices_to_remove) > 0:
            # Remove embeddings (in reverse order)
            indices_to_remove.sort(reverse=True)
            mask = np.ones(len(self.embeddings), dtype=bool)
            for idx in indices_to_remove:
                if idx < len(mask):
                    mask[idx] = False
            
            self.embeddings = self.embeddings[mask]
            
            # Rebuild FAISS index
            if self.index is not None and len(self.embeddings) > 0:
                dimension = self.embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dimension)
                normalized = self.embeddings.copy()
                faiss.normalize_L2(normalized)
                self.index.add(normalized)
                logger.info(f"Rebuilt FAISS index after cleanup")
            elif len(self.embeddings) == 0:
                self.index = None
                self.embeddings = None
        
        removed = original_count - len(self.messages)
        logger.info(f"Removed {removed} old messages (cutoff: {cutoff_date})")
        
        return removed
    
    def archive_old_messages(
        self,
        cutoff_date: datetime,
        archive_path: Optional[Path] = None
    ) -> dict:
        """
        Archive old messages by summarizing and saving to archive (advanced mode).
        
        This mode:
        1. Groups old messages by channel and date
        2. Creates summaries (can be extended with LLM)
        3. Saves to archive file
        4. Removes from active storage
        
        Args:
            cutoff_date: Messages older than this date will be archived
            archive_path: Path to save archive (default: storage_path/archive)
            
        Returns:
            Dictionary with archive statistics
        """
        if not self.messages:
            return {'archived': 0, 'archived_by_channel': {}}
        
        if archive_path is None:
            archive_path = self.storage_path / "archive"
        archive_path.mkdir(parents=True, exist_ok=True)
        
        cutoff_date = cutoff_date.replace(tzinfo=None)
        
        # Group old messages by channel
        old_messages_by_channel = defaultdict(list)
        indices_to_remove = []
        
        for idx, msg in enumerate(self.messages):
            msg_date = msg.date.replace(tzinfo=None) if msg.date.tzinfo else msg.date
            if msg_date < cutoff_date:
                old_messages_by_channel[msg.channel_username].append((idx, msg))
                indices_to_remove.append(idx)
        
        if not indices_to_remove:
            return {'archived': 0, 'archived_by_channel': {}}
        
        # Save archive by channel
        archived_count = 0
        archived_by_channel = {}
        
        for channel, messages_data in old_messages_by_channel.items():
            messages = [msg for _, msg in messages_data]
            archived_count += len(messages)
            archived_by_channel[channel] = len(messages)
            
            # Save to JSONL archive file
            archive_file = archive_path / f"{channel}_{cutoff_date.strftime('%Y%m%d')}.jsonl"
            with open(archive_file, 'w', encoding='utf-8') as f:
                for msg in messages:
                    f.write(json.dumps(msg.to_dict(), ensure_ascii=False, default=str) + '\n')
            
            logger.debug(f"Archived {len(messages)} messages from {channel}")
        
        # Remove archived messages from active storage
        indices_to_remove.sort(reverse=True)
        for idx in indices_to_remove:
            del self.messages[idx]
        
        self._rebuild_map()
        
        # Remove from embeddings/index
        if self.embeddings is not None and len(indices_to_remove) > 0:
            mask = np.ones(len(self.embeddings), dtype=bool)
            for idx in indices_to_remove:
                if idx < len(mask):
                    mask[idx] = False
            
            self.embeddings = self.embeddings[mask]
            
            if self.index is not None and len(self.embeddings) > 0:
                dimension = self.embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dimension)
                normalized = self.embeddings.copy()
                faiss.normalize_L2(normalized)
                self.index.add(normalized)
            elif len(self.embeddings) == 0:
                self.index = None
                self.embeddings = None
        
        logger.info(
            f"Archived {archived_count} old messages from {len(archived_by_channel)} channels "
            f"(cutoff: {cutoff_date})"
        )
        
        return {
            'archived': archived_count,
            'archived_by_channel': archived_by_channel,
            'archive_path': str(archive_path)
        }
    
    def get_stats(self) -> dict:
        channel_counts = defaultdict(int)
        media_count = 0
        dates = []
        
        for msg in self.messages:
            channel_counts[msg.channel_username] += 1
            if msg.has_media:
                media_count += 1
            dates.append(msg.date)
        
        return {
            'total_messages': len(self.messages),
            'channels': dict(channel_counts),
            'media_count': media_count,
            'date_range': [min(dates), max(dates)] if dates else [None, None],
            'has_embeddings': self.embeddings is not None,
            'embedding_count': len(self.embeddings) if self.embeddings is not None else 0
        }

