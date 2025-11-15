import asyncio
import logging
import re
from typing import List, Optional
from datetime import datetime
from pathlib import Path

from telethon import TelegramClient, events
from telethon.errors import FloodWaitError, SessionPasswordNeededError
from telethon.tl.types import Channel, Message

from services.shared.models import TelegramMessage
from services.shared.http_client import ServiceClient
from services.collector.config import settings


logger = logging.getLogger(__name__)


class MessageFilter:
    """Filter messages to remove ads and media-only content"""
    
    AD_KEYWORDS = [
        'промокод', 'скидка', 'акция', 'купон',
        'discount', 'promo', 'партнерская ссылка', 'affiliate', 'sponsored',
        'получи скидку', 'переходи по ссылке', 'жми на ссылку',
        'при регистрации', 'bonus', 'бонус', 'cashback', 'кэшбэк',
        'зарегистрируйтесь по ссылке', 'регистрация по ссылке',
    ]
    
    AD_END_PATTERNS = [
        r'реклама[\.\s:,]',
        r'#реклама',
        r'инн[\s:]*\d{10,12}',
        r'erid[\s:]*[\w\d]+',
        r'о рекламодател',
        r'общество с ограниченной ответственностью',
        r'ооо\s+["\«\']',
        r'ип\s+[а-яё]+\s+[а-яё]\.?\s*[а-яё]?\.?',
        r'огрн[\s:]*\d{13,15}',
        r'рекламодател',
        r'\bооо\b.*инн',
        r'\bип\b.*инн',
    ]
    
    SPAM_PATTERNS = [
        r'👉.*👈',
        r'‼️.*‼️',
        r'🔥{3,}',
        r'💰{3,}',
        r'жми.*ссылк',
        r'переходи.*по.*ссылк',
        r'регистрир.*по.*ссылк',
        r'подпис.*на.*канал',
        r'\[media only',
        r'\[caption:\s*\]',
    ]
    
    EXACT_SKIP_TEXTS = [
        '[Media only - no caption]',
        '[Media only]',
        '[Caption: ]',
    ]
    
    def __init__(
        self,
        min_text_length: int = 50,
        max_text_length: int = 10000,
        filter_media_only: bool = True,
        filter_ads: bool = True
    ):
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.filter_media_only = filter_media_only
        self.filter_ads = filter_ads
        
        self.stats = {
            'filtered_media_only': 0,
            'filtered_ads': 0,
            'filtered_too_short': 0,
            'filtered_too_long': 0,
        }
    
    def has_ad_disclaimer(self, text: str) -> bool:
        """Check if text ends with advertisement disclaimer"""
        if not text or len(text) < 50:
            return False
        
        last_300_chars = text[-300:].lower()
        
        for pattern in self.AD_END_PATTERNS:
            if re.search(pattern, last_300_chars, re.IGNORECASE | re.DOTALL):
                return True
        
        if 'реклам' in last_300_chars and 'инн' in last_300_chars:
            return True
        
        if 'реклам' in last_300_chars and 'erid' in last_300_chars:
            return True
        
        if re.search(r'(ооо|ип)\s+.*инн.*\d{10}', last_300_chars, re.IGNORECASE):
            return True
        
        return False
    
    def is_advertisement(self, text: str) -> bool:
        """Check if message is advertisement"""
        if not text:
            return False
        
        if self.has_ad_disclaimer(text):
            return True
        
        text_lower = text.lower()
        
        last_100 = text[-100:].lower() if len(text) > 100 else text_lower
        if 'реклам' in last_100:
            return True
        
        for keyword in self.AD_KEYWORDS:
            if keyword in text_lower:
                return True
        
        for pattern in self.SPAM_PATTERNS:
            if re.search(pattern, text_lower):
                return True
        
        if text.count('http') > 3:
            return True
        
        emoji_count = len(re.findall(r'[👉👈‼️🔥💰🎁🎉]', text))
        if emoji_count > 10:
            return True
        
        return False
    
    def is_media_only(self, text: str, has_media: bool) -> bool:
        """Check if message is media-only without meaningful text"""
        if not text:
            return True
        
        for skip_text in self.EXACT_SKIP_TEXTS:
            if text == skip_text:
                return True
        
        if text.lower().startswith('[media only'):
            return True
        
        if text.startswith('[Caption:'):
            caption_text = text.replace('[Caption:', '').replace(']', '').strip()
            if len(caption_text) < 30:
                return True
        
        if has_media and len(text) < 20:
            return True
        
        words = text.split()
        if len(words) < 5 and has_media:
            return True
        
        return False
    
    def should_keep(self, text: str, has_media: bool) -> tuple[bool, Optional[str]]:
        """
        Determine if message should be kept.
        
        Returns:
            (should_keep, reason) tuple
            reason is None if message should be kept, otherwise reason for filtering
        """
        if not text:
            if self.filter_media_only:
                return False, 'media_only'
            return True, None
        
        text_length = len(text)
        
        if text_length < self.min_text_length:
            return False, 'too_short'
        
        if text_length > self.max_text_length:
            return False, 'too_long'
        
        if self.filter_media_only and self.is_media_only(text, has_media):
            return False, 'media_only'
        
        if self.filter_ads and self.is_advertisement(text):
            return False, 'ads'
        
        return True, None
    
    def get_stats(self) -> dict:
        """Get filtering statistics"""
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset filtering statistics"""
        self.stats = {
            'filtered_media_only': 0,
            'filtered_ads': 0,
            'filtered_too_short': 0,
            'filtered_too_long': 0,
        }


class TelegramCollector:
    def __init__(self, search_api_client: ServiceClient):
        # Determine session path
        session_dir = Path("/app/sessions") if Path("/app/sessions").exists() else Path(".")
        session_dir.mkdir(parents=True, exist_ok=True)
        session_path = str(session_dir / settings.session_name)
        
        self.client = TelegramClient(
            session_path,
            settings.telegram_api_id,
            settings.telegram_api_hash
        )
        self.search_api_client = search_api_client
        
        # Initialize message filter
        self.message_filter = MessageFilter(
            min_text_length=settings.min_message_length,
            max_text_length=settings.max_message_length,
            filter_media_only=settings.filter_media_only,
            filter_ads=settings.filter_ads
        )
        
        self.channels: dict = {}
        self.message_buffer: List[TelegramMessage] = []
        self.last_flush = datetime.now()
        self._is_running = False
    
    def _get_session_path(self) -> Path:
        """Get full path to session file"""
        # In Docker, sessions are stored in /app/sessions
        # Locally, they're in current directory
        session_dir = Path("/app/sessions") if Path("/app/sessions").exists() else Path(".")
        return session_dir / f"{settings.session_name}.session"
    
    def _is_session_valid(self) -> bool:
        """Check if session file exists and is valid"""
        session_path = self._get_session_path()
        return session_path.exists() and session_path.stat().st_size > 0
    
    async def start(self):
        """Start Telegram client with proper error handling and interactive code input"""
        try:
            # Check if session exists
            if self._is_session_valid():
                logger.info("Found existing session, attempting to connect...")
                await self.client.connect()
                
                # Check if we're already authorized
                if await self.client.is_user_authorized():
                    logger.info("Session is valid, already authorized")
                    me = await self.client.get_me()
                    logger.info(f"Logged in as: {me.first_name} (@{me.username})")
                    return
                else:
                    logger.warning("Session exists but not authorized, will request new auth")
            else:
                logger.info("No existing session found, will create new one")
            
            # Need to authenticate
            logger.info("=" * 60)
            logger.info("TELEGRAM AUTHENTICATION REQUIRED")
            logger.info("=" * 60)
            logger.info(f"Phone number: {settings.telegram_phone}")
            logger.info("")
            logger.info("A verification code will be sent to your Telegram account.")
            logger.info("Please check your Telegram app for the code.")
            logger.info("")
            
            # Start authentication - Telethon will prompt for code
            # We use a custom callback to make it more user-friendly
            def code_callback():
                print("\n" + "=" * 60)
                print("ENTER VERIFICATION CODE")
                print("=" * 60)
                code = input("Please enter the code you received in Telegram: ").strip()
                print("")
                return code
            
            def password_callback():
                print("\n" + "=" * 60)
                print("TWO-FACTOR AUTHENTICATION")
                print("=" * 60)
                password = input("Please enter your 2FA password: ").strip()
                print("")
                return password
            
            logger.info("Requesting verification code from Telegram...")
            await self.client.start(
                phone=settings.telegram_phone,
                code_callback=code_callback,
                password=password_callback
            )
            
            logger.info("=" * 60)
            logger.info("SUCCESSFULLY AUTHENTICATED")
            logger.info("=" * 60)
            me = await self.client.get_me()
            logger.info(f"Logged in as: {me.first_name} (@{me.username})")
            logger.info("Session saved. You won't need to enter code again.")
            logger.info("=" * 60)
            
        except FloodWaitError as e:
            wait_seconds = e.seconds
            wait_minutes = wait_seconds / 60
            logger.error("=" * 60)
            logger.error("FLOOD WAIT ERROR")
            logger.error("=" * 60)
            logger.error(
                f"Telegram requires waiting {wait_seconds} seconds "
                f"({wait_minutes:.1f} minutes) before next authentication attempt."
            )
            logger.error("This happens when too many login attempts are made in a short time.")
            logger.error("")
            logger.error("Solutions:")
            logger.error("1. Wait for the specified time before restarting")
            logger.error("2. If you have a valid session file, ensure it's mounted correctly")
            logger.error("3. Use an existing session file from a previous successful login")
            logger.error("4. Consider using bot token instead of user account for production")
            logger.error("=" * 60)
            raise
            
        except SessionPasswordNeededError:
            logger.error("=" * 60)
            logger.error("2FA PASSWORD REQUIRED")
            logger.error("=" * 60)
            logger.error("Two-factor authentication is enabled.")
            logger.error("The password should be entered automatically via callback.")
            logger.error("If you see this error, 2FA password callback failed.")
            logger.error("=" * 60)
            raise
            
        except Exception as e:
            logger.error(f"Failed to start Telegram client: {e}")
            raise
    
    async def stop(self):
        self._is_running = False
        
        if self.message_buffer:
            await self._flush_buffer()
        
        # Log final filtering statistics
        self.log_filter_stats()
        
        await self.client.disconnect()
        logger.info("Telegram client disconnected")
    
    async def add_channel(self, username: str):
        try:
            entity = await self.client.get_entity(username)
            
            if not isinstance(entity, Channel):
                logger.warning(f"{username} is not a channel")
                return False
            
            self.channels[username] = entity
            logger.info(f"Added channel: {username} ({entity.title})")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add channel {username}: {e}")
            return False
    
    def _process_message(
        self,
        message: Message,
        channel_username: str
    ) -> Optional[TelegramMessage]:
        if not message or not message.id:
            return None
        
        text = self._extract_text(message)
        has_media = message.media is not None
        
        # Apply filtering logic
        should_keep, filter_reason = self.message_filter.should_keep(text, has_media)
        
        if not should_keep:
            # Update statistics
            if filter_reason in ['media_only', 'ads', 'too_short', 'too_long']:
                stats_key = f'filtered_{filter_reason}'
                if stats_key in self.message_filter.stats:
                    self.message_filter.stats[stats_key] += 1
            
            logger.debug(
                f"Filtered message from {channel_username}: {filter_reason} "
                f"(text length: {len(text) if text else 0})"
            )
            return None
        
        # Handle empty text (should not happen after filtering, but keep for safety)
        if not text:
            if settings.skip_empty_messages:
                return None
            text = "[Media only - no caption]"
        
        channel_id = message.peer_id.channel_id if hasattr(message.peer_id, 'channel_id') else 0
        
        return TelegramMessage(
            message_id=message.id,
            channel_username=channel_username,
            channel_id=channel_id,
            text=text,
            date=message.date,
            url=f"https://t.me/{channel_username.lstrip('@')}/{message.id}",
            has_media=has_media,
            media_type=self._get_media_type(message)
        )
    
    def _extract_text(self, message: Message) -> str:
        parts = []
        
        if message.message:
            parts.append(message.message)
        
        if message.media and hasattr(message.media, 'caption') and message.media.caption:
            parts.append(f"[Caption: {message.media.caption}]")
        
        return ' '.join(parts).strip()
    
    def _get_media_type(self, message: Message) -> Optional[str]:
        from telethon.tl.types import (
            MessageMediaPhoto,
            MessageMediaDocument,
            MessageMediaWebPage,
            MessageMediaPoll
        )
        
        if not message.media:
            return None
        
        if isinstance(message.media, MessageMediaPhoto):
            return 'photo'
        elif isinstance(message.media, MessageMediaDocument):
            if message.media.document.mime_type.startswith('video'):
                return 'video'
            elif message.media.document.mime_type.startswith('audio'):
                return 'audio'
            return 'document'
        elif isinstance(message.media, MessageMediaWebPage):
            return 'webpage'
        elif isinstance(message.media, MessageMediaPoll):
            return 'poll'
        else:
            return 'other'
    
    async def collect_history(self, channel_username: str, limit: int):
        if channel_username not in self.channels:
            logger.error(f"Channel {channel_username} not added")
            return 0
        
        entity = self.channels[channel_username]
        collected = 0
        
        logger.info(f"Collecting last {limit} messages from {channel_username}...")
        
        try:
            async for message in self.client.iter_messages(entity, limit=limit):
                msg_data = self._process_message(message, channel_username)
                
                if msg_data:
                    self.message_buffer.append(msg_data)
                    collected += 1
                    
                    if len(self.message_buffer) >= settings.batch_size:
                        await self._flush_buffer()
            
            if self.message_buffer:
                await self._flush_buffer()
            
            # Log filtering statistics
            self.log_filter_stats()
            
            logger.info(f"Collected {collected} messages from {channel_username}")
            return collected
            
        except Exception as e:
            logger.error(f"Error collecting from {channel_username}: {e}")
            return collected
    
    async def _flush_buffer(self):
        if not self.message_buffer:
            return
        
        try:
            messages_dict = [msg.to_dict() for msg in self.message_buffer]
            
            response = await self.search_api_client.post(
                "/ingest",
                json_data={
                    "messages": messages_dict,
                    "generate_embeddings": True
                }
            )
            
            logger.info(
                f"Flushed {len(self.message_buffer)} messages, "
                f"added {response['added']}"
            )
            
            self.message_buffer.clear()
            self.last_flush = datetime.now()
            
        except Exception as e:
            logger.error(f"Failed to flush buffer: {e}")
    
    def get_filter_stats(self) -> dict:
        """Get message filtering statistics"""
        return self.message_filter.get_stats()
    
    def log_filter_stats(self):
        """Log filtering statistics"""
        stats = self.message_filter.get_stats()
        total_filtered = sum(stats.values())
        
        if total_filtered > 0:
            logger.info(
                f"Message filtering stats: "
                f"media-only={stats['filtered_media_only']}, "
                f"ads={stats['filtered_ads']}, "
                f"too-short={stats['filtered_too_short']}, "
                f"too-long={stats['filtered_too_long']}, "
                f"total-filtered={total_filtered}"
            )
    
    async def _check_flush_timeout(self):
        last_stats_log = datetime.now()
        stats_log_interval = 300  # Log stats every 5 minutes
        
        while self._is_running:
            now = datetime.now()
            elapsed = (now - self.last_flush).total_seconds()
            
            if elapsed >= settings.batch_timeout_seconds and self.message_buffer:
                logger.info("Flush timeout reached, flushing buffer")
                await self._flush_buffer()
            
            # Periodically log filtering statistics
            if (now - last_stats_log).total_seconds() >= stats_log_interval:
                self.log_filter_stats()
                last_stats_log = now
            
            await asyncio.sleep(10)
    
    async def start_listening(self):
        if not self.channels:
            logger.error("No channels added")
            return
        
        channel_ids = [entity.id for entity in self.channels.values()]
        
        logger.info(f"Starting to listen to {len(channel_ids)} channels")
        
        @self.client.on(events.NewMessage(chats=channel_ids))
        async def handler(event):
            channel_username = self._get_channel_username(event.chat_id)
            if not channel_username:
                return
            
            msg_data = self._process_message(event.message, channel_username)
            
            if msg_data:
                logger.info(f"New message from {channel_username}: {msg_data.text[:50]}...")
                self.message_buffer.append(msg_data)
                
                if len(self.message_buffer) >= settings.batch_size:
                    await self._flush_buffer()
        
        self._is_running = True
        
        flush_task = asyncio.create_task(self._check_flush_timeout())
        
        try:
            while self._is_running:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            logger.info("Received interrupt signal")
        finally:
            flush_task.cancel()
            await self.stop()
    
    def _get_channel_username(self, chat_id: int) -> Optional[str]:
        for username, entity in self.channels.items():
            if entity.id == chat_id:
                return username
        return None

