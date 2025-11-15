import asyncio
import logging
import sys
from pathlib import Path
import yaml

from services.shared.http_client import ServiceClient
from services.collector.config import settings
from services.collector.telegram_collector import TelegramCollector


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def load_channels() -> list:
    config_path = Path(settings.channels_config_path)
    
    if not config_path.exists():
        logger.error(f"Channels config not found: {config_path}")
        return []
    
    with open(config_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    channels = []
    for channel_data in data.get('channels', []):
        if channel_data.get('enabled', True):
            channels.append(channel_data['username'])
    
    return channels


async def main():
    logger.info(f"Starting {settings.service_name} v{settings.service_version}")
    
    search_api_client = ServiceClient(settings.search_api_url)
    
    logger.info("Checking Search API availability...")
    max_retries = 30
    for i in range(max_retries):
        if await search_api_client.health_check():
            logger.info("Search API is available")
            break
        else:
            logger.warning(f"Search API not ready, retrying {i+1}/{max_retries}...")
            await asyncio.sleep(2)
    else:
        logger.error("Search API is not available after retries")
        return
    
    collector = TelegramCollector(search_api_client)
    
    try:
        await collector.start()
        
        # Log filtering configuration
        logger.info("=" * 60)
        logger.info("MESSAGE FILTERING CONFIGURATION")
        logger.info("=" * 60)
        logger.info(f"Min message length:  {settings.min_message_length}")
        logger.info(f"Max message length:  {settings.max_message_length}")
        logger.info(f"Filter media-only:    {settings.filter_media_only}")
        logger.info(f"Filter ads:          {settings.filter_ads}")
        logger.info("=" * 60)
        
        channels = load_channels()
        if not channels:
            logger.error("No channels configured")
            return
        
        logger.info(f"Loading {len(channels)} channels...")
        for channel_username in channels:
            await collector.add_channel(channel_username)
        
        if settings.collect_on_startup:
            logger.info("Collecting message history...")
            for channel_username in collector.channels.keys():
                await collector.collect_history(
                    channel_username,
                    settings.history_limit
                )
                await asyncio.sleep(1)
        
        logger.info("Starting real-time monitoring...")
        await collector.start_listening()
        
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        # Exit with error code to prevent infinite restart loop on auth errors
        import sys
        sys.exit(1)
    finally:
        try:
            await collector.stop()
        except:
            pass
        try:
            await search_api_client.close()
        except:
            pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Application stopped")
        sys.exit(0)

