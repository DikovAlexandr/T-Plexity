import logging
import asyncio
import re
from typing import Optional
from datetime import datetime

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message, InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.enums import ParseMode, ChatAction
from aiogram.client.default import DefaultBotProperties

from services.shared.http_client import ServiceClient
from services.telegram_bot.config import settings


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize bot and dispatcher
bot = Bot(token=settings.bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
dp = Dispatcher()

# Search API client
search_client: Optional[ServiceClient] = None


async def initialize_search_client():
    """Initialize search API client"""
    global search_client
    search_client = ServiceClient(settings.search_api_url)
    
    # Check if search API is available
    max_retries = 30
    for i in range(max_retries):
        if await search_client.health_check():
            logger.info("Search API is available")
            return True
        else:
            logger.warning(f"Search API not ready, retrying {i+1}/{max_retries}...")
            await asyncio.sleep(2)
    
    logger.error("Search API is not available after retries")
    return False


async def close_search_client():
    """Close search API client"""
    global search_client
    if search_client:
        await search_client.close()


def convert_markdown_to_html(text: str) -> str:
    """
    Convert Markdown formatting to HTML.
    This handles cases where the LLM might use Markdown despite instructions.
    """
    # Convert **bold** to <b>bold</b>
    text = re.sub(r'\*\*([^\*]+)\*\*', r'<b>\1</b>', text)
    
    # Convert __italic__ or *italic* to <i>italic</i>
    text = re.sub(r'__([^_]+)__', r'<i>\1</i>', text)
    text = re.sub(r'(?<!\*)\*(?!\*)([^\*]+)\*(?!\*)', r'<i>\1</i>', text)
    
    # Convert [text](url) to <a href="url">text</a>
    text = re.sub(r'\[([^\]]+)\]\(([^\)]+)\)', r'<a href="\2">\1</a>', text)
    
    return text


def convert_urls_to_links(text: str) -> str:
    """
    Convert plain URLs to HTML links if they are not already formatted.
    Preserves existing HTML links.
    """
    # Pattern to match URLs that are NOT already in HTML <a> tags or parentheses
    # Exclude URLs in format (https://...)
    url_pattern = r'(?<!href=")(?<!\()(?<![\[])(?<!href=\')(?<!<a )https?://[^\s<>")\]]+(?![\]>])'
    
    def replace_url(match):
        url = match.group(0)
        # Create a shortened display text (show domain + path start)
        display = url.replace('https://', '').replace('http://', '')
        if len(display) > 50:
            display = display[:47] + '...'
        return f'<a href="{url}">{display}</a>'
    
    return re.sub(url_pattern, replace_url, text)


def format_message(message_data: dict, index: int) -> str:
    """Format a single search result message"""
    text = message_data.get('text', '')
    channel = message_data.get('channel_username', '')
    url = message_data.get('url', '')
    date = message_data.get('date', '')
    score = message_data.get('score', 0)
    
    # Format date if it's a string
    if isinstance(date, str):
        try:
            dt = datetime.fromisoformat(date.replace('Z', '+00:00'))
            date_str = dt.strftime('%d.%m.%Y %H:%M')
        except:
            date_str = date
    else:
        date_str = str(date)
    
    # Truncate text if too long
    max_text_length = 300
    if len(text) > max_text_length:
        text = text[:max_text_length] + "..."
    
    # Format message
    result = f"<b>#{index}</b> (релевантность: {score:.2f})\n"
    result += f"{date_str}\n"
    result += f"{channel}\n\n"
    result += f"{text}\n\n"
    result += f"<a href='{url}'>Открыть в Telegram</a>"
    
    return result


@dp.message(CommandStart())
async def cmd_start(message: Message):
    """Handle /start command"""
    welcome_text = (
        "<b>Добро пожаловать в T-Plexity Bot!</b>\n\n"
        "Я помогаю искать информацию в инвестиционных каналах Telegram.\n\n"
        "<b>Как использовать:</b>\n"
        "Просто напишите ваш вопрос или запрос, и я найду релевантные сообщения.\n\n"
        "<b>Примеры запросов:</b>\n"
        "• \"новости про акции Apple\"\n"
        "• \"криптовалюты сегодня\"\n"
        "• \"анализ рынка\"\n\n"
        "Используйте /help для получения дополнительной информации."
    )
    await message.answer(welcome_text)


@dp.message(Command("help"))
async def cmd_help(message: Message):
    """Handle /help command"""
    help_text = (
        "<b>Справка по использованию бота</b>\n\n"
        "<b>Основные команды:</b>\n"
        "/start - Начать работу с ботом\n"
        "/help - Показать эту справку\n"
        "/stats - Показать статистику базы данных\n\n"
        "<b>Поиск:</b>\n"
        "Просто напишите ваш запрос в чат. Бот найдет наиболее релевантные сообщения "
        "из отслеживаемых инвестиционных каналов.\n\n"
        "<b>Ограничения:</b>\n"
        f"Максимум результатов: {settings.max_results}\n"
        "Поиск работает по содержимому сообщений из каналов."
    )
    await message.answer(help_text)


@dp.message(Command("stats"))
async def cmd_stats(message: Message):
    """Handle /stats command"""
    if not search_client:
        await message.answer("Сервис поиска недоступен. Попробуйте позже.")
        return
    
    try:
        stats = await search_client.get("/stats")
        
        total = stats.get('total_messages', 0)
        channels = stats.get('channels', {})
        date_range = stats.get('date_range', [None, None])
        
        stats_text = "<b>Статистика базы данных</b>\n\n"
        stats_text += f"Всего сообщений: <b>{total}</b>\n"
        stats_text += f"Каналов: <b>{len(channels)}</b>\n\n"
        
        if channels:
            stats_text += "<b>По каналам:</b>\n"
            for channel, count in list(channels.items())[:10]:
                stats_text += f"• {channel}: {count}\n"
            if len(channels) > 10:
                stats_text += f"... и еще {len(channels) - 10} каналов\n"
        
        if date_range[0] and date_range[1]:
            stats_text += f"\nПериод: {date_range[0]} - {date_range[1]}"
        
        await message.answer(stats_text)
        
    except Exception as e:
        logger.error(f"Error getting stats: {e}", exc_info=True)
        await message.answer("Ошибка при получении статистики.")


@dp.message(F.text)
async def handle_search(message: Message):
    """Handle search queries"""
    if not search_client:
        await message.answer("Сервис поиска недоступен. Попробуйте позже.")
        return
    
    query = message.text.strip()
    
    if not query:
        await message.answer("Пожалуйста, введите запрос для поиска.")
        return
    
    # Check if LLM answers are enabled
    if settings.enable_llm_answers:
        # Show typing animation (needs to be sent periodically)
        async def keep_typing():
            while True:
                try:
                    await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
                    await asyncio.sleep(5)  # Telegram typing action lasts ~5 seconds
                except asyncio.CancelledError:
                    break
                except Exception:
                    break
        
        typing_task = asyncio.create_task(keep_typing())
        
        try:
            # Generate answer using LLM with session_id (user_id for Telegram)
            session_id = f"telegram_{message.from_user.id}"
            answer_response = await search_client.post(
                "/answer",
                json_data={
                    "question": query,
                    "k": settings.max_results,
                    "session_id": session_id
                }
            )
            
            # Cancel typing animation
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass
            
            answer = answer_response.get('answer', '')
            context_docs = answer_response.get('context_documents', 0)
            search_time = answer_response.get('search_time_ms', 0)
            gen_time = answer_response.get('generation_time_ms', 0)
            
            if answer:
                # Convert milliseconds to seconds
                search_sec = search_time / 1000
                gen_sec = gen_time / 1000
                
                # Convert Markdown to HTML if model used it
                formatted_answer = convert_markdown_to_html(answer)
                
                # Convert any remaining plain URLs to HTML links
                formatted_answer = convert_urls_to_links(formatted_answer)
                
                answer_text = f"<b>Ответ на ваш вопрос:</b>\n\n"
                answer_text += f"{formatted_answer}\n\n"
                answer_text += f"<i>Использовано документов: {context_docs}</i>\n"
                answer_text += f"<i>Поиск: {search_sec:.2f}с, Генерация: {gen_sec:.2f}с</i>"
                
                await message.answer(answer_text, disable_web_page_preview=True)
            else:
                await message.answer("Не удалось сгенерировать ответ. Попробуйте позже.")
        
        except Exception as e:
            logger.error(f"Answer generation error: {e}", exc_info=True)
            # Cancel typing animation
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass
            # Fallback to regular search
            await message.answer("Ищу информацию...")
            await handle_search_results(message, query, None)
    else:
        # Regular search mode
        searching_msg = await message.answer("Ищу информацию...")
        await handle_search_results(message, query, searching_msg)


async def handle_search_results(message: Message, query: str, status_msg: Message):
    """Handle search results display"""
    try:
        # Perform search
        search_response = await search_client.post(
            "/search",
            json_data={
                "query": query,
                "k": settings.max_results
            }
        )
        
        results = search_response.get('results', [])
        
        if not results:
            await status_msg.edit_text(
                f"По запросу <b>\"{query}\"</b> ничего не найдено.\n\n"
                "Попробуйте изменить формулировку запроса."
            )
            return
        
        # Format and send results
        results_text = f"<b>Результаты поиска:</b> \"{query}\"\n\n"
        results_text += f"Найдено: {len(results)} результатов\n\n"
        results_text += "─" * 30 + "\n\n"
        
        # Send first result in the same message
        if results:
            first_result = results[0]
            results_text += format_message(first_result['message'], 1)
            
            # If there are more results, add inline keyboard
            if len(results) > 1:
                keyboard = InlineKeyboardMarkup(inline_keyboard=[[
                    InlineKeyboardButton(
                        text=f"Показать еще ({len(results) - 1})",
                        callback_data=f"show_more:{query}"
                    )
                ]])
                await status_msg.edit_text(results_text, reply_markup=keyboard, disable_web_page_preview=not settings.enable_preview)
            else:
                await status_msg.edit_text(results_text, disable_web_page_preview=not settings.enable_preview)
        else:
            await status_msg.edit_text(results_text, disable_web_page_preview=not settings.enable_preview)
    
    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        await status_msg.edit_text(
            f"Ошибка при выполнении поиска.\n\n"
            f"Попробуйте позже или измените запрос."
        )


@dp.callback_query(F.data.startswith("show_more:"))
async def handle_show_more(callback_query):
    """Handle 'show more' button"""
    query = callback_query.data.split(":", 1)[1]
    
    if not search_client:
        await callback_query.answer("Сервис недоступен", show_alert=True)
        return
    
    try:
        # Perform search again
        search_response = await search_client.post(
            "/search",
            json_data={
                "query": query,
                "k": settings.max_results
            }
        )
        
        results = search_response.get('results', [])
        
        if len(results) <= 1:
            await callback_query.answer("Больше результатов нет", show_alert=True)
            return
        
        # Format all results
        results_text = f"<b>Все результаты:</b> \"{query}\"\n\n"
        results_text += "─" * 30 + "\n\n"
        
        for idx, result in enumerate(results, 1):
            results_text += format_message(result['message'], idx)
            results_text += "\n\n" + "─" * 30 + "\n\n"
        
        await callback_query.message.edit_text(
            results_text,
            disable_web_page_preview=not settings.enable_preview
        )
        await callback_query.answer()
    
    except Exception as e:
        logger.error(f"Error showing more results: {e}", exc_info=True)
        await callback_query.answer("Ошибка при загрузке результатов", show_alert=True)


async def main():
    """Main function to start the bot"""
    logger.info(f"Starting {settings.service_name} v{settings.service_version}")
    
    # Initialize search API client
    if not await initialize_search_client():
        logger.error("Failed to connect to search API. Exiting.")
        return
    
    try:
        # Start polling
        logger.info("Bot is starting...")
        await dp.start_polling(bot)
    except Exception as e:
        logger.error(f"Bot error: {e}", exc_info=True)
    finally:
        await close_search_client()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")

