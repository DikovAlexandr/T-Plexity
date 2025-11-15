import streamlit as st
import httpx
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

from services.streamlit_app.config import settings


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def search_messages(query: str) -> Optional[Dict[str, Any]]:
    """Perform search using Search API"""
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{settings.search_api_url}/search",
                json={
                    "query": query,
                    "k": settings.max_results
                }
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as e:
        logger.error(f"Search API error: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return None


def format_date(date_str: str) -> str:
    """Format ISO date string to readable format"""
    try:
        dt = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        return dt.strftime('%d.%m.%Y %H:%M')
    except:
        return date_str


def format_result(result: Dict[str, Any], index: int) -> str:
    """Format a single search result"""
    message = result.get('message', {})
    score = result.get('score', 0)
    
    text = message.get('text', '')
    channel = message.get('channel_username', '')
    url = message.get('url', '')
    date = message.get('date', '')
    
    # Format date
    date_str = format_date(date) if isinstance(date, str) else str(date)
    
    # Truncate text if too long
    max_text_length = 500
    if len(text) > max_text_length:
        text = text[:max_text_length] + "..."
    
    # Format result
    formatted = f"### #{index} (Релевантность: {score:.2f})\n\n"
    formatted += f"**📅 {date_str}** | **📢 {channel}**\n\n"
    formatted += f"{text}\n\n"
    formatted += f"[🔗 Открыть в Telegram]({url})\n\n"
    formatted += "---\n\n"
    
    return formatted


# Page configuration
st.set_page_config(
    page_title=settings.page_title,
    page_icon=settings.page_icon,
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for centering
st.markdown("""
    <style>
    .main {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 80vh;
    }
    .stTextInput > div > div > input {
        text-align: center;
        font-size: 18px;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("🔍 T-Plexity Search")
st.markdown("---")

# Search input - centered
query = st.text_input(
    "Введите запрос для поиска",
    placeholder="Например: новости про акции Apple",
    label_visibility="collapsed"
)

# Search button
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    search_button = st.button("🔍 Поиск", type="primary", use_container_width=True)

# Perform search
if search_button and query:
    with st.spinner("🔍 Ищу информацию..."):
        results = search_messages(query.strip())
        
        if results is None:
            st.error("❌ Ошибка при выполнении поиска. Попробуйте позже.")
        elif not results.get('results'):
            st.info(f"❌ По запросу **\"{query}\"** ничего не найдено.\n\nПопробуйте изменить формулировку запроса.")
        else:
            search_results = results.get('results', [])
            total_found = results.get('total_found', len(search_results))
            search_time = results.get('search_time_ms', 0)
            
            # Show search info
            st.success(f"✅ Найдено результатов: {total_found} (время поиска: {search_time:.0f}мс)")
            st.markdown("---")
            
            # Display results
            for idx, result in enumerate(search_results, 1):
                st.markdown(format_result(result, idx))
            
            # Show "no more results" if all results displayed
            if len(search_results) >= total_found:
                st.info("📄 Все результаты отображены")
            elif len(search_results) < total_found:
                st.info(f"📄 Показано {len(search_results)} из {total_found} результатов")

# Sidebar with stats
with st.sidebar:
    st.header("ℹ️ Информация")
    
    # Try to get stats
    try:
        with httpx.Client(timeout=10.0) as client:
            stats_response = client.get(f"{settings.search_api_url}/stats")
            if stats_response.status_code == 200:
                stats = stats_response.json()
                
                st.metric("Всего сообщений", stats.get('total_messages', 0))
                st.metric("Каналов", len(stats.get('channels', {})))
                
                date_range = stats.get('date_range', [None, None])
                if date_range[0] and date_range[1]:
                    st.caption(f"Период: {date_range[0][:10]} - {date_range[1][:10]}")
    except:
        st.caption("Статистика недоступна")
    
    st.markdown("---")
    st.caption("T-Plexity Search v" + settings.service_version)

