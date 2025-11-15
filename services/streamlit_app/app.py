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
    """Search messages using the Search API"""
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
    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        return None


def format_result(result: Dict[str, Any], index: int) -> str:
    """Format a search result for display"""
    message = result.get('message', {})
    score = result.get('score', 0)
    
    channel = message.get('channel_username', 'N/A')
    text = message.get('text', '')
    url = message.get('url', '')
    date = message.get('date', '')
    
    # Format date
    try:
        if isinstance(date, str):
            date_obj = datetime.fromisoformat(date.replace('Z', '+00:00'))
            date_str = date_obj.strftime('%d.%m.%Y %H:%M')
        else:
            date_str = str(date)
    except:
        date_str = str(date)
    
    result_text = f"### {index}. 📢 {channel}\n\n"
    result_text += f"**Релевантность:** {score:.2f} | **Дата:** {date_str}\n\n"
    result_text += f"{text}\n\n"
    if url:
        result_text += f"[🔗 Открыть в Telegram]({url})\n\n"
    result_text += "---\n\n"
    
    return result_text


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
    .main { display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 80vh; }
    .stTextInput > div > div > input { text-align: center; font-size: 18px; }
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

# Search mode selection
if settings.enable_llm_answers:
    col_mode1, col_mode2 = st.columns(2)
    search_mode = st.session_state.get('search_mode', 'search')
    
    with col_mode1:
        if st.button("🔍 Поиск", use_container_width=True, type="primary" if search_mode == "search" else "secondary"):
            st.session_state.search_mode = "search"
            st.rerun()
    with col_mode2:
        if st.button("🤖 Сгенерировать ответ", use_container_width=True, type="primary" if search_mode == "answer" else "secondary"):
            st.session_state.search_mode = "answer"
            st.rerun()
    
    search_mode = st.session_state.get('search_mode', 'search')
    search_button = True
else:
    # Search button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        search_button = st.button("🔍 Поиск", type="primary", use_container_width=True)
    search_mode = "search"

# Perform search or generate answer
if query and search_button:
    if settings.enable_llm_answers and search_mode == "answer":
        # Generate answer using LLM
        with st.spinner("🤖 Генерирую ответ на основе найденных документов..."):
            try:
                with httpx.Client(timeout=300.0) as client:
                    response = client.post(
                        f"{settings.search_api_url}/answer",
                        json={
                            "question": query.strip(),
                            "k": settings.max_results
                        }
                    )
                    response.raise_for_status()
                    answer_data = response.json()
                    
                    answer = answer_data.get('answer', '')
                    context_docs = answer_data.get('context_documents', 0)
                    search_time = answer_data.get('search_time_ms', 0)
                    gen_time = answer_data.get('generation_time_ms', 0)
                    
                    if answer:
                        st.success("✅ Ответ сгенерирован")
                        st.markdown("---")
                        st.markdown(f"### 💬 Ответ на ваш вопрос")
                        st.markdown(answer)
                        st.markdown("---")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Документов использовано", context_docs)
                        with col2:
                            st.metric("Время поиска", f"{search_time:.0f}мс")
                        with col3:
                            st.metric("Время генерации", f"{gen_time:.0f}мс")
                    else:
                        st.error("❌ Не удалось сгенерировать ответ. Попробуйте позже.")
            except Exception as e:
                logger.error(f"Answer generation error: {e}", exc_info=True)
                st.error("❌ Ошибка при генерации ответа. Попробуйте позже.")
    
    else:
        # Regular search mode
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
