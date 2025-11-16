import streamlit as st
import httpx
import logging
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any
from PIL import Image
import os

from services.streamlit_app.config import settings


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Helper functions
def get_image_path(filename: str) -> str:
    """Get absolute path to image file"""
    return os.path.join(os.path.dirname(__file__), filename)


def answer_question(question: str, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Generate answer using LLM with optional session_id for chat history"""
    try:
        with httpx.Client(timeout=300.0) as client:
            json_data = {
                "question": question.strip(),
                "k": settings.max_results
            }
            if session_id:
                json_data["session_id"] = session_id
            
            response = client.post(
                f"{settings.search_api_url}/answer",
                json=json_data
            )
            response.raise_for_status()
            return response.json()
    except Exception as e:
        logger.error(f"Answer generation error: {e}", exc_info=True)
        return None


# Page configuration
st.set_page_config(
    page_title="Инвестиционный аналитик",
    page_icon="📈",
    layout="wide"
)

# Upper banner - star logo
col1s, col2s, col3s = st.columns([1, 0.25, 1])
with col2s:
    try:
        star_path = get_image_path("star.png")
        if os.path.exists(star_path):
            st.image(star_path, use_column_width=True)
    except Exception as e:
        logger.warning(f"Could not load star.png: {e}")

def html_to_markdown(html_text: str) -> str:
    """
    Convert HTML to Markdown for better Streamlit rendering.
    Handles common HTML tags used in LLM responses.
    """
    import re
    
    # Replace <b> and <strong> with **
    text = re.sub(r'<b>(.*?)</b>', r'**\1**', html_text, flags=re.DOTALL)
    text = re.sub(r'<strong>(.*?)</strong>', r'**\1**', text, flags=re.DOTALL)
    
    # Replace <i> and <em> with *
    text = re.sub(r'<i>(.*?)</i>', r'*\1*', text, flags=re.DOTALL)
    text = re.sub(r'<em>(.*?)</em>', r'*\1*', text, flags=re.DOTALL)
    
    # Replace <a href="url">text</a> with [text](url)
    text = re.sub(r'<a\s+href=["\']([^"\']+)["\']>([^<]+)</a>', r'[\2](\1)', text)
    
    # Replace <br> and <br/> with newlines
    text = re.sub(r'<br\s*/?>', '\n', text, flags=re.IGNORECASE)
    
    # Replace <p> tags with newlines
    text = re.sub(r'<p>(.*?)</p>', r'\1\n\n', text, flags=re.DOTALL)
    
    # Remove any remaining HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Clean up multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()

# Styles for banner and cards
st.markdown(
    """
<style>
/* Скрываем боковую панель */
section[data-testid="stSidebar"] {
    display: none !important;
}

/* Увеличиваем размер текста в чате */
[data-testid="stChatMessageContent"] {
    font-size: 1.2rem !important;
    line-height: 1.8 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}

[data-testid="stChatMessageContent"] p {
    font-size: 1.2rem !important;
    margin-bottom: 1em !important;
    word-wrap: break-word !important;
    white-space: normal !important;
}

/* Улучшаем отображение HTML тегов */
[data-testid="stChatMessageContent"] b,
[data-testid="stChatMessageContent"] strong {
    font-weight: 700 !important;
    font-size: 1.25rem !important;
}

[data-testid="stChatMessageContent"] i,
[data-testid="stChatMessageContent"] em {
    font-style: italic !important;
    opacity: 0.9;
}

[data-testid="stChatMessageContent"] a {
    color: #667eea !important;
    text-decoration: none !important;
    font-size: 1.2rem !important;
}

[data-testid="stChatMessageContent"] a:hover {
    text-decoration: underline !important;
}

/* Улучшаем отображение списков */
[data-testid="stChatMessageContent"] ul,
[data-testid="stChatMessageContent"] ol {
    font-size: 1.2rem !important;
    line-height: 1.8 !important;
    margin: 1em 0 !important;
    padding-left: 2em !important;
}

[data-testid="stChatMessageContent"] li {
    margin-bottom: 0.5em !important;
}

.header-banner {
    background: linear-gradient(135deg, #667eea 0%, #667eea 100%);
    padding: 30px;
    border-radius: 16px;
    color: white;
    text-align: center;
    margin-bottom: 30px;
}
.header-title {
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
}
.header-subtitle {
    font-size: 1.2rem;
    opacity: 0.9;
    margin: 0;
}
.button-card {
    width: 100%;
    background-color: #f8f9fa;
    color: #111;
    border: 1px solid #e5e7eb;
    padding: 16px;
    border-radius: 12px;
    font-size: 16px;
    text-align: left;
    transition: 0.2s;
    cursor: pointer;
    margin: 8px 0;
}
.button-card:hover {
    background-color: #eef2ff;
    border-color: #c7d2fe;
    transform: translateY(-2px);
}
.shadow-box {
    box-shadow: 5px 5px 10px rgba(0,0,0,0.1);
    padding: 20px;
    border: 1px solid #e5e7eb;
    background-color: white;
    border-radius: 12px;
}

/* Стили для кнопок популярных вопросов */
button[data-testid^=stButton-btn_] {
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.45);
    transition: box-shadow 0.2s ease, transform 0.2s ease;
}
button[data-testid^=stButton-btn_]:hover {
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.45);
    transform: translateY(-2px);
}

/* СКРЫВАЕМ ИКОНКИ В ЧАТЕ */
[data-testid=stChatAvatarIconUser],
[data-testid=stChatAvatarIconAssistant] {
    display: none !important;
}

/* Скрываем кнопку Deploy */
.stAppDeployButton {
    visibility: hidden;
}
</style>
""",
    unsafe_allow_html=True,
)

# Banner at the top
st.markdown(
    """
<div class="header-banner">
    <div class="header-title">
        Инвестиционный аналитик
    </div>
    <div class="header-subtitle">
        Задавайте вопросы о рынках и получайте ответы на основе проверенных Telegram-каналов
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "clicked_question" not in st.session_state:
    st.session_state.clicked_question = None

# Show chat history
for message in st.session_state.messages:
    role = message["role"]
    try:
        if role == "user":
            avatar = Image.open(get_image_path('user_icon.png'))
        else:
            avatar = Image.open(get_image_path('bot_icon.png'))
    except:
        avatar = None
    
    with st.chat_message(role, avatar=avatar):
        st.markdown(message["content"], unsafe_allow_html=True)

# Examples of popular questions
popular_questions = [
    "Какие последние новости по акциям NVIDIA?",
    "Что объявила ФРС по процентным ставкам?",
    "Как ведет себя биткоин на этой неделе?",
    "Что аналитики говорят о акциях компании Microsoft?",
    "Какие акции купить?",
    "Стоит ли инвестировать в облигации?",
]

# Section of popular questions (show only if there are no messages)
if len(st.session_state.messages) == 0 and st.session_state.clicked_question is None:
    with st.container():
        st.markdown("### Популярные вопросы")
        cols = st.columns(3, gap="large")

        for i, question in enumerate(popular_questions):
            with cols[i % 3]:
                if st.button(question, key=f"btn_{i}", use_container_width=True):
                    st.session_state.clicked_question = question
                    st.rerun()

# Processing clicked question
if st.session_state.clicked_question:
    question = st.session_state.clicked_question
    # Add to history
    st.session_state.messages.append({"role": "user", "content": question})

    # Show user message
    try:
        user_avatar = Image.open(get_image_path('user_icon.png'))
    except:
        user_avatar = None
    
    with st.chat_message("user", avatar=user_avatar):
        st.markdown(question)

    # Get answer from API
    try:
        bot_avatar = Image.open(get_image_path('bot_icon.png'))
    except:
        bot_avatar = None
        
    with st.chat_message("assistant", avatar=bot_avatar):
        with st.spinner("Генерирую ответ..."):
            answer_data = answer_question(question, session_id=st.session_state.session_id)
            
            if answer_data:
                answer = answer_data.get('answer', '')
                context_docs = answer_data.get('context_documents', 0)
                search_time = answer_data.get('search_time_ms', 0)
                gen_time = answer_data.get('generation_time_ms', 0)
                
                if answer:
                    # Convert time to seconds
                    search_sec = search_time / 1000
                    gen_sec = gen_time / 1000
                    
                    markdown_answer = html_to_markdown(answer)
                    st.markdown(markdown_answer)
                    st.caption(f"Использовано документов: {context_docs} | Поиск: {search_sec:.2f}с, Генерация: {gen_sec:.2f}с")
                    
                    # Add to history
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    error_msg = "Не удалось сгенерировать ответ. Попробуйте позже."
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg}
                    )
            else:
                error_msg = "Не удалось подключиться к серверу."
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )

    # Reset clicked question
    st.session_state.clicked_question = None

# Main chat input
st.markdown("---")
user_input = st.chat_input("Спросите о рынках, акциях или последних новостях...")

if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    try:
        user_avatar = Image.open(get_image_path('user_icon.png'))
    except:
        user_avatar = None
    
    with st.chat_message("user", avatar=user_avatar):
        st.markdown(user_input)

    # Get answer from API
    try:
        bot_avatar = Image.open(get_image_path('bot_icon.png'))
    except:
        bot_avatar = None
        
    with st.chat_message("assistant", avatar=bot_avatar):
        with st.spinner("Генерирую ответ..."):
            answer_data = answer_question(user_input, session_id=st.session_state.session_id)
            
            if answer_data:
                answer = answer_data.get('answer', '')
                context_docs = answer_data.get('context_documents', 0)
                search_time = answer_data.get('search_time_ms', 0)
                gen_time = answer_data.get('generation_time_ms', 0)
                
                if answer:
                    # Convert time to seconds
                    search_sec = search_time / 1000
                    gen_sec = gen_time / 1000
                    
                    markdown_answer = html_to_markdown(answer)
                    st.markdown(markdown_answer)
                    st.caption(f"Использовано документов: {context_docs} | Поиск: {search_sec:.2f}с, Генерация: {gen_sec:.2f}с")
                    
                    # Add to history
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    error_msg = "Не удалось сгенерировать ответ. Попробуйте позже."
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg}
                    )
            else:
                error_msg = "Не удалось подключиться к серверу."
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )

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
