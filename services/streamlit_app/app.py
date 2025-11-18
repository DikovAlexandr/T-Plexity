import streamlit as st
import streamlit.components.v1 as components
import httpx
import logging
import uuid
import json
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


def st_star_rating(label: str, max_value: int = 5, default_value: int = 0, key=None):
    """
    Beautiful interactive star rating component with HTML/CSS.
    Returns the selected rating (1-5) or default_value if not selected.
    """
    if key is None:
        key = f"star_rating_{label.replace(' ', '_')}"
    
    css_code = """
    <style>
        .star-rating {
            display: flex;
            flex-direction: row-reverse;
            justify-content: center;
            font-size: 2.5em;
            unicode-bidi: bidi-override;
            color: #ddd;
            position: relative;
            cursor: pointer;
            padding: 10px 0;
            margin: 0;
        }
        .star-rating input {
            display: none;
        }
        .star-rating label {
            transition: color 0.2s ease-in-out, transform 0.2s ease;
            padding: 0 5px;
        }
        .star-rating label:hover,
        .star-rating label:hover ~ label,
        .star-rating input:checked ~ label {
            color: #ffc107;
        }
        .star-rating label:hover {
            transform: scale(1.2);
        }
    </style>
    """
    
    stars_html = "".join(
        f"""
        <input type="radio" id="{key}_star{i}" name="{key}_rating" value="{i}" 
               {'checked' if i == default_value else ''}
               onclick="Streamlit.setComponentValue(this.value)">
        <label for="{key}_star{i}" title="{i} звезд">★</label>
        """
        for i in range(max_value, 0, -1)
    )
    
    html_code = f"""
    {css_code}
    <div class="star-rating">{stars_html}</div>
    """
    
    selected_value_from_js = components.html(html_code, height=80)
    
    try:
        final_value = int(selected_value_from_js) if selected_value_from_js else default_value
    except (ValueError, TypeError):
        final_value = default_value
    
    return final_value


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


def show_thinking_animation_html(status_text: str = "Подготавливаю запрос") -> str:
    """Generate HTML with CSS-animated thinking dots and status text"""
    return f"""
    <div style="font-size: 1.2rem; color: #666; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
        <div style="margin-bottom: 8px;">
            Думаю<span class="dots"><span>.</span><span>.</span><span>.</span></span>
        </div>
        <div style="font-size: 0.95rem; color: #999; font-style: italic;">
            {status_text}
        </div>
    </div>
    <style>
        .dots {{
            display: inline-block;
        }}
        .dots span {{
            animation: blink 1.4s infinite;
            animation-fill-mode: both;
        }}
        .dots span:nth-child(2) {{
            animation-delay: 0.2s;
        }}
        .dots span:nth-child(3) {{
            animation-delay: 0.4s;
        }}
        @keyframes blink {{
            0%, 20% {{
                opacity: 0;
            }}
            40% {{
                opacity: 1;
            }}
            100% {{
                opacity: 0;
            }}
        }}
    </style>
    """


def answer_question_stream(question: str, session_id: Optional[str] = None, placeholder=None):
    """Stream answer using LLM with optional session_id for chat history
    
    Yields only text chunks as strings.
    If placeholder is provided, shows thinking animation before first chunk.
    """
    try:
        json_data = {
            "question": question.strip(),
            "k": settings.max_results
        }
        if session_id:
            json_data["session_id"] = session_id
        
        # Show initial thinking animation with CSS
        if placeholder:
            placeholder.markdown(show_thinking_animation_html("Ищу информацию в базе знаний"), unsafe_allow_html=True)
        
        with httpx.Client(timeout=300.0) as client:
            with client.stream(
                "POST",
                f"{settings.search_api_url}/answer/stream",
                json=json_data,
                headers={"Accept": "text/event-stream"}
            ) as response:
                response.raise_for_status()
                
                # Read streaming response line by line
                first_chunk_received = False
                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        try:
                            data = json.loads(line[6:])  # Remove "data: " prefix
                            event_type = data.get("type")
                            
                            if event_type == "search_complete":
                                # Update status to show we're generating answer
                                if placeholder and not first_chunk_received:
                                    docs_count = data.get("context_documents", 0)
                                    placeholder.markdown(
                                        show_thinking_animation_html(f"Анализирую {docs_count} документов и формулирую ответ"),
                                        unsafe_allow_html=True
                                    )
                            elif event_type == "chunk":
                                chunk = data.get("content", "")
                                if chunk:
                                    first_chunk_received = True
                                    yield chunk
                            elif event_type == "error":
                                error_msg = data.get("message", "Произошла ошибка")
                                yield f"\n\n{error_msg}"
                                return
                        except json.JSONDecodeError:
                            continue
    except Exception as e:
        logger.error(f"Streaming error: {e}", exc_info=True)
        yield f"\n\nОшибка подключения к серверу: {str(e)}"


def generate_related_questions(question: str, answer: str) -> List[str]:
    """
    Generate related questions asynchronously by calling the dedicated API endpoint.
    Returns list of related questions or empty list on error.
    """
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                f"{settings.search_api_url}/generate_related_questions",
                json={
                    "question": question,
                    "answer": answer,
                    "num_questions": 3
                }
            )
            response.raise_for_status()
            data = response.json()
            questions = data.get("questions", [])
            logger.info(f"Generated {len(questions)} related questions")
            return questions
    except Exception as e:
        logger.error(f"Error generating related questions: {e}", exc_info=True)
        return []

# Page configuration
st.set_page_config(
    page_title="Инвестиционный аналитик",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Upper banner - star logo
col1s, col2s, col3s = st.columns([1, 0.25, 1])
with col2s:
    try:
        star_path = get_image_path("star.png")
        if os.path.exists(star_path):
            # st.image(star_path, use_column_width=True)
            import base64

            def image_to_base64(image_path):
                with open(image_path, "rb") as img_file:
                    return base64.b64encode(img_file.read()).decode()

            star_base64 = image_to_base64(star_path)
            st.markdown(
                f"""
                <div style="display: flex; justify-content: center;">
                    <img src="data:image/png;base64,{star_base64}" 
                        style="border-radius: 20px; width: 100%; max-width: 200px;">
                </div>
                """,
                unsafe_allow_html=True,
            )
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
if "last_related_questions" not in st.session_state:
    st.session_state.last_related_questions = []
if "message_ratings" not in st.session_state:
    st.session_state.message_ratings = {}  # Store ratings by message index

# Show chat history
for idx, message in enumerate(st.session_state.messages):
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
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # Stream the answer with controlled updates
            chunk_buffer = ""
            first_chunk = True
            
            for chunk in answer_question_stream(question, session_id=st.session_state.session_id, placeholder=message_placeholder if first_chunk else None):
                # Stop animation on first real chunk
                if first_chunk and chunk:
                    first_chunk = False
                
                chunk_buffer += chunk
                
                # Update UI every few words to avoid SessionInfo errors
                if len(chunk_buffer) > 100:  # Update every ~100 characters
                    full_response += chunk_buffer
                    chunk_buffer = ""
                    # Convert HTML to markdown for display
                    markdown_response = html_to_markdown(full_response)
                    message_placeholder.markdown(markdown_response)
            
            # Add remaining buffer
            if chunk_buffer:
                full_response += chunk_buffer
            
            # Final update
            if full_response:
                final_markdown = html_to_markdown(full_response)
                message_placeholder.markdown(final_markdown)
                
                # Add to history
                st.session_state.messages.append(
                    {"role": "assistant", "content": full_response}
                )
                
                # Generate related questions asynchronously after answer is complete
                logger.info("Starting related questions generation...")
                related_questions = generate_related_questions(question, full_response)
                st.session_state.last_related_questions = related_questions
                logger.info(f"Stored {len(related_questions)} related questions in session state")
            else:
                error_msg = "Не удалось сгенерировать ответ. Попробуйте позже."
                message_placeholder.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
                st.session_state.last_related_questions = []
        except Exception as e:
            error_msg = f"Ошибка при генерации ответа: {str(e)}"
            message_placeholder.error(error_msg)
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
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # Stream the answer with controlled updates
            chunk_buffer = ""
            first_chunk = True
            
            for chunk in answer_question_stream(user_input, session_id=st.session_state.session_id, placeholder=message_placeholder if first_chunk else None):
                # Stop animation on first real chunk
                if first_chunk and chunk:
                    first_chunk = False
                
                chunk_buffer += chunk
                
                # Update UI every few words to avoid SessionInfo errors
                if len(chunk_buffer) > 100:  # Update every ~100 characters
                    full_response += chunk_buffer
                    chunk_buffer = ""
                    # Convert HTML to markdown for display
                    markdown_response = html_to_markdown(full_response)
                    message_placeholder.markdown(markdown_response)
            
            # Add remaining buffer
            if chunk_buffer:
                full_response += chunk_buffer
            
            # Final update
            if full_response:
                final_markdown = html_to_markdown(full_response)
                message_placeholder.markdown(final_markdown)
                
                # Add to history
                st.session_state.messages.append(
                    {"role": "assistant", "content": full_response}
                )
                
                # Generate related questions asynchronously after answer is complete
                logger.info("Starting related questions generation...")
                related_questions = generate_related_questions(user_input, full_response)
                st.session_state.last_related_questions = related_questions
                logger.info(f"Stored {len(related_questions)} related questions in session state")
            else:
                error_msg = "Не удалось сгенерировать ответ. Попробуйте позже."
                message_placeholder.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
                st.session_state.last_related_questions = []
        except httpx.ConnectError:
            error_msg = "❌ Не удалось подключиться к серверу. Убедитесь, что бекенд запущен на localhost:8000"
            message_placeholder.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg}
            )
        except httpx.TimeoutException:
            error_msg = "Превышено время ожидания ответа от сервера."
            message_placeholder.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg}
            )
        except Exception as e:
            error_msg = f"Произошла ошибка: {str(e)}"
            message_placeholder.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg}
            )

# Rating for the last generated answer (before related questions)
if len(st.session_state.messages) > 0:
    last_msg_idx = len(st.session_state.messages) - 1
    last_msg = st.session_state.messages[last_msg_idx]
    
    # Show rating for the last assistant message if not yet rated
    if last_msg["role"] == "assistant" and last_msg_idx not in st.session_state.message_ratings:
        # Initialize rating in session state if not exists
        rating_key = f"temp_rating_{last_msg_idx}"
        prev_rating_key = f"prev_rating_{last_msg_idx}"
        submitted_key = f"rating_submitted_{last_msg_idx}"
        
        if rating_key not in st.session_state:
            st.session_state[rating_key] = 0  # Start with 0 (no selection)
        if prev_rating_key not in st.session_state:
            st.session_state[prev_rating_key] = 0
        if submitted_key not in st.session_state:
            st.session_state[submitted_key] = False
        
        # Only show stars if not yet submitted
        if not st.session_state[submitted_key]:
            # Beautiful interactive star rating
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                rating = st_star_rating(
                    label="answer_rating",
                    max_value=5,
                    default_value=st.session_state.get(rating_key, 0),
                    key=f"star_rating_{last_msg_idx}"
                )
                
                # Auto-submit when rating changes and is > 0
                if rating > 0 and rating != st.session_state.get(prev_rating_key, 0):
                    st.session_state[prev_rating_key] = rating
                    st.session_state[submitted_key] = True  # Mark as submitted to hide stars immediately
                    
                    # Find corresponding question
                    question = ""
                    if last_msg_idx > 0 and st.session_state.messages[last_msg_idx-1]["role"] == "user":
                        question = st.session_state.messages[last_msg_idx-1]["content"]
                    
                    # Send feedback to API automatically
                    try:
                        with httpx.Client(timeout=10.0) as client:
                            response = client.post(
                                f"{settings.search_api_url}/feedback",
                                json={
                                    "question": question,
                                    "answer": last_msg["content"],
                                    "rating": rating,
                                    "session_id": st.session_state.session_id
                                }
                            )
                            if response.status_code == 200:
                                st.session_state.message_ratings[last_msg_idx] = rating
                                st.balloons()
                                st.rerun()  # This will hide the stars because condition will be False
                            else:
                                # Reset on API error
                                st.session_state[submitted_key] = False
                                st.error("Не удалось отправить оценку")
                    except Exception as e:
                        logger.error(f"Failed to submit rating: {e}")
                        st.session_state[submitted_key] = False  # Reset on error
                        st.error("Не удалось отправить оценку")

# Display related questions if available
if st.session_state.last_related_questions and len(st.session_state.last_related_questions) > 0:
    cols = st.columns(min(3, len(st.session_state.last_related_questions)), gap="large")
    
    for i, related_question in enumerate(st.session_state.last_related_questions[:3]):
        with cols[i % 3]:
            if st.button(related_question, key=f"related_{i}", use_container_width=True):
                # Clear the related questions to avoid showing them again
                st.session_state.last_related_questions = []
                st.session_state.clicked_question = related_question
                st.rerun()

# Sidebar with stats
with st.sidebar:
    st.header("Информация")
    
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