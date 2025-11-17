import streamlit as st
import requests
import uuid
from PIL import Image

st.set_page_config(page_title="Инвестиционный аналитик", page_icon="📈", layout="wide")

col1s, col2s, col3s = st.columns([1, 0.25, 1])
with col2s:
    # Convert the image to base64 and apply rounded corners
    import base64

    def image_to_base64(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()

    # Convert your star image to base64
    star_base64 = image_to_base64("C:\\Users\\User\\Desktop\\tplex\\star.png")

    # Display with rounded corners
    st.markdown(
        f"""
        <div style="display: flex; justify-content: center;">
            <img src="data:image/png;base64,{star_base64}" 
                 style="border-radius: 20px; width: 100%; max-width: 200px;">
        </div>
        """,
        unsafe_allow_html=True,
    )

# Стили для плашки и карточек
st.markdown(
    """
<style>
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
</style>
""",
    unsafe_allow_html=True,
)


st.markdown(
    """
<style>
.stAppDeployButton {
    visibility: hidden;
}
</style>
""",
    unsafe_allow_html=True,
)

# Красивая плашка сверху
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

# Инициализация session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "clicked_question" not in st.session_state:
    st.session_state.clicked_question = None

# Показ истории чата
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Популярные вопросы
popular_questions = [
    "Какие последние новости по акциям NVIDIA",
    "Что объявила ФРС по процентным ставкам",
    "Как ведет себя биткоин на этой неделе",
    "Что аналитики говорят о акциях компании Microsoft",
    "Какие акции купить",
    "Стоит ли инвестировать в облигации",
]

# Секция популярных вопросов в карточке (показываем только если еще нет сообщений)
if len(st.session_state.messages) == 0 and st.session_state.clicked_question is None:
    with st.container():
        st.markdown("Популярные вопросы")
        cols = st.columns(3, gap="large")

        for i, question in enumerate(popular_questions):
            with cols[i % 3]:
                if st.button(question, key=f"btn_{i}", use_container_width=True):
                    st.session_state.clicked_question = question
                    st.rerun()

# Обработка кликнутого вопроса
if st.session_state.clicked_question:
    question = st.session_state.clicked_question
    # Добавляем в историю
    st.session_state.messages.append({"role": "user", "content": question})

    # Показываем сообщение пользователя
    with st.chat_message("user", avatar=Image.open('C:\\Users\\User\\Desktop\\tplex\\user_icon.png')):
        st.markdown(question)

    # Получаем ответ от API
    try:
        with st.chat_message("assistant", avatar=Image.open('C:\\Users\\User\\Desktop\\tplex\\bot_icon.png')):
            with st.spinner(""):
                response = requests.post(
                    "http://localhost:8000/chat",
                    json={
                        "message": question,
                        "session_id": st.session_state.session_id,
                        "stream": False,
                    },
                    timeout=30,
                )

                if response.status_code == 200:
                    answer = response.json()["content"]
                    st.markdown(answer)
                    # Добавляем в историю
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    st.error(f"Ошибка API: {response.status_code}")

    except requests.exceptions.ConnectionError:
        st.error(
            "Не удалось подключиться к серверу. Убедитесь, что бекенд запущен на localhost:8000"
        )
    except requests.exceptions.Timeout:
        st.error("Превышено время ожидания ответа от сервера")
    except Exception as e:
        st.error(f"Произошла ошибка: {str(e)}")

    # Сбрасываем кликнутую question
    st.session_state.clicked_question = None

# Основной инпут чата
st.markdown("---")
user_input = st.chat_input("Спросите о рынках, акциях или последних новостях...")

if user_input:
    # Добавляем сообщение пользователя
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar=Image.open('C:\\Users\\User\\Desktop\\tplex\\user_icon.png')):
        st.markdown(user_input)

    # Получаем ответ
    with st.chat_message("assistant", avatar=Image.open('C:\\Users\\User\\Desktop\\tplex\\bot_icon.png')):
        with st.spinner(""):
            try:
                response = requests.post(
                    "http://localhost:8000/chat",
                    json={
                        "message": user_input,
                        "session_id": st.session_state.session_id,
                        "stream": False,
                    },
                    timeout=30,
                )

                if response.status_code == 200:
                    answer = response.json()["content"]
                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    error_msg = f"Ошибка сервера: {response.status_code}"
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg}
                    )

            except requests.exceptions.ConnectionError:
                error_msg = "❌ Не удалось подключиться к серверу. Запустите бекенд: `uvicorn backend.api:app --reload`"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
            except Exception as e:
                error_msg = f"Произошла ошибка: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}

                )
