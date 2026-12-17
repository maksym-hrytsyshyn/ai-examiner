import os
from pathlib import Path

import streamlit as st
from groq import APIError, Groq

from examiner import Examiner

st.set_page_config(page_title="Іспит з NLP", page_icon="📚")
st.title("Іспит з NLP")
st.write("Відповідай на запитання з трьох тем і отримай оцінку та відгук.")

api_key = os.getenv("GROQ_API_KEY") or st.sidebar.text_input(
    "Ключ Groq API", type="password",
)
st.sidebar.caption("Демо-студент: Олена Тестова, olena@example.com. Використовуй тестові дані.")
if st.sidebar.button("Новий іспит") or "exam" not in st.session_state:
    st.session_state.exam = Examiner(Path(__file__).with_name("exam_log.jsonl"))
    st.session_state.pop("request_error", None)
exam = st.session_state.exam

for message in exam.messages[1:]:
    if message["role"] in ("user", "assistant") and not message.get("tool_calls"):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

if exam.tool_names:
    with st.expander("Виклики інструментів"):
        for name in exam.tool_names:
            st.code(name, language=None)

if not api_key or not api_key.strip():
    st.info("Введи ключ Groq у бічній панелі.")

if "request_error" in st.session_state:
    st.error(st.session_state.request_error)
retry = exam.waiting and st.button("Повторити запит")
text = st.chat_input(
    "Твоя відповідь",
    disabled=exam.finished or exam.waiting or not (api_key and api_key.strip()),
    max_chars=3000,
)

new_message = bool(text and text.strip())
if new_message:
    exam.add_user(text.strip())

if (new_message or retry) and exam.waiting and api_key and api_key.strip():
    st.session_state.pop("request_error", None)
    with st.spinner("Екзаменатор готує відповідь…"):
        try:
            exam.respond(Groq(api_key=api_key.strip(), max_retries=0, timeout=45))
        except APIError:
            st.session_state.request_error = (
                "Запит до Groq не пройшов. Перевір ключ і натисни «Повторити запит»."
            )
        except RuntimeError as exc:
            st.session_state.request_error = str(exc)
    st.rerun()
