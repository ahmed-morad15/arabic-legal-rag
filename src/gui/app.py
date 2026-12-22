
"""Streamlit interface for the Egyptian Civil Code RAG application."""

from __future__ import annotations

import requests
import streamlit as st

st.set_page_config(
    page_title="المساعد القانوني المصري",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_API_URL = "http://127.0.0.1:8000"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Cairo', sans-serif;
    }

    .stApp {
        direction: rtl;
    }

    [data-testid="stSidebar"] {
        direction: rtl;
        text-align: right;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #17365D;
        text-align: center;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    .info-card {
        background: #f1f5f9;
        border: 1px solid #dbe3ec;
        border-radius: 12px;
        padding: 16px;
        margin: 12px 0;
        direction: rtl;
        text-align: right;
    }

    .disclaimer {
        background: #fff8e6;
        border-right: 4px solid #d69e2e;
        border-radius: 8px;
        padding: 12px 16px;
        color: #744210;
        direction: rtl;
        text-align: right;
        font-size: 0.9rem;
        margin-top: 18px;
    }

    [data-testid="stChatMessage"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stChatInput"] {
        direction: rtl;
    }

    .section-title {
        color: #17365D;
        font-weight: 700;
        font-size: 1.05rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API_URL

# Sidebar
with st.sidebar:
    st.markdown("## ⚖️ المساعد القانوني")
    st.caption("نظام للإجابة عن الأسئلة المتعلقة بالقانون المدني المصري.")

    st.divider()

    st.markdown("### إعدادات الاتصال")

    st.session_state.api_url = st.text_input(
        "عنوان FastAPI",
        value=st.session_state.api_url,
        help="العنوان الأساسي لخادم FastAPI.",
    ).strip().rstrip("/")

    if st.button("فحص اتصال API", use_container_width=True):
        try:
            response = requests.get(
                f"{st.session_state.api_url}/health",
                timeout=5,
            )
            response.raise_for_status()
            st.success("خادم API يعمل بنجاح.")
        except requests.RequestException:
            st.error("تعذر الاتصال بخادم API.")

    st.divider()

    st.markdown("### عن المشروع")
    st.write(
        """
        نظام سؤال وجواب قانوني يعتمد على تقنيات
        **Retrieval-Augmented Generation (RAG)**.

        يعتمد على:
        - القانون المدني المصري.
        - Hybrid Retrieval.
        - ChromaDB.
        - Groq LLM.
        - FastAPI.
        """
    )

    st.divider()

    if st.button("مسح المحادثة", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("الإصدار 0.1.0")


# Main page
st.markdown(
    '<div class="main-title">المساعد القانوني المصري</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "اسأل عن أحكام القانون المدني المصري واحصل على إجابات "
    "مستندة إلى النصوص القانونية المسترجعة."
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="info-card">
        <strong>مرحبًا بك!</strong><br>
        اكتب سؤالك القانوني باللغة العربية، وسيحاول النظام
        تقديم إجابة مدعومة بالمواد القانونية ذات الصلة.
    </div>
    """,
    unsafe_allow_html=True,
)

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("disclaimer"):
            st.markdown(
                f'<div class="disclaimer">{message["disclaimer"]}</div>',
                unsafe_allow_html=True,
            )

# Chat input
question = st.chat_input(
    "اكتب سؤالك القانوني هنا...",
    max_chars=2000,
)

if question:
    question = question.strip()

    if question:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        try:
            with st.spinner("جاري البحث في النصوص القانونية وإعداد الإجابة..."):
                response = requests.post(
                    f"{st.session_state.api_url}/ask",
                    json={"question": question},
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "disclaimer": result.get("disclaimer", ""),
                }
            )

        except requests.Timeout:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "استغرق الطلب وقتًا أطول من المتوقع. "
                        "حاول مرة أخرى."
                    ),
                }
            )

        except requests.HTTPError as exc:
            detail = "تعذر معالجة السؤال."

            try:
                detail = exc.response.json().get("detail", detail)
            except (ValueError, AttributeError):
                pass

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"حدث خطأ من الخادم: {detail}",
                }
            )

        except requests.ConnectionError:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "تعذر الاتصال بخادم API. "
                        "تأكد من تشغيل FastAPI."
                    ),
                }
            )

        except (KeyError, ValueError):
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "استجابة الخادم غير متوقعة.",
                }
            )

        except requests.RequestException:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "حدث خطأ أثناء الاتصال بالخادم.",
                }
            )

        st.rerun()
