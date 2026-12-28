import html
import os
import re

import streamlit as st
from dotenv import load_dotenv

from src.sanad_core import SanadEngine


load_dotenv()

ABSTENTION_ANSWERS = {
    "لا توجد إجابة كافية في المواد المتاحة حاليًا.",
    "There is not enough evidence in the available articles to answer this question.",
}

EXAMPLE_QUESTIONS = [
    "لو استخدمت حقي بس عشان أضر حد تاني، ده يبقى إيه؟",
    "لو أجرت شقة لمدة معينة مقابل مبلغ معلوم، ده عقد إيه؟",
    "ما تعريف عقد البيع؟",
    "What is a contract of sale?",
]


def get_gemini_api_key() -> str:
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""

    return secret_key or os.getenv("GEMINI_API_KEY", "")


@st.cache_resource(show_spinner="Sanad بيجهز مواد القانون...")
def get_engine(gemini_api_key: str) -> SanadEngine:
    return SanadEngine(gemini_api_key)


st.set_page_config(
    page_title="Sanad AI",
    page_icon="⚖️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f7f9fc 0%, #eef4f7 100%);
    }

    .block-container {
        max-width: 880px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        direction: rtl;
        text-align: center;
        background: linear-gradient(135deg, #102a43, #0f766e);
        color: white;
        border-radius: 24px;
        padding: 2.2rem 1.5rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 16px 40px rgba(16, 42, 67, 0.18);
    }

    .hero-icon {
        font-size: 2.6rem;
        line-height: 1;
    }

    .hero h1 {
        margin: 0.4rem 0 0.2rem;
        font-size: 2.5rem;
        color: white;
    }

    .hero p {
        margin: 0.35rem auto;
        max-width: 650px;
        font-size: 1.05rem;
        line-height: 1.9;
        color: #e6f4f1;
    }

    .hero .small {
        font-size: 0.88rem;
        color: #cbd5e1;
    }

    .section-title {
        direction: rtl;
        text-align: right;
        color: #102a43;
        font-size: 1.25rem;
        font-weight: 700;
        margin: 1.4rem 0 0.7rem;
    }

    .answer-card {
        background: white;
        border: 1px solid #dbe7ee;
        border-right: 6px solid #0f766e;
        border-radius: 18px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 10px 28px rgba(16, 42, 67, 0.08);
        font-size: 1.08rem;
        line-height: 2;
        color: #1f2937;
    }

    .answer-ar {
        direction: rtl;
        text-align: right;
    }

    .answer-en {
        direction: ltr;
        text-align: left;
        border-right: 1px solid #dbe7ee;
        border-left: 6px solid #0f766e;
    }

    .source-card {
        direction: rtl;
        text-align: center;
        background: white;
        border: 1px solid #dbe7ee;
        border-radius: 16px;
        padding: 0.9rem 0.5rem;
        min-height: 92px;
        box-shadow: 0 6px 18px rgba(16, 42, 67, 0.06);
    }

    .source-article {
        color: #0f766e;
        font-size: 1.15rem;
        font-weight: 800;
    }

    .source-page {
        color: #64748b;
        font-size: 0.9rem;
        margin-top: 0.25rem;
    }

    div[data-testid="stTextArea"] textarea {
        direction: rtl;
        text-align: right;
        font-size: 1.05rem;
        line-height: 1.9;
        border-radius: 16px;
    }

    div[data-testid="stButton"] button {
        border-radius: 999px;
        font-weight: 700;
        min-height: 2.8rem;
    }

    .footer-note {
        direction: rtl;
        text-align: center;
        color: #64748b;
        font-size: 0.9rem;
        margin-top: 2rem;
        line-height: 1.9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("عن Sanad AI")
    st.write(
        "مساعد بحث في مواد القانون المدني المصري، "
        "يجيب بالعربية أو الإنجليزية مع ذكر رقم المادة وصفحة الـ PDF."
    )
    st.subheader("إزاي بيشتغل؟")
    st.write("1. يفهم سؤالك حتى لو بالعامية.")
    st.write("2. يدور في مواد القانون.")
    st.write("3. يجاوب من المواد اللي لقاها فقط.")
    st.write("4. لو الدليل مش كفاية، يقول إنه مش قادر يجاوب.")
    st.warning("Sanad AI ليس بديلًا عن استشارة قانونية.")

st.markdown(
    """
    <div class="hero">
        <div class="hero-icon">⚖️</div>
        <h1>Sanad AI</h1>
        <p>
            اسأل عن القانون المدني المصري بالعربي أو الإنجليزي،
            وهتلاقي إجابة مبنية على مواد القانون مع رقم المادة وصفحة الـ PDF.
        </p>
        <p class="small">بحث قانوني بالمصادر، من غير تخمين.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

gemini_api_key = get_gemini_api_key()
if not gemini_api_key:
    st.error("GEMINI_API_KEY مش موجود في إعدادات التطبيق.")
    st.stop()

engine = get_engine(gemini_api_key)

if "question" not in st.session_state:
    st.session_state.question = ""

st.markdown('<div class="section-title">جرّب سؤال جاهز</div>', unsafe_allow_html=True)

example_columns = st.columns(2)
for index, example in enumerate(EXAMPLE_QUESTIONS):
    with example_columns[index % 2]:
        if st.button(example, key=f"example-{index}", use_container_width=True):
            st.session_state.question = example
            st.rerun()

st.markdown('<div class="section-title">سؤالك</div>', unsafe_allow_html=True)

question = st.text_area(
    "اكتب سؤالك",
    key="question",
    placeholder="مثال: لو حد غلط وسبب ضرر لغيره، القانون بيقول إيه؟",
    height=120,
    label_visibility="collapsed",
)

ask_clicked = st.button(
    "اسأل Sanad",
    type="primary",
    use_container_width=True,
)

if ask_clicked:
    if len(question.strip()) < 3:
        st.warning("اكتب سؤالًا أوضح من فضلك.")
    else:
        with st.spinner("Sanad بيدور في مواد القانون..."):
            try:
                result = engine.ask(question)
            except Exception as error:
                st.error("حصلت مشكلة أثناء تجهيز الإجابة. جرّب تاني بعد شوية.")
                st.caption(str(error))
            else:
                answer = result["answer"].strip()
                is_abstention = answer in ABSTENTION_ANSWERS
                answer_class = (
                    "answer-en" if result.get("language") == "en" else "answer-ar"
                )

                st.markdown(
                    '<div class="section-title">الإجابة</div>',
                    unsafe_allow_html=True,
                )
                answer_html = html.escape(answer).replace("\n", "<br>")
                answer_html = re.sub(
                    r"\*\*(.+?)\*\*",
                    r"<strong>\1</strong>",
                    answer_html,
                )
                st.markdown(
                    f"""
                    <div class="answer-card {answer_class}">
                        {answer_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if not is_abstention and result.get("sources"):
                    st.markdown(
                        '<div class="section-title">المصادر</div>',
                        unsafe_allow_html=True,
                    )

                    sources = result["sources"]
                    source_columns = st.columns(min(len(sources), 5))

                    for column, source in zip(source_columns, sources):
                        with column:
                            st.markdown(
                                f"""
                                <div class="source-card">
                                    <div class="source-article">
                                        المادة {source["article_number"]}
                                    </div>
                                    <div class="source-page">
                                        صفحة PDF {source["pdf_page_start"]}
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                with st.expander("تفاصيل البحث"):
                    st.write("صيغ البحث المستخدمة:")
                    for search_query in result.get("search_queries", []):
                        st.write(f"- {search_query}")

                    st.caption(
                        f"وقت البحث: {result['retrieval_seconds']} ثانية | "
                        f"وقت الإجابة: {result['generation_seconds']} ثانية | "
                        f"الوقت الكلي: {result['total_seconds']} ثانية"
                    )

st.markdown(
    """
    <div class="footer-note">
        Sanad AI مساعد بحث في نصوص القانون المدني، وليس بديلًا عن استشارة قانونية.
    </div>
    """,
    unsafe_allow_html=True,
)
