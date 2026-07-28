import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from rag_pipeline import ask_question

st.set_page_config(
    page_title="Agritech Analyst Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Custom styling ----------
st.markdown("""
<style>
    :root {
        --deep-green: #1B3A2B;
        --mid-green: #2D5F3E;
        --wheat: #D4A94C;
        --cream: #FAF6EE;
    }

    .stApp {
        background-color: var(--cream);
    }

    .hero {
        background: linear-gradient(135deg, var(--deep-green) 0%, var(--mid-green) 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .hero h1 {
        margin: 0;
        font-size: 2rem;
        color: white;
    }
    .hero p {
        margin: 0.4rem 0 0 0;
        color: #E8E0CC;
        font-size: 1rem;
    }

    div[data-testid="stButton"] button {
        background-color: white;
        border: 1px solid #D4A94C;
        color: var(--deep-green);
        border-radius: 10px;
        font-size: 0.85rem;
        padding: 0.5rem 0.8rem;
        text-align: left;
        transition: all 0.15s ease;
    }
    div[data-testid="stButton"] button:hover {
        background-color: var(--wheat);
        color: white;
        border-color: var(--wheat);
    }

    section[data-testid="stSidebar"] {
        background-color: var(--deep-green);
    }
    section[data-testid="stSidebar"] * {
        color: #F0EAD8 !important;
    }
    .stat-box {
        background: rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 0.8rem;
        margin-bottom: 0.6rem;
    }
    .stat-number {
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--wheat) !important;
    }
    .stat-label {
        font-size: 0.8rem;
        opacity: 0.85;
    }

    .source-tag {
        display: inline-block;
        background: #EFE9D8;
        border-left: 3px solid var(--wheat);
        padding: 0.3rem 0.7rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        border-radius: 4px;
        font-size: 0.82rem;
        color: var(--deep-green);
    }
</style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 🌾 Project Stats")

    st.markdown("""
    <div class="stat-box">
        <div class="stat-number">3</div>
        <div class="stat-label">Companies covered</div>
    </div>
    <div class="stat-box">
        <div class="stat-number">2,625</div>
        <div class="stat-label">Filing chunks indexed</div>
    </div>
    <div class="stat-box">
        <div class="stat-number">85%</div>
        <div class="stat-label">Evaluation accuracy</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📁 Companies")
    st.markdown("""
    **Deere & Company**
    Mature equipment giant, cyclical macro risk

    **Corteva, Inc.**
    Agricultural science & seeds

    **AppHarvest, Inc.**
    Early-stage vertical farming (filed for bankruptcy, 2024)
    """)

    st.markdown("---")
    st.markdown("### ℹ️ How it works")
    st.caption("Retrieves relevant filing passages (RAG), then generates a grounded answer with source citations — refuses to answer if the filings don't cover it.")

    st.markdown("---")
    st.caption("Built with LangChain · ChromaDB · Gemini · Streamlit")

# ---------- Header ----------
st.markdown("""
<div class="hero">
    <h1>🌾 Agritech Analyst Assistant</h1>
    <p>Ask questions across real SEC 10-K filings — grounded answers, with citations, no hallucination.</p>
</div>
""", unsafe_allow_html=True)

company_options = {
    "All companies": None,
    "Deere & Company": "deere",
    "Corteva": "corteva",
    "AppHarvest": "appharvest"
}

col1, col2 = st.columns([2, 1])
with col1:
    selected_company = st.selectbox("Filter by company", list(company_options.keys()))
with col2:
    st.write("")
    st.write("")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- Example questions ----------
st.markdown("**Try asking:**")
example_questions = [
    "What are Deere's main risk factors?",
    "What financial difficulties has AppHarvest faced?",
    "Compare risk profiles: large manufacturer vs. small startup",
    "What does Corteva say about crop protection products?"
]

ex_cols = st.columns(4)
clicked_example = None
for i, q in enumerate(example_questions):
    with ex_cols[i]:
        if st.button(q, key=f"ex_{i}", use_container_width=True):
            clicked_example = q

st.markdown("<br>", unsafe_allow_html=True)

# ---------- Chat state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "sources" in message:
            source_html = "".join(
                f'<span class="source-tag">📄 {c.upper()} · {d}</span>'
                for c, d in message["sources"]
            )
            st.markdown(source_html, unsafe_allow_html=True)

# ---------- Handle input (typed or example click) ----------
prompt = st.chat_input("Ask a question about these filings...")
if clicked_example:
    prompt = clicked_example

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching filings and generating answer..."):
            answer, sources = ask_question(
                prompt,
                company_filter=company_options[selected_company]
            )
            st.markdown(answer)
            source_html = "".join(
                f'<span class="source-tag">📄 {c.upper()} · {d}</span>'
                for c, d in sources
            )
            st.markdown(source_html, unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
