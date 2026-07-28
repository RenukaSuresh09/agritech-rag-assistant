import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from rag_pipeline import ask_question

st.set_page_config(page_title="Agritech Analyst Assistant", page_icon="🌾")

st.title("🌾 Agritech Analyst Assistant")
st.caption("Ask questions about Deere, Corteva, and AppHarvest's SEC 10-K filings — powered by RAG")

company_options = {
    "All companies": None,
    "Deere & Company": "deere",
    "Corteva": "corteva",
    "AppHarvest": "appharvest"
}

selected_company = st.selectbox("Filter by company (optional)", list(company_options.keys()))

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about these filings..."):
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

            with st.expander("📄 Sources used"):
                for company, date in sources:
                    st.write(f"- {company.upper()} 10-K, filed {date}")

    st.session_state.messages.append({"role": "assistant", "content": answer})