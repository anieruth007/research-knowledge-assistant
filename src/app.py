"""Streamlit chat UI for the research RAG assistant.

Run:
    streamlit run src/app.py
"""

from pathlib import Path

import streamlit as st

from rag_chain import answer_question, load_vectorstore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

st.set_page_config(page_title="Research Knowledge Assistant", page_icon="📚")
st.title("📚 Research Knowledge Assistant")
st.caption("Ask questions over your own papers and project reports. "
           "Answers are grounded in retrieved chunks and cite their source.")


@st.cache_resource
def get_vectorstore():
    return load_vectorstore()


try:
    vectorstore = get_vectorstore()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Filter")
    source_files = sorted(
        p.name for p in DATA_DIR.iterdir() if p.suffix.lower() in (".pdf", ".docx")
    )
    selected_source = st.selectbox(
        "Restrict retrieval to a document",
        options=["All"] + source_files,
        help="Only chunks from the selected document will be retrieved.",
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources"):
                for s in message["sources"]:
                    st.markdown(f"**{s['filename']}** ({s['chunk_id']})")
                    st.text(s["snippet"])

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            try:
                result = answer_question(
                    question, vectorstore=vectorstore, source_filter=selected_source
                )
            except EnvironmentError as e:
                st.error(str(e))
                st.stop()

        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Sources"):
                for s in result["sources"]:
                    st.markdown(f"**{s['filename']}** ({s['chunk_id']})")
                    st.text(s["snippet"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        }
    )
