"""Launch with: streamlit run app.py"""
import streamlit as st

from rag import Chatbot

st.set_page_config(page_title="Company PDF Assistant", page_icon="📚")
st.title("Company PDF Assistant")
st.caption("Answers from the company PDFs, with page references. Each question is searched independently.")


@st.cache_resource
def get_bot():
    return Chatbot()


with st.sidebar:
    st.write("Ingest the PDFs with `python ingest.py` before chatting.")
    st.write("Answers use up to three reranked passages and up to three verification attempts.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


def show_answer(result):
    st.write(result["answer"])
    for number, source in enumerate(result["sources"], start=1):
        with st.expander(f"Source {number}: {source['source']} · page {int(source['page'])}"):
            st.caption(f"Citation ID: {source['parent_id']}")
            st.text(source["parent_text"])
    with st.expander("Retrieval and verification steps"):
        st.json(result["trace"])


if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_answer(message["result"])
        else:
            st.write(message["content"])

if question := st.chat_input("Ask about a company policy", max_chars=4000):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the PDFs and checking the answer…"):
                result = get_bot().ask(question)
            show_answer(result)
            st.session_state.messages.append({"role": "assistant", "result": result})
        except Exception:
            # SDK error strings can contain request details; do not expose them in the UI.
            st.error("The request could not finish. Check .env, API access, index dimensions, "
                     "and that ingestion completed. Please try again.")
