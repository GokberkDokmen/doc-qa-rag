"""
Streamlit front end: upload a document, ask questions, get one-sentence answers.

Run:  streamlit run app.py
"""
import hashlib
import os
import time

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

import rag

load_dotenv()
st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="centered")
st.title("📄 Document Q&A")
st.caption("Upload a PDF, Word or text file and ask questions about it.")

# --- API key: .env / environment first, otherwise ask in the sidebar ---------
api_key = os.getenv("OPENAI_API_KEY") or st.sidebar.text_input(
    "OpenAI API key", type="password", help="Stored only for this browser session."
)
if not api_key:
    st.info("Add your OpenAI API key (see README) to get started.")
    st.stop()
client = OpenAI(api_key=api_key)

# --- Upload + index (cached per file content, so re-runs are instant) -------
uploaded = st.file_uploader("Document", type=["pdf", "docx", "txt", "md"])
if not uploaded:
    st.stop()

data = uploaded.getvalue()
file_id = hashlib.sha256(data).hexdigest()
if st.session_state.get("file_id") != file_id:
    with st.spinner("Reading and indexing the document…"):
        try:
            st.session_state.index = rag.build_index(client, uploaded.name, data)
            st.session_state.file_id = file_id
        except ValueError as e:
            st.error(str(e))
            st.stop()

index = st.session_state.index
st.success(f"Indexed {len(index.chunks)} chunks from **{uploaded.name}**.")

# --- Question / answer --------------------------------------------------------
question = st.text_input("Your question", placeholder="e.g. What is the notice period?")
if question:
    t0 = time.perf_counter()
    with st.spinner("Thinking…"):
        reply, sources = rag.answer(client, index, question)
    st.markdown(f"### {reply}")
    st.caption(f"Answered in {time.perf_counter() - t0:.1f}s")
    with st.expander("Show the passages used"):
        for chunk, score in sources:
            st.markdown(f"**similarity {score:.2f}**")
            st.write(chunk)
