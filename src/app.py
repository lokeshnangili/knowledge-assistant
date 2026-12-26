import subprocess
import sys
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

@st.cache_resource
def load_tools():
    # no cupboard yet? build it with your 3 scripts
    if not Path("data/chroma").exists():
        for script in ["collect_data.py", "chunk_data.py", "build_index.py"]:
            subprocess.run([sys.executable, f"src/{script}"], check=True)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    db = chromadb.PersistentClient(path="data/chroma")
    return Groq(), model, db.get_collection("handbook")

llm, model, collection = load_tools()

st.title("Company Knowledge Assistant")
question = st.text_input("Ask a question")

if st.button("Get answer") and question:
    result = collection.query(
        query_embeddings=model.encode([question]).tolist(), n_results=5
    )
    context = "\n\n".join(result["documents"][0])

    prompt = f"""Answer using only the context below.
If the answer is not there, say "I don't know".
If the question is unclear, say what you found and ask which part the user means.

Context:
{context}

Question: {question}"""

    with st.spinner("Searching..."):
        reply = llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
        )
    answer = reply.choices[0].message.content
    st.write(answer)

    if "i don't know" not in answer.lower().replace("’", "'"):
        st.subheader("Sources")
        for url in {m["source"] for m in result["metadatas"][0]}:
            st.write(url)