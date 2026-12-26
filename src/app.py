import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

@st.cache_resource                      # load these only once
def load_tools():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    db = chromadb.PersistentClient(path="data/chroma")
    return Groq(), model, db.get_collection("handbook")

llm, model, collection = load_tools()

st.title("Company Knowledge Assistant")           # page heading
question = st.text_input("Ask a question")        # typing box

if st.button("Get answer") and question:          # when clicked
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

    with st.spinner("Searching..."):              # loading circle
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