import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()
llm = Groq()
model = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="data/chroma").get_collection("handbook")
app = FastAPI(title="Company Knowledge Assistant")

@app.get("/ask")
def ask(question: str):
    result = collection.query(
        query_embeddings=model.encode([question]).tolist(), n_results=5
    )
    context = "\n\n".join(result["documents"][0])
    prompt = f"""Answer using only the context below.
If the answer is not there, say "I don't know".

Context:
{context}

Question: {question}"""
    reply = llm.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
    )
    return {
        "answer": reply.choices[0].message.content,
        "sources": list({m["source"] for m in result["metadatas"][0]}),
    }