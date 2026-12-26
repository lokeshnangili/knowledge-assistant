import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()
llm = Groq()
model = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="data/chroma").get_collection("handbook")

question = input("Ask a question: ")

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

reply = llm.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": prompt}],
)

print("\nANSWER:", reply.choices[0].message.content)
print("\nSOURCES:")
for url in {m["source"] for m in result["metadatas"][0]}:
    print(url)