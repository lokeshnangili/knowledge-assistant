import json
from importlib import import_module
from pathlib import Path
try:
    chromadb = import_module("chromadb")
except ModuleNotFoundError as exc:
    if exc.name != "chromadb":
        raise
    raise SystemExit(
        "Missing dependency: install it with 'python -m pip install chromadb'."
    ) from exc

try:
    SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
except ModuleNotFoundError as exc:
    if exc.name != "sentence_transformers":
        raise
    raise SystemExit(
        "Missing dependency: install it with 'python -m pip install sentence-transformers'."
    ) from exc

# load the pieces
chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
texts = [c["text"] for c in chunks]

# turn words into numbers
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(texts).tolist()

# put them in the cupboard
client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_or_create_collection("handbook")
collection.upsert(
    ids=[str(i) for i in range(len(chunks))],
    documents=texts,
    embeddings=vectors,
    metadatas=[{"source": c["source"]} for c in chunks],
)
print("Stored:", collection.count())

# try one question
question = "How do I claim travel expenses?"
result = collection.query(
    query_embeddings=model.encode([question]).tolist(),
    n_results=3,
)
for text, info in zip(result["documents"][0], result["metadatas"][0]):
    print("\nSOURCE:", info["source"])
    print(text[:200])