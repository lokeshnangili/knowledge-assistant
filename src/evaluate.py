import csv
import re
import time
import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()
llm = Groq()
model = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="data/chroma").get_collection("handbook")

with open("test/questions.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

score = 0
for row in rows:
    question = row["question"]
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
    answer = reply.choices[0].message.content

    # is the expected word or number in the answer?
    clean = answer.lower().replace("’", "'")
    expected = re.escape(row["expected"].strip().lower())
    passed = re.search(rf"\b{expected}\b", clean) is not None
    score += passed

    print("\nPASS" if passed else "\nFAIL", "-", question)
    if not passed:
        print("Robot said:", answer)
    time.sleep(10)          # wait, to stay within the free limit

print(f"\nScore: {score}/{len(rows)}")