# Company Knowledge Assistant

Ask questions about company policies and get answers with sources.

**Live demo:** https://knowledge-assistant-jtzfbyag848gayvmvcnyey.streamlit.app/

## How it works
1. Collects pages from the public GitLab Handbook
2. Splits them into overlapping chunks
3. Stores embeddings in ChromaDB
4. Retrieves the 5 closest chunks for a question
5. An LLM on Groq answers using only those chunks

## Tools
Python, Sentence Transformers (all-MiniLM-L6-v2), ChromaDB,
Groq (openai/gpt-oss-20b), Streamlit

## Run locally
    pip install -r requirements.txt
    streamlit run src/app.py

Add `GROQ_API_KEY=your_key` to a `.env` file first.

## Next improvements
- Test set with accuracy score
- Hybrid search and reranking

## Data credit
Content comes from the GitLab Handbook. This is a learning project,
not affiliated with GitLab.