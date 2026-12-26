import json
from pathlib import Path

SIZE = 800
OVERLAP = 150

chunks = []

for file in Path("data/raw").glob("*.txt"):
    content = file.read_text(encoding="utf-8")
    url, text = content.split("\n\n", 1)

    for start in range(0, len(text), SIZE - OVERLAP):
        piece = text[start:start + SIZE]
        chunks.append({"source": url, "text": piece})

Path("data/chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
print("Total chunks:", len(chunks))