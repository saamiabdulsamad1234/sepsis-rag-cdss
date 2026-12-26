"""Vector search over the short notes in guidelines/, held in an in-memory Chroma collection."""
import re
import uuid
from pathlib import Path

import chromadb

from sepsis_app.config import ROOT
from sepsis_app.schemas import Passage


def load_passages(folder: Path = ROOT / "guidelines") -> list[dict]:
    """One passage per '##' section, with the file's source details attached."""
    out = []
    for path in sorted(folder.glob("*.md")):
        _, front, body = path.read_text(encoding="utf-8").split("---\n", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        for section in re.split(r"(?m)^## ", body)[1:]:
            title, text = section.split("\n", 1)
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            out.append({"id": f"{path.stem}/{slug}", "text": f"{title}\n{text.strip()}", **meta})
    return out


def openai_embedder(api_key: str, model: str):
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    return lambda texts: [d.embedding for d in client.embeddings.create(model=model, input=texts).data]


class Retriever:
    def __init__(self, embed):
        self.embed = embed
        self.passages = {p["id"]: p for p in load_passages()}
        self.collection = chromadb.EphemeralClient().create_collection(
            f"guidelines-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        texts = [p["text"] for p in self.passages.values()]
        self.collection.add(ids=list(self.passages), documents=texts, embeddings=embed(texts))

    def search(self, query: str, k: int) -> list[Passage]:
        hits = self.collection.query(query_embeddings=self.embed([query]), n_results=min(k, len(self.passages)))
        return [Passage(**self.passages[i], similarity=round(1 - d, 3))
                for i, d in zip(hits["ids"][0], hits["distances"][0], strict=True)]
