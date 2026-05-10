"""Embedding service for semantic search over the knowledge base."""

import os
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))


def embed_document(text: str) -> list[float]:
    """Embed a knowledge-base article for semantic retrieval."""
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=text,
    )
    return response.data[0].embedding


def embed_query(query: str) -> list[float]:
    """Embed a user search query for nearest-neighbour lookup."""
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=query,
    )
    return response.data[0].embedding


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts in a single API call."""
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=texts,
    )
    return [item.embedding for item in response.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x ** 2 for x in a) ** 0.5
    mag_b = sum(x ** 2 for x in b) ** 0.5
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


def find_similar(query: str, corpus: list[str], top_k: int = 5) -> list[dict]:
    """Find the top-k most similar documents to the query."""
    q_emb   = embed_query(query)
    c_embs  = embed_batch(corpus)
    scored  = [
        {"text": doc, "score": cosine_similarity(q_emb, emb)}
        for doc, emb in zip(corpus, c_embs)
    ]
    return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_k]
