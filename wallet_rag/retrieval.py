from collections import Counter
from dataclasses import dataclass
from math import log
from typing import Literal, Protocol

from .corpus import Chunk
from .text import keywords


Mode = Literal["bm25", "dense", "hybrid", "rerank"]


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float


class DenseSearcher(Protocol):
    def search(self, question: str, limit: int) -> list[Hit]: ...


class Reranker(Protocol):
    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]: ...


class BM25:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tokens = [Counter(keywords(chunk.search_text)) for chunk in chunks]
        self.lengths = [sum(tokens.values()) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / len(chunks) or 1.0
        document_freq = Counter(word for tokens in self.tokens for word in tokens)
        self.idf = {
            word: log(1 + (len(chunks) - count + 0.5) / (count + 0.5))
            for word, count in document_freq.items()
        }
        self.unknown_idf = log(1 + (len(chunks) + 0.5) / 0.5)
        self.words = {chunk.chunk_id: set(tokens) for chunk, tokens in zip(chunks, self.tokens, strict=True)}

    def search(self, question: str, limit: int) -> list[Hit]:
        query = sorted(set(keywords(question)) & self.idf.keys())
        hits = []
        for chunk, tokens, length in zip(self.chunks, self.tokens, self.lengths, strict=True):
            normalizer = 1.5 * (0.25 + 0.75 * length / self.average_length)
            score = sum(self.idf[word] * 2.5 * tokens[word] / (tokens[word] + normalizer) for word in query)
            if score > 0:
                hits.append(Hit(chunk, score))
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]

    def evidence(self, question: str, hit: Hit) -> tuple[float, int]:
        query = set(keywords(question))
        match = query & self.words[hit.chunk.chunk_id]
        total = sum(self.idf.get(word, self.unknown_idf) for word in query)
        weight = sum(self.idf[word] for word in match)
        return (weight / total if total else 0.0, len(match))


def fuse_ranks(rankings: list[list[Hit]], rank_constant: int = 60) -> list[Hit]:
    chunks: dict[str, Chunk] = {}
    scores: Counter[str] = Counter()
    for hits in rankings:
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit.chunk.chunk_id
            chunks[chunk_id] = hit.chunk
            scores[chunk_id] += 1 / (rank_constant + rank)
    ordered_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [Hit(chunks[chunk_id], scores[chunk_id]) for chunk_id in ordered_ids]


class Retriever:
    def __init__(self, chunks: list[Chunk], dense: DenseSearcher | None = None, reranker: Reranker | None = None):
        self.bm25 = BM25(chunks)
        self.dense = dense
        self.reranker = reranker
        self.available_modes: tuple[Mode, ...] = ("bm25",)
        if self.dense is not None:
            self.available_modes += ("dense", "hybrid")
        if self.reranker is not None:
            self.available_modes += ("rerank",)

    def retrieve(self, question: str, mode: Mode, top_k: int = 5) -> list[Hit]:
        if mode not in self.available_modes:
            raise ValueError(f"Retrieval mode is unavailable: {mode}")
        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50")
        if mode == "bm25":
            return self.bm25.search(question, top_k)
        assert self.dense is not None
        if mode == "dense":
            return self.dense.search(question, top_k)
        candidates = max(20, top_k)
        fused = fuse_ranks([self.bm25.search(question, candidates), self.dense.search(question, candidates)])
        if mode == "rerank":
            assert self.reranker is not None
            return self.reranker.rerank(question, fused[:max(12, top_k)])[:top_k]
        return fused[:top_k]
