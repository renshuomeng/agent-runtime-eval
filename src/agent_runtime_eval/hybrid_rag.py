"""Small-corpus retrieval. Both ranks are computed inside the authorized slice."""
import math
import random
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Scope:
    domain: str
    access_scope: str
    audience: str


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    scope: Scope


@dataclass(frozen=True)
class Hit:
    doc: Document
    score: float
    lexical_rank: int | None
    dense_rank: int | None


def words(text):
    return re.findall(r"\w+", text.casefold())


ALIASES = {"reimburse": "refund", "reimbursement": "refund", "repayment": "refund",
           "delivery": "shipping", "parcel": "package", "restore": "recover",
           "credentials": "password", "reset": "recover"}


def embed(text):
    """Random indexing with a small domain lexicon, replaceable by a local encoder."""
    vector = [0.0] * 128
    for term in words(text):
        rng = random.Random(ALIASES.get(term, term))
        for i in range(len(vector)):
            vector[i] += rng.uniform(-1, 1)
    return vector


def cosine(a, b):
    denom = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b, strict=True)) / denom if denom else 0.0


def bm25(query, documents, k1=1.5, b=0.75):
    counts = [Counter(words(doc.text)) for doc in documents]
    n = len(counts)
    avg = sum(c.total() for c in counts) / max(n, 1) or 1
    scores = [0.0] * n
    for term in sorted(set(words(query))):
        df = sum(term in c for c in counts)
        idf = math.log1p((n - df + 0.5) / (df + 0.5))
        for i, c in enumerate(counts):
            norm = k1 * (1 - b + b * c.total() / avg)
            scores[i] += idf * c[term] * (k1 + 1) / (c[term] + norm)
    return scores


class HybridRetriever:
    def __init__(self, docs, encoder=embed):
        self.docs = tuple(docs)
        self.encoder = encoder
        if len({d.id for d in self.docs}) != len(self.docs):
            raise ValueError("duplicate document ID")
        self.vectors = {d.id: encoder(d.text) for d in self.docs}

    def search(self, query, *, scope: Scope, k=5, rrf_k=60):
        if k < 1 or rrf_k < 0:
            raise ValueError("invalid ranking parameters")
        docs = [d for d in self.docs if d.scope == scope]
        if not docs or not words(query):
            return []

        def ranks(scores, threshold):
            pairs = sorted(zip(docs, scores), key=lambda p: (-p[1], p[0].id))
            eligible = (d for d, score in pairs if score > threshold)
            return {d.id: i for i, d in enumerate(eligible, 1)}

        lexical = ranks(bm25(query, docs), 0)
        q = self.encoder(query)
        dense = ranks([cosine(q, self.vectors[d.id]) for d in docs], 0.15)
        hits = []
        for doc in docs:
            positions = lexical.get(doc.id), dense.get(doc.id)
            score = sum(1 / (rrf_k + r) for r in positions if r)
            if score:
                hits.append(Hit(doc, score, *positions))
        return sorted(hits, key=lambda h: (-h.score, h.dense_rank or math.inf, h.doc.id))[:k]


def retrieval_metrics(ranked_ids, relevant, k):
    """Binary relevance for one query. Macro-average these values over queries."""
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant)
    ids = list(dict.fromkeys(ranked_ids))[:k]
    ranks = [i for i, key in enumerate(ids, 1) if key in relevant]

    def dcg(positions):
        return sum(1 / math.log2(i + 1) for i in positions)

    ideal = dcg(range(1, min(k, len(relevant)) + 1))
    return {"hit": float(bool(ranks)), "mrr": 1 / ranks[0] if ranks else 0.0,
            "ndcg": dcg(ranks) / ideal if ideal else 0.0}
