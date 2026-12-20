"""Bounded in-process memory for one conversational worker."""
import time
from collections import OrderedDict
from dataclasses import dataclass

from .hybrid_rag import Scope, cosine, embed, words


def compact(messages, budget, count=lambda text: len(words(text))):
    """Keep a contiguous suffix of whole messages, including pinned system messages."""
    pinned = [m for m in messages if m["role"] == "system"]
    remaining = budget - sum(count(m["content"]) for m in pinned)
    if remaining < 0:
        raise ValueError("system instructions exceed budget")
    tail = []
    for m in reversed(messages):
        if m["role"] == "system":
            continue
        remaining -= count(m["content"])
        if remaining < 0:
            break
        tail.append(m)
    return pinned + tail[::-1]


@dataclass
class Entry:
    value: str
    expires: float
    tokens: int
    vector: list[float]


class QueryCache:
    def __init__(self, ttl=60, threshold=0.95, capacity=128, clock=time.monotonic,
                 encoder=embed):
        if ttl <= 0 or capacity < 1 or not 0 < threshold <= 1:
            raise ValueError("invalid cache settings")
        self.ttl, self.threshold, self.capacity = ttl, threshold, capacity
        self.clock, self.encoder = clock, encoder
        self.entries = OrderedDict()
        self.requests = self.exact = self.similar = self.saved = 0

    def _expire(self):
        now = self.clock()
        for key in list(self.entries):
            if self.entries[key].expires <= now:
                del self.entries[key]

    def put(self, query, value, *, scope: Scope, tokens):
        if tokens < 0:
            raise ValueError("negative cost")
        self._expire()
        key = scope, query
        self.entries[key] = Entry(value, self.clock() + self.ttl, tokens, self.encoder(query))
        self.entries.move_to_end(key)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def get(self, query, *, scope: Scope, allow_similar=True):
        self._expire()
        self.requests += 1
        key = scope, query
        if key in self.entries:
            self.exact += 1
        elif allow_similar:
            vector = self.encoder(query)
            scores = ((cosine(vector, e.vector), k) for k, e in self.entries.items()
                      if k[0] == scope)
            score, key = max(scores, default=(0, None), key=lambda pair: pair[0])
            if score < self.threshold:
                return None
            self.similar += 1
        else:
            return None
        self.entries.move_to_end(key)
        self.saved += self.entries[key].tokens
        return self.entries[key].value

    def stats(self):
        return {"requests": self.requests, "exact": self.exact, "similar": self.similar,
                "hit_rate": (self.exact + self.similar) / max(1, self.requests),
                "tokens_saved": self.saved}
