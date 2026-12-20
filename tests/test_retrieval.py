import math
from dataclasses import replace

import pytest

from agent_runtime_eval.cache_memory import QueryCache, compact
from agent_runtime_eval.hybrid_rag import Document, HybridRetriever, Scope, retrieval_metrics

PUBLIC = Scope("shop", "public", "customer")
RETURNS = Document("returns", "refund policy within 30 days", PUBLIC)
ORDERS = Document("orders", "shipping policy for packages", PUBLIC)


@pytest.mark.parametrize("other", [
    replace(PUBLIC, access_scope="private"),
    replace(PUBLIC, audience="employee"),
    replace(PUBLIC, domain="finance"),
])
def test_isolation_including_ranks_and_cache(other):
    hidden = Document("hidden", "refund policy", other)
    expected = HybridRetriever([RETURNS]).search("refund policy", scope=PUBLIC)
    assert expected
    actual = HybridRetriever([hidden, RETURNS]).search("refund policy", scope=PUBLIC)
    assert actual == expected
    cache = QueryCache()
    cache.put("refund", "secret", scope=other, tokens=10)
    assert cache.get("refund", scope=PUBLIC) is None
    assert cache.get("reimbursement", scope=PUBLIC) is None


def test_rrf_tie_prefers_dense():
    hits = HybridRetriever([ORDERS, RETURNS]).search("reimbursement policy", scope=PUBLIC)
    assert [(h.doc.id, h.lexical_rank, h.dense_rank) for h in hits] == [
        ("returns", 2, 1), ("orders", 1, 2)]
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_dense_only():
    hit, = HybridRetriever([Document("r", "refund", PUBLIC)]).search(
        "reimburse", scope=PUBLIC)
    assert hit.lexical_rank is None and hit.dense_rank == 1


def test_binary_metrics_cutoff():
    ids = ["x", "a", "b"]
    result = retrieval_metrics(ids, {"a", "b"}, 2)
    assert result["hit"] == 1 and result["mrr"] == 0.5
    assert result["ndcg"] == pytest.approx(1 / (math.log2(3) + 1))
    assert not any(retrieval_metrics(ids, {"a"}, 1).values())


def test_ttl_and_savings():
    now = [0]
    cache = QueryCache(ttl=2, clock=lambda: now[0])
    cache.put("refund", "ok", scope=PUBLIC, tokens=11)
    assert cache.get("refund", scope=PUBLIC) == "ok"
    assert cache.get("reimburse", scope=PUBLIC, allow_similar=False) is None
    assert cache.get("reimburse", scope=PUBLIC) == "ok"
    now[0] = 2
    assert cache.get("refund", scope=PUBLIC) is None
    assert cache.stats() == dict(requests=4, exact=1, similar=1, hit_rate=0.5, tokens_saved=22)


def test_lru():
    cache = QueryCache(capacity=2)
    for key in "abac":
        cache.put(key, key, scope=PUBLIC, tokens=1)
    assert cache.get("b", scope=PUBLIC, allow_similar=False) is None
    assert cache.get("a", scope=PUBLIC) == "a"


def test_pinned_context():
    messages = [{"role": "system", "content": "be kind"},
                {"role": "user", "content": "old text"},
                {"role": "user", "content": "new"}]
    assert compact(messages, 3) == messages[::2]
    with pytest.raises(ValueError):
        compact(messages, 1)
