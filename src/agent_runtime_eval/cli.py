"""Offline command line entry points."""
import argparse
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

from .cache_memory import QueryCache
from .eval_harness import benchmark, export
from .graph import START, END, CheckpointSaver, StateGraph
from .hybrid_rag import Document, HybridRetriever, Scope, retrieval_metrics


class Counter(TypedDict):
    count: Annotated[int, add]


def demo_graph():
    graph = StateGraph(Counter).add_node("tick", lambda _: {"count": 1})
    graph.add_edge(START, "tick").add_conditional_edges(
        "tick", lambda s: s["count"] < 3, {True: "tick", False: END})
    config = {"configurable": {"thread_id": "demo"}}
    with CheckpointSaver(":memory:") as saver:
        app = graph.compile(saver)
        try:
            app.invoke({"count": 0}, config, max_steps=1)
        except RuntimeError as exc:
            if str(exc) != "step limit reached":
                raise
        print("Paused at", saver.load("demo").state)
        print("Resumed", app.invoke(None, config))
        print("Replayed", app.replay("demo", 1))


def demo_rag():
    public = Scope("shop", "public", "customer")
    docs = [Document("returns", "refund policy within 30 days", public),
            Document("orders", "shipping policy for packages", public),
            Document("internal", "reimbursement policy", Scope("shop", "private", "staff"))]
    query = "reimbursement policy"
    hits = HybridRetriever(docs).search(query, scope=public, k=2)
    for hit in hits:
        print(f"{hit.doc.id}  RRF={hit.score:.5f}  BM25={hit.lexical_rank}  dense={hit.dense_rank}")
    print("Metrics@2", retrieval_metrics([h.doc.id for h in hits], {"returns"}, 2))
    cache = QueryCache()
    cache.put(query, hits[0].doc.text, scope=public, tokens=5)
    print(cache.get("refund policy", scope=public))
    print(cache.stats())


def main():
    parser = argparse.ArgumentParser(prog="agent-runtime-eval")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("benchmark", help="compare paired tool traces")
    bench.add_argument("--tasks", type=Path)
    bench.add_argument("--out", type=Path, default=Path("reports"))
    bench.add_argument("--samples", type=int, default=2000)
    bench.add_argument("--seed", type=int, default=42)
    commands.add_parser("demo-graph", help="pause, resume and replay a counter")
    commands.add_parser("demo-rag", help="rank visible documents and reuse a result")
    args = parser.parse_args()
    if args.command == "benchmark":
        print(export(benchmark(args.tasks, seed=args.seed, samples=args.samples), args.out))
    elif args.command == "demo-graph":
        demo_graph()
    else:
        demo_rag()
