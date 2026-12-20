# agent-runtime-eval

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)
![Offline](https://img.shields.io/badge/demos-offline-087F5B)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A small agent runtime you can interrupt, replay, and measure. Compare identical tool proposals with and without deterministic validation, then inspect the calls behind each score.

**中文简介**　一个可离线运行的智能体工程示例。用 SQLite 实现断点恢复与回放，用严格校验和资源锁拦截非法调用，通过混合检索、分域缓存和配对自助法评估运行效果。无需 API 密钥。

## Quickstart

From the repository root with Python 3.11+, Pydantic 2 and pytest installed, run these commands offline.

```sh
python -m agent_runtime_eval demo-graph
python -m agent_runtime_eval demo-rag
python -m agent_runtime_eval benchmark
pytest -v
```

For a fresh environment, install once with `python -m pip install ".[test]"`. This also adds the `agent-runtime-eval` command. Installation needs a package index or local wheels. For Docker, run `docker build -t agent-runtime-eval .` then `docker run --rm --network none agent-runtime-eval demo-rag`.

## Execution model

```mermaid
flowchart LR
  subgraph Runtime
    A[Scripted proposals] --> B[StateGraph]
    B <-->|optional snapshots| C[(SQLite)]
    B -->|guarded| D[Strict schema + repair]
    D --> E[FSM + ordered locks]
    E -->|admit| F[File simulator]
    B -->|baseline| F
    F --> G[Paired traces]
    G --> H[Bootstrap CI + reports]
  end
  subgraph Retrieval
    Q[Query + scope] --> K[Scoped TTL cache]
    K -->|miss| S[Filter metadata]
    S --> L[BM25]
    S --> V[Dense cosine]
    L --> R[RRF]
    V --> R
    R --> K
  end
```

### Pause and replay

`demo-graph` prints

```text
Paused at {'count': 1}
Resumed {'count': 3}
Replayed {'count': 3}
```

[StateGraph](src/agent_runtime_eval/graph.py) implements a synchronous subset of the LangGraph API. Nodes return partial updates. TypedDict fields with an `Annotated` reducer accumulate values. Exactly one branch runs at a time. Each invocation has a step budget.

Use `CheckpointSaver("run.sqlite")` as a context manager and pass it to `graph.compile(saver)`. Start with `app.invoke(initial, config)` where `config = {"configurable": {"thread_id": "job-1"}}`. Reopen the same database and graph and call `app.invoke(None, config)` to continue. Use `app.replay("job-1", 1)` to re-execute after step 1 without modifying history.

Snapshots store JSON state and the next node. A crash between an external write and a checkpoint can repeat a side effect. Use idempotency keys. The [guard](src/agent_runtime_eval/guardrails.py) tracks in-process locks separately. It rejects contention, descending lock order and transitions without a reachable lock-free exit. Its admission updates are local and do not roll back external tool failures.

### Retrieval and memory

`demo-rag` ranks “reimbursement policy” against customer-visible documents. The internal exact match is excluded before ranking.

```text
returns  RRF=0.03252  BM25=2  dense=1
orders  RRF=0.03252  BM25=1  dense=2
Metrics@2 {'hit': 1.0, 'mrr': 1.0, 'ndcg': 1.0}
refund policy within 30 days
{'requests': 1, 'exact': 0, 'similar': 1, 'hit_rate': 1.0, 'tokens_saved': 5}
```

[Retrieval](src/agent_runtime_eval/hybrid_rag.py) sums `1 / (60 + rank)` over positive BM25 and cosine scores above 0.15 respectively. Dense rank breaks ties, followed by ID. The offline encoder sums seeded 128-dimensional word vectors with a small synonym dictionary. Inject a local encoder for broader semantic coverage. Metrics use binary relevance.

Derive domain, access scope and audience from trusted caller context. [Memory](src/agent_runtime_eval/cache_memory.py) partitions entries by these fields. Disable approximate reuse with `allow_similar=False` for sensitive queries. Token savings use caller-supplied costs. The context window pins system instructions and keeps the newest whole messages that fit a configurable token counter.

## What do the guards change?

[16 synthetic tasks](examples/tasks.json) supply a desired write count and a fixed proposal list. Both arms run the same graph and file simulator. Full-Guarded repairs casing once and rejects invalid transitions before dispatch. Missing writes remain missing. The benchmark isolates guard behavior. Retrieval and cache quality are exercised separately.

| Metric | Baseline | Full-Guarded | Change | Paired 95% CI |
|---|---:|---:|---:|---:|
| Task completion | 56.25% | 75.00% | +18.75 pp | [0.00, 37.50] pp |
| Tool call accuracy | 25.00% | 75.00% | +50.00 pp | [25.00, 75.00] pp |
| P95 latency | 0.154 ms | 0.191 ms | +0.037 ms | [−0.007, 0.068] ms |

Local Python 3.13 sample. Completion requires a closed file and the requested write count. Tool call accuracy is the fraction of tasks with an exact executed trace, including order and multiplicity. Latency includes graph construction and dispatch after one warm-up per arm. Arm order alternates. With 16 tasks nearest-rank P95 is the maximum, so timings are noisy.

The [harness](src/agent_runtime_eval/eval_harness.py) resamples task indices jointly 2,000 times with seed 42, recomputing each statistic and taking percentile bounds on Full-Guarded minus Baseline. These intervals describe this small fixture set. The completion interval includes zero.

```sh
python -m agent_runtime_eval benchmark --tasks examples/tasks.json --samples 5000 --seed 7 --out reports
```

Inspect `reports/benchmark.json` for executed and blocked calls and `reports/benchmark.md` for the summary.

## Optional providers

[MockProvider, OpenAIProvider and GeminiProvider](src/agent_runtime_eval/providers.py) expose `complete(prompt)`. Instantiate an HTTP provider with your model ID and set `OPENAI_API_KEY` or `GEMINI_API_KEY` in the environment. Calling it sends the prompt to that provider and may incur charges. Demos and benchmarks use local data only.

[MIT License](LICENSE)
