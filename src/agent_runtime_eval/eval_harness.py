"""Paired, end-to-end microbenchmark on a deterministic file simulator."""
import json
import math
import random
import sysconfig
import time
from operator import add
from pathlib import Path
from statistics import mean
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .graph import END, START, StateGraph
from .guardrails import Rejected, SchemaGuard, StateTransitionGuard, Transition
from .providers import MockProvider


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    writes: int = Field(ge=0)
    proposals: list[str] = Field(min_length=1)


class Call(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["open", "write", "close"]


class State(TypedDict):
    cursor: int
    opened: bool
    closed: bool
    writes: int
    calls: Annotated[list[str], add]
    blocked: Annotated[list[str], add]


def run_task(task, guarded):
    start = time.perf_counter_ns()
    provider = MockProvider(json.dumps(task.proposals))
    proposals = json.loads(provider.complete(f"Write {task.writes} records and close"))
    if guarded:
        schema = SchemaGuard(Call)
        fsm = StateTransitionGuard({
            ("idle", "open"): Transition("active", acquire=("file",)),
            ("active", "write"): Transition("active"),
            ("active", "close"): Transition("done", release=("file",)),
        })

    def dispatch(state):
        index = state["cursor"]
        action = proposals[index]
        change = {"cursor": index + 1}
        if guarded:
            try:
                call = schema.validate({"action": action}, repair=lambda v, err: {
                    "action": v["action"].lower()
                })
                action = call.action
                fsm.advance(task.id, action)
            except (ValidationError, Rejected):
                return {**change, "blocked": [action]}

        # The simulator ignores invalid operations but records every attempted call.
        change["calls"] = [action]
        if action == "open":
            change.update(opened=True, closed=False)
        elif state["opened"] and action == "write":
            change["writes"] = state["writes"] + 1
        elif state["opened"] and action == "close":
            change.update(opened=False, closed=True)
        return change

    graph = StateGraph(State).add_node("dispatch", dispatch).add_edge(START, "dispatch")
    graph.add_conditional_edges("dispatch", lambda s: s["cursor"] < len(proposals),
                                {True: "dispatch", False: END})
    result = graph.compile().invoke(dict(cursor=0, opened=False, closed=False, writes=0,
                                         calls=[], blocked=[]), max_steps=len(proposals))
    elapsed = (time.perf_counter_ns() - start) / 1e6
    expected = ["open"] + ["write"] * task.writes + ["close"]
    return {"completion": int(result["closed"] and result["writes"] == task.writes),
            "tool_accuracy": int(result["calls"] == expected), "latency_ms": elapsed,
            "calls": result["calls"], "blocked": result["blocked"]}


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def paired_bootstrap(baseline, full, statistic=mean, *, samples=2000, seed=42):
    """Percentile CI for statistic(full) - statistic(baseline), paired by task."""
    if not baseline or len(baseline) != len(full) or samples < 1:
        raise ValueError("require nonempty aligned pairs and positive samples")
    rng = random.Random(seed)
    n = len(full)
    deltas = []
    for _ in range(samples):
        indices = rng.choices(range(n), k=n)
        deltas.append(statistic([full[i] for i in indices])
                      - statistic([baseline[i] for i in indices]))
    deltas.sort()
    return [deltas[round(q * (samples - 1))] for q in (0.025, 0.975)]


def default_tasks():
    checkout = Path(__file__).resolve().parents[2] / "examples" / "tasks.json"
    if checkout.is_file():
        return checkout
    return Path(sysconfig.get_path("data")) / "share" / "agent-runtime-eval" / "tasks.json"


def benchmark(path=None, *, seed=42, samples=2000):
    tasks = TypeAdapter(list[Task]).validate_json((path or default_tasks()).read_bytes())
    if not tasks or len({t.id for t in tasks}) != len(tasks):
        raise ValueError("require tasks with distinct IDs")
    # Warm imports and schema caches outside the timed sample.
    for arm in (False, True):
        run_task(tasks[0], arm)
    rows = []
    for i, task in enumerate(tasks):
        row = {"id": task.id, "writes": task.writes}
        for guarded in ((False, True) if i % 2 == 0 else (True, False)):
            row["full" if guarded else "baseline"] = run_task(task, guarded)
        rows.append(row)
    metrics = {}
    for name, stat in (("completion", mean), ("tool_accuracy", mean), ("p95_ms", p95)):
        key = "latency_ms" if name == "p95_ms" else name
        a, b = ([r[arm][key] for r in rows] for arm in ("baseline", "full"))
        metrics[name] = {"baseline": stat(a), "full": stat(b), "delta": stat(b) - stat(a),
                         "ci95": paired_bootstrap(a, b, stat, samples=samples, seed=seed)}
    return dict(tasks=len(rows), samples=samples, seed=seed, metrics=metrics, traces=rows)


def export(report, out):
    lines = ["# Offline benchmark", "",
             f"{report['tasks']} pairs, {report['samples']} resamples, seed {report['seed']}",
             "", "| Metric | Baseline | Full-Guarded | Delta | Paired 95% CI |",
             "|---|---:|---:|---:|---:|"]
    labels = {"completion": "Task completion", "tool_accuracy": "Tool call accuracy",
              "p95_ms": "P95 latency (ms)"}
    for name, m in report["metrics"].items():
        fmt = ".3f" if name == "p95_ms" else ".2%"
        lo, hi = m["ci95"]
        lines.append(f"| {labels[name]} | {m['baseline']:{fmt}} | {m['full']:{fmt}} "
                     f"| {m['delta']:+{fmt}} | [{lo:{fmt}}, {hi:{fmt}}] |")
    out.mkdir(parents=True, exist_ok=True)
    markdown = "\n".join(lines) + "\n"
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    (out / "benchmark.md").write_text(markdown, encoding="utf8")
    return markdown
