"""Synchronous, single-dispatch subset of the StateGraph API."""
import json
import sqlite3
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, get_args, get_origin, get_type_hints

START, END = "__start__", "__end__"


@dataclass(frozen=True)
class Snapshot:
    step: int
    node: str
    state: dict


class CheckpointSaver:
    """Append-only snapshots. The primary key prevents silent history forks."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS history (
                thread TEXT, step INTEGER, node TEXT, state TEXT,
                PRIMARY KEY(thread, step))
        """)

    def save(self, thread, step, node, state):
        payload = json.dumps(state, allow_nan=False)
        if json.loads(payload) != state:
            raise ValueError("checkpoint state must round-trip through JSON")
        with self.db:
            self.db.execute("INSERT INTO history VALUES (?, ?, ?, ?)",
                            (thread, step, node, payload))

    def load(self, thread, step=None):
        row = self.db.execute("""
            SELECT step, node, state FROM history
            WHERE thread=? AND (? IS NULL OR step=?) ORDER BY step DESC LIMIT 1
        """, (thread, step, step)).fetchone()
        if row is None:
            raise KeyError((thread, step))
        return Snapshot(row[0], row[1], json.loads(row[2]))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()


class StateGraph:
    def __init__(self, state_schema):
        self.fields = get_type_hints(state_schema, include_extras=True)
        self.reducers = {
            key: get_args(hint)[1] for key, hint in self.fields.items()
            if get_origin(hint) is Annotated and callable(get_args(hint)[1])
        }
        self.nodes, self.edges = {}, {}

    def add_node(self, name, action):
        if name in self.nodes or name in (START, END):
            raise ValueError(name)
        self.nodes[name] = action
        return self

    def add_edge(self, source, target):
        return self.add_conditional_edges(source, lambda _: target, {target: target})

    def add_conditional_edges(self, source, path, path_map):
        if source in self.edges or not path_map:
            raise ValueError(source)
        self.edges[source] = (path, dict(path_map))
        return self

    def compile(self, checkpointer=None):
        if set(self.edges) != set(self.nodes) | {START}:
            raise ValueError("START and every node need one routing rule")
        for _, routes in self.edges.values():
            if set(routes.values()) - set(self.nodes) - {END}:
                raise ValueError("unknown destination")
        return Runtime(deepcopy(self), checkpointer)


class Runtime:
    def __init__(self, graph, saver):
        self.graph, self.saver = graph, saver

    def _next(self, node, state):
        path, routes = self.graph.edges[node]
        return routes[path(deepcopy(state))]

    def invoke(self, input, config=None, *, max_steps=100):
        thread = (config or {}).get("configurable", {}).get("thread_id")
        if self.saver and not thread:
            raise ValueError("checkpoints require configurable.thread_id")
        if input is None:
            if not self.saver:
                raise ValueError("resume requires a saver")
            return self._run(self.saver.load(thread), thread, max_steps)
        if input.keys() - self.graph.fields.keys():
            raise ValueError("unknown input field")
        start = Snapshot(0, self._next(START, input), deepcopy(input))
        if self.saver:
            self.saver.save(thread, 0, start.node, start.state)
        return self._run(start, thread, max_steps)

    def replay(self, thread, step, *, max_steps=100):
        """Re-execute from a snapshot without writing to the original history."""
        if not self.saver:
            raise ValueError("replay requires a saver")
        return self._run(self.saver.load(thread, step), None, max_steps)

    def _run(self, snapshot, thread, budget):
        node, state, step = snapshot.node, snapshot.state, snapshot.step
        while node != END:
            if budget <= 0:
                raise RuntimeError("step limit reached")
            delta = self.graph.nodes[node](deepcopy(state))
            for key, value in delta.items():
                if key not in self.graph.fields:
                    raise KeyError(key)
                reducer = self.graph.reducers.get(key)
                state[key] = reducer(state[key], value) if reducer and key in state else value
            node = self._next(node, state)
            step += 1
            budget -= 1
            if self.saver and thread is not None:
                self.saver.save(thread, step, node, state)
        return state
