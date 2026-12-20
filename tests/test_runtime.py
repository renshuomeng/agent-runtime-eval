import sqlite3
from operator import add
from typing import Annotated, TypedDict

import pytest
from pydantic import BaseModel, ValidationError

from agent_runtime_eval.graph import END, START, CheckpointSaver, StateGraph
from agent_runtime_eval.guardrails import Rejected, SchemaGuard, StateTransitionGuard, Transition


class History(TypedDict):
    events: Annotated[list[int], add]


CONFIG = {"configurable": {"thread_id": "a"}}


def loop(action):
    graph = StateGraph(History).add_node("append", action)
    graph.add_edge(START, "append")
    return graph.add_conditional_edges(
        "append", lambda s: len(s["events"]) < 3, {True: "append", False: END})


def test_disk_resume_after_failure_and_replay(tmp_path):
    path = tmp_path / "run.sqlite"
    calls = []

    def append(state):
        n = len(state["events"])
        calls.append(n)
        state["events"].clear()
        if calls == [0, 1]:
            raise OSError("simulated outage")
        return {"events": [n]}

    with CheckpointSaver(path) as saver:
        with pytest.raises(OSError):
            loop(append).compile(saver).invoke({"events": []}, CONFIG)
    with CheckpointSaver(path) as saver:
        app = loop(append).compile(saver)
        assert saver.load("a").state == {"events": [0]}
        assert app.invoke(None, CONFIG) == {"events": [0, 1, 2]}
        assert app.invoke(None, CONFIG) == {"events": [0, 1, 2]}
        assert calls == [0, 1, 1, 2]
        assert app.replay("a", 2) == {"events": [0, 1, 2]}
        assert calls[-2:] == [2, 2]
        assert saver.load("a").step == 3
        with pytest.raises(sqlite3.IntegrityError):
            app.invoke({"events": []}, CONFIG)
        with pytest.raises(KeyError):
            saver.load("other")


def test_cycle_limit_preserves_progress():
    with CheckpointSaver(":memory:") as saver:
        app = loop(lambda _: {"events": [1]}).compile(saver)
        with pytest.raises(RuntimeError, match="step limit"):
            app.invoke({"events": []}, CONFIG, max_steps=2)
        assert saver.load("a").step == 2
        assert app.invoke(None, CONFIG, max_steps=1)["events"] == [1, 1, 1]


def test_bad_target():
    with pytest.raises(ValueError, match="destination"):
        StateGraph(History).add_edge(START, "missing").compile()


def test_unknown_update():
    with pytest.raises(KeyError):
        loop(lambda _: {"event": []}).compile().invoke({"events": []})


class Output(BaseModel):
    total: int


def test_strict_json_repair():
    guard = SchemaGuard(Output)
    with pytest.raises(ValidationError):
        guard.validate({"total": "3"})
    assert guard.validate('{"total":"3"}', repair=lambda *_: {"total": 3}).total == 3


def test_retry_bound():
    attempts = []
    with pytest.raises(ValidationError):
        SchemaGuard(Output).validate({}, repair=lambda v, e: attempts.append(e), retries=2)
    assert len(attempts) == 2


def test_exclusion_and_release():
    guard = StateTransitionGuard({
        ("idle", "take"): Transition("held", ("A",)),
        ("held", "free"): Transition("done", release=("A",)),
    })
    with pytest.raises(Rejected):
        guard.advance("bob", "free")
    guard.advance("alice", "take")
    with pytest.raises(Rejected, match="busy"):
        guard.advance("bob", "take")
    assert guard.state("bob") == "idle"
    guard.advance("alice", "free")
    assert guard.advance("bob", "take") == "held"


def test_dead_end_with_cycle():
    guard = StateTransitionGuard({
        ("idle", "take"): Transition("held", ("A",)),
        ("held", "wait"): Transition("held"),
        ("held", "leak"): Transition("done"),
    })
    with pytest.raises(Rejected, match="no lock-free exit"):
        guard.advance("a", "take")
    assert guard.state("a") == "idle"


@pytest.mark.parametrize("rule", [
    Transition("done", ("B", "A"), ("A", "B")),
    Transition("done", release=("A",)),
    Transition("done", ("A", "A")),
])
def test_invalid_markings(rule):
    with pytest.raises(Rejected):
        StateTransitionGuard({("idle", "act"): rule}).advance("a", "act")
