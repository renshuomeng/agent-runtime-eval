import json

import pytest

from agent_runtime_eval import providers
from agent_runtime_eval.eval_harness import Task, benchmark, export, p95, paired_bootstrap, run_task


def test_paired_constant_delta():
    assert paired_bootstrap([1, 40, 1000], [3, 42, 1002]) == [2, 2]


def test_bootstrap_known_endpoints():
    assert paired_bootstrap([0, 1], [1, 0], samples=500) == [-1, 1]
    assert p95(list(range(20))) == 18
    assert paired_bootstrap([2, 5], [3, 6], p95) == [1, 1]


def test_unaligned_pairs():
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])


def test_repair_and_reject_before_dispatch():
    task = Task(id="x", writes=1, proposals=["write", "open", "bad", "WRITE", "close"])
    full = run_task(task, True)
    assert full["blocked"] == ["write", "bad"]
    assert full["calls"] == ["open", "write", "close"]
    assert full["completion"] == full["tool_accuracy"] == 1
    assert run_task(task, False)["completion"] == 0


def test_missing_operation_stays_missing():
    task = Task(id="x", writes=2, proposals=["open", "write", "close"])
    assert run_task(task, True)["completion"] == 0


def test_export(tmp_path):
    report = benchmark(samples=100)
    md = export(report, tmp_path)
    assert json.loads((tmp_path / "benchmark.json").read_text()) == report
    assert (tmp_path / "benchmark.md").read_text() == md
    assert report["tasks"] == len(report["traces"]) == 16
    assert report["metrics"]["completion"]["delta"] == 3 / 16
    assert report["metrics"]["tool_accuracy"]["delta"] == 8 / 16


def test_http_contracts_without_network(monkeypatch):
    def fake(url, headers, body):
        if "Authorization" in headers:
            assert headers["Authorization"] == "Bearer test"
            assert body["messages"][0]["content"] == "hi"
            return {"choices": [{"message": {"content": "hello"}}]}
        assert headers["x-goog-api-key"] == "test"
        assert url.endswith("model:generateContent")
        return {"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(providers, "_post", fake)
    for provider in (providers.OpenAIProvider, providers.GeminiProvider):
        assert provider("model").complete("hi") == "hello"
