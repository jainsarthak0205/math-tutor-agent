"""HTTP API tests for math-tutor-agent."""
from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    sys.modules.pop("math_tutor.api", None)
    from math_tutor import api  # noqa: WPS433
    return TestClient(api.app), api


def _inject_fake_llm(api_mod, steps):
    from math_tutor.llm import FakeLLMClient
    api_mod.state.llm = FakeLLMClient(script=steps)


def test_health(client):
    c, _ = client
    assert c.get("/health").json() == {"status": "ok"}


def test_info(client):
    c, _ = client
    body = c.get("/info").json()
    assert body["n_problems"] == 18
    assert "geometry" in body["categories"]
    assert body["model"] == "claude-opus-4-8"


def test_problems_list(client):
    c, _ = client
    body = c.get("/problems").json()
    assert len(body["problems"]) == 18


def test_get_problem(client):
    c, _ = client
    body = c.get("/problems/train_distance").json()
    assert body["id"] == "train_distance"
    assert body["answer"] == 210.0


def test_get_problem_unknown_returns_404(client):
    c, _ = client
    assert c.get("/problems/ghost").status_code == 404


def test_calc_endpoint_simple(client):
    c, _ = client
    body = c.post("/calc", json={"expression": "2 + 3 * 4"}).json()
    assert body["result"] == 14.0


def test_calc_with_variables(client):
    c, _ = client
    body = c.post("/calc", json={
        "expression": "speed * time",
        "variables": {"speed": 60, "time": 3.5},
    }).json()
    assert body["result"] == 210.0


def test_calc_rejects_unsafe_with_400(client):
    c, _ = client
    r = c.post("/calc", json={"expression": "__import__('os')"})
    assert r.status_code == 400


def test_solve_with_fake_llm(client):
    c, api = client
    from math_tutor.llm import FakeStep, ToolCall
    _inject_fake_llm(api, [
        FakeStep(tool_calls=[ToolCall(id="t1", name="define",
                                       input={"name": "speed", "value_expression": "60"})]),
        FakeStep(tool_calls=[ToolCall(id="t2", name="define",
                                       input={"name": "time", "value_expression": "3.5"})]),
        FakeStep(tool_calls=[ToolCall(id="t3", name="calc",
                                       input={"expression": "speed * time"})]),
        FakeStep(final_text="FINAL ANSWER: 210 miles"),
    ])
    r = c.post("/solve", json={"problem_id": "train_distance", "show_trace": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["final_numeric"] == 210.0
    assert body["variables"]["speed"] == 60.0
    assert body["variables"]["time"] == 3.5
    assert body["n_tool_calls"] == 3


def test_solve_with_custom_question(client):
    c, api = client
    from math_tutor.llm import FakeStep
    _inject_fake_llm(api, [FakeStep(final_text="FINAL ANSWER: 42")])
    r = c.post("/solve", json={"question": "what's the answer to everything?"})
    assert r.status_code == 200
    body = r.json()
    assert body["final_numeric"] == 42.0


def test_solve_requires_problem_id_or_question(client):
    c, api = client
    from math_tutor.llm import FakeLLMClient
    # Ensure the LLM doesn't 503 before the validation runs.
    api.state.llm = FakeLLMClient(script=[])
    r = c.post("/solve", json={})
    assert r.status_code == 422


def test_solve_unknown_problem_returns_404(client):
    c, api = client
    from math_tutor.llm import FakeLLMClient
    api.state.llm = FakeLLMClient(script=[])
    r = c.post("/solve", json={"problem_id": "ghost"})
    assert r.status_code == 404


def test_solve_without_api_key_returns_503(client, monkeypatch):
    c, api = client
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    api.state.llm = None
    r = c.post("/solve", json={"problem_id": "train_distance"})
    assert r.status_code == 503
