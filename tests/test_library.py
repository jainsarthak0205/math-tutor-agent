"""Library tests for math-tutor-agent.

All tests run offline. The agentic loop is exercised through
FakeLLMClient — no Anthropic API key is required.

Heavy on:
  - safe-calculator correctness (positive cases) and refusal (negative cases)
  - Ground-truth answers on all 18 bundled word problems (`safe_calc`
    against the canonical solution expression must equal the stored
    `answer` exactly).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from math_tutor.calc import ALLOWED_FUNCTIONS, CalcError, safe_calc
from math_tutor.llm import FakeLLMClient, FakeStep, ToolCall
from math_tutor.problems import (
    Problem,
    ProblemSet,
    bundled_problems_path,
    load_problems,
)
from math_tutor.tutor import (
    AgentConfig,
    MathTutor,
    TOOL_DEFINITIONS,
    extract_final_numeric,
)


PKG_ROOT = Path(__file__).resolve().parents[1]


# ---------- safe_calc ----------

@pytest.mark.parametrize("expr,expected", [
    ("1 + 1", 2.0),
    ("3 * 4 - 2", 10.0),
    ("12 / 5", 2.4),
    ("12 // 5", 2.0),
    ("12 % 5", 2.0),
    ("2 ** 10", 1024.0),
    ("(3 + 4) * 5", 35.0),
    ("-7 + 3", -4.0),
    ("+7 * -1", -7.0),
    ("sqrt(9 ** 2 + 12 ** 2)", 15.0),
    ("min(3, 5, 1)", 1.0),
    ("max(3, 5, 1)", 5.0),
    ("abs(-7.5)", 7.5),
    ("round(3.456, 2)", 3.46),
    ("floor(3.9)", 3.0),
    ("ceil(3.1)", 4.0),
    ("pow(2, 8)", 256.0),
])
def test_safe_calc_positive(expr, expected):
    assert safe_calc(expr) == pytest.approx(expected, rel=1e-9)


def test_safe_calc_constants():
    assert safe_calc("pi") == pytest.approx(math.pi)
    assert safe_calc("e") == pytest.approx(math.e)
    assert safe_calc("tau") == pytest.approx(math.tau)


def test_safe_calc_variables():
    assert safe_calc("speed * time", variables={"speed": 60, "time": 3.5}) == 210.0


def test_safe_calc_variables_with_constants():
    # Variables override builtin constants in the local scope.
    assert safe_calc("pi * r ** 2", variables={"r": 5}) == pytest.approx(78.5398163, abs=1e-6)


def test_safe_calc_rejects_empty():
    for bad in ["", "   "]:
        with pytest.raises(CalcError):
            safe_calc(bad)


def test_safe_calc_rejects_non_string():
    with pytest.raises(CalcError):
        safe_calc(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_expr", [
    "__import__('os')",         # builtin call not allowed
    "open('/etc/passwd')",      # name lookup not in scope
    "[1, 2, 3]",                # list literal
    "(1, 2, 3)",                # tuple literal
    "{'a': 1}",                 # dict literal
    "x[0]",                     # subscript
    "x.attr",                   # attribute
    "a + b",                    # undefined names
    "lambda x: x",              # lambda
    "x or y",                   # boolean op
    "1 == 1",                   # comparison
    "print(1)",                 # not in whitelist
])
def test_safe_calc_rejects_unsafe(bad_expr):
    with pytest.raises(CalcError):
        safe_calc(bad_expr)


def test_safe_calc_rejects_keyword_args_in_calls():
    with pytest.raises(CalcError):
        safe_calc("round(3.5, ndigits=1)")


def test_safe_calc_zero_division():
    with pytest.raises(CalcError) as e:
        safe_calc("1 / 0")
    assert "division by zero" in str(e.value)


def test_safe_calc_function_as_value_errors_helpfully():
    """Using `sqrt` as a value instead of calling it should error with a
    helpful hint, not crash."""
    with pytest.raises(CalcError) as e:
        safe_calc("sqrt + 1")
    assert "call it" in str(e.value)


def test_safe_calc_rejects_non_numeric_constants():
    with pytest.raises(CalcError):
        safe_calc("'hello'")


def test_allowed_functions_is_complete():
    expected = {
        "sqrt", "abs", "round", "min", "max",
        "log", "log10", "log2", "exp",
        "sin", "cos", "tan",
        "floor", "ceil", "pow",
    }
    assert set(ALLOWED_FUNCTIONS) == expected


# ---------- problems ----------

def test_bundled_problem_set_loads():
    pset = load_problems()
    assert len(pset) == 18
    assert "train_distance" in pset.ids()


def test_problem_set_get_unknown_raises():
    pset = load_problems()
    with pytest.raises(ValueError):
        pset.get("ghost")


def test_problem_set_categories():
    pset = load_problems()
    cats = pset.categories()
    # The bundled set covers several distinct categories.
    assert "rate_distance" in cats
    assert "geometry" in cats
    assert "percentage" in cats
    assert "algebra" in cats


def test_problem_set_rejects_empty():
    with pytest.raises(ValueError):
        ProblemSet([])


def test_bundled_path_exists():
    assert bundled_problems_path().exists()


# ---------- ground truth: every bundled problem's reference computation
# matches its stored answer.
#
# `CANONICAL` maps each problem id to (expression, variables) such that
# `safe_calc(expression, variables=variables)` produces the stored
# answer. This is the canonical solution path the agent should follow.

CANONICAL = {
    "train_distance":        ("speed * time",                  {"speed": 60, "time": 3.5}),
    "rectangle_area":        ("length * width",                {"length": 12, "width": 7}),
    "circle_area":           ("round(pi_val * r ** 2, 2)",     {"pi_val": 3.14159, "r": 5}),
    "apples_share":          ("total - total/3 - total/4",     {"total": 24}),
    "shirt_discount":        ("price * (1 - 0.25) - 5",        {"price": 40}),
    "consecutive_evens":     ("(84 - 6) / 3",                  {}),
    "pythagorean":           ("sqrt(9 ** 2 + 12 ** 2)",        {}),
    "two_cars_perpendicular":("sqrt((40*t)**2 + (30*t)**2)",   {"t": 2}),
    "simple_interest":       ("p + p * r * t",                 {"p": 2000, "r": 0.04, "t": 3}),
    "average_speed":         ("(120 + 180) / (2 + 3)",         {}),
    "ratio_mix":             ("flour * 2 / 5",                 {"flour": 30}),
    "age_problem":           ("ben_now * 3",                   {"ben_now": 8}),  # Anna=3b; b+8=2*(3b-...) solve → ben=8
    "marbles_left":          ("total * (1 - 0.35 - 0.25)",     {"total": 240}),
    "tank_fill":             ("1 / (1/a + 1/b)",               {"a": 6, "b": 12}),
    "triangle_area":         ("base * height / 2",             {"base": 14, "height": 9}),
    "cube_volume":           ("edge ** 3",                     {"edge": 4}),
    "ticket_revenue":        ("adults * adult_price + kids * kid_price",
                              {"adults": 320, "adult_price": 12, "kids": 180, "kid_price": 7}),
    "percent_change":        ("round((new - old) / old * 100, 1)",
                              {"new": 100, "old": 80}),
}


@pytest.mark.parametrize("problem_id", list(CANONICAL.keys()))
def test_canonical_solution_matches_stored_answer(problem_id):
    """For every bundled problem, the canonical math reproduces the answer.

    This is the ground-truth assertion the agent's tools are tested against
    — it pins both the problem corpus and the safe-calculator semantics."""
    pset = load_problems()
    problem = pset.get(problem_id)
    expression, variables = CANONICAL[problem_id]
    computed = safe_calc(expression, variables=variables)
    assert computed == pytest.approx(problem.answer, abs=0.01), (
        f"{problem_id}: expected {problem.answer}, computed {computed}"
    )


# ---------- extract_final_numeric ----------

def test_extract_final_numeric_marker():
    assert extract_final_numeric("FINAL ANSWER: 42 miles") == 42.0


def test_extract_final_numeric_case_insensitive():
    assert extract_final_numeric("final answer: 3.14") == 3.14


def test_extract_final_numeric_negative_and_scientific():
    assert extract_final_numeric("FINAL ANSWER: -1.5e2") == -150.0


def test_extract_final_numeric_falls_back_to_last_number():
    assert extract_final_numeric("After 3 hours at 60 mph, distance is 180.") == 180.0


def test_extract_final_numeric_returns_none_when_empty():
    assert extract_final_numeric("") is None
    assert extract_final_numeric("no numbers here") is None


# ---------- tool definitions ----------

def test_tool_definitions_complete():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert names == {"calc", "define", "recall", "verify", "take_note"}
    for t in TOOL_DEFINITIONS:
        assert "description" in t and len(t["description"]) > 0
        assert t["input_schema"]["type"] == "object"


# ---------- agent loop with FakeLLMClient ----------

def test_tutor_solves_train_distance():
    """Canonical trace: define -> define -> calc -> verify -> final answer."""
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(
            id="t1", name="define",
            input={"name": "speed", "value_expression": "60"},
        )]),
        FakeStep(tool_calls=[ToolCall(
            id="t2", name="define",
            input={"name": "time", "value_expression": "3.5"},
        )]),
        FakeStep(tool_calls=[ToolCall(
            id="t3", name="calc",
            input={"expression": "speed * time"},
        )]),
        FakeStep(tool_calls=[ToolCall(
            id="t4", name="verify",
            input={"expected_expression": "210", "computed_expression": "speed * time"},
        )]),
        FakeStep(final_text="FINAL ANSWER: 210 miles"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("A train travels at 60 mph for 3.5 hours. How far?")
    assert result.final_numeric == 210.0
    assert result.variables == {"speed": 60.0, "time": 3.5}
    assert result.n_tool_calls == 4
    # The verify step's result was a YES match
    verify_step = next(s for s in result.steps if s.tool_name == "verify")
    assert "match=YES" in verify_step.tool_result
    assert not verify_step.is_error


def test_tutor_verify_mismatch_marks_is_error():
    """When verify's two sides disagree, the step is marked is_error=True so
    the LLM sees a clear signal."""
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(
            id="t1", name="verify",
            input={"expected_expression": "210", "computed_expression": "200"},
        )]),
        FakeStep(final_text="I miscalculated. FINAL ANSWER: 210"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.steps[0].is_error is True
    assert "match=NO" in result.steps[0].tool_result


def test_tutor_define_persists_across_calls():
    """A variable defined in turn 1 must be visible to calls in turn 2."""
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(
            id="t1", name="define",
            input={"name": "x", "value_expression": "5"},
        )]),
        FakeStep(tool_calls=[ToolCall(
            id="t2", name="calc",
            input={"expression": "x * 2 + 1"},
        )]),
        FakeStep(final_text="FINAL ANSWER: 11"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    calc_step = next(s for s in result.steps if s.tool_name == "calc")
    assert calc_step.tool_result == "11.0"
    assert result.variables == {"x": 5.0}


def test_tutor_define_with_compound_value_expression():
    """`define(area, "length * width")` should compute the right-hand side
    through calc, using existing variables."""
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(id="t1", name="define",
                                       input={"name": "length", "value_expression": "12"})]),
        FakeStep(tool_calls=[ToolCall(id="t2", name="define",
                                       input={"name": "width", "value_expression": "7"})]),
        FakeStep(tool_calls=[ToolCall(id="t3", name="define",
                                       input={"name": "area",
                                              "value_expression": "length * width"})]),
        FakeStep(final_text="FINAL ANSWER: 84 cm^2"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.variables == {"length": 12.0, "width": 7.0, "area": 84.0}


def test_tutor_recall_undefined_variable_errors():
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(id="t1", name="recall", input={"name": "ghost"})]),
        FakeStep(final_text="(no answer)"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.steps[0].is_error
    assert "not defined" in result.steps[0].tool_result


def test_tutor_define_rejects_bad_names():
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(id="t1", name="define",
                                       input={"name": "123bad", "value_expression": "1"})]),
        FakeStep(final_text="oops"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.steps[0].is_error
    assert "invalid variable name" in result.steps[0].tool_result


def test_tutor_define_rejects_shadowing_builtin_function():
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(id="t1", name="define",
                                       input={"name": "sqrt", "value_expression": "1"})]),
        FakeStep(final_text="oops"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.steps[0].is_error
    assert "shadow" in result.steps[0].tool_result


def test_tutor_calc_safe_eval_rejection_surfaces_as_error():
    """If the LLM submits an unsafe expression, the calc tool returns
    is_error=True with a CalcError message — the agent shouldn't crash."""
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(
            id="t1", name="calc",
            input={"expression": "__import__('os').system('rm -rf /')"},
        )]),
        FakeStep(final_text="That's a security violation."),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.steps[0].is_error
    assert "error:" in result.steps[0].tool_result


def test_tutor_take_note_populates_notes():
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(id="t1", name="take_note",
                                       input={"text": "first note"})]),
        FakeStep(tool_calls=[ToolCall(id="t2", name="take_note",
                                       input={"text": "second note"})]),
        FakeStep(final_text="FINAL ANSWER: 0"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.notes == ["first note", "second note"]


def test_tutor_respects_max_steps():
    forever = lambda hist: FakeStep(  # noqa: E731
        tool_calls=[ToolCall(id=f"loop_{len(hist)}", name="calc",
                              input={"expression": "1"})]
    )
    fake = FakeLLMClient(script=forever)
    tutor = MathTutor(llm=fake, config=AgentConfig(max_steps=3))
    result = tutor.solve("loop")
    assert result.stopped_at_max_steps
    assert result.n_tool_calls == 3
    assert result.final_numeric is None


def test_tutor_rejects_empty_question():
    fake = FakeLLMClient(script=[])
    tutor = MathTutor(llm=fake)
    with pytest.raises(ValueError):
        tutor.solve("")


def test_tutor_unknown_tool_errors_cleanly():
    fake = FakeLLMClient(script=[
        FakeStep(tool_calls=[ToolCall(id="t1", name="differentiate", input={})]),
        FakeStep(final_text="no such tool"),
    ])
    tutor = MathTutor(llm=fake)
    result = tutor.solve("placeholder")
    assert result.steps[0].is_error
    assert "unknown tool" in result.steps[0].tool_result


# ---------- CLI ----------

def _run_cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "math_tutor", *args],
        cwd=PKG_ROOT,
        env={**os.environ, "PYTHONPATH": str(PKG_ROOT)},
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_cli_calc_basic():
    r = _run_cli("calc", "(3+4)*5")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "35.0"


def test_cli_calc_unsafe_returns_nonzero():
    r = _run_cli("calc", "__import__('os')")
    assert r.returncode != 0


def test_cli_problems_json():
    r = _run_cli("problems", "--json")
    assert r.returncode == 0, r.stderr
    problems = json.loads(r.stdout)
    assert len(problems) == 18
    assert any(p["id"] == "train_distance" for p in problems)


def test_cli_solve_without_api_key_errors_clearly():
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env["PYTHONPATH"] = str(PKG_ROOT)
    r = subprocess.run(
        [sys.executable, "-m", "math_tutor", "solve", "--problem-id", "train_distance"],
        cwd=PKG_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 2
    assert "ANTHROPIC_API_KEY" in r.stderr


def test_cli_solve_requires_question_or_problem_id():
    r = _run_cli("solve")
    assert r.returncode != 0
    assert "problem-id" in r.stderr or "question" in r.stderr
