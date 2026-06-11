"""Deterministic, offline demo of math-tutor-agent.

Runs the agent on a few bundled problems with a scripted ``FakeLLMClient`` so
the demo prints a reproducible trace without needing an Anthropic API key.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from math_tutor.llm import FakeLLMClient, FakeStep, ToolCall
from math_tutor.problems import load_problems
from math_tutor.tutor import AgentConfig, MathTutor


def _train_distance_script():
    return [
        FakeStep(tool_calls=[ToolCall(id="t1", name="define",
                                       input={"name": "speed", "value_expression": "60"})]),
        FakeStep(tool_calls=[ToolCall(id="t2", name="define",
                                       input={"name": "time", "value_expression": "3.5"})]),
        FakeStep(tool_calls=[ToolCall(id="t3", name="calc",
                                       input={"expression": "speed * time"})]),
        FakeStep(final_text="FINAL ANSWER: 210 miles"),
    ]


def _shirt_discount_script():
    return [
        FakeStep(tool_calls=[ToolCall(id="t1", name="calc",
                                       input={"expression": "40 - 40 * 0.375"})]),
        FakeStep(final_text="FINAL ANSWER: 25 dollars"),
    ]


def _circle_area_script():
    return [
        FakeStep(tool_calls=[ToolCall(id="t1", name="define",
                                       input={"name": "r", "value_expression": "5"})]),
        FakeStep(tool_calls=[ToolCall(id="t2", name="calc",
                                       input={"expression": "pi * r * r"})]),
        FakeStep(final_text="FINAL ANSWER: 78.54 square units"),
    ]


SCRIPTS = {
    "train_distance": _train_distance_script(),
    "shirt_discount": _shirt_discount_script(),
    "circle_area": _circle_area_script(),
}


def main() -> int:
    pset = load_problems()
    for pid, script in SCRIPTS.items():
        problem = pset.get(pid)
        print(f"\n=== {pid} ===")
        print(f"Q: {problem.text}")
        llm = FakeLLMClient(script=script)
        tutor = MathTutor(llm=llm, config=AgentConfig(max_steps=8))
        result = tutor.solve(problem.text)
        for step in result.steps:
            if step.tool_name:
                print(f"  [step {step.step}] {step.tool_name}({step.tool_input}) -> {step.tool_result}")
        print(f"  -> answer text: {result.answer_text}")
        print(f"  -> numeric:     {result.final_numeric}")
        print(f"  -> expected:    {problem.answer}")
        assert abs(result.final_numeric - problem.answer) < 0.01, (
            f"demo regression: {pid} returned {result.final_numeric}, expected {problem.answer}"
        )
    print("\nAll demo problems solved correctly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
