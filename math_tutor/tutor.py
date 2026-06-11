"""MathTutor — multi-step word-problem agent.

Tools:
  - calc(expression)                 : safe AST-based math eval
  - define(name, value_expression)   : bind a name to a number (right-hand side runs through calc)
  - recall(name)                     : look up a previously-defined name
  - verify(expected_expression, computed_expression) : a structured self-check; both sides go through calc
  - take_note(text)                  : scratchpad surfaced in result.notes

The agent runs a manual agentic loop on top of a pluggable LLM client.
Variables defined via `define` persist across all subsequent tool calls
for the current question — that's the agent's working memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from math_tutor.calc import ALLOWED_FUNCTIONS, CalcError, safe_calc
from math_tutor.llm import LLMClient, ToolCall


SYSTEM_PROMPT = """You are a careful math tutor. Solve the user's word problem step by step using your tools.

Tools:
  - `calc(expression)` — evaluate a numerical expression. Supports +, -, *, /, //, %, **, parentheses,
    and the functions sqrt, abs, round, min, max, log, log10, log2, exp, sin, cos, tan, floor, ceil,
    pow. The constants pi, e, tau are available without declaring them.
  - `define(name, value_expression)` — give a named handle to an intermediate quantity (e.g. define
    `speed`=60, then later `time*speed`). The right-hand side is evaluated via `calc` and can refer
    to previously-defined variables.
  - `recall(name)` — read back a previously defined value.
  - `verify(expected_expression, computed_expression)` — a structured self-check. Both sides are
    evaluated via calc and compared. Use this BEFORE finalising your answer to catch arithmetic
    errors.
  - `take_note(text)` — record one finding per call.

Method:
  1. Read the problem carefully. Identify the known quantities and the unknown to solve for.
  2. For each known quantity, call `define(name, value)`. Use descriptive names (`speed`, not `x`).
  3. Express the unknown in terms of the knowns and call `calc`.
  4. Always call `verify(expected_expression, computed_expression)` before answering. The two
     expressions must compute to the same number. Use this to catch off-by-one and unit-conversion mistakes.
  5. State the final answer with units (when given) on the last line, in the form:
        FINAL ANSWER: <number> <unit>

Be terse. No preamble. Start with `define` or `calc`."""


# ---------- tool definitions ----------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "calc",
        "description": (
            "Safely evaluate a numerical expression. Supports +, -, *, /, //, %, **, "
            "parentheses, and the functions sqrt, abs, round, min, max, log, log10, log2, "
            "exp, sin, cos, tan, floor, ceil, pow. Constants pi, e, tau are pre-defined. "
            "Previously-defined variables are in scope. Returns the numeric result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Numerical expression to evaluate",
                },
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "define",
        "description": (
            "Bind a name to a numeric value. The value_expression runs through calc, so it "
            "can reference earlier definitions: define('speed', '60'), define('time', '3.5'), "
            "define('distance', 'speed * time')."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Variable name (letters / underscores / digits, not starting with a digit)",
                },
                "value_expression": {
                    "type": "string",
                    "description": "Numerical expression for the value",
                },
            },
            "required": ["name", "value_expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "recall",
        "description": "Return the current numeric value of a previously-defined variable.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify",
        "description": (
            "Structured self-check. Both `expected_expression` and `computed_expression` run "
            "through calc with the current variables in scope. Returns whether they evaluate "
            "to the same number (within tolerance 1e-6). Use this before committing to a final "
            "answer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expected_expression": {"type": "string"},
                "computed_expression": {"type": "string"},
            },
            "required": ["expected_expression", "computed_expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "take_note",
        "description": "Write a short note to your scratchpad. One note per concrete finding.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1}},
            "required": ["text"],
            "additionalProperties": False,
        },
    },
]


# ---------- result types ----------

@dataclass
class StepLog:
    step: int
    tool_name: Optional[str] = None
    tool_input: Dict[str, Any] = field(default_factory=dict)
    tool_result: str = ""
    is_error: bool = False
    final_text: str = ""


@dataclass
class AgentResult:
    answer_text: str
    notes: List[str] = field(default_factory=list)
    steps: List[StepLog] = field(default_factory=list)
    stopped_at_max_steps: bool = False
    variables: Dict[str, float] = field(default_factory=dict)
    final_numeric: Optional[float] = None

    @property
    def n_tool_calls(self) -> int:
        return sum(1 for s in self.steps if s.tool_name is not None)


@dataclass
class AgentConfig:
    max_steps: int = 12
    max_tokens_per_turn: int = 2048
    answer_tolerance: float = 1e-6


# ---------- final-answer extraction ----------

import re

_FINAL_RE = re.compile(
    r"FINAL\s+ANSWER\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)


def extract_final_numeric(text: str) -> Optional[float]:
    """Pull a number from a 'FINAL ANSWER: <n>' line, or the last number in the text."""
    if not text:
        return None
    match = _FINAL_RE.search(text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    # Fallback: the last numeric token in the text.
    nums = re.findall(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


# ---------- the agent ----------

class MathTutor:
    def __init__(
        self,
        llm: LLMClient,
        config: Optional[AgentConfig] = None,
        system_prompt: Optional[str] = None,
    ):
        self.llm = llm
        self.config = config or AgentConfig()
        self.system_prompt = system_prompt or SYSTEM_PROMPT

    # ---- tool dispatch -----------------------------------------------

    def _is_valid_name(self, name: str) -> bool:
        if not isinstance(name, str) or not name:
            return False
        if not (name[0].isalpha() or name[0] == "_"):
            return False
        return all(c.isalnum() or c == "_" for c in name)

    def _dispatch_tool(
        self,
        name: str,
        args: Dict[str, Any],
        variables: Dict[str, float],
        notes: List[str],
    ) -> tuple[str, bool]:
        try:
            if name == "calc":
                expr = args.get("expression", "")
                value = safe_calc(expr, variables=variables)
                return f"{value}", False

            if name == "define":
                varname = args.get("name", "")
                if not self._is_valid_name(varname):
                    return (
                        f"error: invalid variable name {varname!r}",
                        True,
                    )
                if varname in ALLOWED_FUNCTIONS:
                    return (
                        f"error: cannot shadow built-in function {varname!r}",
                        True,
                    )
                expr = args.get("value_expression", "")
                value = safe_calc(expr, variables=variables)
                variables[varname] = value
                return f"{varname} = {value}", False

            if name == "recall":
                varname = args.get("name", "")
                if varname not in variables:
                    return (
                        f"error: variable {varname!r} not defined "
                        f"(have: {sorted(variables)})",
                        True,
                    )
                return f"{varname} = {variables[varname]}", False

            if name == "verify":
                expected_expr = args.get("expected_expression", "")
                computed_expr = args.get("computed_expression", "")
                expected = safe_calc(expected_expr, variables=variables)
                computed = safe_calc(computed_expr, variables=variables)
                diff = abs(expected - computed)
                ok = diff <= self.config.answer_tolerance
                msg = (
                    f"expected={expected}, computed={computed}, diff={diff:g}, "
                    f"match={'YES' if ok else 'NO'}"
                )
                return msg, not ok  # treat mismatch as is_error so the LLM notices

            if name == "take_note":
                text = str(args.get("text", "")).strip()
                if not text:
                    return "error: empty note", True
                notes.append(text)
                return f"saved (now {len(notes)} note(s))", False

            return f"error: unknown tool {name!r}", True

        except CalcError as e:
            return f"error: {e}", True
        except Exception as e:
            return f"error: {type(e).__name__}: {e}", True

    # ---- main loop ---------------------------------------------------

    def solve(self, question: str) -> AgentResult:
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": question.strip()},
        ]
        steps: List[StepLog] = []
        notes: List[str] = []
        variables: Dict[str, float] = {}

        for step_idx in range(1, self.config.max_steps + 1):
            response = self.llm.complete(
                system=self.system_prompt,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                max_tokens=self.config.max_tokens_per_turn,
            )

            if not response.tool_calls:
                final_text = response.text or "(no answer)"
                steps.append(StepLog(step=step_idx, final_text=final_text))
                return AgentResult(
                    answer_text=final_text,
                    notes=notes,
                    steps=steps,
                    variables=dict(variables),
                    final_numeric=extract_final_numeric(final_text),
                )

            assistant_blocks: List[Dict[str, Any]] = []
            if response.text:
                assistant_blocks.append({"type": "text", "text": response.text})
            for call in response.tool_calls:
                assistant_blocks.append({
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.input,
                })
            messages.append({"role": "assistant", "content": assistant_blocks})

            tool_results: List[Dict[str, Any]] = []
            for call in response.tool_calls:
                rendered, is_error = self._dispatch_tool(
                    call.name, call.input, variables, notes,
                )
                steps.append(StepLog(
                    step=step_idx,
                    tool_name=call.name,
                    tool_input=dict(call.input),
                    tool_result=rendered,
                    is_error=is_error,
                ))
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": rendered,
                    "is_error": is_error,
                })
            messages.append({"role": "user", "content": tool_results})

        return AgentResult(
            answer_text="(stopped: max_steps reached without final answer)",
            notes=notes,
            steps=steps,
            stopped_at_max_steps=True,
            variables=dict(variables),
            final_numeric=None,
        )
