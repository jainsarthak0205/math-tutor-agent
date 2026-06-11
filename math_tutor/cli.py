"""CLI for math-tutor-agent."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from math_tutor.calc import safe_calc
from math_tutor.llm import ClaudeClient, SUPPORTED_MODELS
from math_tutor.problems import load_problems
from math_tutor.tutor import AgentConfig, MathTutor


def _cmd_calc(args):
    try:
        result = safe_calc(args.expression)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"expression": args.expression, "result": result}))
    else:
        print(result)
    return 0


def _cmd_problems(args):
    pset = load_problems(args.problems)
    if args.json:
        print(json.dumps(
            [
                {"id": p.id, "category": p.category, "text": p.text, "answer": p.answer, "unit": p.unit}
                for p in pset.problems
            ],
            indent=2,
        ))
        return 0
    for p in pset.problems:
        print(f"{p.id} [{p.category}]")
        print(f"  {p.text}")
        print(f"  answer: {p.answer} {p.unit}".rstrip())
    return 0


def _resolve_question(args, pset_path: Optional[str]) -> str:
    if args.problem_id:
        pset = load_problems(pset_path)
        return pset.get(args.problem_id).text
    return args.question


def _cmd_solve(args):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "ERROR: ANTHROPIC_API_KEY is not set. Export it before running the agent.\n"
            "  export ANTHROPIC_API_KEY=sk-ant-...\n"
            "(Tests use a deterministic fake client and do not need this.)",
            file=sys.stderr,
        )
        return 2
    question = _resolve_question(args, args.problems)
    llm = ClaudeClient(api_key=api_key, model=args.model)
    tutor = MathTutor(llm=llm, config=AgentConfig(max_steps=args.max_steps))
    result = tutor.solve(question)
    if args.json:
        print(json.dumps({
            "answer_text": result.answer_text,
            "final_numeric": result.final_numeric,
            "variables": result.variables,
            "notes": result.notes,
            "n_tool_calls": result.n_tool_calls,
            "stopped_at_max_steps": result.stopped_at_max_steps,
            "steps": [
                {
                    "step": s.step,
                    "tool_name": s.tool_name,
                    "tool_input": s.tool_input,
                    "tool_result": s.tool_result,
                    "is_error": s.is_error,
                    "final_text": s.final_text or None,
                }
                for s in result.steps
            ],
        }, indent=2))
        return 0
    print(f"Q: {question}\n")
    if args.show_trace:
        for s in result.steps:
            if s.tool_name:
                marker = " [err]" if s.is_error else ""
                print(f"[step {s.step}] {s.tool_name}({json.dumps(s.tool_input)}){marker}")
                for line in s.tool_result.splitlines()[:4]:
                    print(f"    {line}")
        if result.variables:
            print("\n[variables]")
            for k, v in result.variables.items():
                print(f"  {k} = {v}")
        if result.notes:
            print("\n[notes]")
            for i, n in enumerate(result.notes, 1):
                print(f"  {i}. {n}")
        print()
    print(result.answer_text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="math-tutor-agent",
        description="Agentic math word-problem tutor (Claude tool use; defaults to Opus 4.8).",
    )
    p.add_argument("--problems", default=None, help="Path to a custom problems.json")
    sub = p.add_subparsers(dest="cmd", required=True)

    cp = sub.add_parser("calc", help="Run the safe calculator directly (no LLM)")
    cp.add_argument("expression")
    cp.add_argument("--json", action="store_true")
    cp.set_defaults(func=_cmd_calc)

    pp = sub.add_parser("problems", help="List bundled word problems")
    pp.add_argument("--json", action="store_true")
    pp.set_defaults(func=_cmd_problems)

    sp = sub.add_parser("solve", help="Ask the agent to solve a problem")
    sp.add_argument("--problem-id", default=None, help="Use a bundled problem by id")
    sp.add_argument("--question", default=None, help="A custom natural-language word problem")
    sp.add_argument(
        "--model",
        default=ClaudeClient.DEFAULT_MODEL,
        help=(
            "Claude model to use. Recommended: "
            + ", ".join(SUPPORTED_MODELS)
            + ". Any other Claude model id is also accepted."
        ),
    )
    sp.add_argument("--max-steps", type=int, default=12)
    sp.add_argument("--show-trace", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=_cmd_solve)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "cmd", None) == "solve":
        if not args.problem_id and not args.question:
            parser.error("solve: must supply --problem-id or --question")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
