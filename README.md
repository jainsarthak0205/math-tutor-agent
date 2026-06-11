# math-tutor-agent

> **An agentic math word-problem solver. Claude solves arithmetic, algebra, geometry, and rate problems by calling a safe AST-based calculator, defining and recalling variables, and self-verifying intermediate results — then prints a single `FINAL ANSWER:` line with units. Defaults to Claude Opus 4.8 but supports any Claude model (Opus 4.6/4.7/4.8, Sonnet 4.6, Haiku 4.5, Fable 5).**

Sixth in the agentic series ([sql-agent](https://github.com/jainsarthak0205/sql-agent), [research-agent](https://github.com/jainsarthak0205/research-agent), [code-review-agent](https://github.com/jainsarthak0205/code-review-agent), [debate-agent](https://github.com/jainsarthak0205/debate-agent), [data-analysis-agent](https://github.com/jainsarthak0205/data-analysis-agent)). Shape: a **scratchpad-style agent** with a tiny tool surface (5 tools) where the safety boundary is a hand-rolled **AST evaluator** instead of an SQL parser, AST detectors, or pandas operations.

The agent gets five tools:

| Tool | What it does |
|---|---|
| `calc(expression)` | Evaluate a math expression through a safe AST evaluator. No `eval()`, no `exec()`. Whitelists numeric literals, names from the scratchpad, arithmetic ops, and a fixed set of functions (`sqrt`, `log`, `sin`, `cos`, `pow`, etc.) and constants (`pi`, `e`, `tau`). |
| `define(name, value_expression)` | Bind a variable on the scratchpad. The value expression goes through the same safe evaluator. |
| `recall(name)` | Look up a previously-defined variable. |
| `verify(expected_expression, computed_expression)` | Self-check: evaluate both sides and report whether they agree (within float tolerance). Returns `is_error=True` on mismatch so the model has to revisit its work. |
| `take_note(text)` | Append a short note to a scratchpad. |

Variables persist across all tool calls for one question. The model is instructed to end with a single `FINAL ANSWER: <number> <unit>` line, which the agent regex-extracts into a structured numeric result.

## Quickstart (with `uv`)

```bash
uv venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # macOS/Linux
uv pip install -e ".[dev]"
python -m pytest -q
python scripts/demo.py          # offline, deterministic demo (no API key)
```

Or with plain `pip`:

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -e ".[dev]"
python -m pytest -q
python scripts/demo.py
```

## CLI

The CLI works offline for `calc` and `problems`; `solve` requires `ANTHROPIC_API_KEY`.

```bash
# Pure calculator, no LLM:
math-tutor-agent calc "sqrt(3*3 + 4*4)"
# -> 5.0

# List the 18 bundled word problems:
math-tutor-agent problems

# Ask the agent to solve a bundled problem (needs API key):
export ANTHROPIC_API_KEY=sk-ant-...
math-tutor-agent solve --problem-id train_distance --show-trace

# Ask a custom question:
math-tutor-agent solve --question "If 3 apples cost \$1.20, how much do 7 apples cost?" --show-trace

# Switch to a faster/cheaper model:
math-tutor-agent solve --problem-id shirt_discount --model claude-haiku-4-5
```

## HTTP API (FastAPI)

```bash
uvicorn math_tutor.api:app --reload
```

Endpoints:

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/info` | Problem count, categories, configured model, `supported_models` list |
| `GET` | `/problems` | List bundled problems |
| `GET` | `/problems/{id}` | One problem by id |
| `POST` | `/calc` | Run the safe calculator. Body: `{"expression": "...", "variables": {...}}` |
| `POST` | `/solve` | Ask the agent. Body: `{"problem_id": "...", "show_trace": true}` or `{"question": "..."}` |

## Bundled dataset

18 hand-curated word problems covering 8 categories — `rate_distance`, `geometry`, `fractions`, `percentage`, `algebra`, `ratio`, `rates`, `arithmetic`. Each problem has a known float answer (ground truth) used by the test suite to lock in the agent's behavior against a deterministic `FakeLLMClient` script.

The canonical solution for every problem is also stored in `tests/test_library.py` (`CANONICAL`) and re-evaluated through `safe_calc` to prove that:

1. The expression is computable through the safe evaluator (security boundary holds).
2. The expression yields the stored numeric answer (ground truth holds).

## Models

| Env var | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | _(required for `solve`)_ | Anthropic API key |
| `MATH_TUTOR_MODEL` | `claude-opus-4-8` | Override the Claude model id. Recommended: `claude-opus-4-8`, `claude-opus-4-7`, `claude-opus-4-6`, `claude-sonnet-4-6`, `claude-haiku-4-5`, `claude-fable-5`. Any other Claude model id is also accepted. |
| `MATH_TUTOR_MAX_STEPS` | `12` | Max agentic steps before stopping |

- **Adaptive thinking is on by default**, but auto-disabled on models that don't support it (e.g. Haiku 4.5). On Opus 4.6+/Sonnet 4.6/Fable 5, `ClaudeClient` sets `thinking={"type": "adaptive"}` so the model can decide per turn whether to plan before answering. See `SUPPORTED_MODELS` / `THINKING_MODELS` in `math_tutor/llm.py`.
- The `LLMClient` is a `Protocol`, so any wrapper (Claude, OpenAI, local model) that returns `LLMResponse` with `tool_calls` will plug in.

## Deploy

A `Dockerfile` is included. Build and run:

```bash
docker build -t math-tutor-agent .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... math-tutor-agent
# curl http://localhost:8000/health
```

Uses `python:3.11-slim` + `uv` for fast installs. The image bundles the 18-problem dataset and exposes port 8000.

## Architecture

```
math_tutor/
  calc.py        # safe AST evaluator: ALLOWED_FUNCTIONS, refuses eval/exec/import
  problems.py    # ProblemSet, Problem dataclass, load_problems()
  data/
    problems.json
  llm.py         # LLMClient Protocol, ClaudeClient, FakeLLMClient (+ SUPPORTED_MODELS)
  tutor.py       # MathTutor agent: tool dispatch loop, variables dict, FINAL ANSWER extraction
  api.py         # FastAPI service
  cli.py         # argparse CLI: calc, problems, solve
tests/
  test_library.py  # unit tests + ground-truth check via CANONICAL
  test_api.py      # HTTP tests with FakeLLMClient injection
scripts/
  demo.py        # offline scripted demo
```

## Why a safe calculator instead of `eval`

Letting a model produce raw Python and `eval()`-ing it lets it open files, hit the network, or fork the process. Instead, `safe_calc` walks the AST and refuses anything that isn't a literal, a name lookup against the caller-provided scope, a numeric binary/unary op, or a call to a function in `ALLOWED_FUNCTIONS`. That's the security boundary, expressed as a small AST visitor in `math_tutor/calc.py`. The HTTP endpoint `/calc` returns HTTP 400 on any rejected expression, and that path is covered in `tests/test_api.py::test_calc_rejects_unsafe_with_400`.

## License

MIT — see [LICENSE](LICENSE).
