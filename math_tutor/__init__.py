"""Agentic word-problem tutor with a safe calculator and self-verification."""

from math_tutor.problems import (
    Problem,
    ProblemSet,
    bundled_problems_path,
    load_problems,
)
from math_tutor.calc import (
    CalcError,
    safe_calc,
    ALLOWED_FUNCTIONS,
)
from math_tutor.tutor import (
    AgentConfig,
    AgentResult,
    MathTutor,
)
from math_tutor.llm import (
    ClaudeClient,
    FakeLLMClient,
    LLMClient,
)

__all__ = [
    "Problem",
    "ProblemSet",
    "bundled_problems_path",
    "load_problems",
    "CalcError",
    "safe_calc",
    "ALLOWED_FUNCTIONS",
    "AgentConfig",
    "AgentResult",
    "MathTutor",
    "ClaudeClient",
    "FakeLLMClient",
    "LLMClient",
]
