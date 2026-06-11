"""FastAPI service for math-tutor-agent."""
from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from math_tutor.calc import CalcError, safe_calc
from math_tutor.llm import ClaudeClient, LLMClient, SUPPORTED_MODELS
from math_tutor.problems import ProblemSet, load_problems
from math_tutor.tutor import AgentConfig, AgentResult, MathTutor


DEFAULT_MODEL = os.environ.get("MATH_TUTOR_MODEL", ClaudeClient.DEFAULT_MODEL)
MAX_STEPS = int(os.environ.get("MATH_TUTOR_MAX_STEPS", "12"))


class _State:
    def __init__(self):
        self.problem_set: Optional[ProblemSet] = None
        self.llm: Optional[LLMClient] = None

    def get_problem_set(self) -> ProblemSet:
        if self.problem_set is None:
            self.problem_set = load_problems()
        return self.problem_set

    def get_llm(self) -> LLMClient:
        if self.llm is not None:
            return self.llm
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="ANTHROPIC_API_KEY is not set. Configure it on the server.",
            )
        self.llm = ClaudeClient(api_key=api_key, model=DEFAULT_MODEL)
        return self.llm


state = _State()


class CalcRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=2000)
    variables: dict = Field(default_factory=dict)


class CalcResponse(BaseModel):
    expression: str
    result: float


class SolveRequest(BaseModel):
    problem_id: Optional[str] = None
    question: Optional[str] = None
    max_steps: int = Field(MAX_STEPS, ge=1, le=20)
    show_trace: bool = False


class StepView(BaseModel):
    step: int
    tool_name: Optional[str] = None
    tool_input: dict = Field(default_factory=dict)
    tool_result: str = ""
    is_error: bool = False
    final_text: Optional[str] = None


class SolveResponse(BaseModel):
    question: str
    answer_text: str
    final_numeric: Optional[float]
    variables: dict
    notes: List[str] = Field(default_factory=list)
    n_tool_calls: int
    stopped_at_max_steps: bool
    steps: List[StepView] = Field(default_factory=list)


class ProblemView(BaseModel):
    id: str
    category: str
    text: str
    answer: float
    unit: str


class ProblemsResponse(BaseModel):
    problems: List[ProblemView]


class InfoResponse(BaseModel):
    n_problems: int
    categories: List[str]
    model: str
    supported_models: List[str]
    api_key_configured: bool


app = FastAPI(
    title="math-tutor-agent",
    description=(
        "Agentic math word-problem tutor. Defaults to Claude Opus 4.8 but "
        "the model is configurable via the MATH_TUTOR_MODEL env var."
    ),
    version="0.1.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info", response_model=InfoResponse)
def info():
    pset = state.get_problem_set()
    return InfoResponse(
        n_problems=len(pset),
        categories=pset.categories(),
        model=DEFAULT_MODEL,
        supported_models=list(SUPPORTED_MODELS),
        api_key_configured=bool(os.environ.get("ANTHROPIC_API_KEY")),
    )


@app.get("/problems", response_model=ProblemsResponse)
def problems():
    pset = state.get_problem_set()
    return ProblemsResponse(problems=[
        ProblemView(id=p.id, category=p.category, text=p.text, answer=p.answer, unit=p.unit)
        for p in pset.problems
    ])


@app.get("/problems/{problem_id}", response_model=ProblemView)
def get_problem(problem_id: str):
    try:
        p = state.get_problem_set().get(problem_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return ProblemView(id=p.id, category=p.category, text=p.text, answer=p.answer, unit=p.unit)


@app.post("/calc", response_model=CalcResponse)
def calc(req: CalcRequest):
    try:
        result = safe_calc(req.expression, variables=req.variables or None)
    except CalcError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return CalcResponse(expression=req.expression, result=result)


@app.post("/solve", response_model=SolveResponse)
def solve(req: SolveRequest):
    pset = state.get_problem_set()
    if not req.problem_id and not req.question:
        raise HTTPException(
            status_code=422,
            detail="must supply either problem_id or question",
        )
    if req.problem_id:
        try:
            question = pset.get(req.problem_id).text
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        question = req.question
    llm = state.get_llm()
    tutor = MathTutor(llm=llm, config=AgentConfig(max_steps=req.max_steps))
    result: AgentResult = tutor.solve(question)
    return SolveResponse(
        question=question,
        answer_text=result.answer_text,
        final_numeric=result.final_numeric,
        variables=result.variables,
        notes=result.notes,
        n_tool_calls=result.n_tool_calls,
        stopped_at_max_steps=result.stopped_at_max_steps,
        steps=[
            StepView(
                step=s.step,
                tool_name=s.tool_name,
                tool_input=s.tool_input,
                tool_result=s.tool_result[:400] if req.show_trace else "",
                is_error=s.is_error,
                final_text=s.final_text or None,
            )
            for s in result.steps
        ] if req.show_trace else [],
    )
