"""A safe numerical-expression evaluator.

Why hand-rolled instead of `eval` or `sympy`?
- `eval` is a security disaster — `eval("__import__('os').system('rm -rf')")`.
- `sympy` is ~50 MB of dependencies for an agent that only needs +-*/.

This module walks a Python AST and refuses anything that isn't a
literal, name lookup (against a caller-provided variable mapping), a
binary or unary numeric operator, or a call to one of the whitelisted
math functions in `ALLOWED_FUNCTIONS`.

Concretely, this accepts:
    1 + 2
    (3 ** 2 + 4 ** 2) ** 0.5
    speed * time
    pi * r ** 2
    sqrt(9 ** 2 + 12 ** 2)

and rejects:
    __import__('os')                # disallowed call
    open('/etc/passwd').read()      # name not in scope
    a := 1                          # walrus / assignment
    [1, 2, 3]                       # list / subscript
    lambda x: x                     # lambda
"""
from __future__ import annotations

import ast
import math
from typing import Any, Dict, Mapping, Optional


class CalcError(ValueError):
    """Raised when an expression is unsafe, malformed, or fails to evaluate."""


# Whitelisted callable names.
ALLOWED_FUNCTIONS: Dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": pow,
}

# Whitelisted constant names that callers always get for free.
_DEFAULT_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def safe_calc(
    expression: str,
    variables: Optional[Mapping[str, float]] = None,
) -> float:
    """Evaluate `expression` against `variables` and return a float.

    Raises `CalcError` for empty / unparseable input, unsafe node types,
    division by zero, references to undefined variables, or calls to
    non-whitelisted functions.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise CalcError("expression must be a non-empty string")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"parse error: {e.msg}") from None

    scope: Dict[str, float] = dict(_DEFAULT_CONSTANTS)
    if variables:
        for k, v in variables.items():
            try:
                scope[k] = float(v)
            except (TypeError, ValueError):
                raise CalcError(
                    f"variable {k!r} has non-numeric value: {v!r}"
                ) from None

    try:
        result = _eval_node(tree.body, scope)
    except CalcError:
        raise
    except ZeroDivisionError:
        raise CalcError("division by zero") from None
    except (TypeError, ValueError) as e:
        raise CalcError(f"evaluation failed: {e}") from None

    if isinstance(result, bool):  # bools are ints in Python — refuse explicitly
        raise CalcError("expression produced a boolean, not a number")
    try:
        return float(result)
    except (TypeError, ValueError):
        raise CalcError(f"expression produced a non-numeric result: {result!r}") from None


# ---- AST walk ---------------------------------------------------

def _eval_node(node: ast.AST, scope: Dict[str, float]) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise CalcError(f"only numeric literals allowed, got {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in scope:
            return scope[node.id]
        if node.id in ALLOWED_FUNCTIONS:
            raise CalcError(
                f"{node.id!r} is a function — call it like {node.id}(...) "
                f"instead of using it as a value"
            )
        raise CalcError(
            f"unknown variable {node.id!r} (known: {sorted(scope)})"
        )

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise CalcError(f"unsupported operator {type(node.op).__name__}")
        return op(_eval_node(node.left, scope), _eval_node(node.right, scope))

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalcError(f"unsupported unary operator {type(node.op).__name__}")
        return op(_eval_node(node.operand, scope))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalcError("only direct function calls allowed")
        name = node.func.id
        if name not in ALLOWED_FUNCTIONS:
            raise CalcError(
                f"call to {name!r} is not allowed; "
                f"allowed: {sorted(ALLOWED_FUNCTIONS)}"
            )
        if node.keywords:
            raise CalcError("keyword arguments are not supported")
        args = [_eval_node(a, scope) for a in node.args]
        return ALLOWED_FUNCTIONS[name](*args)

    raise CalcError(f"unsupported syntax: {type(node).__name__}")
