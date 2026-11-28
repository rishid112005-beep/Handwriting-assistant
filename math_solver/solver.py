"""
Takes ParsedLine objects from translator.py and produces an actual result
using sympy. Never raises a raw sympy/parsing exception up to the UI —
always returns a (success, result_or_message) pair.

v2 scope: arithmetic expressions and linear equations -- see translator.py.
"""
from typing import List, Tuple

import sympy
from sympy.core.sympify import SympifyError
from sympy.parsing.sympy_parser import parse_expr

from math_solver.translator import TranslationError, translate_line


def _safe_parse(expr_string: str):
    try:
        return parse_expr(expr_string, evaluate=True)
    except (SympifyError, TypeError, SyntaxError) as e:
        raise TranslationError(f"Couldn't parse '{expr_string}': {e}")


def solve_single(tokens: List[str]) -> Tuple[bool, str]:
    try:
        parsed = translate_line(tokens)

        if parsed.kind == "equation":
            lhs = _safe_parse(parsed.lhs_string)
            rhs = _safe_parse(parsed.rhs_string)
            eq = sympy.Eq(lhs, rhs)
            free_vars = sorted(eq.free_symbols, key=lambda s: s.name)
            if not free_vars:
                return True, f"{eq} -> {'True' if bool(eq) else 'False'}"
            solutions = sympy.solve(eq, free_vars)
            return True, f"{parsed.lhs_string} = {parsed.rhs_string}  ->  {_format_solutions(free_vars, solutions)}"

        # plain expression
        expr = _safe_parse(parsed.expr_string)
        value = sympy.simplify(expr)
        return True, f"{parsed.expr_string} = {_format_number(value)}"

    except TranslationError as e:
        return False, str(e)
    except Exception as e:  # noqa: BLE001 - never let a raw sympy error reach the UI
        return False, f"Couldn't solve this: {e}"


def _format_number(value) -> str:
    if value.is_Float:
        return f"{float(value):.6g}"
    return str(value)


def _format_solutions(free_vars, solutions) -> str:
    if not solutions:
        return "no solution found"
    if isinstance(solutions, dict):
        # one equation, multiple unknowns: sympy expresses some in terms of
        # the others (e.g. x+y=5 -> {x: 5-y}) -- a correct relation, not an error.
        return ", ".join(f"{k} = {v}" for k, v in solutions.items())
    if isinstance(solutions, list):
        if len(free_vars) == 1:
            return ", ".join(f"{free_vars[0]} = {v}" for v in solutions)
        return "; ".join(
            ", ".join(f"{var} = {val}" for var, val in zip(free_vars, sol))
            for sol in solutions
        )
    return str(solutions)
