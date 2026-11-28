"""
Translates a flat left-to-right token stream (after human correction) into
a sympy-parsable string. Deliberately rule-based rather than raw sympify of
OCR text, because handwritten notation is ambiguous (implied multiplication,
multi-digit numbers) in ways sympy's parser doesn't guess at.

v2 scope: arithmetic expressions and linear equations in x/y (digits,
+ - * /, parentheses, "="). Quadratics, derivatives, integrals, and sqrt
are not included -- see the project plan for why, and bring them back by
restoring the deleted branches in a diff against this file's git history.
"""
from dataclasses import dataclass
from typing import List, Optional

DIGITS = set("0123456789")
VARIABLE_CHARS = set("xy")


class TranslationError(Exception):
    pass


@dataclass
class ParsedLine:
    kind: str  # "expr" | "equation"
    expr_string: Optional[str] = None       # for "expr"
    lhs_string: Optional[str] = None        # for "equation"
    rhs_string: Optional[str] = None        # for "equation"


def _is_atom_start(tok: str) -> bool:
    return bool(tok) and (tok[0] in DIGITS or tok[0] in VARIABLE_CHARS or tok == "(")


def _is_atom_end(tok: str) -> bool:
    return bool(tok) and (tok[-1] in DIGITS or tok[-1] in VARIABLE_CHARS or tok == ")")


def insert_implied_multiplication(tokens: List[str]) -> List[str]:
    out = []
    for i, tok in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            if _is_atom_end(prev) and _is_atom_start(tok) and not (prev in DIGITS and tok in DIGITS):
                # consecutive digit tokens (e.g. '1','2' -> "12") are a single
                # multi-digit number, not multiplication.
                out.append("*")
        out.append(tok)
    return out


def _merge_multidigit_numbers(tokens: List[str]) -> List[str]:
    out = []
    for tok in tokens:
        if out and out[-1] and out[-1][-1] in DIGITS and tok in DIGITS:
            out[-1] += tok
        else:
            out.append(tok)
    return out


def _join(tokens: List[str]) -> str:
    # operators/parens get no surrounding spaces so "12*(" etc. stay tight.
    return "".join(tokens)


def _preprocess(tokens: List[str]) -> List[str]:
    tokens = _merge_multidigit_numbers(tokens)
    tokens = insert_implied_multiplication(tokens)
    return tokens


def translate_line(tokens: List[str]) -> ParsedLine:
    if not tokens:
        raise TranslationError("Empty line.")

    if "=" in tokens:
        idx = tokens.index("=")
        lhs = _preprocess(tokens[:idx])
        rhs = _preprocess(tokens[idx + 1:])
        if not lhs or not rhs:
            raise TranslationError("Equation must have both sides of '='.")
        return ParsedLine(kind="equation", lhs_string=_join(lhs), rhs_string=_join(rhs))

    expr = _preprocess(tokens)
    return ParsedLine(kind="expr", expr_string=_join(expr))
