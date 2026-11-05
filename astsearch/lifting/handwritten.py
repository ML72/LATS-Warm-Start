"""Hand-written arithmetic rules. A reference baseline only: the method uses LLM-written rules (synthesis.py).

These produced every number in the preliminary report. `closes` is effectively a one-step lookahead:
on a two-number state it decides solvability exactly.
"""
from __future__ import annotations

from fractions import Fraction

from ..envs.arithmetic import OPS, apply_op
from .rules import RuleSet


def number_role(x: Fraction, state, goal: dict) -> str:
    T = goal["target"]
    if x == T:
        return "T"
    if x.denominator != 1:
        return "frac"
    if x < 0:
        return "neg"
    if x == 0:
        return "zero"
    if x == 1:
        return "one"
    if x < T and T % x == 0:
        return "divT"
    if x > T:
        return "multT" if x % T == 0 else "gtT"
    return "ltT"


def _one_op_results(a: Fraction, b: Fraction) -> set[Fraction]:
    results = {apply_op(x, op, y) for x, y in ((a, b), (b, a)) for op in OPS}
    return results - {None}


def closes(a: Fraction, b: Fraction, state, goal: dict) -> bool:
    return goal["target"] in _one_op_results(a, b)


def makes_divisor(a: Fraction, b: Fraction, state, goal: dict) -> bool:
    T = goal["target"]
    return any(r.denominator == 1 and 1 < r < T and T % r == 0 for r in _one_op_results(a, b))


def equal(a: Fraction, b: Fraction, state, goal: dict) -> bool:
    return a == b


ARITHMETIC_RULES = RuleSet(
    entities=lambda state, goal: list(state),
    progress=lambda state, goal: len(state),
    roles={"role": number_role},
    relations={"closes": closes, "mkdiv": makes_divisor, "eq": equal},
)

HANDWRITTEN = {"arithmetic": ARITHMETIC_RULES}
