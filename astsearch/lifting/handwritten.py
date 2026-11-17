"""Hand-written lifting rules: the reference that LLM-written rules (synthesis.py) are compared against.

Arithmetic: numbers are described relative to the target. `closes` is a one-step lookahead: on a two-number state it
decides solvability exactly. Blocksworld: blocks are described relative to their goal positions; `ready` is the
analogous one-move lookahead. LOOKAHEAD lists these rules, for the ablation that drops them.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

from ..envs.arithmetic import OPS, apply_op
from ..envs.blocksworld import in_place, support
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


@lru_cache(maxsize=200_000)
def _blocks(stacks, goal_stacks) -> tuple[dict, dict, dict, frozenset]:
    goal_below = support(goal_stacks)
    return support(stacks), goal_below, in_place(stacks, goal_below), frozenset(s[-1] for s in stacks)


def _facts(state, goal: dict):
    """(below, goal_below, in place, clear blocks), computed once per state rather than once per rule call."""
    return _blocks(state.stacks, tuple(map(tuple, goal["stacks"])))     # env.goal lists the stacks in canonical order


def home(x: str, state, goal: dict) -> bool:
    return _facts(state, goal)[2][x]


def ready(x: str, state, goal: dict) -> bool:
    """Misplaced, clear, and its goal spot is free and final: one move puts it in place."""
    _, goal_below, placed, clear = _facts(state, goal)
    target = goal_below[x]
    return not placed[x] and x in clear and (target is None or (target in clear and placed[target]))


BLOCKSWORLD_RULES = RuleSet(
    entities=lambda state, goal: [b for s in state.stacks for b in s],
    progress=lambda state, goal: state.moves_left,
    roles={"home": home, "ready": ready,
           "clear": lambda x, state, goal: x in _facts(state, goal)[3],
           "table": lambda x, state, goal: _facts(state, goal)[0][x] is None,
           "goal_table": lambda x, state, goal: _facts(state, goal)[1][x] is None},
    relations={"on": lambda x, y, state, goal: _facts(state, goal)[0][x] == y,
               "goal_on": lambda x, y, state, goal: _facts(state, goal)[1][x] == y},
    directed=True,
)

HANDWRITTEN = {"arithmetic": ARITHMETIC_RULES, "blocksworld": BLOCKSWORLD_RULES}
LOOKAHEAD = {"arithmetic": ("closes", "mkdiv"), "blocksworld": ("ready",)}
