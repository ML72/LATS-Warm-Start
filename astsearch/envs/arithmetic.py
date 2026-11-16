"""Arithmetic combination puzzles: Game of 24 and a Countdown variant.

A state is the sorted tuple of numbers still available. An action combines two of them with
+ - * / and replaces them by the result. The episode ends when one number remains, and succeeds if
that number equals the target. Countdown also requires non-negative integer intermediates.
"""
from __future__ import annotations

import csv
import io
import itertools
import random
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .base import Environment, PromptTemplates

Numbers = tuple[Fraction, ...]
OPS = ["+", "-", "*", "/"]

PROMPTS = PromptTemplates(
    propose="""You are solving a number puzzle. {rules}

Example (target 24):
Numbers: 2 8 8 14
Possible next steps:
14 - 8 = 6 (left: 2 6 8)
2 * 8 = 16 (left: 8 14 16)
14 + 2 = 16 (left: 8 8 16)
8 / 2 = 4 (left: 4 8 14)
14 - 2 = 12 (left: 8 8 12)
{memory}{reflections}
Now the target is {target}.
Numbers: {state}
Propose {k} different promising next steps, one per line, in the same format. Write only the steps.""",
    value="""You are judging positions in a number puzzle. {rules}
For each numbered position below, judge whether the remaining numbers can still reach exactly {target}.
Work through the positions in order, briefly. With two numbers, try every operation. Say "sure" only if you found an exact solution.
Then end your reply with the line VERDICTS, followed by one line per position in the form "<index>: sure", "<index>: likely" or "<index>: impossible".

{items}""",
    value_item="Numbers: {state}",
    reflect="""You are solving a number puzzle. {rules}
Starting numbers: {start}
This attempt failed:
{trajectory}
In one short sentence, state what to avoid or try differently next time. Write only the sentence.""",
    trajectory_step="{action} (left: {state})",
)


def fmt(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"({x.numerator}/{x.denominator})"


def apply_op(a: Fraction, op: str, b: Fraction) -> Fraction | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return None if b == 0 else a / b
    raise ValueError(op)


@dataclass(frozen=True)
class Action:
    a: Fraction
    op: str
    b: Fraction

    def __str__(self) -> str:
        return f"{fmt(self.a)} {self.op} {fmt(self.b)}"


_NUM = r"\(\s*-?\d+\s*/\s*\d+\s*\)|-?\d+(?:\.\d+)?"
_STEP_RE = re.compile(rf"({_NUM})\s*([+\-*/×x÷])\s*({_NUM})")
_OP_SYMBOLS = {"×": "*", "x": "*", "÷": "/"}


def _parse_num(token: str) -> Fraction:
    token = token.strip().strip("()")
    if "/" in token:
        p, q = token.split("/")
        return Fraction(int(p), int(q))
    return Fraction(token)


class ArithmeticEnv(Environment[Numbers, Action]):
    domain = "arithmetic"
    prompts = PROMPTS
    integer_only = False

    @property
    def target(self) -> int:
        return self.task["target"]

    @staticmethod
    def make_state(numbers) -> Numbers:
        return tuple(sorted(Fraction(n) for n in numbers))

    def initial_state(self) -> Numbers:
        return self.make_state(self.task["numbers"])

    def step(self, state: Numbers, action: Action) -> Numbers | None:
        rest = list(state)
        for x in (action.a, action.b):
            if x not in rest:
                return None
            rest.remove(x)
        result = apply_op(action.a, action.op, action.b)
        if result is None or (self.integer_only and (result.denominator != 1 or result < 0)):
            return None
        return tuple(sorted(rest + [result]))

    def legal_actions(self, state: Numbers) -> list[Action]:
        actions = []
        for i, j in itertools.permutations(range(len(state)), 2):
            for op in OPS:
                if op in "+*" and i > j:
                    continue
                action = Action(state[i], op, state[j])
                if self.step(state, action) is not None:
                    actions.append(action)
        return actions

    def is_terminal(self, state: Numbers) -> bool:
        return len(state) == 1

    def is_success(self, state: Numbers) -> bool:
        return len(state) == 1 and state[0] == self.target

    def format_state(self, state: Numbers) -> str:
        return " ".join(fmt(x) for x in state)

    def parse_state(self, text: str) -> Numbers:
        return tuple(sorted(_parse_num(token) for token in re.findall(_NUM, text)))

    def parse_actions(self, state: Numbers, text: str) -> list[Action]:
        actions, seen = [], set()
        for line in text.splitlines():
            match = _STEP_RE.search(line)
            if not match:
                continue
            try:
                action = Action(_parse_num(match.group(1)), _OP_SYMBOLS.get(match.group(2), match.group(2)),
                                _parse_num(match.group(3)))
            except (ValueError, ZeroDivisionError):
                continue
            next_state = self.step(state, action)
            if next_state is not None and next_state not in seen:
                seen.add(next_state)
                actions.append(action)
        return actions

    def rules(self) -> str:
        extra = (" Every intermediate result must be a non-negative whole number (no fractions)."
                 if self.integer_only else " Fractions are allowed.")
        return (f"Combine all the numbers using + - * / to obtain exactly {self.target}. Each step picks two "
                f"of the remaining numbers and replaces them with the result of one operation.{extra}")

    def prompt_fields(self) -> dict:
        return {"target": self.target}

    @property
    def goal(self) -> dict:
        return {"target": self.target}

    def exact_key(self, state: Numbers) -> str:
        return f"T={self.target}|" + ",".join(str(x) for x in state)

    @classmethod
    def describe_domain(cls) -> str:
        return ("Combine all the numbers using + - * / to reach a target number exactly. Each step picks two of "
                "the remaining numbers and replaces them with the result of one operation. The episode ends "
                "when one number remains. Some tasks allow fractions; others require non-negative integer "
                "intermediates.\n"
                "state: a sorted tuple of fractions.Fraction, the numbers still available.\n"
                'goal: a dict {"target": int}.')

    def describe_task(self) -> str:
        return f"Numbers: {' '.join(map(str, self.task['numbers']))} (target {self.target})"

    def task_similarity(self, other: dict) -> float:
        mine, theirs = Counter(self.task["numbers"]), Counter(other["numbers"])
        overlap = sum((mine & theirs).values()) / sum((mine | theirs).values())
        return overlap + (0.5 if self.target == other["target"] else 0.0)

    def solvable(self, state: Numbers) -> bool:
        return _solvable(state, Fraction(self.target), self.integer_only)


class Game24(ArithmeticEnv):
    pass


class Countdown(ArithmeticEnv):
    integer_only = True


def game24(numbers) -> Game24:
    return Game24({"env": "game24", "numbers": list(numbers), "target": 24})


def countdown(numbers, target: int) -> Countdown:
    return Countdown({"env": "countdown", "numbers": list(numbers), "target": target})


@lru_cache(maxsize=None)
def _solvable(state: Numbers, target: Fraction, integer_only: bool) -> bool:
    if len(state) == 1:
        return state[0] == target
    for i, j in itertools.combinations(range(len(state)), 2):
        a, b = state[i], state[j]
        rest = [state[k] for k in range(len(state)) if k not in (i, j)]
        for r in {a + b, a - b, b - a, a * b, a / b if b else None, b / a if a else None}:
            if r is None or (integer_only and (r.denominator != 1 or r < 0)):
                continue
            if _solvable(tuple(sorted(rest + [r])), target, integer_only):
                return True
    return False


def count_solutions(env: ArithmeticEnv, state: Numbers) -> int:
    """Number of terminal-success action sequences, a difficulty proxy. Equal numbers count as separate moves."""
    if env.is_terminal(state):
        return int(env.is_success(state))
    return sum(count_solutions(env, env.step(state, a)) for a in env.legal_actions(state))


def make_game24_tasks(n: int, seed: int, max_solutions: int) -> list[dict]:
    """Sample solvable 4-number (1..13) tasks with few solutions, i.e. hard ones."""
    pool = []
    for combo in itertools.combinations_with_replacement(range(1, 14), 4):
        env = game24(combo)
        state = env.initial_state()
        if env.solvable(state):
            k = count_solutions(env, state)
            if k <= max_solutions:
                pool.append({**env.task, "n_solutions": k})
    random.Random(seed).shuffle(pool)
    return pool[:n]


def tot_tasks(csv_text: str, first_rank: int = 901, last_rank: int = 1000) -> list[dict]:
    """Puzzles from the Tree of Thoughts dataset. Ranks 901-1000 are the split used by published results."""
    rows = csv.DictReader(io.StringIO(csv_text))
    return [game24(map(int, row["Puzzles"].split())).task for row in rows if first_rank <= int(row["Rank"]) <= last_rank]


def make_countdown_tasks(n: int, seed: int, n_numbers: int, target_range: tuple[int, int],
                         max_solutions: int) -> list[dict]:
    """Sample solvable integer-only tasks with a random target."""
    rng, tasks, seen = random.Random(seed), [], set()
    while len(tasks) < n:
        numbers = sorted(rng.randint(1, 13) for _ in range(n_numbers))
        target = rng.randint(*target_range)
        env = countdown(numbers, target)
        state = env.initial_state()
        if (tuple(numbers), target) in seen or not env.solvable(state):
            continue
        k = count_solutions(env, state)
        if k <= max_solutions:
            seen.add((tuple(numbers), target))
            tasks.append({**env.task, "n_solutions": k})
    return tasks


def solvable_first_move_share(env: ArithmeticEnv, state: Numbers) -> float:
    children = {env.step(state, a) for a in env.legal_actions(state)}
    return sum(env.solvable(c) for c in children) / len(children)


def make_large_countdown_tasks(n: int, seed: int, sizes: tuple[int, ...] = (5, 6),
                               target_range: tuple[int, int] = (100, 999), max_share: float = 0.25) -> list[dict]:
    """Hard tasks with more numbers. Counting solutions is too slow at this size, so hardness is the share of
    first moves that keep the task solvable."""
    rng, tasks, seen = random.Random(seed), [], set()
    while len(tasks) < n:
        numbers = sorted(rng.randint(1, 13) for _ in range(sizes[len(tasks) % len(sizes)]))
        target = rng.randint(*target_range)
        env = countdown(numbers, target)
        state = env.initial_state()
        if (tuple(numbers), target) in seen or not env.solvable(state):
            continue
        share = solvable_first_move_share(env, state)
        if share <= max_share:
            seen.add((tuple(numbers), target))
            tasks.append({**env.task, "solvable_first_move_share": round(share, 3)})
    return tasks
