"""Blocksworld with move actions, scaled up: 20+ lettered blocks in many stacks. With 24-26 blocks a state has about
100 legal moves at the start and 160 where search expands, since setting blocks aside creates stacks.

A state is the canonical tuple of stacks (each bottom to top) plus the moves left. An action moves the top block of
one stack onto another stack, or onto the table where it starts a new stack. The episode ends when the stacks match
the goal (success) or no moves are left (failure). Tasks come from random walks away from a goal and are kept when
their optimal plan length falls in a chosen range and needs at least one detour: a move that does not put a block in
its final place. Without one, greedily placing blocks is optimal and a goal-count rule solves nearly every task.
The move limit is the optimal length plus a slack.

Optimal plan length is exact and cheap (Gupta & Nau 1992): a block whose goal spot is ready can always be moved
there at no loss, so search only branches over which deadlocked block goes to the table.
"""
from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass
from functools import lru_cache

from .base import Environment, PromptTemplates

Stacks = tuple[tuple[str, ...], ...]
TABLE = "table"

PROMPTS = PromptTemplates(
    propose="""You are solving a block-stacking puzzle. {rules}

Example:
Goal: [A C] [B D]
Stacks: [A B] [C D], moves left: 3
Possible next moves:
move B onto table
move D onto B
move B onto D
move D onto table
{memory}{reflections}
Goal: {goal}
Stacks: {state}
Propose {k} different promising next moves, one per line, in the same format: the block to move, then the top block of the stack it goes onto, or table. Write only the moves.""",
    value="""You are judging positions in a block-stacking puzzle. {rules}
Goal: {goal}
For each numbered position below, judge whether the goal can still be reached within its moves left.
Work through the positions in order, briefly. Say "sure" only if you found a plan that fits.
Then end your reply with the line VERDICTS, followed by one line per position in the form "<index>: sure", "<index>: likely" or "<index>: impossible".

{items}""",
    value_item="Stacks: {state}",
    reflect="""You are solving a block-stacking puzzle. {rules}
Goal: {goal}
Starting stacks: {start}
This attempt failed:
{trajectory}
In one short sentence, state what to avoid or try differently next time. Write only the sentence.""",
    trajectory_step="{action} (stacks: {state})",
)


@dataclass(frozen=True)
class BWState:
    stacks: Stacks      # sorted; each stack lists its blocks from bottom to top
    moves_left: int


@dataclass(frozen=True)
class Move:
    block: str
    dest: str           # a block name, or "table"

    def __str__(self) -> str:
        return f"move {self.block} onto {self.dest}"


def canonical(stacks) -> Stacks:
    return tuple(sorted(tuple(s) for s in stacks if s))


def format_stacks(stacks: Stacks) -> str:
    return " ".join(f"[{' '.join(s)}]" for s in stacks)


def support(stacks: Stacks) -> dict[str, str | None]:
    """Block -> the block it sits on, or None for the table."""
    return {b: (s[i - 1] if i else None) for s in stacks for i, b in enumerate(s)}


def in_place(stacks: Stacks, goal_below: dict[str, str | None]) -> dict[str, bool]:
    """A block is in place if it sits on its goal support and that support is in place (the table always is)."""
    out = {}
    for s in stacks:
        ok = True
        for i, b in enumerate(s):
            ok = ok and goal_below[b] == (s[i - 1] if i else None)
            out[b] = ok
    return out


def all_moves(stacks: Stacks) -> list[Move]:
    tops = [s[-1] for s in stacks]
    return [Move(b, d) for b in tops for d in tops if d != b] + [Move(s[-1], TABLE) for s in stacks if len(s) > 1]


def apply_move(stacks: Stacks, move: Move) -> Stacks | None:
    """The stacks after `move`, or None if it is illegal."""
    current = [list(s) for s in stacks]
    source = next((s for s in current if s[-1] == move.block), None)
    if source is None:
        return None
    if move.dest == TABLE:
        if len(source) == 1:
            return None
        current.append([source.pop()])
    else:
        dest = next((s for s in current if s[-1] == move.dest), None)
        if dest is None or dest is source:
            return None
        dest.append(source.pop())
    return canonical(current)


_STACK_RE = re.compile(r"\[([^\]]*)\]")
_MOVES_RE = re.compile(r"moves left:\s*(\d+)")
_MOVE_RE = re.compile(r"\b[Mm]ove\s+(?:block\s+)?([A-Z])\b(.*)")
_DEST_RE = re.compile(r"\b(?:onto|on top of|on|to)\b(.*)", re.IGNORECASE)
_TABLE_RE = re.compile(r"\W*(?:the\s+)?(?:table|(?:a\s+)?new stack)\b", re.IGNORECASE)
_DEST_BLOCKS_RE = re.compile(r"[^A-Za-z]*(?:(?:the|stack|block|top|of)\b[^A-Za-z]*)*((?:[A-Z]\b[\s,\[\]]*)+)")


def parse_move(line: str) -> Move | None:
    """Read "move X onto Y". A destination written as a whole stack ("onto [M F]") means its top block, the last one."""
    match = _MOVE_RE.search(line)
    dest = _DEST_RE.search(match.group(2)) if match else None
    if dest is None:
        return None
    if _TABLE_RE.match(dest.group(1)):
        return Move(match.group(1), TABLE)
    blocks = _DEST_BLOCKS_RE.match(dest.group(1))
    return Move(match.group(1), re.findall(r"[A-Z]", blocks.group(1))[-1]) if blocks else None


class Blocksworld(Environment[BWState, Move]):
    domain = "blocksworld"
    prompts = PROMPTS

    def __init__(self, task: dict):
        super().__init__(task)
        self.goal_stacks = canonical(task["goal"])
        self.goal_below = support(self.goal_stacks)

    def initial_state(self) -> BWState:
        return BWState(canonical(self.task["init"]), self.task["moves"])

    def step(self, state: BWState, action: Move) -> BWState | None:
        if state.moves_left <= 0:
            return None
        stacks = apply_move(state.stacks, action)
        return None if stacks is None else BWState(stacks, state.moves_left - 1)

    def legal_actions(self, state: BWState) -> list[Move]:
        return [] if self.is_terminal(state) else all_moves(state.stacks)

    def is_terminal(self, state: BWState) -> bool:
        return state.moves_left <= 0 or self.is_success(state)

    def is_success(self, state: BWState) -> bool:
        return state.stacks == self.goal_stacks

    def format_state(self, state: BWState) -> str:
        return f"{format_stacks(state.stacks)}, moves left: {state.moves_left}"

    def parse_state(self, text: str) -> BWState:
        stacks = [tuple(s.split()) for s in _STACK_RE.findall(text)]
        return BWState(canonical(stacks), int(_MOVES_RE.search(text).group(1)))

    def parse_actions(self, state: BWState, text: str) -> list[Move]:
        actions, seen = [], set()
        for line in text.splitlines():
            action = parse_move(line)
            if action is None:
                continue
            next_state = self.step(state, action)
            if next_state is not None and next_state not in seen:
                seen.add(next_state)
                actions.append(action)
        return actions

    def rules(self) -> str:
        return ("Blocks sit in stacks on a table; each stack is listed from bottom to top. A move takes the top block of "
                "any stack and puts it on top of another stack, or on the table where it starts a new stack. Rearrange "
                "the blocks so that the stacks match the goal exactly, using at most the moves left.")

    def prompt_fields(self) -> dict:
        return {"goal": format_stacks(self.goal_stacks)}

    @property
    def goal(self) -> dict:
        return {"stacks": [list(s) for s in self.goal_stacks]}

    def exact_key(self, state: BWState) -> str:
        return f"G={format_stacks(self.goal_stacks)}|{self.format_state(state)}"

    @classmethod
    def describe_domain(cls) -> str:
        return ("Blocksworld: lettered blocks sit in stacks on a table. A move takes the top block of a stack and puts it "
                "on top of another stack, or on the table where it starts a new stack. The goal is a target arrangement of "
                "all the blocks, which must be reached within a limited number of moves. Tasks differ in the number of "
                "blocks (about 20 or more), their names and their arrangement.\n"
                "state: an object with two attributes: `stacks`, a sorted tuple of stacks, each a tuple of block names from "
                "bottom to top; and `moves_left`, an int.\n"
                'goal: a dict {"stacks": list of stacks, each a list of block names from bottom to top}.')

    def describe_task(self) -> str:
        return (f"Goal {format_stacks(self.goal_stacks)}; start {format_stacks(canonical(self.task['init']))}; "
                f"{self.task['moves']} moves")

    def task_similarity(self, other: dict) -> float:
        def pairs(task: dict) -> set:
            return {(k, b, below) for k in ("init", "goal") for b, below in support(canonical(task[k])).items()}
        mine, theirs = pairs(self.task), pairs(other)
        return len(mine & theirs) / max(len(mine | theirs), 1)

    def solvable(self, state: BWState) -> bool:
        return optimal_moves(state.stacks, self.goal_stacks) <= state.moves_left


@lru_cache(maxsize=None)
def optimal_moves(stacks: Stacks, goal: Stacks) -> int:
    """Length of a shortest plan from `stacks` to `goal`."""
    goal_below, moves = support(goal), 0
    current = [list(s) for s in stacks]
    while True:     # constructive moves: a misplaced top block whose goal spot is ready goes straight there
        frozen = canonical(current)
        placed = in_place(frozen, goal_below)
        tops = {s[-1]: s for s in current}
        move = None
        for b, s in tops.items():
            target = goal_below[b]
            if placed[b]:
                continue
            if target is None and len(s) > 1:
                move = (s, None)
            elif target in tops and placed[target]:
                move = (s, tops[target])
            if move:
                break
        if move is None:
            break
        source, dest = move
        block = source.pop()
        if dest is None:
            current.append([block])
        else:
            dest.append(block)
        current = [s for s in current if s]
        moves += 1
    if all(placed.values()):
        return moves
    # Deadlock: some misplaced top block must go to the table first. Try each.
    options = []
    for s in current:
        if len(s) > 1 and not placed[s[-1]]:
            child = [list(t) for t in current if t is not s] + [s[:-1], [s[-1]]]
            options.append(1 + optimal_moves(canonical(child), goal))
    return moves + min(options)


def random_stacks(blocks: list[str], n_stacks: int, rng: random.Random) -> Stacks:
    order = list(blocks)
    rng.shuffle(order)
    cuts = sorted(rng.sample(range(1, len(order)), n_stacks - 1))
    return canonical(order[i:j] for i, j in zip([0] + cuts, cuts + [len(order)]))


def random_walk(stacks: Stacks, length: int, rng: random.Random) -> Stacks:
    """`length` random moves, never moving the same block twice in a row."""
    previous = None
    for _ in range(length):
        previous = rng.choice([m for m in all_moves(stacks) if previous is None or m.block != previous.block])
        stacks = apply_move(stacks, previous)
    return stacks


def detours(stacks: Stacks, goal: Stacks) -> int:
    """Moves an optimal plan needs beyond one per misplaced block: blocks set aside to break a deadlock."""
    return optimal_moves(stacks, goal) - sum(not ok for ok in in_place(stacks, support(goal)).values())


def make_blocksworld_tasks(n: int, seed: int, n_blocks: tuple[int, int] = (24, 26), n_stacks: tuple[int, int] = (12, 16),
                           walk: tuple[int, int] = (10, 18), optimal: tuple[int, int] = (5, 9), slack: int = 0,
                           min_detours: int = 1) -> list[dict]:
    """Random goals, scrambled by a random walk; kept if the optimal plan length is in `optimal` and the plan needs
    at least `min_detours` detours."""
    rng, tasks, seen = random.Random(seed), [], set()
    while len(tasks) < n:
        blocks = list(string.ascii_uppercase[:rng.randint(*n_blocks)])
        goal = random_stacks(blocks, rng.randint(*n_stacks), rng)
        init = random_walk(goal, rng.randint(*walk), rng)
        length = optimal_moves(init, goal)
        if optimal[0] <= length <= optimal[1] and (init, goal) not in seen and detours(init, goal) >= min_detours:
            seen.add((init, goal))
            tasks.append({"env": "blocksworld", "init": [list(s) for s in init], "goal": [list(s) for s in goal],
                          "moves": length + slack, "optimal_moves": length, "detours": detours(init, goal)})
    return tasks
