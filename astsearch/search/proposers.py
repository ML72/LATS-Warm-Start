"""Non-LLM sources of extra actions per expansion. Each new source is one small class."""
from __future__ import annotations

import json
import random
from typing import Protocol

from ..envs.base import Environment


class Proposer(Protocol):
    source: str     # recorded on every child, so traces show where each action came from

    def propose(self, env: Environment, state, taken: list) -> list:
        """Extra legal actions, given the actions already `taken` at this expansion."""


class RandomProposer:
    """Uniformly random legal actions leading to states not yet proposed."""

    source = "random"

    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed

    def propose(self, env: Environment, state, taken: list) -> list:
        seen = {env.step(state, a) for a in taken}
        fresh = {}
        for action in env.legal_actions(state):
            fresh.setdefault(env.step(state, action), action)
        pool = [a for next_state, a in fresh.items() if next_state not in seen]
        # Keyed on the task too: otherwise one unlucky draw for a common state fails every task that reaches it.
        rng = random.Random(f"{self.seed}|{json.dumps(env.task, sort_keys=True)}|{env.format_state(state)}")
        return rng.sample(pool, min(self.n, len(pool)))


class MemoryProposer:
    """Top legal actions by a scorer's m: an AST memory, a heuristic, or both. Never proposes a known dead end."""

    source = "memory"

    def __init__(self, memory, n: int):
        self.memory, self.n = memory, n

    def propose(self, env: Environment, state, taken: list) -> list:
        seen = {env.step(state, a) for a in taken}
        scored = {}
        for action in env.legal_actions(state):
            next_state = env.step(state, action)
            if next_state in seen or next_state in scored:
                continue
            hit = self.memory.lookup(next_state, env, parent=state)
            if hit is not None and not hit.dead:
                scored[next_state] = (hit.m, action)
        best = sorted(scored.values(), key=lambda item: -item[0])[: self.n]
        return [action for _, action in best]
