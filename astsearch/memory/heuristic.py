"""Matched-feature baseline: the same relation features as the memory, scored by a fixed rule with no traces.

If the memory cannot beat this, its gains come from the features and not from what it learned.
"""
from __future__ import annotations

from ..envs.base import Environment
from ..lifting.rules import RuleSet
from .ast_memory import ASTConfig, Hit


class RelationHeuristic:
    """Two entities left: `closing` relation means alive, otherwise dead. More: share of `useful` pairs."""

    def __init__(self, rules: RuleSet, closing: str = "closes", useful: tuple[str, ...] = ("closes", "mkdiv"),
                 config: ASTConfig | None = None):
        self.rules, self.closing, self.useful, self.cfg = rules, closing, useful, config or ASTConfig()

    def _holds(self, name: str, x, y, state, goal: dict) -> bool:
        return bool(self.rules.relations[name](x, y, state, goal))

    def lookup(self, state, env: Environment) -> Hit | None:
        goal = env.goal
        objects = self.rules.entities(state, goal)
        if len(objects) < 2:    # terminal, which the memory never stores either
            return None
        pairs = [(x, y) for i, x in enumerate(objects) for y in objects[i + 1:]]
        if len(objects) == 2:
            alive = self._holds(self.closing, *pairs[0], state, goal)
            return (Hit(1.0, self.cfg.max_pseudo, "heuristic", 1, 0, False) if alive
                    else Hit(0.0, self.cfg.dead_pseudo, "heuristic", 0, 1, True))
        useful = sum(any(self._holds(r, x, y, state, goal) for r in self.useful) for x, y in pairs)
        return Hit(useful / len(pairs), self.cfg.max_pseudo, "heuristic", useful, len(pairs) - useful, False)
