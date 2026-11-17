"""Fixed rules on the memory's features: the same hand-written relations, scored by a formula instead of statistics.

If the memory cannot beat these, its gains come from the features and not from what it learned from search trees.
"""
from __future__ import annotations

from ..envs.base import Environment
from ..lifting.rules import RuleSet
from ..memory.ast_memory import ASTConfig, Hit


class RelationHeuristic:
    """Two entities left: `closing` relation means alive, otherwise dead. More: share of `useful` pairs."""

    def __init__(self, rules: RuleSet, closing: str = "closes", useful: tuple[str, ...] = ("closes", "mkdiv"),
                 config: ASTConfig | None = None):
        self.rules, self.closing, self.useful, self.cfg = rules, closing, useful, config or ASTConfig()

    def _holds(self, name: str, x, y, state, goal: dict) -> bool:
        return bool(self.rules.relations[name](x, y, state, goal))

    def lookup(self, state, env: Environment, parent=None) -> Hit | None:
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


class GoalCountHeuristic:
    """Blocksworld: every block not in place needs a move, so more of them than moves left is a dead end.
    Otherwise the score is the share of blocks in place, which puts a block-to-its-goal move first. With
    `ready_weight`, blocks one move from their place also count, which prefers detours that unblock something."""

    def __init__(self, rules: RuleSet, in_place: str = "home", ready: str = "ready", ready_weight: float = 0.0,
                 config: ASTConfig | None = None):
        self.rules, self.in_place, self.ready, self.ready_weight = rules, in_place, ready, ready_weight
        self.cfg = config or ASTConfig()

    def lookup(self, state, env: Environment, parent=None) -> Hit | None:
        goal = env.goal
        objects = self.rules.entities(state, goal)
        away = sum(not self.rules.roles[self.in_place](x, state, goal) for x in objects)
        if away > self.rules.progress(state, goal):
            return Hit(0.0, self.cfg.dead_pseudo, "heuristic", 0, 1, True)
        ready = sum(bool(self.rules.roles[self.ready](x, state, goal)) for x in objects) if self.ready_weight else 0
        score = (len(objects) - away + self.ready_weight * ready) / (len(objects) * (1 + self.ready_weight))
        return Hit(round(score, 4), self.cfg.max_pseudo, "heuristic", len(objects) - away, away, False)


FIXED_RULES = {"arithmetic": RelationHeuristic, "blocksworld": GoalCountHeuristic}
