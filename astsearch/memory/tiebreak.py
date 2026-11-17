"""The memory as a plug-in for a heuristic: the heuristic ranks states, and the memory breaks its ties.

    m = (1 - EPS) * m_heuristic + EPS * m_memory

EPS is far below the gap between two distinct heuristic scores, so the heuristic keeps its ranking, its dead ends and
its pruning. The memory only orders states the heuristic scores alike, using what it saw lead to success on other
tasks. A state the memory has no statistics for gets its base rate.
"""
from __future__ import annotations

from dataclasses import replace

from ..envs.base import Environment
from .ast_memory import ASTMemory, Hit

EPS = 1e-4


class TieBreak:
    def __init__(self, heuristic, memory: ASTMemory, eps: float = EPS):
        self.heuristic, self.memory, self.eps = heuristic, memory, eps
        self.base_rate = memory.cfg.a / (memory.cfg.a + memory.cfg.b)

    def lookup(self, state, env: Environment, parent=None) -> Hit | None:
        hit = self.heuristic.lookup(state, env, parent)
        if hit is None or hit.dead:
            return hit
        known = self.memory.lookup(state, env, parent)
        return replace(hit, m=(1 - self.eps) * hit.m + self.eps * (self.base_rate if known is None else known.m))
