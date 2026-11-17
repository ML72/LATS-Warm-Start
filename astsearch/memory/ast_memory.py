"""Abstract Search Tree (AST) memory: cross-task statistics over lifted search states.

Build: every labelled node of every past tree is lifted to a key per level, counting
    pos = nodes with a success below them,  neg = nodes whose children all led to failure.
Keys come from a Lifter; local levels also need the state each node was reached from.
Query: hierarchical Beta smoothing from coarse to fine. Each level that has seen the key refines
    the coarser estimate:  m <- (pos + kappa * m) / (pos + neg + kappa).
The finest matched level sets the pseudo-visits n0 = min(pseudo_scale * (pos + neg), max_pseudo).
A dead-end skeleton (finest level has pos == 0, neg >= dead_min) gets m = 0 and n0 = dead_pseudo.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import networkx as nx

from ..envs import make_env
from ..envs.base import Environment
from ..lifting.lifter import Lifter


@dataclass
class ASTConfig:
    min_count: int = 3            # a key needs this many labels to count as matched
    a: float = 1.0                # Beta base rate m = a / (a + b)
    b: float = 1.0
    kappa: float = 2.0
    pseudo_scale: float = 0.5
    max_pseudo: float = 4.0
    dead_min: int = 4
    dead_pseudo: float = 8.0
    use_negative: bool = True     # ablation: False keeps only success statistics


@dataclass(frozen=True)
class Hit:
    m: float
    n0: float
    level: str
    pos: int
    neg: int
    dead: bool


class ASTMemory:
    def __init__(self, lifter: Lifter, config: ASTConfig | None = None):
        self.lifter, self.cfg = lifter, config or ASTConfig()
        self.stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])      # key -> [pos, neg]
        self.edges: dict[tuple[str, str], int] = defaultdict(int)           # abstract transitions

    @classmethod
    def from_traces(cls, traces: list[dict], lifter: Lifter, config: ASTConfig | None = None) -> "ASTMemory":
        memory = cls(lifter, config)
        for trace in traces:
            memory.add_trace(trace)
        return memory

    def add_trace(self, trace: dict) -> None:
        env = make_env(trace["task"])
        by_id = {n["id"]: n for n in trace["nodes"]}
        for n in trace["nodes"]:
            if n["terminal"]:
                continue    # terminal outcomes are already known exactly to the search
            pos, neg = n["success_below"], n["verified_dead"]
            if not (pos or (neg and self.cfg.use_negative)):
                continue
            state = env.parse_state(n["state"])
            parent = None if n["parent"] is None else env.parse_state(by_id[n["parent"]]["state"])
            for level in self.lifter.levels:
                key = self.lifter.key(state, env, level, parent)
                if key is not None:     # local keys need a parent
                    self.stats[key][0 if pos else 1] += 1
            if parent is not None:
                for level in self.lifter.levels:
                    if level != "exact" and not level.startswith("loc"):
                        self.edges[(self.lifter.key(parent, env, level), self.lifter.key(state, env, level))] += 1

    def lookup(self, state, env: Environment, parent=None) -> Hit | None:
        c = self.cfg
        m, finest = c.a / (c.a + c.b), None
        for level in reversed(self.lifter.levels):      # coarse -> fine
            key = self.lifter.key(state, env, level, parent)
            if key is None or key not in self.stats:
                continue
            pos, neg = self.stats[key]
            if pos + neg < c.min_count:
                continue
            m = (pos + c.kappa * m) / (pos + neg + c.kappa)
            finest = (level, pos, neg)
        if finest is None:
            return None
        level, pos, neg = finest
        if pos == 0 and neg >= c.dead_min and c.use_negative:
            return Hit(0.0, c.dead_pseudo, level, pos, neg, True)
        return Hit(round(m, 4), min(c.pseudo_scale * (pos + neg), c.max_pseudo), level, pos, neg, False)

    def dag(self, level: str = "wl1") -> nx.DiGraph:
        """The abstract search DAG at one level, with pos/neg counts on its nodes."""
        g = nx.DiGraph()
        for (u, v), count in self.edges.items():
            if u.startswith(level + "|"):
                g.add_edge(u, v, count=count)
        for node in g.nodes:
            pos, neg = self.stats.get(node, [0, 0])
            g.nodes[node].update(pos=pos, neg=neg)
        return g
