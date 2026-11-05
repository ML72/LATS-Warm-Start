"""Lifting: map concrete states to task-invariant keys on a fine-to-coarse chain.

A RuleSet turns a state into a relation graph (vertices = entities labelled by role, edges = relations).
The key is the Weisfeiler-Lehman hash of that graph, plus `progress` and the level name:

    exact  ->  wl2  ->  wl1  ->  wl0          (fine -> coarse)

`exact` is the unabstracted state. `wl0` sees only the multiset of vertex labels.
"""
from __future__ import annotations

import itertools
from typing import Protocol

import networkx as nx

from ..envs.base import Environment
from .rules import RuleSet, combined_label

LEVELS = ("exact", "wl2", "wl1", "wl0")


class Lifter(Protocol):
    levels: tuple[str, ...]     # fine -> coarse

    def key(self, state, env: Environment, level: str) -> str: ...


class WLLifter:
    def __init__(self, rules: RuleSet, levels: tuple[str, ...] = LEVELS):
        self.rules, self.levels = rules, levels
        self._keys: dict[tuple[str, str], str] = {}     # the same states recur across tasks and seeds

    def graph(self, state, env: Environment) -> nx.Graph:
        rules, goal = self.rules, env.goal
        objects = rules.entities(state, goal)

        def relation(i: int, j: int) -> str:
            return combined_label(rules.relations, objects[i], objects[j], state, goal)

        g = nx.DiGraph() if rules.directed else nx.Graph()
        for i, x in enumerate(objects):
            g.add_node(i, label=combined_label(rules.roles, x, state, goal))
        if rules.directed:
            # networkx's WL hash loses arc direction when edges are labelled, so the label itself carries it.
            for i, j in itertools.permutations(range(len(objects)), 2):
                forward, backward = relation(i, j), relation(j, i)
                if forward or backward:
                    g.add_edge(i, j, label=f"{forward}>{backward}")
        else:
            for i, j in itertools.combinations(range(len(objects)), 2):
                label = relation(i, j)
                if label:
                    g.add_edge(i, j, label=label)
        return g

    def key(self, state, env: Environment, level: str) -> str:
        exact = env.exact_key(state)
        if level == "exact":
            return f"exact|{exact}"
        if (exact, level) not in self._keys:
            self._keys[exact, level] = self._abstract_key(state, env, level)
        return self._keys[exact, level]

    def _abstract_key(self, state, env: Environment, level: str) -> str:
        prefix = f"{level}|n={self.rules.progress(state, env.goal)}|"
        g = self.graph(state, env)
        if level == "wl0":
            return prefix + ",".join(sorted(nx.get_node_attributes(g, "label").values()))
        return prefix + nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="label",
                                                        iterations=int(level[2:]))

    def keys(self, state, env: Environment) -> dict[str, str]:
        return {level: self.key(state, env, level) for level in self.levels}
