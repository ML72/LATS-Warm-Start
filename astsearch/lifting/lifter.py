"""Lifting: map concrete states to task-invariant keys on a fine-to-coarse chain.

A RuleSet turns a state into a relation graph (vertices = entities labelled by role, edges = relations).
Every key carries `progress` and its level name. Two chains:

    exact -> wl2  -> wl1  -> wl0     whole state: the Weisfeiler-Lehman hash of the graph; wl0 sees only vertex labels
    exact -> loc2 -> loc1 -> loc0    local: the WL colours, at depth 2, 1 or 0, of the entities the last move changed

`exact` is the unabstracted state. Whole-state keys stop recurring across tasks once states hold many entities;
local keys describe a move in its context, so they keep recurring, but they need the state the move came from.
A local level ending in "a" (loc1a) ignores progress, pooling the same move from any point of the episode.
"""
from __future__ import annotations

import hashlib
import itertools
import threading
from collections import Counter, OrderedDict
from typing import NamedTuple, Protocol

import networkx as nx

from ..envs.base import Environment
from .rules import RuleSet, combined_label

LEVELS = ("exact", "wl2", "wl1", "wl0")
LOCAL_LEVELS = ("exact", "loc2", "loc1", "loc0")
MAX_CACHED_GRAPHS = 4096


class Lifter(Protocol):
    levels: tuple[str, ...]     # fine -> coarse

    def key(self, state, env: Environment, level: str, parent=None) -> str | None:
        """None when the level needs a `parent` and there is none."""


class Compact(NamedTuple):
    """A relation graph reduced to what local keys need."""
    ids: list[str]                      # entity identities, to match entities across a move
    labels: list[str]
    out: list[list[tuple[str, int]]]    # per vertex: (edge label, neighbour)


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def wl_colours(g: Compact, depth: int) -> list[str]:
    """Each vertex's colour after `depth` rounds of WL refinement: a hash of its depth-hop neighbourhood."""
    colours = list(g.labels)
    for _ in range(depth):
        colours = [_digest(f"{colours[i]}|" + ";".join(sorted(f"{label}:{colours[j]}" for label, j in g.out[i])))
                   for i in range(len(colours))]
    return colours


def changed_vertices(before: Compact, after: Compact) -> list[int]:
    """Vertices of `after` whose label or labelled neighbours differ from the same entity's in `before`."""
    def signature(g: Compact, i: int) -> tuple:
        return g.ids[i], g.labels[i], tuple(sorted((label, g.ids[j]) for label, j in g.out[i]))

    unmatched = Counter(signature(before, i) for i in range(len(before.ids)))
    changed = []
    for i in range(len(after.ids)):
        s = signature(after, i)
        if unmatched[s]:
            unmatched[s] -= 1
        else:
            changed.append(i)
    return changed


class WLLifter:
    def __init__(self, rules: RuleSet, levels: tuple[str, ...] = LEVELS):
        self.rules, self.levels = rules, levels
        self._keys: dict[tuple, str] = {}     # the same states recur across tasks and seeds
        self._compact: OrderedDict[str, Compact] = OrderedDict()    # recent graphs: a parent serves all its children
        self._lock = threading.Lock()

    def graph(self, state, env: Environment) -> nx.Graph:
        rules, goal = self.rules, env.goal
        objects = rules.entities(state, goal)

        def relation(i: int, j: int) -> str:
            return combined_label(rules.relations, objects[i], objects[j], state, goal)

        g = nx.DiGraph() if rules.directed else nx.Graph()
        for i, x in enumerate(objects):
            g.add_node(i, label=combined_label(rules.roles, x, state, goal), entity=repr(x))
        if rules.directed:
            # networkx's WL hash loses arc direction when edges are labelled, so the label itself carries it.
            labels = {(i, j): relation(i, j) for i, j in itertools.permutations(range(len(objects)), 2)}
            for (i, j), forward in labels.items():
                backward = labels[j, i]
                if forward or backward:
                    g.add_edge(i, j, label=f"{forward}>{backward}")
        else:
            for i, j in itertools.combinations(range(len(objects)), 2):
                label = relation(i, j)
                if label:
                    g.add_edge(i, j, label=label)
        return g

    def key(self, state, env: Environment, level: str, parent=None) -> str | None:
        exact = env.exact_key(state)
        if level == "exact":
            return f"exact|{exact}"
        if level.startswith("loc"):
            return None if parent is None else self._local_key(state, parent, env, exact, level)
        if (exact, level) not in self._keys:
            # One graph serves every level: building it (all rule calls) costs far more than hashing it.
            g, progress = self.graph(state, env), self.rules.progress(state, env.goal)
            for other in {level, *self.levels} - {"exact"}:
                if not other.startswith("loc"):
                    self._keys[exact, other] = self._abstract_key(g, progress, other)
        return self._keys[exact, level]

    @staticmethod
    def _abstract_key(g: nx.Graph, progress, level: str) -> str:
        prefix = f"{level}|n={progress}|"
        if level == "wl0":
            return prefix + ",".join(sorted(nx.get_node_attributes(g, "label").values()))
        return prefix + nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="label",
                                                        iterations=int(level[2:]))

    def _local_key(self, state, parent, env: Environment, exact: str, level: str) -> str:
        source = env.exact_key(parent)
        if (exact, source, level) not in self._keys:
            after = self._graph_compact(state, env, exact)
            changed = changed_vertices(self._graph_compact(parent, env, source), after)
            progress = f"n={self.rules.progress(state, env.goal)}|"
            for other in {level, *self.levels}:
                if other.startswith("loc"):
                    depth = int(other[3])
                    colours = sorted(wl_colours(after, depth)[i] for i in changed)
                    body = ",".join(colours) if depth == 0 else _digest(",".join(colours))
                    self._keys[exact, source, other] = f"{other}|{'' if other.endswith('a') else progress}{body}"
        return self._keys[exact, source, level]

    def _graph_compact(self, state, env: Environment, exact: str) -> Compact:
        with self._lock:
            if exact in self._compact:
                self._compact.move_to_end(exact)
                return self._compact[exact]
        g = self.graph(state, env)
        out = [[] for _ in g.nodes]
        for i, j, data in g.edges(data=True):
            out[i].append((data["label"], j))
            if not g.is_directed():
                out[j].append((data["label"], i))
        compact = Compact([g.nodes[i]["entity"] for i in g.nodes], [g.nodes[i]["label"] for i in g.nodes], out)
        with self._lock:
            self._compact[exact] = compact
            if len(self._compact) > MAX_CACHED_GRAPHS:
                self._compact.popitem(last=False)
        return compact

    def keys(self, state, env: Environment, parent=None) -> dict[str, str | None]:
        return {level: self.key(state, env, level, parent) for level in self.levels}
