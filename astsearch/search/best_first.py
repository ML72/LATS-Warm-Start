"""Greedy best-first search, the search AutoHD pairs with its heuristic.

Each expansion asks the LLM for k next steps from the best open state, as LATS does, and a scorer ranks the resulting
states. There are no LLM value calls, rollouts or reflections, and states the scorer calls dead ends are pruned. One
expansion is one LLM proposal call, so budgets compare directly with LATS. Proposal prompts and sampling match LATS,
so the two share cached replies for the states both reach.
"""
from __future__ import annotations

import heapq
import itertools
from typing import Sequence

from ..envs.base import Environment
from ..llm import Usage
from . import prompts
from .lats import LATSConfig, Node, SearchResult, WarmStart
from .proposers import Proposer


class BestFirst:
    def __init__(self, llm, config: LATSConfig, scorer: WarmStart, proposers: Sequence[Proposer] = (),
                 condition: str = "autohd", seed: int = 0):
        self.llm, self.cfg, self.scorer, self.proposers = llm, config, scorer, proposers
        self.condition, self.seed = condition, seed

    def run(self, env: Environment, memory_text: str = "") -> SearchResult:
        self.env, self.memory_text, self.usage, self.nodes = env, memory_text, Usage(), []
        order, root = itertools.count(), self._new_node(env.initial_state())
        frontier, seen = [(0.0, 0, next(order), root)], {root.state}
        expansions, solved_at, solution = 0, None, []
        while frontier and expansions < self.cfg.max_expansions and solved_at is None:
            *_, node = heapq.heappop(frontier)
            expansions += 1
            node.expanded, node.expand_order = True, expansions
            for action, source in self._propose(node):
                child = self._new_node(env.step(node.state, action), node, str(action), source)
                node.children.append(child)
                child.terminal = env.is_terminal(child.state)
                if child.terminal:
                    child.success, child.exhausted = env.is_success(child.state), True
                    if child.success and solved_at is None:
                        solved_at, solution = expansions, [p.action for p in child.path()[1:]]
                    continue
                if child.state in seen:
                    child.exhausted = True
                    continue
                seen.add(child.state)
                child.mem = self.scorer.lookup(child.state, env, parent=node.state)
                if child.mem is not None and child.mem.dead:
                    child.exhausted = True
                    continue
                score = child.mem.m if child.mem is not None else 0.0
                heapq.heappush(frontier, (-score, -len(child.path()), next(order), child))
        return SearchResult(env.task, self.condition, solved_at is not None, expansions, solved_at, self.usage, solution,
                            self.nodes, [])

    def _propose(self, node: Node) -> list[tuple]:
        prompt = prompts.propose_prompt(self.env, node.state, self.cfg.k, [], self.memory_text)
        text, usage = self.llm.chat([{"role": "user", "content": prompt}], temperature=self.cfg.temperature,
                                    max_tokens=200, sample_key=f"seed{self.seed}")
        self.usage.add(usage)
        proposals = [(a, "llm") for a in self.env.parse_actions(node.state, text)[: self.cfg.k]]
        for proposer in self.proposers:
            taken = [a for a, _ in proposals]
            proposals += [(a, proposer.source) for a in proposer.propose(self.env, node.state, taken)]
        return proposals

    def _new_node(self, state, parent: Node | None = None, action: str = "", source: str = "") -> Node:
        node = Node(id=len(self.nodes), state=state, parent=parent, action=action, source=source)
        self.nodes.append(node)
        return node
