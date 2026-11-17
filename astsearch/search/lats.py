"""Language Agent Tree Search (LATS) with a warm-start hook.

One iteration is one LLM expansion:
  1. Selection   descend from the root with PUCT over non-exhausted children.
  2. Expansion   the LLM proposes k next steps; proposers may add more.
  3. Evaluation  terminal children get the environment reward; the rest get a batched LLM value.
  4. Simulation  greedy rollout to a terminal state. Every rollout step counts toward the budget.
  5. Backprop    the leaf value is propagated to the root.
  6. Reflection  a terminal failure yields a one-line lesson for later proposals in the same task.

A state already in the tree is not searched again: with cached sampling it would return the same proposals.

Warm start: a `WarmStart` gives a new child a score m and pseudo-visits n0, which enter PUCT as
    Q(c) = (w + n0 * m) / (n + n0),   U(c) = c_puct * P(c) * sqrt(sum_n) / (1 + n + n0)
and the prior mixes m with the LLM value. Without a warm start this is plain cold-start LATS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from ..envs.base import Environment
from ..llm import Usage
from . import prompts
from .proposers import Proposer


class WarmStart(Protocol):
    def lookup(self, state, env: Environment, parent=None) -> Any:
        """An object with `.m` in [0, 1] and `.n0`, or None if nothing is known. `parent` is the state it came from."""


@dataclass
class LATSConfig:
    k: int = 5                    # LLM proposals per expansion
    max_expansions: int = 30      # LLM proposal calls per task
    c_puct: float = 1.0
    rollout: bool = True
    reflection: bool = True
    max_reflections: int = 3
    temperature: float = 0.7
    prior_mix: float = 0.5        # lambda: weight of the memory score in the geometric prior
    value_tokens_per_state: int = 300   # room to reason: about 100 are used, and 20 cuts every verdict off


@dataclass
class Node:
    id: int
    state: Any
    parent: "Node | None" = None
    action: str = ""
    source: str = ""              # who proposed `action`: "llm", or a Proposer's source
    children: list["Node"] = field(default_factory=list)
    expanded: bool = False
    terminal: bool = False
    success: bool = False
    exhausted: bool = False
    llm_value: float | None = None
    prior: float = 1.0
    n: float = 0.0
    w: float = 0.0
    n0: float = 0.0
    w0: float = 0.0
    mem: Any = None
    expand_order: int | None = None

    @property
    def q(self) -> float:
        total = self.n + self.n0
        return (self.w + self.w0) / total if total > 0 else 0.0

    def path(self) -> list["Node"]:
        out, cur = [], self
        while cur is not None:
            out.append(cur)
            cur = cur.parent
        return out[::-1]


@dataclass
class SearchResult:
    task: dict
    condition: str
    solved: bool
    expansions: int
    expansions_to_solve: int | None
    usage: Usage
    solution: list[str]
    nodes: list[Node]
    reflections: list[str]


class LATS:
    def __init__(self, llm, config: LATSConfig, warm_start: WarmStart | None = None,
                 proposers: Sequence[Proposer] = (), condition: str = "cold", seed: int = 0):
        self.llm, self.cfg, self.warm, self.proposers = llm, config, warm_start, proposers
        self.condition, self.seed = condition, seed

    def run(self, env: Environment, memory_text: str = "") -> SearchResult:
        self.env, self.memory_text = env, memory_text
        self.usage, self.reflections, self.nodes = Usage(), [], []
        self.expansions, self.solved_at, self.solution = 0, None, []
        root = self._new_node(env.initial_state())
        self.seen = {root.state: root}
        while self.expansions < self.cfg.max_expansions and self.solved_at is None:
            leaf = self._select(root)
            if leaf is None:    # the whole tree is exhausted
                break
            self._expand_and_simulate(leaf)
        return SearchResult(env.task, self.condition, self.solved_at is not None, self.expansions, self.solved_at,
                            self.usage, self.solution, self.nodes, list(self.reflections))

    def _select(self, node: Node) -> Node | None:
        while node.expanded:
            live = [c for c in node.children if not c.exhausted]
            if not live:
                return None
            sqrt_n = math.sqrt(sum(c.n + c.n0 for c in node.children) + 1)
            node = max(live, key=lambda c: c.q + self.cfg.c_puct * c.prior * sqrt_n / (1 + c.n + c.n0))
        return None if node.exhausted else node

    def _expand_and_simulate(self, node: Node) -> None:
        while True:
            best = self._expand(node)
            if best is None or self.solved_at is not None:
                return
            if best.exhausted or not self.cfg.rollout or self.expansions >= self.cfg.max_expansions:
                self._backprop(best, float(best.success) if best.terminal else best.llm_value)
                if best.terminal and not best.success:
                    self._reflect(best)
                return
            node = best

    def _expand(self, node: Node) -> Node | None:
        """Expand `node` and return its best child, or None if nothing usable was proposed."""
        self.expansions += 1
        node.expanded, node.expand_order = True, self.expansions
        proposals = self._propose(node)
        if not proposals:
            self._mark_exhausted(node)
            self._backprop(node, 0.0)
            return None

        node.children = [self._new_node(self.env.step(node.state, a), node, str(a), source) for a, source in proposals]
        self._evaluate(node.children)
        self._apply_memory(node.children)

        winners = [c for c in node.children if c.success]
        if winners:
            self.solved_at = self.expansions
            self.solution = [p.action for p in winners[0].path()[1:]]
            self._backprop(winners[0], 1.0)
            return winners[0]
        if all(c.exhausted for c in node.children):
            self._mark_exhausted(node)
        return max(node.children, key=lambda c: (not c.exhausted, c.q, c.prior))

    def _propose(self, node: Node) -> list[tuple]:
        prompt = prompts.propose_prompt(self.env, node.state, self.cfg.k,
                                        self.reflections[-self.cfg.max_reflections:], self.memory_text)
        text = self._call(prompt, max_tokens=200, temperature=self.cfg.temperature)
        proposals = [(a, "llm") for a in self.env.parse_actions(node.state, text)[: self.cfg.k]]
        for proposer in self.proposers:
            taken = [a for a, _ in proposals]
            proposals += [(a, proposer.source) for a in proposer.propose(self.env, node.state, taken)]
        return proposals

    def _evaluate(self, children: list[Node]) -> None:
        open_children = []
        for c in children:
            c.terminal = self.env.is_terminal(c.state)
            if c.terminal:
                c.success = self.env.is_success(c.state)
                c.llm_value, c.exhausted = float(c.success), True
            elif c.state in self.seen:
                c.llm_value, c.exhausted = self.seen[c.state].llm_value or 0.0, True
            else:
                self.seen[c.state] = c
                open_children.append(c)
        if open_children:
            text = self._call(prompts.value_prompt(self.env, [c.state for c in open_children]),
                              max_tokens=self.cfg.value_tokens_per_state * len(open_children), temperature=0.0)
            for c, v in zip(open_children, prompts.parse_values(text, len(open_children))):
                c.llm_value = v
        for c in children:
            c.n, c.w = 1.0, c.llm_value

    def _apply_memory(self, children: list[Node]) -> None:
        for c in children:
            if self.warm is not None and not c.terminal:
                c.mem = self.warm.lookup(c.state, self.env, parent=c.parent.state)
                if c.mem is not None:
                    c.n0, c.w0 = c.mem.n0, c.mem.n0 * c.mem.m
        lam, eps = self.cfg.prior_mix, 1e-3
        raw = []
        for c in children:
            p = c.llm_value + eps
            if c.mem is not None:
                p = p ** (1 - lam) * (c.mem.m + eps) ** lam
            raw.append(p)
        total = sum(raw)
        for c, p in zip(children, raw):
            c.prior = p / total

    def _backprop(self, node: Node, value: float) -> None:
        # The leaf already holds its evaluation as its first visit.
        for p in node.path()[:-1]:
            p.n += 1
            p.w += value

    def _mark_exhausted(self, node: Node) -> None:
        node.exhausted = True
        p = node.parent
        while p is not None and p.expanded and all(c.exhausted for c in p.children):
            p.exhausted = True
            p = p.parent

    def _reflect(self, leaf: Node) -> None:
        if not self.cfg.reflection:
            return
        path = leaf.path()
        steps = [prompts.trajectory_step(self.env, p.action, p.state) for p in path[1:]]
        text = self._call(prompts.reflect_prompt(self.env, path[0].state, steps), max_tokens=60, temperature=0.0)
        if text.strip():
            self.reflections.append(text.strip().splitlines()[0][:200])

    def _new_node(self, state, parent: Node | None = None, action: str = "", source: str = "") -> Node:
        node = Node(id=len(self.nodes), state=state, parent=parent, action=action, source=source)
        self.nodes.append(node)
        return node

    def _call(self, prompt: str, max_tokens: int, temperature: float) -> str:
        text, usage = self.llm.chat([{"role": "user", "content": prompt}], temperature=temperature,
                                    max_tokens=max_tokens, sample_key=f"seed{self.seed}")
        self.usage.add(usage)
        return text
