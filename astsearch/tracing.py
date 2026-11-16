"""Serialise search trees to JSON traces, with post-hoc labels.

Tree-derived labels, available to the memory:
  success_below   a success terminal exists in this node's subtree
  verified_dead   every child led to failure, as observed by this search only: proposals are a subset
                  of the legal actions, so this label can be wrong. A node with no usable proposals
                  has no evidence either way and gets no label.
Evaluation-only label, never read by the memory:
  oracle_solvable
"""
from __future__ import annotations

from dataclasses import asdict

from .envs.base import Environment
from .search.lats import Node, SearchResult


def _success_below(nodes: list[Node]) -> dict[int, bool]:
    out = {n.id: n.success for n in nodes}
    for n in sorted(nodes, key=lambda n: -len(n.path())):   # deepest first
        if out[n.id] and n.parent is not None:
            out[n.parent.id] = True
    return out


def _verified_dead(nodes: list[Node]) -> dict[int, bool]:
    dead = {}
    for n in sorted(nodes, key=lambda n: -len(n.path())):   # deepest first
        dead[n.id] = not n.success if n.terminal else bool(n.children) and all(dead[c.id] for c in n.children)
    return dead


def result_to_dict(result: SearchResult, env: Environment) -> dict:
    below, dead = _success_below(result.nodes), _verified_dead(result.nodes)
    nodes = [{
        "id": n.id, "parent": n.parent.id if n.parent else None, "action": n.action, "source": n.source,
        "state": env.format_state(n.state), "depth": len(n.path()) - 1,
        "terminal": n.terminal, "success": n.success, "expanded": n.expanded,
        "expand_order": n.expand_order, "llm_value": n.llm_value, "prior": round(n.prior, 4),
        "n": n.n, "q": round(n.q, 4), "n0": n.n0, "mem": asdict(n.mem) if n.mem else None,
        "success_below": below[n.id], "verified_dead": dead[n.id],
        "oracle_solvable": env.solvable(n.state),
    } for n in result.nodes]
    return {
        "task": result.task, "condition": result.condition, "solved": result.solved,
        "expansions": result.expansions, "expansions_to_solve": result.expansions_to_solve,
        "calls": result.usage.calls, "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens, "solution": result.solution,
        "reflections": result.reflections, "nodes": nodes,
    }
