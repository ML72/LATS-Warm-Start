"""Metrics computed from JSONL traces (see tracing.py for the format)."""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import binomtest

from .envs import make_env
from .search.prompts import DEFAULT_VALUE


def task_id(task: dict) -> str:
    return json.dumps(task, sort_keys=True)


def success_at_budget(traces: list[dict], budgets: np.ndarray) -> np.ndarray:
    """Fraction solved within b expansions. Reads prefixes of one max-budget run, which matches a separate
    run at budget b up to the rollout being cut at the boundary."""
    e = np.array([t["expansions_to_solve"] if t["solved"] else np.inf for t in traces])
    return np.array([(e <= b).mean() for b in budgets])


def dead_end_rate(trace: dict) -> float:
    """Fraction of expanded non-root nodes that are provably unsolvable (oracle)."""
    expanded = [n for n in trace["nodes"] if n["expanded"] and n["parent"] is not None]
    return float(np.mean([not n["oracle_solvable"] for n in expanded])) if expanded else 0.0


def default_value_share(traces: list[dict]) -> float:
    """Fraction of evaluated states whose LLM value is the parser's fallback, i.e. no verdict was read."""
    values = [n["llm_value"] for t in traces for n in t["nodes"]
              if n["parent"] is not None and not n["terminal"] and n["llm_value"] is not None]
    return float(np.mean([v == DEFAULT_VALUE for v in values])) if values else 0.0


def summarize(traces: list[dict]) -> dict:
    solved = np.array([t["solved"] for t in traces], float)
    expansions = np.array([t["expansions"] for t in traces], float)
    tokens = np.array([t["prompt_tokens"] + t["completion_tokens"] for t in traces], float)
    dead = np.array([dead_end_rate(t) for t in traces])
    solved_tokens = tokens[solved == 1]
    return {
        "n": len(traces), "success": solved.mean(), "success_se": solved.std(ddof=1) / np.sqrt(len(solved)),
        "expansions": expansions.mean(), "tokens": tokens.mean(), "dead_end_rate": dead.mean(),
        "tokens_per_success": tokens.sum() / max(solved.sum(), 1),
        "median_tokens_solved": float(np.median(solved_tokens)) if len(solved_tokens) else float("nan"),
    }


def paired_sign_test(a: list[dict], b: list[dict]) -> dict:
    """Exact McNemar test on per-task success (a vs b on the same tasks, same seed)."""
    other = {task_id(t["task"]): t["solved"] for t in b}
    wins = sum(1 for t in a if t["solved"] and not other[task_id(t["task"])])
    losses = sum(1 for t in a if not t["solved"] and other[task_id(t["task"])])
    p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    return {"wins": wins, "losses": losses, "p": p}


def node_scores(traces: list[dict], memory) -> dict[str, np.ndarray]:
    """For every non-terminal, non-root node: oracle label, LLM value and memory score."""
    y, llm, mem, covered, depth = [], [], [], [], []
    for t in traces:
        env = make_env(t["task"])
        for n in t["nodes"]:
            if n["parent"] is None or n["terminal"] or n["llm_value"] is None:
                continue
            hit = memory.lookup(env.parse_state(n["state"]), env)
            y.append(n["oracle_solvable"])
            llm.append(n["llm_value"])
            mem.append(hit.m if hit else np.nan)
            covered.append(hit is not None)
            depth.append(n["depth"])
    return {k: np.array(v, float) for k, v in dict(y=y, llm=llm, mem=mem, covered=covered, depth=depth).items()}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney statistic (ties count 1/2)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))
