"""Sanity check on scaled-up Blocksworld: do the arithmetic findings survive a large action space? No API calls.

  results      success within 10 / 20 / 30 expansions, tokens, unread value verdicts
  significance task-level paired tests against cold and against the fixed rule, Holm-corrected
  coverage     how often the memory has anything to say about a test state, by level
  dead_ends    dead-end AUC by moves left: LLM value vs memory vs the fixed rule
  labels       tree-derived labels in the train traces, by moves left, and how often they are wrong
  ceiling      how often LLM proposals keep the task solvable, against random moves
  attribution  who proposed the moves on winning paths
  llm_free     the memory and the fixed rule with random proposals instead of the LLM

Usage:  python -m experiments.audit_blocksworld --run blocksworld [--sections results coverage]
"""
import argparse
import functools
import json
import random
import re
import time
from collections import Counter

import numpy as np

from astsearch.envs import make_env
from astsearch.experiment import CONDITIONS, build_memory, build_proposers, load_traces, stored_config, write_atomic
from astsearch.llm import NullLLM
from astsearch.metrics import auc, default_value_share, holm, paired_effect, success_at_budget, summarize
from astsearch.paths import RESULTS, Run
from astsearch.search.lats import LATS
from astsearch.search.prompts import DEFAULT_VALUE

SUITE = "blocksworld"
BUDGETS = np.array([10, 20, 30])
FREE_SEEDS = range(5)
MEMORIES = {"ast_propose": "whole-state keys, handwritten rules", "ast_llm_propose": "whole-state keys, LLM-written rules",
            "ast_local_propose": "local keys, handwritten rules", "ast_llm_local_propose": "local keys, LLM-written rules",
            "ast_llm_loc1_propose": "local keys to loc1, LLM-written rules"}
FREE = ("random", "random_heur_propose", "random_ast_propose", "random_llm_propose", "random_local_propose",
        "random_llm_local_propose")


class Data:
    def __init__(self, run: Run):
        self.run = run

    @functools.lru_cache(maxsize=None)
    def runs(self, condition: str) -> list[list[dict]]:
        return [load_traces([p]) for p in self.run.seed_traces(f"{SUITE}_test_{condition}")]

    def pooled(self, condition: str) -> list[dict]:
        return [t for seed in self.runs(condition) for t in seed]

    def conditions(self) -> list[str]:
        prefix = f"{SUITE}_test_"
        return sorted({re.sub(r"_s\d+$", "", p.stem)[len(prefix):] for p in self.run.traces.glob(f"{prefix}*_s*.jsonl")})

    @functools.cached_property
    def train(self) -> list[dict]:
        return load_traces([self.run.traces / f"{SUITE}_train_cold_s0.jsonl"])

    @functools.cached_property
    def tasks(self) -> list[dict]:
        return json.loads((RESULTS / f"tasks_{SUITE}.json").read_text())["test"]

    @functools.lru_cache(maxsize=None)
    def scorer(self, condition: str):
        """The memory (or fixed rule) a condition searches with."""
        return build_memory(CONDITIONS[condition], SUITE, self.train, self.run)


def rates(runs: list[list[dict]]) -> dict:
    curves = np.array([success_at_budget(r, BUDGETS) for r in runs])
    return {f"@{b}": float(curves[:, i].mean()) for i, b in enumerate(BUDGETS)}


def results(data: Data) -> dict:
    out = {}
    for condition in data.conditions():
        traces = data.pooled(condition)
        stats = summarize(traces)
        out[condition] = {"seeds": len(data.runs(condition)), "n": len(traces), **rates(data.runs(condition)),
                          "tokens": stats["tokens"], "default_value_share": default_value_share(traces)}
    return out


def significance(data: Data) -> dict:
    rows = {}
    for condition in data.conditions():
        for baseline in ("cold", "heur_propose"):
            if condition != baseline and data.runs(baseline):
                for b in BUDGETS:
                    rows[f"{condition} vs {baseline}@{b}"] = paired_effect(data.runs(condition), data.runs(baseline), int(b))
    holm(rows)
    return rows


def _nodes(traces: list[dict]):
    """(env, node, parent node) for every non-root, non-terminal node."""
    for t in traces:
        env, by_id = make_env(t["task"]), {n["id"]: n for n in t["nodes"]}
        for n in t["nodes"]:
            if n["parent"] is not None and not n["terminal"]:
                yield env, n, by_id[n["parent"]]


def _lookup(scorer, env, node: dict, parent: dict):
    return scorer.lookup(env.parse_state(node["state"]), env, parent=env.parse_state(parent["state"]))


def coverage(data: Data) -> dict:
    out = {}
    nodes = list(_nodes(data.pooled("cold")))
    for condition in MEMORIES:
        try:
            memory = data.scorer(condition)
        except FileNotFoundError as error:
            out[condition] = str(error)
            continue
        levels = Counter(getattr(_lookup(memory, env, n, p), "level", None) for env, n, p in nodes)
        # Proposal coverage: of all legal moves from a sample of expanded states, how many the memory can score.
        rng, scored, total, seconds = random.Random(0), 0, 0, 0.0
        for env, n, _ in rng.sample(nodes, min(200, len(nodes))):
            state = env.parse_state(n["state"])
            start = time.perf_counter()
            hits = [memory.lookup(env.step(state, a), env, parent=state) for a in env.legal_actions(state)]
            seconds += time.perf_counter() - start
            scored, total = scored + sum(h is not None for h in hits), total + len(hits)
        out[condition] = {"nodes": len(nodes), "hit_share": 1 - levels[None] / len(nodes),
                          "by_level": {str(k): v / len(nodes) for k, v in levels.items()},
                          "legal_moves_scored": scored / max(total, 1), "seconds_per_state_scored": seconds / 200}
    return out


def dead_ends(data: Data) -> dict:
    scorers = {"memory": data.scorer("ast_propose"), "local_memory": data.scorer("ast_local_propose"),
               "rule": data.scorer("heur_propose")}
    rows = {"y": [], "left": [], "llm": [], **{k: [] for k in scorers}}
    for env, n, p in _nodes(data.pooled("cold")):
        if n["llm_value"] is None:
            continue
        rows["y"].append(n["oracle_solvable"])
        rows["left"].append(env.parse_state(n["state"]).moves_left)
        rows["llm"].append(n["llm_value"])
        for name, scorer in scorers.items():
            hit = _lookup(scorer, env, n, p)
            rows[name].append(hit.m if hit else 0.5)
    table = {k: np.array(v, float) for k, v in rows.items()}
    out = {"n": len(table["y"]), "solvable_rate": float(table["y"].mean()),
           "verdicts_read": float((table["llm"] != DEFAULT_VALUE).mean())}
    groups = {"pooled": np.ones(len(table["y"]), bool)} | {f"{int(k)}_left": table["left"] == k for k in sorted(set(table["left"]))}
    for label, select in groups.items():
        out[label] = {"n": int(select.sum()), "solvable_rate": float(table["y"][select].mean()),
                      **{s: auc(table["y"][select], table[s][select]) for s in ("llm", *scorers)}}
    return out


def labels(data: Data) -> dict:
    pos, dead, wrong_pos, wrong_dead = Counter(), Counter(), Counter(), Counter()
    for env, n, _ in _nodes(data.train):
        left = env.parse_state(n["state"]).moves_left
        if n["success_below"]:
            pos[left] += 1
            wrong_pos[left] += not n["oracle_solvable"]
        elif n["verified_dead"]:
            dead[left] += 1
            wrong_dead[left] += n["oracle_solvable"]
    keys = sorted(set(pos) | set(dead))
    return {"by_moves_left": {k: {"success_below": pos[k], "verified_dead": dead[k], "dead_but_solvable": wrong_dead[k]} for k in keys},
            "success_below": sum(pos.values()), "verified_dead": sum(dead.values()),
            "wrong_success": sum(wrong_pos.values()), "wrong_dead": sum(wrong_dead.values())}


def ceiling(data: Data) -> dict:
    llm, rand = [], []
    for t in data.pooled("cold"):
        env, by_parent = make_env(t["task"]), {}
        for n in t["nodes"]:
            if n["parent"] is not None and n["source"] == "llm":
                by_parent.setdefault(n["parent"], []).append(n["oracle_solvable"])
        for pid, kids in by_parent.items():
            parent = next(n for n in t["nodes"] if n["id"] == pid)
            if not parent["oracle_solvable"]:
                continue
            state = env.parse_state(parent["state"])
            moves = [env.step(state, a) for a in env.legal_actions(state)]
            llm.append(np.mean(kids))
            rand.append(np.mean([env.solvable(m) for m in moves]))
    return {"solvable_share_of_llm_proposals": float(np.mean(llm)), "solvable_share_of_legal_moves": float(np.mean(rand)),
            "expansions": len(llm)}


def attribution(data: Data) -> dict:
    out = {}
    for condition in data.conditions():
        tally = Counter()
        for t in data.pooled(condition):
            if not t["solved"]:
                continue
            by_id = {n["id"]: n for n in t["nodes"]}
            node, sources = next(n for n in t["nodes"] if n["success"]), []
            while node["parent"] is not None:
                sources.append(node["source"])
                node = by_id[node["parent"]]
            tally["solved"] += 1
            tally["moves"] += len(sources)
            tally["memory_moves"] += sum(s != "llm" for s in sources)
            tally["solved_with_non_llm_move"] += any(s != "llm" for s in sources)
        if tally["solved"] and tally["memory_moves"]:
            out[condition] = dict(tally)
    return out


def free_runs(condition: str, data: Data) -> list[list[dict]]:
    memory = data.scorer(condition) if CONDITIONS[condition].memory else None
    config = stored_config(data.run)
    outcomes = []
    for seed in FREE_SEEDS:
        proposers = build_proposers(CONDITIONS[condition], memory, seed)
        searches = [LATS(NullLLM(), config, memory, proposers, condition, seed).run(make_env(t)) for t in data.tasks]
        outcomes.append([{"solved": r.solved, "expansions_to_solve": r.expansions_to_solve} for r in searches])
    return outcomes


def llm_free(data: Data) -> dict:
    out = {"cold LATS (real LLM)": rates(data.runs("cold"))}
    for condition in FREE:
        try:
            out[condition] = rates(free_runs(condition, data))
        except FileNotFoundError as error:
            out[condition] = str(error)
        print(condition, out[condition], flush=True)
    return out


SECTIONS = {f.__name__: f for f in (results, significance, coverage, dead_ends, labels, ceiling, attribution, llm_free)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=SUITE)
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    args = parser.parse_args()
    data = Data(Run(args.run))
    path = data.run.root / "audit.json"
    audit = json.loads(path.read_text()) if path.exists() else {}
    for name in args.sections:
        audit[name] = SECTIONS[name](data)
        write_atomic(path, json.dumps(audit, indent=1, default=float))
        print(f"finished {name}", flush=True)


if __name__ == "__main__":
    main()
