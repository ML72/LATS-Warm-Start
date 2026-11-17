"""Why the conditions do what they do, from stored traces and the exact oracle. No API calls.

    python -m experiments.diagnostics --suite blocksworld [--sections dead_ends ceiling]

  dead_ends     how well the LLM value and each scorer (memories, fixed rule, AutoHD heuristic) separate solvable
                states from dead ends on cold test trees, by progress (numbers or moves left)
  labels        tree-derived labels in the train trees, by progress, and how often the oracle contradicts them
  ceiling       at solvable states that cold search expands: how often the LLM's proposals keep the task solvable,
                against a random legal move
  coverage      how often each memory has statistics for a state cold search reaches, by key level
  ties          how often a heuristic's two proposals are an arbitrary pick among tied moves, and whether the memory
                breaking those ties keeps more proposals solvable
  llm_free      zero-token controls: the LLM's proposals replaced by random ones and its values by a constant
  amortization  tokens spent building a memory against tokens it saves per task

The oracle is used here only, never by search, memory or synthesis. Results go to results/runs/<run>/diagnostics.json.
"""
import argparse
import functools
import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from astsearch.conditions import CONDITIONS, build_memory, build_proposers, without_llm
from astsearch.envs import make_env
from astsearch.lifting import load_rules
from astsearch.llm import NullLLM
from astsearch.metrics import auc, success_at_budget, summarize
from astsearch.paths import Run
from astsearch.runner import load_traces, stored_config, without_tasks, write_atomic
from astsearch.search.best_first import BestFirst
from astsearch.search.lats import LATS
from astsearch.search.prompts import DEFAULT_VALUE

from experiments.suites import SOURCES, SUITES

BUDGETS = np.array([5, 10, 20, 30])
SCORERS = ("ast_propose", "ast_local_propose", "ast_llm_propose", "ast_llm_loc1_propose", "heur_propose", "autohd_propose")
LLM_FREE = ("cold", "ast_propose", "ast_local_propose", "ast_llm_loc1_propose", "heur_propose", "autohd_propose",
            "autohd_ast_local_propose")
FREE_SEEDS = range(5)
TIEBREAKS = {"heur_propose": "heur_ast_local_propose", "autohd_propose": "autohd_ast_local_propose"}
TIE_STATES = 500    # sampled states; the oracle labels every move in a tie


class Suite:
    """Traces, memories and scorers of one suite in its run."""

    def __init__(self, name: str, source: str | None):
        self.suite, self.run = SUITES[name], Run(SUITES[name].run)
        self.source = source or self.suite.memory or "game24"
        self.domain = make_env(self.test[0]).domain
        self.progress = load_rules("handwritten", self.domain).progress    # numbers left, or moves left

    @functools.cached_property
    def test(self) -> list[dict]:
        return self.suite.split()[1]

    @functools.cached_property
    def cold(self) -> list[dict]:
        return [t for p in self.run.seed_traces(f"{self.suite.name}_test_cold") for t in load_traces([p])]

    @functools.cached_property
    def trees(self) -> list[dict]:
        """The memory source's train trees, without test tasks. They must exist: diagnostics never call the LLM."""
        paths = [self.run.traces / f"{name}_train_cold_s0.jsonl" for name in SOURCES[self.source]]
        return without_tasks(load_traces(paths), self.test)

    @functools.lru_cache(maxsize=None)
    def scorer(self, condition: str):
        return build_memory(CONDITIONS[condition], self.domain, self.trees, self.run)

    def scorers(self) -> dict:
        out = {}
        for name in SCORERS:
            try:
                out[name] = self.scorer(name)
            except FileNotFoundError:      # LLM-written rules or heuristic not synthesized in this run
                continue
        return out


def nodes(traces: list[dict]):
    """(env, state, parent state, node) for every non-root, non-terminal node."""
    for t in traces:
        env, by_id = make_env(t["task"]), {n["id"]: n for n in t["nodes"]}
        for n in t["nodes"]:
            if n["parent"] is not None and not n["terminal"]:
                yield env, env.parse_state(n["state"]), env.parse_state(by_id[n["parent"]]["state"]), n


def dead_ends(s: Suite) -> dict:
    scorers = s.scorers()
    rows = {"y": [], "progress": [], "llm": [], **{name: [] for name in scorers}}
    for env, state, parent, n in nodes(s.cold):
        if n["llm_value"] is None:
            continue
        rows["y"].append(n["oracle_solvable"])
        rows["progress"].append(s.progress(state, env.goal))
        rows["llm"].append(n["llm_value"])
        for name, scorer in scorers.items():
            hit = scorer.lookup(state, env, parent=parent)
            rows[name].append(0.5 if hit is None else hit.m)
    table = {k: np.array(v, float) for k, v in rows.items()}
    groups = {"pooled": np.ones(len(table["y"]), bool)}
    groups |= {f"progress_{int(p)}": table["progress"] == p for p in sorted(set(table["progress"]))}
    out = {"states": len(table["y"]), "solvable_share": float(table["y"].mean()),
           "verdicts_read": float((table["llm"] != DEFAULT_VALUE).mean())}
    for label, select in groups.items():
        out[label] = {"states": int(select.sum()), "solvable_share": float(table["y"][select].mean()),
                      **{name: auc(table["y"][select], table[name][select]) for name in ("llm", *scorers)}}
    return out


def labels(s: Suite) -> dict:
    counts = {key: Counter() for key in ("success_below", "verified_dead", "success_below_but_dead", "dead_but_solvable")}
    for env, state, _, n in nodes(s.trees):
        progress = s.progress(state, env.goal)
        if n["success_below"]:
            counts["success_below"][progress] += 1
            counts["success_below_but_dead"][progress] += not n["oracle_solvable"]
        elif n["verified_dead"]:
            counts["verified_dead"][progress] += 1
            counts["dead_but_solvable"][progress] += n["oracle_solvable"]
    unlabelled = sum(1 for _ in nodes(s.trees)) - sum(counts["success_below"].values()) - sum(counts["verified_dead"].values())
    return {"unlabelled": unlabelled, **{k: sum(v.values()) for k, v in counts.items()},
            "by_progress": {p: {k: v[p] for k, v in counts.items()} for p in sorted(counts["success_below"].keys()
                                                                                   | counts["verified_dead"].keys())}}


def ceiling(s: Suite) -> dict:
    llm_share, legal_share, any_solvable = [], [], []
    for t in s.cold:
        env, children = make_env(t["task"]), {}
        for n in t["nodes"]:
            if n["parent"] is not None and n["source"] == "llm":
                children.setdefault(n["parent"], []).append(n["oracle_solvable"])
        by_id = {n["id"]: n for n in t["nodes"]}
        for parent, outcomes in children.items():
            if not by_id[parent]["oracle_solvable"]:
                continue
            state = env.parse_state(by_id[parent]["state"])
            legal_share.append(np.mean([env.solvable(env.step(state, a)) for a in env.legal_actions(state)]))
            llm_share.append(np.mean(outcomes))
            any_solvable.append(any(outcomes))
    return {"expansions": len(llm_share), "llm_proposals_solvable": float(np.mean(llm_share)),
            "legal_moves_solvable": float(np.mean(legal_share)), "some_llm_proposal_solvable": float(np.mean(any_solvable))}


def coverage(s: Suite) -> dict:
    out = {}
    states = list(nodes(s.cold))
    for name in ("ast_propose", "ast_local_propose", "ast_llm_propose", "ast_llm_loc1_propose"):
        try:
            memory = s.scorer(name)
        except FileNotFoundError:
            continue
        levels = Counter(getattr(memory.lookup(state, env, parent=parent), "level", None) for env, state, parent, _ in states)
        out[name] = {"states": len(states), "matched": 1 - levels[None] / len(states),
                     "by_level": {str(level): count / len(states) for level, count in levels.items()}}
    return out


def _ranked(scorer, env, state) -> list:
    """Distinct next states that are not known dead ends, with their m, best first. Ties keep legal-move order, as in
    MemoryProposer (which also skips the LLM's own proposals; here every legal move counts)."""
    scored = {}
    for action in env.legal_actions(state):
        next_state = env.step(state, action)
        if next_state not in scored:
            hit = scorer.lookup(next_state, env, parent=state)
            if hit is not None and not hit.dead:
                scored[next_state] = hit.m
    return sorted(scored.items(), key=lambda item: -item[1])


def ties(s: Suite) -> dict:
    out = {}
    states = [(env, env.parse_state(n["state"])) for t in s.cold for env in [make_env(t["task"])] for n in t["nodes"]
              if n["expanded"] and n["oracle_solvable"]]
    states = random.Random(0).sample(states, min(TIE_STATES, len(states)))
    for alone, combined in TIEBREAKS.items():
        try:
            scorers = {"alone": s.scorer(alone), "tiebreak": s.scorer(combined)}
        except FileNotFoundError:      # AutoHD heuristic not synthesized in this run
            continue
        tied = mixed = 0
        solvable = {name: [] for name in scorers}
        for env, state in states:
            ranked = _ranked(scorers["alone"], env, state)
            if len(ranked) > 2 and ranked[1][1] == ranked[2][1]:
                tied += 1
                mixed += len({env.solvable(next_state) for next_state, m in ranked if m == ranked[1][1]}) == 2
            for name, scorer in scorers.items():
                top = ranked if name == "alone" else _ranked(scorer, env, state)
                solvable[name] += [env.solvable(next_state) for next_state, _ in top[:2]]
        out[alone] = {"states": len(states), "tied_at_cut": tied / len(states), "tie_mixes_dead_ends": mixed / len(states),
                      **{f"proposals_solvable_{name}": float(np.mean(v)) for name, v in solvable.items()}}
        print(alone, out[alone], flush=True)
    return out


@functools.lru_cache(maxsize=None)
def _suite(name: str, source: str | None) -> Suite:
    return Suite(name, source)


def _free_run(job: tuple) -> tuple:
    """One zero-token control, one seed, every test task. Runs in a worker process, which builds its scorers once."""
    name, source, condition, seed = job
    s = _suite(name, source)
    try:
        memory = s.scorer(condition) if CONDITIONS[condition].memory else None
    except FileNotFoundError:      # LLM-written rules or heuristic not synthesized in this run
        return condition, seed, None
    control, config = without_llm(CONDITIONS[condition]), stored_config(s.run)
    proposers = build_proposers(control, memory, seed)
    search = (BestFirst(NullLLM(), config, memory, proposers, condition, seed) if control.search == "best_first"
              else LATS(NullLLM(), config, memory if control.prior else None, proposers, condition, seed))
    outcomes = [search.run(make_env(task)) for task in s.test]
    return condition, seed, success_at_budget([{"solved": r.solved, "expansions_to_solve": r.expansions_to_solve}
                                               for r in outcomes], BUDGETS)


def llm_free(s: Suite) -> dict:
    jobs = [(s.suite.name, s.source, condition, seed) for condition in LLM_FREE for seed in FREE_SEEDS]
    rates: dict[str, list] = {}
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as pool:
        for condition, seed, rate in pool.map(_free_run, jobs):
            if rate is not None:
                rates.setdefault(condition, []).append(rate)
    out = {c: {f"@{b}": float(v) for b, v in zip(BUDGETS, np.mean(r, axis=0))} for c, r in rates.items()}
    for condition, row in out.items():
        print(condition, row, flush=True)
    return out


def amortization(s: Suite) -> dict:
    build = sum(t["prompt_tokens"] + t["completion_tokens"] for t in s.trees)
    cold = summarize(s.cold)["tokens"] if s.cold else None
    out = {"tokens_to_build_memory": build}
    for name in ("ast_propose", "ast_local_propose", "ast_llm_loc1_propose"):
        paths = s.run.seed_traces(f"{s.suite.name}_test_{name}")
        if paths and cold:
            saved = cold - summarize([t for p in paths for t in load_traces([p])])["tokens"]
            out[name] = {"tokens_saved_per_task": saved, "tasks_to_break_even": build / saved if saved > 0 else None}
    return out


SECTIONS = {f.__name__: f for f in (dead_ends, labels, ceiling, coverage, ties, llm_free, amortization)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, choices=SUITES)
    parser.add_argument("--source", help="memory source, by default the suite's own (game24 where it has none)")
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    args = parser.parse_args()
    suite = Suite(args.suite, args.source)
    path = suite.run.diagnostics
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in args.sections:
        stored.setdefault(args.suite, {})[name] = SECTIONS[name](suite)
        write_atomic(path, json.dumps(stored, indent=1, default=float))
        print(f"finished {name}", flush=True)


if __name__ == "__main__":
    main()
