"""Claims audit: test each headline claim against stored traces and zero-token controls. No API calls.

  results       success, tokens and dead-end rate for every suite and condition
  significance  task-level paired tests, Holm-corrected across all of them
  dead_ends     dead-end detection by numbers left: LLM value vs memory vs a fixed rule on the same features
  flags         dead-end flag precision and recall, against the base rate
  labels        how often tree-derived labels disagree with the oracle
  ceiling       does the LLM propose solvable moves more often than chance?
  attribution   who proposed the moves on winning paths
  amortization  tokens spent building the memory vs tokens saved per task
  llm_free      the method with the LLM replaced by random proposals and a constant value
  rule_sets     which rule sets carry the signal: full, no lookahead relations, LLM-written

Usage:  python -m experiments.audit [--run main] [--sections results significance]
"""
import argparse
import functools
import json
import re
from collections import Counter
from math import comb

import numpy as np

from astsearch.envs import make_env
from astsearch.experiment import CONDITIONS, LOOKAHEAD, build_memory, build_proposers, load_traces, without_tasks, write_atomic
from astsearch.lifting import WLLifter, load_rules
from astsearch.llm import NullLLM
from astsearch.memory.ast_memory import ASTMemory
from astsearch.memory.heuristic import RelationHeuristic
from astsearch.metrics import auc, default_value_share, holm, paired_effect, success_at_budget, summarize, task_id
from astsearch.paths import DEFAULT_RUN, RESULTS, Run
from astsearch.search.lats import LATS, LATSConfig
from astsearch.search.prompts import DEFAULT_VALUE

BUDGETS = np.array([5, 10, 30])
N_BOOT = 2000
RNG_SEED = 0
FREE_SEEDS = range(20)
HAND_RULES = load_rules("handwritten", "arithmetic")
SOURCE = "game24_train_cold_s0"
SUITES = {"game24": "", "game24_tot": "", "countdown": "_from_game24", "countdown_large": "_from_game24"}  # memory file suffix
COMPARISONS = [("ast{m}", "heur_prior"), ("ast_propose{m}", "heur_propose"), ("ast_llm_propose{m}", "ast_propose{m}"),
               ("ast_propose{m}", "ast{m}")]


class Data:
    """Trace access for one run."""

    def __init__(self, run: Run):
        self.run = run
        self.suites = [suite for suite in SUITES if self.runs(suite, "cold")]

    @functools.lru_cache(maxsize=None)
    def runs(self, suite: str, condition: str) -> list[list[dict]]:
        return [load_traces([p]) for p in sorted(self.run.traces.glob(f"{suite}_test_{condition}_s*.jsonl"))]

    def pooled(self, suite: str, condition: str) -> list[dict]:
        return [t for seed in self.runs(suite, condition) for t in seed]

    def conditions(self, suite: str) -> list[str]:
        prefix = f"{suite}_test_"
        return sorted({re.sub(r"_s\d+$", "", p.stem)[len(prefix):] for p in self.run.traces.glob(f"{prefix}*_s*.jsonl")})

    def tasks(self, suite: str) -> list[dict]:
        return json.loads((RESULTS / f"tasks_{suite}.json").read_text())["test"]

    def memory_traces(self, suite: str) -> list[dict]:
        return without_tasks(load_traces([self.run.traces / f"{SOURCE}.jsonl"]), self.tasks(suite))

    def memory(self, suite: str, rules=HAND_RULES) -> ASTMemory:
        return ASTMemory.from_traces(self.memory_traces(suite), WLLifter(rules))


def budget_rates(runs: list[list[dict]]) -> dict:
    curves = np.array([success_at_budget(r, BUDGETS) for r in runs])
    return {f"@{b}": float(curves[:, i].mean()) for i, b in enumerate(BUDGETS)} | {
        "se@30": float(curves[:, -1].std(ddof=1) / np.sqrt(len(runs))) if len(runs) > 1 else None}


def results(data: Data) -> dict:
    out = {}
    for suite in data.suites:
        out[suite] = {}
        for condition in data.conditions(suite):
            traces = data.pooled(suite, condition)
            stats = summarize(traces)
            out[suite][condition] = {
                "seeds": len(data.runs(suite, condition)), **budget_rates(data.runs(suite, condition)),
                "tokens": stats["tokens"], "tokens_per_success": stats["tokens_per_success"],
                "dead_end_rate": stats["dead_end_rate"], "default_value_share": default_value_share(traces)}
    return out


def significance(data: Data) -> dict:
    rows = {}
    for suite in data.suites:
        memory_suffix = SUITES[suite]
        pairs = [(c, "cold") for c in data.conditions(suite) if c != "cold"]
        pairs += [(a.format(m=memory_suffix), b.format(m=memory_suffix)) for a, b in COMPARISONS]
        for a, b in pairs:
            if data.runs(suite, a) and data.runs(suite, b):
                for budget in BUDGETS:
                    rows[f"{suite}/{a} vs {b}@{budget}"] = paired_effect(data.runs(suite, a), data.runs(suite, b), int(budget))
    holm(rows)
    return rows


def node_table(traces: list[dict], scorers: dict) -> dict[str, np.ndarray]:
    """Oracle label, numbers left, task index, LLM value and each scorer's score for non-terminal, non-root nodes."""
    rows = {"y": [], "left": [], "task": [], "llm": [], **{name: [] for name in scorers}}
    tasks: dict[str, int] = {}
    for trace in traces:
        env = make_env(trace["task"])
        index = tasks.setdefault(task_id(trace["task"]), len(tasks))
        for n in trace["nodes"]:
            if n["parent"] is None or n["terminal"] or n["llm_value"] is None:
                continue
            state = env.parse_state(n["state"])
            rows["y"].append(n["oracle_solvable"])
            rows["left"].append(HAND_RULES.progress(state, env.goal))
            rows["task"].append(index)
            rows["llm"].append(n["llm_value"])
            for name, scorer in scorers.items():
                hit = scorer.lookup(state, env)
                rows[name].append(hit.m if hit else 0.5)
    return {k: np.array(v, float) for k, v in rows.items()}


def bootstrap_auc_gap(table: dict, a: str, b: str, select: np.ndarray) -> dict:
    """AUC(a) - AUC(b) with a 95% CI, resampling whole tasks."""
    rng = np.random.default_rng(RNG_SEED)
    tasks = np.unique(table["task"][select])
    rows = {t: np.where(select & (table["task"] == t))[0] for t in tasks}
    gaps = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rows[t] for t in rng.choice(tasks, len(tasks))])
        gaps.append(auc(table["y"][idx], table[a][idx]) - auc(table["y"][idx], table[b][idx]))
    low, high = np.nanpercentile(gaps, [2.5, 97.5])
    return {"gap": auc(table["y"][select], table[a][select]) - auc(table["y"][select], table[b][select]),
            "ci95": [float(low), float(high)]}


def dead_ends(data: Data) -> dict:
    out = {}
    for suite in data.suites:
        table = node_table(data.pooled(suite, "cold"), {"memory": data.memory(suite), "heuristic": RelationHeuristic(HAND_RULES)})
        row = {"n_nodes": len(table["y"]), "solvable_rate": float(table["y"].mean())}
        groups = {"pooled": np.ones(len(table["y"]), bool)}
        groups |= {f"{int(left)}_left": table["left"] == left for left in sorted(set(table["left"]))}
        for label, select in groups.items():
            y = table["y"][select]
            row[label] = {"n": int(select.sum()), "solvable_rate": float(y.mean()),
                          "verdicts_read": float((table["llm"][select] != DEFAULT_VALUE).mean()),
                          **{s: auc(y, table[s][select]) for s in ("llm", "memory", "heuristic")}}
        three_left = table["left"] == 3
        if table["y"][three_left].sum():
            row["memory_minus_heuristic_3_left"] = bootstrap_auc_gap(table, "memory", "heuristic", three_left)
            row["llm_minus_memory_3_left"] = bootstrap_auc_gap(table, "llm", "memory", three_left)
        out[suite] = row
    return out


def flags(data: Data) -> dict:
    out = {}
    for suite in data.suites:
        memory = data.memory(suite)
        flagged, dead = [], []
        for t in data.pooled(suite, "cold"):
            env = make_env(t["task"])
            for n in t["nodes"]:
                if n["parent"] is not None and not n["terminal"] and n["llm_value"] is not None:
                    hit = memory.lookup(env.parse_state(n["state"]), env)
                    flagged.append(bool(hit and hit.dead))
                    dead.append(not n["oracle_solvable"])
        flagged, dead = np.array(flagged), np.array(dead)
        out[suite] = {"flag_precision": float(dead[flagged].mean()) if flagged.any() else None,
                      "flag_recall": float(flagged[dead].mean()), "precision_if_every_node_flagged": float(dead.mean())}
    return out


def labels(data: Data) -> dict:
    out = {}
    for path in sorted(data.run.traces.glob("*_train_cold_s0.jsonl")):
        dead, false_dead, pos, false_pos = Counter(), Counter(), 0, 0
        for t in load_traces([path]):
            for n in t["nodes"]:
                if n["terminal"] or n["parent"] is None:
                    continue
                if n["success_below"]:
                    pos += 1
                    false_pos += not n["oracle_solvable"]
                elif n["verified_dead"]:
                    dead[n["depth"]] += 1
                    false_dead[n["depth"]] += n["oracle_solvable"]
        out[path.stem] = {"success_below": pos, "success_below_unsolvable": false_pos, "verified_dead": sum(dead.values()),
                          "verified_dead_but_solvable": sum(false_dead.values()),
                          "false_dead_rate_by_depth": {d: false_dead[d] / dead[d] for d in sorted(dead)}}
    return out


def ceiling(data: Data) -> dict:
    out = {}
    for suite in data.suites:
        runs = data.pooled(suite, "cold")
        llm_hit, random_hit = [], []
        for t in runs:
            env = make_env(t["task"])
            root = env.initial_state()
            children = {env.step(root, a) for a in env.legal_actions(root)}
            good = sum(env.solvable(c) for c in children)
            if len(children) >= 5:
                random_hit.append(1 - comb(len(children) - good, 5) / comb(len(children), 5))
            llm_hit.append(any(n["parent"] == 0 and n["oracle_solvable"] for n in t["nodes"]))
        llm_hit, solved = np.array(llm_hit), np.array([t["solved"] for t in runs])
        out[suite] = {"llm_first_moves_contain_solvable": float(llm_hit.mean()), "random5_contains_solvable": float(np.mean(random_hit)),
                      "failed_runs_without_solvable_first_move": float((~llm_hit[~solved]).mean()) if (~solved).any() else None}
    return out


def attribution(data: Data) -> dict:
    out = {}
    for suite in data.suites:
        tally = Counter()
        for t in data.pooled(suite, f"ast_propose{SUITES[suite]}"):
            if not t["solved"]:
                continue
            by_id = {n["id"]: n for n in t["nodes"]}
            node, sources = next(n for n in t["nodes"] if n["success"]), []
            while node["parent"] is not None:
                sources.append(node.get("source"))
                node = by_id[node["parent"]]
            tally["solved"] += 1
            tally["solved_with_memory_move"] += "memory" in sources
        if tally["solved"]:
            out[suite] = {**tally, "memory_share_of_wins": tally["solved_with_memory_move"] / tally["solved"]}
    return out


def amortization(data: Data) -> dict:
    out = {}
    build = sum(t["prompt_tokens"] + t["completion_tokens"] for t in load_traces([data.run.traces / f"{SOURCE}.jsonl"]))
    for suite in data.suites:
        warm = data.pooled(suite, f"ast_propose{SUITES[suite]}")
        if warm:
            saved = summarize(data.pooled(suite, "cold"))["tokens"] - summarize(warm)["tokens"]
            out[suite] = {"tokens_to_build_memory": build, "tokens_saved_per_task": saved,
                          "tasks_to_break_even": build / saved if saved > 0 else None}
    return out


def free_runs(name: str, tasks: list[dict], memory_traces: list[dict], run: Run) -> list[list[dict]]:
    """One list of outcomes per seed. The memory is built once, so its lifting cache spans all seeds."""
    condition = CONDITIONS[name]
    memory = build_memory(condition, "arithmetic", memory_traces, run)
    outcomes = []
    for seed in FREE_SEEDS:
        proposers = build_proposers(condition, memory, seed)
        searches = [LATS(NullLLM(), LATSConfig(), memory, proposers, name, seed).run(make_env(t)) for t in tasks]
        outcomes.append([{"solved": r.solved, "expansions_to_solve": r.expansions_to_solve} for r in searches])
    return outcomes


def seed_paired_gap(a: list[list[dict]], b: list[list[dict]]) -> dict:
    """Mean difference in success per budget, with a 95% CI over seeds on fixed tasks."""
    gaps = np.array([success_at_budget(x, BUDGETS) - success_at_budget(y, BUDGETS) for x, y in zip(a, b)])
    half = 1.96 * gaps.std(0, ddof=1) / np.sqrt(len(gaps))
    return {f"@{budget}": {"gap": float(gaps[:, i].mean()), "ci95": [float(gaps[:, i].mean() - half[i]), float(gaps[:, i].mean() + half[i])]}
            for i, budget in enumerate(BUDGETS)}


def llm_free(data: Data) -> dict:
    out = {}
    for suite in data.suites:
        tasks, memory = data.tasks(suite), data.memory_traces(suite)
        row = {"cold LATS (real LLM)": budget_rates(data.runs(suite, "cold"))}
        if data.runs(suite, f"ast_propose{SUITES[suite]}"):
            row["AST + proposals (real LLM)"] = budget_rates(data.runs(suite, f"ast_propose{SUITES[suite]}"))
        runs = {name: free_runs(name, tasks, memory, data.run)
                for name in ("random", "random6_ast_propose", "random6_heur_propose")}
        row |= {name: budget_rates(r) for name, r in runs.items()}
        row["memory_minus_heuristic"] = seed_paired_gap(runs["random6_ast_propose"], runs["random6_heur_propose"])
        print(suite, {k: v for k, v in row.items() if k.startswith("random6")}, flush=True)
        out[suite] = row
    return out


def rule_sets(data: Data) -> dict:
    variants = {"handwritten": (HAND_RULES, "random6_ast_propose"),
                "no_lookahead": (HAND_RULES.without(*LOOKAHEAD), "random6_nolook_propose")}
    if (data.run.rules / "arithmetic.json").exists():
        variants["llm_written"] = (load_rules("llm", "arithmetic", data.run), "random6_llm_propose")
    out = {}
    for suite in data.suites:
        row = {}
        for name, (rules, condition) in variants.items():
            table = node_table(data.pooled(suite, "cold"), {"memory": data.memory(suite, rules)})
            row[name] = {f"auc_{int(left)}_left": auc(table["y"][table["left"] == left], table["memory"][table["left"] == left])
                         for left in sorted(set(table["left"]))}
            row[name] |= budget_rates(free_runs(condition, data.tasks(suite), data.memory_traces(suite), data.run))
            print(suite, name, row[name], flush=True)
        out[suite] = row
    return out


SECTIONS = {f.__name__: f for f in (results, significance, dead_ends, flags, labels, ceiling, attribution, amortization,
                                    llm_free, rule_sets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    args = parser.parse_args()
    data = Data(Run(args.run))
    audit = json.loads(data.run.audit.read_text()) if data.run.audit.exists() else {}
    for name in args.sections:
        audit[name] = SECTIONS[name](data)
        write_atomic(data.run.audit, json.dumps(audit, indent=1, default=float))
        print(f"finished {name}", flush=True)


if __name__ == "__main__":
    main()
