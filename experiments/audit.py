"""Claims audit: stress-test the headline results with stored traces and zero-token controls. No API calls.

  value_function  is the LLM's verdict actually read, or truncated away by the token cap?
  dead_ends       dead-end detection by depth: LLM value vs memory vs a fixed rule on the same features
  claims          reported dead-end flag precision and recall, against the base rate
  labels          how often tree-derived labels disagree with the oracle
  ceiling         does the LLM propose solvable moves more often than chance?
  significance    task-level paired tests against cold, with Holm correction
  attribution     who proposed the moves on winning paths (replayed offline from the cache)
  llm_free        the method with the LLM replaced by random proposals and a constant value
  cache_only      memory vs heuristic with real LLM responses where cached, nothing otherwise
  rule_sets       which rule sets carry the signal: full, no lookahead relations, LLM-written
  amortization    tokens spent building the memory vs tokens saved per task

Usage:  python -m experiments.audit [--sections llm_free cache_only]
"""
import argparse
import json
from collections import Counter
from math import comb

import numpy as np
from scipy.stats import rankdata

from astsearch.envs import make_env
from astsearch.experiment import CONDITIONS, LOOKAHEAD, build_memory, build_proposers, load_traces, run_condition
from astsearch.lifting import WLLifter, load_rules
from astsearch.llm import CacheMiss, LLMClient, NullLLM, Usage
from astsearch.memory.ast_memory import ASTMemory
from astsearch.memory.heuristic import RelationHeuristic
from astsearch.metrics import default_value_share, success_at_budget, summarize, task_id
from astsearch.paths import RESULTS, RULES, TRACES
from astsearch.search.lats import LATS, LATSConfig
from astsearch.search.prompts import DEFAULT_VALUE, parse_values

BUDGETS = np.array([5, 10, 30])
N_BOOT = 2000
RNG_SEED = 0
FREE_SEEDS = range(30)
RULES_HAND = load_rules("handwritten", "arithmetic")
# domain -> (test trace prefix, memory source, suffix of memory conditions' trace files)
DOMAINS = {"game24": ("game24_test", "game24_train_cold_s0", ""),
           "countdown": ("countdown_test", "game24_train_cold_s0", "_from_game24")}


class CacheOnlyLLM:
    """Real cached responses where they exist, silence where they do not. Never calls the API."""

    def __init__(self, llm: LLMClient):
        self.llm, self.hits, self.misses = llm, 0, 0

    def chat(self, messages, **kwargs):
        try:
            result = self.llm.chat(messages, **kwargs)
            self.hits += 1
            return result
        except CacheMiss:
            self.misses += 1
            return "", Usage(1, 1)

    def spent_usd(self) -> float:
        return 0.0


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if not n_pos or not n_neg:
        return float("nan")
    return float((rankdata(s)[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def traces_of(prefix: str) -> list[list[dict]]:
    return [load_traces([path]) for path in sorted(TRACES.glob(f"{prefix}_s*.jsonl"))]


def memory_from(source: str, rules=RULES_HAND) -> ASTMemory:
    return ASTMemory.from_traces(load_traces([TRACES / f"{source}.jsonl"]), WLLifter(rules))


def node_table(traces: list[dict], scorers: dict) -> dict[str, np.ndarray]:
    """Oracle label, depth, task index, LLM value and each scorer's score for non-terminal, non-root nodes."""
    rows = {"y": [], "depth": [], "task": [], "llm": [], **{name: [] for name in scorers}}
    tasks: dict[str, int] = {}
    for trace in traces:
        env = make_env(trace["task"])
        index = tasks.setdefault(task_id(trace["task"]), len(tasks))
        for n in trace["nodes"]:
            if n["parent"] is None or n["terminal"] or n["llm_value"] is None:
                continue
            state = env.parse_state(n["state"])
            rows["y"].append(n["oracle_solvable"])
            rows["depth"].append(n["depth"])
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
        gaps.append(fast_auc(table["y"][idx], table[a][idx]) - fast_auc(table["y"][idx], table[b][idx]))
    low, high = np.nanpercentile(gaps, [2.5, 97.5])
    point = fast_auc(table["y"][select], table[a][select]) - fast_auc(table["y"][select], table[b][select])
    return {"gap": point, "ci95": [float(low), float(high)]}


class ValueCallRecorder:
    """Replays from the cache and records each value call."""

    def __init__(self, llm: LLMClient):
        self.llm, self.calls = llm, []

    def chat(self, messages, **kwargs):
        text, usage = self.llm.chat(messages, **kwargs)
        prompt = messages[0]["content"]
        if "judging positions" in prompt:
            self.calls.append((prompt.count("Numbers:"), text, kwargs["max_tokens"], usage.completion_tokens))
        return text, usage


def value_function() -> dict:
    out = {}
    for domain, (test, _, _) in DOMAINS.items():
        runs = [t for seed in traces_of(f"{test}_cold") for t in seed]
        values = [(n["llm_value"], n["oracle_solvable"]) for t in runs for n in t["nodes"]
                  if n["parent"] is not None and not n["terminal"] and n["llm_value"] is not None]
        read = np.array([(v, y) for v, y in values if v != DEFAULT_VALUE], float)
        recorder = ValueCallRecorder(LLMClient(offline=True))
        for row in traces_of(f"{test}_cold")[0]:
            try:
                LATS(recorder, LATSConfig(), condition="cold", seed=0).run(make_env(row["task"]))
            except CacheMiss:
                continue
        states = sum(n for n, _, _, _ in recorder.calls)
        parsed = sum(sum(v is not None for v in parse_values(text, n, default=None))
                     for n, text, _, _ in recorder.calls)
        out[domain] = {"evaluated_states": len(values), "default_value_share": default_value_share(runs),
                       "value_distribution": {str(k): v for k, v in sorted(Counter(v for v, _ in values).items())},
                       "value_calls": len(recorder.calls),
                       "calls_cut_off_at_token_cap": float(np.mean([ct >= cap for _, _, cap, ct in recorder.calls])),
                       "states_with_a_parsed_verdict": parsed / states,
                       "auc_on_parsed_verdicts": fast_auc(read[:, 1], read[:, 0]),
                       "n_parsed_verdicts": len(read), "solvable_rate_parsed": float(read[:, 1].mean())}
    return out


def dead_ends() -> dict:
    out = {}
    for domain, (test, source, _) in DOMAINS.items():
        scorers = {"memory": memory_from(source), "heuristic": RelationHeuristic(RULES_HAND)}
        cold = [t for seed in traces_of(f"{test}_cold") for t in seed]
        table = node_table(cold, scorers)
        row = {"n_nodes": len(table["y"]), "solvable_rate": float(table["y"].mean())}
        for label, select in (("pooled", np.ones(len(table["y"]), bool)), ("3_left", table["depth"] == 1),
                              ("2_left", table["depth"] == 2)):
            row[label] = {"n": int(select.sum()), "solvable_rate": float(table["y"][select].mean()),
                          **{s: fast_auc(table["y"][select], table[s][select]) for s in ("llm", "memory", "heuristic")}}
        row["memory_minus_heuristic_3_left"] = bootstrap_auc_gap(table, "memory", "heuristic", table["depth"] == 1)
        out[domain] = row
    return out


def claims() -> dict:
    out = {}
    for domain, (test, source, _) in DOMAINS.items():
        memory = memory_from(source)
        flagged, dead = [], []
        for t in [t for seed in traces_of(f"{test}_cold") for t in seed]:
            env = make_env(t["task"])
            for n in t["nodes"]:
                if n["parent"] is not None and not n["terminal"] and n["llm_value"] is not None:
                    hit = memory.lookup(env.parse_state(n["state"]), env)
                    flagged.append(bool(hit and hit.dead))
                    dead.append(not n["oracle_solvable"])
        flagged, dead = np.array(flagged), np.array(dead)
        out[domain] = {"flag_precision": float(dead[flagged].mean()), "flag_recall": float(flagged[dead].mean()),
                       "precision_if_every_node_flagged": float(dead.mean())}
    memory = memory_from("game24_train_cold_s0")
    wl2 = {k: v for k, v in memory.stats.items() if k.startswith("wl2|")}
    pos, neg = sum(v[0] for v in wl2.values()), sum(v[1] for v in wl2.values())
    dag = memory.dag("wl2")
    out["memory"] = {"negative_label_share": neg / (pos + neg), "dag_nodes": dag.number_of_nodes(),
                     "dag_edges": dag.number_of_edges(), "abstract_states": len(wl2)}
    return out


def labels() -> dict:
    out = {}
    for name in ("game24_train_cold_s0", "countdown_train_cold_s0"):
        dead, false_dead, pos, false_pos, no_children = Counter(), Counter(), 0, 0, 0
        for t in load_traces([TRACES / f"{name}.jsonl"]):
            parents = {n["parent"] for n in t["nodes"]}
            for n in t["nodes"]:
                if n["terminal"]:
                    continue
                if n["success_below"]:
                    pos += 1
                    false_pos += not n["oracle_solvable"]
                elif n["verified_dead"]:
                    dead[n["depth"]] += 1
                    false_dead[n["depth"]] += n["oracle_solvable"]
                    no_children += n["id"] not in parents
        out[name] = {"success_below": pos, "success_below_unsolvable": false_pos,
                     "verified_dead": sum(dead.values()), "verified_dead_but_solvable": sum(false_dead.values()),
                     "verified_dead_from_unparseable_output": no_children,
                     "false_dead_rate_by_depth": {d: false_dead[d] / dead[d] for d in sorted(dead)}}
    return out


def ceiling() -> dict:
    out = {}
    for domain, (test, _, _) in DOMAINS.items():
        runs = [t for seed in traces_of(f"{test}_cold") for t in seed]
        solvable_first, random_hit = [], []
        for t in runs:
            env = make_env(t["task"])
            root = env.initial_state()
            children = {env.step(root, a) for a in env.legal_actions(root)}
            good = sum(env.solvable(c) for c in children)
            random_hit.append(1 - comb(len(children) - good, 5) / comb(len(children), 5))
            solvable_first.append(any(n["parent"] == 0 and n["oracle_solvable"] for n in t["nodes"]))
        solvable_first = np.array(solvable_first)
        solved = np.array([t["solved"] for t in runs])
        out[domain] = {"llm_first_move_set_contains_solvable": float(solvable_first.mean()),
                       "random5_contains_solvable": float(np.mean(random_hit)),
                       "failed_runs_without_solvable_first_move": float((~solvable_first[~solved]).mean())}
    return out


def per_task_success(prefix: str, budget: int) -> dict[str, float]:
    """Task -> success within budget, averaged over seeds, so the task is the unit of analysis."""
    outcome: dict[str, list[bool]] = {}
    for seed in traces_of(prefix):
        for t in seed:
            outcome.setdefault(task_id(t["task"]), []).append(t["solved"] and t["expansions_to_solve"] <= budget)
    return {k: float(np.mean(v)) for k, v in outcome.items()}


def paired_effect(prefix: str, reference: str, budget: int) -> dict:
    a, b = per_task_success(prefix, budget), per_task_success(reference, budget)
    diff = np.array([a[k] - b[k] for k in sorted(a)])
    rng = np.random.default_rng(RNG_SEED)
    boot = rng.choice(diff, (N_BOOT * 5, len(diff))).mean(1)
    flips = rng.choice([-1.0, 1.0], (N_BOOT * 10, len(diff)))
    p = float((np.abs((flips * diff).mean(1)) >= abs(diff.mean()) - 1e-12).mean())
    return {"effect": float(diff.mean()), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])], "p": max(p, 1 / (N_BOOT * 10))}


def significance() -> dict:
    rows = {}
    grids = {"game24": ["ast", "ast_propose", "rag", "cold_random2", "ast_exact", "ast_posonly", "ast_wl0"],
             "countdown": ["ast_from_game24", "ast_propose_from_game24", "rag_from_game24", "cold_random2",
                           "ast_from_countdown"]}
    for domain, conditions in grids.items():
        cold = f"{domain}_test_cold"
        for condition in conditions:
            for budget in BUDGETS:
                rows[f"{domain}/{condition}@{budget}"] = paired_effect(f"{domain}_test_{condition}", cold, int(budget))
    ordered = sorted(rows, key=lambda k: rows[k]["p"])     # Holm step-down across all comparisons
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, rows[key]["p"] * (len(ordered) - i)))
        rows[key]["p_holm"] = running
    return rows


def attribution() -> dict:
    llm, out = LLMClient(offline=True), {}
    for domain, (test, source, suffix) in DOMAINS.items():
        condition = CONDITIONS["ast_propose"]
        memory = build_memory(condition, "arithmetic", load_traces([TRACES / f"{source}.jsonl"]))
        tally = Counter()
        for seed, runs in enumerate(traces_of(f"{test}_ast_propose{suffix}")):
            proposers = build_proposers(condition, memory, seed)
            for row in runs:
                agent = LATS(llm, LATSConfig(), memory, proposers, "ast_propose", seed)
                try:
                    result = agent.run(make_env(row["task"]))
                except CacheMiss:
                    tally["skipped_unreplayable"] += 1
                    continue
                if not result.solved:
                    tally["unsolved"] += 1
                    continue
                winner = next(n for n in agent.nodes if n.success)
                sources = [n.source for n in winner.path()[1:]]
                tally["solved"] += 1
                tally["solved_with_memory_move"] += "memory" in sources
                tally["solved_memory_first_move"] += sources[0] == "memory"
        out[domain] = {**tally, "memory_share_of_wins": tally["solved_with_memory_move"] / tally["solved"]}
    return out


def _budget_rates(runs: list[list[dict]]) -> dict:
    curves = np.array([success_at_budget(r, BUDGETS) for r in runs])
    return {f"@{b}": float(curves[:, i].mean()) for i, b in enumerate(BUDGETS)} | {
        "se@30": float(curves[:, -1].std(ddof=1) / np.sqrt(len(runs))) if len(runs) > 1 else 0.0}


def _free_runs(name: str, tasks: list[dict], memory_traces: list[dict]) -> list[list[dict]]:
    """One list of outcomes per seed. The memory is built once, so its lifting cache spans all seeds."""
    condition = CONDITIONS[name]
    memory = build_memory(condition, "arithmetic", memory_traces)
    runs = []
    for seed in FREE_SEEDS:
        proposers = build_proposers(condition, memory, seed)
        results = [LATS(NullLLM(), LATSConfig(), memory, proposers, name, seed).run(make_env(t)) for t in tasks]
        runs.append([{"solved": r.solved, "expansions_to_solve": r.expansions_to_solve} for r in results])
    return runs


def _seed_paired_gap(a: list[list[dict]], b: list[list[dict]]) -> dict:
    """Mean difference in success per budget, with a 95% CI over seeds."""
    gaps = np.array([success_at_budget(x, BUDGETS) - success_at_budget(y, BUDGETS) for x, y in zip(a, b)])
    half = 1.96 * gaps.std(0, ddof=1) / np.sqrt(len(gaps))
    return {f"@{budget}": {"gap": float(gaps[:, i].mean()), "ci95": [float(gaps[:, i].mean() - half[i]),
                                                                     float(gaps[:, i].mean() + half[i])]}
            for i, budget in enumerate(BUDGETS)}


def llm_free() -> dict:
    out = {}
    for domain, (test, source, suffix) in DOMAINS.items():
        tasks = json.loads((RESULTS / f"tasks_{domain}.json").read_text())["test"]
        memory = load_traces([TRACES / f"{source}.jsonl"])
        row = {"reference: cold LATS (real LLM)": _budget_rates(traces_of(f"{test}_cold")),
               "reference: AST + proposals (real LLM)": _budget_rates(traces_of(f"{test}_ast_propose{suffix}"))}
        runs = {}
        for name in ("random", "random_ast", "random_ast_propose", "random_heur_propose", "random6_ast_propose",
                     "random6_heur_propose"):
            runs[name] = _free_runs(name, tasks, memory)
            row[name] = _budget_rates(runs[name])
            print(domain, name, row[name], flush=True)
        row["memory_minus_heuristic_k5"] = _seed_paired_gap(runs["random_ast_propose"], runs["random_heur_propose"])
        row["memory_minus_heuristic_k6"] = _seed_paired_gap(runs["random6_ast_propose"], runs["random6_heur_propose"])
        out[domain] = row
    return out


def cache_only() -> dict:
    """Reflection is off so that prompts depend only on the state, which maximises cache hits for every condition."""
    out = {}
    names = ["cold", "ast", "heur_prior", "ast_propose", "heur_propose", "ast_nolook", "ast_nolook_propose"]
    names += ["ast_llm", "ast_llm_propose"] if (RULES / "arithmetic.json").exists() else []
    for domain, (_, source, _) in DOMAINS.items():
        tasks = json.loads((RESULTS / f"tasks_{domain}.json").read_text())["test"]
        memory = load_traces([TRACES / f"{source}.jsonl"])
        row = {}
        for name in names:
            llm = CacheOnlyLLM(LLMClient(offline=True))
            runs = [run_condition(name, tasks, None, llm, memory, seed, workers=1,
                                  lats_config=LATSConfig(reflection=False)) for seed in (0, 1)]
            row[name] = {**_budget_rates(runs), "cache_hit_rate": llm.hits / (llm.hits + llm.misses)}
            print(domain, name, row[name], flush=True)
        out[domain] = row
    return out


def rule_sets() -> dict:
    """Dead-end AUC by depth and zero-token search for each available rule set."""
    variants = {"handwritten": RULES_HAND, "no_lookahead": RULES_HAND.without(*LOOKAHEAD)}
    searches = {"handwritten": "random6_ast_propose", "no_lookahead": "random6_nolook_propose"}
    if (RULES / "arithmetic.json").exists():
        variants["llm_written"] = load_rules("llm", "arithmetic")
        searches["llm_written"] = "random6_llm_propose"
    out = {}
    for domain, (test, source, _) in DOMAINS.items():
        tasks = json.loads((RESULTS / f"tasks_{domain}.json").read_text())["test"]
        memory = load_traces([TRACES / f"{source}.jsonl"])
        cold = [t for seed in traces_of(f"{test}_cold") for t in seed]
        row = {}
        for name, rules in variants.items():
            table = node_table(cold, {"memory": memory_from(source, rules)})
            row[name] = {f"auc_{left}_left": fast_auc(table["y"][table["depth"] == depth],
                                                      table["memory"][table["depth"] == depth])
                         for left, depth in ((3, 1), (2, 2))}
            row[name] |= _budget_rates(_free_runs(searches[name], tasks, memory))
            print(domain, name, row[name], flush=True)
        out[domain] = row
    return out


def amortization() -> dict:
    out = {}
    for domain, (test, source, suffix) in DOMAINS.items():
        build = sum(t["prompt_tokens"] + t["completion_tokens"] for t in load_traces([TRACES / f"{source}.jsonl"]))
        cold = summarize([t for s in traces_of(f"{test}_cold") for t in s])["tokens"]
        warm = summarize([t for s in traces_of(f"{test}_ast_propose{suffix}") for t in s])["tokens"]
        out[domain] = {"tokens_to_build_memory": build, "tokens_saved_per_task": cold - warm,
                       "tasks_to_break_even": build / (cold - warm)}
    return out


SECTIONS = {f.__name__: f for f in (value_function, dead_ends, claims, labels, ceiling, significance, attribution, amortization,
                                     llm_free, cache_only, rule_sets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    args = parser.parse_args()
    path = RESULTS / "audit.json"
    audit = json.loads(path.read_text()) if path.exists() else {}
    for name in args.sections:
        audit[name] = SECTIONS[name]()
        path.write_text(json.dumps(audit, indent=1, default=float))
        print(f"finished {name}", flush=True)


if __name__ == "__main__":
    main()
