"""Results of a run from its stored traces: success by budget, paired tests, and who proposed the winning moves. No
API calls.

    python -m experiments.analyze --run blocksworld

Writes results/runs/<run>/analysis.json and prints one markdown table per suite. Effects are paired by task, with
seeds averaged per task; p is a sign-flip permutation test, Holm-corrected over every comparison in the run, and again
within the primary family (PRIMARY) on the primary suites, which is what claims are tested against.
"""
import argparse
import functools
import json
import re
from collections import Counter

import numpy as np

from astsearch.metrics import default_value_share, holm, paired_effect, success_at_budget, summarize
from astsearch.paths import Run
from astsearch.runner import load_traces, write_atomic

from experiments.suites import SUITES

BUDGETS = (5, 10, 20, 30)
# Besides cold LATS, the comparisons a claim rests on: (condition, baseline), wherever both were run.
COMPARISONS = [
    ("ast_propose", "heur_propose"), ("ast_local_propose", "heur_propose"),
    ("ast_llm_propose", "ast_propose"), ("ast_local_propose", "ast_propose"),
    ("ast_local_propose", "autohd"), ("ast_llm_loc1_propose", "autohd"), ("ast_local_propose", "rag"),
    ("ast_local_propose_support_from_more", "ast_local_propose_from_more"),
    ("autohd_ast_local", "autohd"), ("autohd_ast_local_propose", "autohd_propose"),
    ("autohd_ast_llm_loc1_propose", "autohd_propose"), ("heur_ast_local_propose", "heur_propose"),
    # the same claims with a memory built from another suite's trees
    ("ast_local_propose_from_game24", "heur_propose"), ("ast_local_propose_from_game24", "autohd"),
    ("ast_llm_loc1_propose_from_game24", "autohd"),
    ("heur_ast_local_propose_from_game24", "heur_propose"), ("autohd_ast_local_propose_from_game24", "autohd_propose"),
    # ablations against the full memory, transfer against an in-domain memory, a richer rule against tie-breaks
    ("ast_local_propose_only", "ast_local_propose"), ("ast_local", "ast_local_propose"),
    ("ast_local_posonly_propose", "ast_local_propose"), ("ast_local_nolook_propose", "ast_local_propose"),
    ("ast_local_propose_oracle", "ast_local_propose"), ("ast_local_propose_from_game24", "ast_local_propose"),
    ("heur_ready_propose", "heur_ast_local_propose"),
]
# The primary family, fixed before the final runs: the comparisons the paper's claims rest on, at the full budget, on the
# confirmatory Blocksworld split and on Game of 24, Holm-corrected within each suite.
PRIMARY_SUITES = ("blocksworld_heldout", "game24")
PRIMARY_BUDGET = 30
PRIMARY = [
    ("ast_local_propose", "cold"), ("ast_llm_loc1_propose", "cold"),                    # the memory helps LATS
    ("ast_local_propose", "cold_k7"), ("ast_local_propose", "cold_random2"),            # ... beyond extra proposals
    ("ast_local_propose", "ast_propose"),                                               # ... because of local keys
    ("ast_local_propose", "rag"), ("ast_local_propose", "autohd"), ("ast_local_propose", "heur_propose"),
    ("heur_ast_local_propose", "heur_propose"), ("autohd_ast_local_propose", "autohd_propose"),  # tie-breaks
    ("autohd_ast_llm_loc1_propose", "autohd_propose"),
]


class Traces:
    def __init__(self, run: Run):
        self.run = run

    def suites(self) -> list[str]:
        return [name for name in SUITES if self.conditions(name)]

    def conditions(self, suite: str) -> list[str]:
        """Conditions run on a suite's test tasks, with any memory source: `ast_propose_from_game24`."""
        prefix = f"{suite}_test_"
        return sorted({re.sub(r"_s\d+$", "", p.stem)[len(prefix):] for p in self.run.traces.glob(f"{prefix}*_s*.jsonl")})

    @functools.lru_cache(maxsize=None)
    def seeds(self, suite: str, condition: str) -> tuple[list[dict], ...]:
        return tuple(load_traces([p]) for p in self.run.seed_traces(f"{suite}_test_{condition}"))


def success(seeds) -> dict:
    curves = np.array([success_at_budget(traces, np.array(BUDGETS)) for traces in seeds])
    return {f"@{b}": float(curves[:, i].mean()) for i, b in enumerate(BUDGETS)}


def results(data: Traces) -> dict:
    out = {}
    for suite in data.suites():
        out[suite] = {}
        for condition in data.conditions(suite):
            seeds = data.seeds(suite, condition)
            pooled = [t for traces in seeds for t in traces]
            stats = summarize(pooled)
            out[suite][condition] = {"seeds": len(seeds), "tasks": len(seeds[0]), **success(seeds),
                                     "tokens": stats["tokens"], "tokens_per_success": stats["tokens_per_success"],
                                     "default_value_share": default_value_share(pooled)}
    return out


def significance(data: Traces) -> dict:
    rows = {}
    for suite in data.suites():
        conditions = set(data.conditions(suite))
        pairs = [(c, "cold") for c in sorted(conditions - {"cold"})] if "cold" in conditions else []
        pairs += [pair for pair in COMPARISONS + PRIMARY if set(pair) <= conditions and pair not in pairs]
        for a, b in pairs:
            for budget in BUDGETS:
                rows[f"{suite}/{a} vs {b}@{budget}"] = paired_effect(list(data.seeds(suite, a)), list(data.seeds(suite, b)),
                                                                     budget)
    holm(rows)
    return rows


def primary(significance_rows: dict) -> dict:
    """The primary family on each primary suite, with p_holm corrected within it. A comparison not run yet is listed as
    missing, since the correction is only final once the whole family is in."""
    out = {}
    for suite in PRIMARY_SUITES:
        keys = {f"{a} vs {b}": f"{suite}/{a} vs {b}@{PRIMARY_BUDGET}" for a, b in PRIMARY}
        family = {name: dict(significance_rows[key]) for name, key in keys.items() if key in significance_rows}
        if family:
            holm(family)
            out[suite] = {"comparisons": family, "missing": [name for name in keys if name not in family]}
    return out


def attribution(data: Traces) -> dict:
    """For solved tasks: moves on the winning path, and how many came from each proposer. Over all trees ("search"):
    expansions of the children each proposer added."""
    out = {}
    for suite in data.suites():
        for condition in data.conditions(suite):
            tally, search = Counter(), Counter()
            for t in (t for traces in data.seeds(suite, condition) for t in traces):
                for n in t["nodes"]:
                    if n["parent"] is not None:
                        search[f"expansions_of_{n['source']}"] += n["expanded"]
                if not t["solved"]:
                    continue
                by_id = {n["id"]: n for n in t["nodes"]}
                node, sources = next(n for n in t["nodes"] if n["success"]), []
                while node["parent"] is not None:
                    sources.append(node["source"])
                    node = by_id[node["parent"]]
                tally["solved"] += 1
                tally["moves"] += len(sources)
                tally.update(f"moves_from_{s}" for s in sources)
                tally["solved_with_a_non_llm_move"] += any(s != "llm" for s in sources)
            if tally["solved_with_a_non_llm_move"]:
                out.setdefault(suite, {})[condition] = {**tally, "search": dict(search)}
    return out


def markdown(analysis: dict, suite: str) -> str:
    rows = [f"| Condition | Seeds | Solved within {' / '.join(map(str, BUDGETS))} expansions (%) | vs cold @30 | p (Holm) |",
            "|---|---|---|---|---|"]
    for condition, r in analysis["results"][suite].items():
        test = analysis["significance"].get(f"{suite}/{condition} vs cold@30")
        effect = f"{100 * test['effect']:+.1f} [{100 * test['ci95'][0]:+.0f}, {100 * test['ci95'][1]:+.0f}]" if test else ""
        p = f"{test['p']:.3f} ({test['p_holm']:.3f})" if test else ""
        rates = " / ".join(f"{100 * r[f'@{b}']:.1f}" for b in BUDGETS)
        rows.append(f"| {condition} | {r['seeds']} | {rates} | {effect} | {p} |")
    claims = [(a, b, analysis["significance"][f"{suite}/{a} vs {b}@30"]) for a, b in COMPARISONS
              if f"{suite}/{a} vs {b}@30" in analysis["significance"]]
    if claims:
        rows += ["", "| Comparison | Effect @30 [95% CI] | p (Holm) |", "|---|---|---|"]
        rows += [f"| {a} vs {b} | {100 * t['effect']:+.1f} [{100 * t['ci95'][0]:+.0f}, {100 * t['ci95'][1]:+.0f}] | "
                 f"{t['p']:.3f} ({t['p_holm']:.3f}) |" for a, b, t in claims]
    family = analysis["primary"].get(suite)
    if family:
        rows += ["", f"| Primary family @{PRIMARY_BUDGET} | Effect [95% CI] | p | p (Holm within family) |",
                 "|---|---|---|---|"]
        rows += [f"| {name} | {100 * t['effect']:+.1f} [{100 * t['ci95'][0]:+.0f}, {100 * t['ci95'][1]:+.0f}] | "
                 f"{t['p']:.4f} | {t['p_holm']:.4f} |" for name, t in family["comparisons"].items()]
        if family["missing"]:
            rows.append(f"\nNot run yet, so the family's correction is not final: {', '.join(family['missing'])}")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    data = Traces(Run(args.run))
    tests = significance(data)
    analysis = {"budgets": BUDGETS, "results": results(data), "significance": tests, "primary": primary(tests),
                "attribution": attribution(data)}
    write_atomic(data.run.analysis, json.dumps(analysis, indent=1, default=float))
    for suite in analysis["results"]:
        print(f"\n## {suite}\n\n{markdown(analysis, suite)}")
    print(f"\n{len(analysis['significance'])} comparisons, Holm-corrected together -> {data.run.analysis}")


if __name__ == "__main__":
    main()
