"""The paper's tables and in-text numbers, from stored results. A number that does not exist yet is written as XXX.
No API calls.

    python paper_11768/scripts/make_tables.py

Run from the repository root, after `python -m experiments.analyze --run <run>` and
`python -m experiments.diagnostics --suite <suite>` for every run and suite with new traces. Writes
paper_11768/tables/<table>.tex and paper_11768/tables/numbers.tex, the macros the text quotes numbers through.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from astsearch.conditions import CONDITIONS  # noqa: E402
from astsearch.envs import make_env  # noqa: E402
from astsearch.llm import LLMClient  # noqa: E402
from astsearch.metrics import success_at_budget, summarize  # noqa: E402
from astsearch.paths import LLM_CACHE, Run  # noqa: E402
from experiments.analyze import PRIMARY, PRIMARY_BUDGET, Traces  # noqa: E402
from experiments.suites import SUITES  # noqa: E402

OUT = ROOT / "paper_11768" / "tables"
X = r"\XXX{}"
SUITE_ORDER = ["game24", "game24_tot", "countdown", "countdown_large", "blocksworld_heldout"]
SOURCE = {"countdown": "game24", "countdown_large": "game24"}   # suites whose memories count another suite's trees

# Short codes for the macros in numbers.tex: \nBWMem is the success of ast_local_propose on held-out Blocksworld.
SUITE_CODES = {"blocksworld_heldout": "BW", "game24": "G", "game24_tot": "ToT", "countdown": "CD", "countdown_large": "CDL"}
CODES = {"cold": "Cold", "cold_random2": "Rand", "cold_k7": "Kseven", "rag": "Rag", "autohd": "Autohd",
         "ast_local_propose": "Mem", "ast_llm_loc1_propose": "MemLLM", "ast_propose": "Whole", "heur_propose": "Fixed",
         "heur_ast_local_propose": "FixedTB", "autohd_propose": "AutohdLATS", "autohd_ast_local_propose": "AutohdTB",
         "autohd_ast_llm_loc1_propose": "AutohdTBLLM",
         "ast_llm_loc1_propose_seed1": "MemLLMSeedOne", "ast_llm_loc1_propose_seed2": "MemLLMSeedTwo",
         # ablations, planned baselines and extra checks
         "ast_local": "MemPrior", "ast_local_propose_only": "MemProp", "ast_exact_propose": "Exact",
         "ast_local_posonly_propose": "PosOnly", "ast_local_nolook_propose": "NoLook", "ast_llm_propose": "LLMWhole",
         "ast_llm_local_propose": "LLMLocal", "autohd_ast_local": "AutohdTBBF", "ast_local_propose_oracle": "Oracle",
         "heur_ready_propose": "FixedReady"}
# Trace names quoted as stored, with their memory source: (suite, trace name)
RAW = {"nCDMemInDomain": ("countdown", "ast_local_propose"),
       "nBWMemMore": ("blocksworld_heldout", "ast_local_propose_from_more"),
       "nBWMemMoreSupport": ("blocksworld_heldout", "ast_local_propose_support_from_more"),
       **{f"n{s}MemSrc{word}": (suite, f"ast_local_propose_from_{source}@{size}")
          for s, suite, source in (("BW", "blocksworld_heldout", "blocksworld"), ("G", "game24", "game24"))
          for size, word in ((10, "Ten"), (30, "Thirty"), (100, "Hundred"))}}
BUDGET_WORDS = {10: "Ten", 20: "Twenty", 30: ""}


# ---------------------------------------------------------------- reading results
@lru_cache(maxsize=None)
def traces(run: str) -> Traces:
    return Traces(Run(run))


@lru_cache(maxsize=None)
def stored(run: str, kind: str) -> dict:
    path = getattr(Run(run), kind)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def needs_memory(condition: str) -> bool:
    c = CONDITIONS.get(condition)
    return c is not None and (c.memory in ("ast", "rag") or c.tiebreak)


def on(condition: str, suite: str) -> str:
    """The trace name of a condition on a suite: on Countdown, memories come from Game-of-24 trees."""
    return f"{condition}_from_{SOURCE[suite]}" if suite in SOURCE and needs_memory(condition) else condition


def seeds(suite: str, condition: str) -> tuple:
    return traces(SUITES[suite].run).seeds(suite, on(condition, suite))


def success(suite: str, condition: str, budget: int = 30) -> tuple[float, float, int] | None:
    """(mean over seeds, sd over seeds, seeds) of the share solved within `budget` expansions."""
    runs = seeds(suite, condition)
    if not runs:
        return None
    rates = [success_at_budget(t, np.array([budget]))[0] for t in runs]
    return float(np.mean(rates)), float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0, len(rates)


def primary_row(suite: str, a: str, b: str) -> dict | None:
    family = stored(SUITES[suite].run, "analysis").get("primary", {}).get(suite, {})
    return family.get("comparisons", {}).get(f"{a} vs {b}")


def diagnostics(suite: str, section: str) -> dict:
    return stored(SUITES[suite].run, "diagnostics").get(suite, {}).get(section, {})


# ---------------------------------------------------------------- formatting
def pct(x: float | None, digits: int = 1) -> str:
    return X if x is None or np.isnan(x) else f"{100 * x:.{digits}f}"


def signed(x: float | None, digits: int = 1) -> str:
    return X if x is None else f"{100 * x:+.{digits}f}".replace("-", "$-$")


def ci(row: dict | None) -> str:
    return X if row is None else f"[{signed(row['ci95'][0], 0)}, {signed(row['ci95'][1], 0)}]"


def pvalue(p: float | None) -> str:
    if p is None:
        return X
    return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def cell(suite: str, condition: str, budget: int = 30, sd: bool = True, bold: bool = False) -> str:
    result = success(suite, condition, budget)
    if result is None:
        return X
    mean, spread, n = result
    note = r"\,{\scriptsize$\pm$" + f"{100 * spread:.1f}" + "}" if sd and n > 1 else ""
    return (rf"\textbf{{{pct(mean)}}}" if bold else pct(mean)) + note + (r"$^{" + str(n) + "}$" if n not in (0, 3) else "")


def write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("% Generated by paper_11768/scripts/make_tables.py; do not edit by hand.\n" + text,
                                     encoding="utf-8")
    print(f"wrote tables/{name}.tex")


# ---------------------------------------------------------------- tables
DATA_ROWS = [("game24", "train"), ("game24", "test"), ("game24_tot", "test"), ("countdown", "train"), ("countdown", "test"),
             ("countdown_large", "test"), ("blocksworld", "train"), ("blocksworld_extra", "train"),
             ("blocksworld_heldout", "test")]
DATA_NAMES = {"game24": "Game of 24", "game24_tot": "\\quad ToT split", "countdown": "Countdown",
              "countdown_large": "Countdown 5--6", "blocksworld": "Blocksworld", "blocksworld_extra": "\\quad extra",
              "blocksworld_heldout": "\\quad held-out"}


def data_table() -> None:
    rows = []
    for suite, part in DATA_ROWS:
        train, test = SUITES[suite].split()
        tasks = train if part == "train" else test
        envs = [make_env(t) for t in tasks]
        sizes = sorted({len(t["numbers"]) if "numbers" in t else sum(map(len, t["init"])) for t in tasks})
        moves = [len(e.legal_actions(e.initial_state())) for e in envs]
        alive = [np.mean([e.solvable(e.step(e.initial_state(), a)) for a in e.legal_actions(e.initial_state())])
                 for e in envs]
        plan = sorted({t.get("optimal_moves", len(t.get("numbers", [])) - 1) for t in tasks})
        span = lambda v: f"{v[0]}" if len(v) == 1 else f"{v[0]}--{v[-1]}"
        rows.append(f"{DATA_NAMES[suite]} & {part} & {len(tasks)} & {span(sizes)} & {np.mean(moves):.0f} & {span(plan)} & "
                    f"{100 * np.mean(alive):.0f} \\\\")
    write("data", "\n".join([
        r"\begin{tabular}{llrcrcr}", r"\toprule",
        r"Suite & Split & Tasks & Objects & Moves & Steps & Alive \\", r"\midrule",
        *rows[:6], r"\midrule", *rows[6:], r"\bottomrule", r"\end{tabular}"]))


MAIN_ROWS = [
    ("Baselines", [
        ("cold", "LATS, cold start"),
        ("cold_random2", r"\quad + 2 random proposals"),
        ("cold_k7", r"\quad + 2 more LLM proposals ($k{=}7$)"),
        ("rag", "Trajectory RAG"),
        ("autohd", "AutoHD as published"),
    ]),
    ("AST memory (ours)", [
        ("ast_local_propose", "Hand-written rules"),
        ("ast_llm_loc1_propose", "LLM-written rules"),
    ]),
    ("Heuristics in LATS", [
        ("heur_propose", "Fixed rule"),
        ("heur_ast_local_propose", r"\quad + memory tie-breaks (ours)"),
        ("autohd_propose", "AutoHD heuristic"),
        ("autohd_ast_local_propose", r"\quad + memory tie-breaks (ours)"),
        ("autohd_ast_llm_loc1_propose", r"\quad + tie-breaks, LLM-written rules (ours)"),
    ]),
]


PRIMARY_ONLY = {"cold_random2", "cold_k7"}   # run on game24 and blocksworld_heldout only


def main_table() -> None:
    """Success within 30 expansions per method and suite; the best entry of each column, as printed, in bold."""
    def shown(suite: str, condition: str) -> bool:
        return condition not in PRIMARY_ONLY or suite in ("game24", "blocksworld_heldout")

    rates = {(s, c): success(s, c) for s in SUITE_ORDER for _, rows in MAIN_ROWS for c, _ in rows if shown(s, c)}
    best = {s: max((round(100 * r[0], 1) for (t, _), r in rates.items() if t == s and r), default=None)
            for s in SUITE_ORDER}

    def entry(suite: str, condition: str) -> str:
        if not shown(suite, condition):
            return "--"
        result = rates[suite, condition]
        return cell(suite, condition, bold=result is not None and round(100 * result[0], 1) == best[suite])

    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{Arithmetic puzzles} & Blocksworld \\",
             r"\cmidrule(lr){2-5} \cmidrule(lr){6-6}",
             r"Method & Game of 24 & ToT split & Countdown & Countdown 5--6 & held-out \\"]
    for group, rows in MAIN_ROWS:
        lines += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\emph{{{group}}}}} \\"]
        for condition, label in rows:
            lines.append(label + " & " + " & ".join(entry(s, condition) for s in SUITE_ORDER) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("main_results", "\n".join(lines))


PRIMARY_NAMES = {
    ("ast_local_propose", "cold"): "Memory vs.\\ cold LATS",
    ("ast_llm_loc1_propose", "cold"): "Memory, LLM rules vs.\\ cold",
    ("ast_local_propose", "cold_k7"): "Memory vs.\\ $k{=}7$ LLM proposals",
    ("ast_local_propose", "cold_random2"): "Memory vs.\\ 2 random proposals",
    ("ast_local_propose", "ast_propose"): "Local vs.\\ whole-state keys",
    ("ast_local_propose", "rag"): "Memory vs.\\ trajectory RAG",
    ("ast_local_propose", "autohd"): "Memory vs.\\ AutoHD as published",
    ("ast_local_propose", "heur_propose"): "Memory vs.\\ fixed rule in LATS",
    ("heur_ast_local_propose", "heur_propose"): "Tie-breaks, fixed rule",
    ("autohd_ast_local_propose", "autohd_propose"): "Tie-breaks, AutoHD heuristic",
    ("autohd_ast_llm_loc1_propose", "autohd_propose"): "\\quad with LLM-written rules",
}


# Exploratory comparisons between two conditions that the text quotes (experiments/analyze.py computes them)
EXPLORATORY = [("ast_local_propose_only", "ast_local_propose"), ("ast_local", "ast_local_propose"),
               ("ast_local_posonly_propose", "ast_local_propose"), ("ast_local_nolook_propose", "ast_local_propose"),
               ("ast_local_propose_oracle", "ast_local_propose"), ("heur_ready_propose", "heur_ast_local_propose")]


def primary_table() -> None:
    lines = [r"\begin{tabular}{lcrcr}", r"\toprule",
             r" & \multicolumn{2}{c}{Blocksworld held-out} & \multicolumn{2}{c}{Game of 24} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r"Comparison & $\Delta$ [95\% CI] & $p_{\mathrm{Holm}}$ & $\Delta$ [95\% CI] & $p_{\mathrm{Holm}}$ \\",
             r"\midrule"]
    for a, b in PRIMARY:
        parts = []
        for suite in ("blocksworld_heldout", "game24"):
            row = primary_row(suite, a, b)
            parts += [X if row is None else f"{signed(row['effect'])} {{\\scriptsize{ci(row)}}}",
                      pvalue(None if row is None else row["p_holm"])]
        lines.append(PRIMARY_NAMES[a, b] + " & " + " & ".join(parts) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("primary", "\n".join(lines))


ABLATIONS = [   # (condition, label, rule below): differences are to the full memory
    ("ast_local_propose", "Full memory", True),
    ("ast_propose", "Whole-state keys", False),
    ("ast_exact_propose", "Exact states, no abstraction", False),
    ("ast_local", "Prior only, no proposals", False),
    ("ast_local_propose_only", "Proposals only, no prior", False),
    ("ast_local_posonly_propose", "No dead-end statistics", False),
    ("ast_local_nolook_propose", "No lookahead relations", False),
    ("ast_local_propose_oracle", "Oracle labels", True),
    ("ast_llm_propose", "LLM rules, whole-state keys", False),
    ("ast_llm_local_propose", "LLM rules, full local chain", False),
    ("ast_llm_loc1_propose", "LLM rules, local keys (main)", True),
    ("cold", "No memory (cold LATS)", True),
]


def ablation_table() -> None:
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Game of 24} & \multicolumn{2}{c}{Blocksworld} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r"Variant & @30 & $\Delta$ & @30 & $\Delta$ \\", r"\midrule"]
    for condition, label, rule in ABLATIONS:
        parts = []
        for suite in ("game24", "blocksworld_heldout"):
            mine, full = success(suite, condition), success(suite, "ast_local_propose")
            delta = "" if condition == "ast_local_propose" else (
                X if mine is None or full is None else signed(mine[0] - full[0]))
            parts += [cell(suite, condition, sd=False), delta]
        lines.append(label + " & " + " & ".join(parts) + r" \\")
        if rule:
            lines.append(r"\midrule")
    parts = []
    for suite in ("game24", "blocksworld_heldout"):
        mine, base = success(suite, "autohd_ast_local"), success(suite, "autohd")
        parts += [cell(suite, "autohd_ast_local", sd=False), X if mine is None or base is None else signed(mine[0] - base[0])]
    lines += [r"AutoHD as published & " + " & & ".join(cell(s, "autohd", sd=False) for s in ("game24", "blocksworld_heldout"))
              + r" & \\", r"\quad + memory tie-breaks & " + " & ".join(parts) + r" \\", r"\bottomrule", r"\end{tabular}"]
    write("ablations", "\n".join(lines))


SCORERS = [("llm", "LLM value"), ("ast_local_propose", "Memory, local keys"), ("heur_propose", "Fixed rule"),
           ("autohd_propose", "AutoHD heuristic")]


def within_progress_auc(table: dict, scorer: str) -> float | None:
    """AUC within each progress value (numbers or moves left), averaged with weights: a scorer gets no credit for
    knowing how far along the episode is."""
    total = weight = 0.0
    for key, group in table.items():
        if key.startswith("progress_") and group.get(scorer) is not None and not np.isnan(group[scorer]):
            total, weight = total + group[scorer] * group["states"], weight + group["states"]
    return total / weight if weight else None


def mechanism_table() -> None:
    suites = ["game24", "blocksworld_heldout"]
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r" & Game of 24 & Blocksworld \\", r"\midrule",
             r"\multicolumn{3}{l}{\emph{Dead-end AUC against the oracle, within progress}} \\"]
    for scorer, label in SCORERS:
        values = [within_progress_auc(diagnostics(s, "dead_ends"), scorer) for s in suites]
        lines.append(rf"\quad {label} & " + " & ".join(X if v is None else f"{v:.3f}".lstrip("0") for v in values) + r" \\")
    lines += [r"\multicolumn{3}{l}{\emph{States search reaches that the memory has counts for (\%)}} \\"]
    for name, label in (("ast_local_propose", "Local keys"), ("ast_propose", "Whole-state keys")):
        values = [diagnostics(s, "coverage").get(name, {}).get("matched") for s in suites]
        lines.append(rf"\quad {label} & " + " & ".join(pct(v, 1 if v is not None and v < 0.01 else 0) for v in values)
                     + r" \\")
    lines += [r"\multicolumn{3}{l}{\emph{Expansions at solvable states (\%)}} \\"]
    for key, label in (("llm_proposals_solvable", "LLM proposals that keep it solvable"),
                       ("legal_moves_solvable", "Legal moves that keep it solvable"),
                       ("some_llm_proposal_solvable", "Some LLM proposal keeps it solvable")):
        values = [diagnostics(s, "ceiling").get(key) for s in suites]
        lines.append(rf"\quad {label} & " + " & ".join(pct(v, 0) for v in values) + r" \\")
    values = [diagnostics(s, "proposals").get("ast_local_propose", {}).get("solvable") for s in suites]
    lines.append(r"\quad Memory proposals that keep it solvable & " + " & ".join(pct(v, 0) for v in values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("mechanism", "\n".join(lines))


TIE_ROWS = [("heur_propose", "heur_ast_local_propose", "Fixed rule"),
            ("autohd_propose", "autohd_ast_local_propose", "AutoHD heuristic")]


def ties_table() -> None:
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r" & & Tied at & Tie hides & \multicolumn{2}{c}{Proposals solvable (\%)} & Search \\",
             r"\cmidrule(lr){5-6}",
             r"Suite & Heuristic & the cut (\%) & a dead end (\%) & alone & + memory & $\Delta$@30 \\", r"\midrule"]
    for suite, name in (("blocksworld_heldout", "Blocksworld"), ("game24", "Game of 24")):
        for alone, combined, label in TIE_ROWS:
            row = diagnostics(suite, "ties").get(alone, {})
            effect = primary_row(suite, combined, alone)
            lines.append(f"{name} & {label} & {pct(row.get('tied_at_cut'), 0)} & {pct(row.get('tie_mixes_dead_ends'), 0)} & "
                         f"{pct(row.get('proposals_solvable_alone'))} & {pct(row.get('proposals_solvable_tiebreak'))} & "
                         f"{X if effect is None else signed(effect['effect'])} \\\\")
            name = ""
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ties", "\n".join(lines))


SYNTHESES = [("ast_llm_loc1_propose", "_loc", "LLM-written, seed 0"),
             ("ast_llm_loc1_propose_seed1", "_loc_seed1", r"\quad seed 1"),
             ("ast_llm_loc1_propose_seed2", "_loc_seed2", r"\quad seed 2")]


def synthesis(suite: str, suffix: str) -> dict:
    """The stored outcome of one rule synthesis for a suite's domain: rules kept, AUC on held-out source-tree labels."""
    path = Run(SUITES[suite].run).rules / f"{'blocksworld' if 'blocksworld' in suite else 'arithmetic'}{suffix}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def synthesis_table() -> None:
    """Per rule set: rules kept, AUC on held-out tree labels (what selection sees), the memory's
    own proposals (share solvable; mean score of the solvable ones and of the dead ends), the share of expansions that
    went to children the memory proposed, and search success."""
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r" & & Tree & \multicolumn{2}{c}{Memory proposals} & Exp. & \\",
             r"\cmidrule(lr){4-5}",
             r"Suite & Rules (kept) & AUC & solv. & $m$: solv./dead & (\%) & @30 \\"]
    for suite, name in (("game24", "Game of 24"), ("blocksworld_heldout", "Blocksworld")):
        proposals = diagnostics(suite, "proposals")
        tally = stored(SUITES[suite].run, "analysis").get("attribution", {}).get(suite, {})
        fmt = lambda v: X if v is None else f"{v:.2f}".lstrip("0")

        def own(condition: str) -> str:
            row = proposals.get(condition, {})
            return f"{pct(row.get('solvable'), 0)} & {fmt(row.get('m_solvable'))}\\,/\\,{fmt(row.get('m_dead'))}"

        def share(condition: str) -> str:
            search = tally.get(condition, {}).get("search", {})
            expansions = sum(v for k, v in search.items() if k.startswith("expansions_of_"))
            return pct(search["expansions_of_memory"] / expansions, 0) if expansions else X

        lines += [r"\midrule",
                  f"{name} & No memory & -- & "
                  f"{pct(proposals.get('llm_proposals_solvable'), 0)}$^\\ast$ & -- & -- & {cell(suite, 'cold', sd=False)} \\\\",
                  f" & Hand-written & -- & {own('ast_local_propose')} & "
                  f"{share('ast_local_propose')} & {cell(suite, 'ast_local_propose', sd=False)} \\\\"]
        for condition, suffix, label in SYNTHESES:
            rules = synthesis(suite, suffix)
            kept = X if not rules else str(len(rules["selected"]))
            lines.append(f" & {label} ({kept}) & {fmt(rules.get('heldout_auc'))} & "
                         f"{own(condition)} & {share(condition)} & {cell(suite, condition, sd=False)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("synthesis", "\n".join(lines))


COST_ROWS = [("cold", "LATS, cold start"), ("cold_k7", r"\quad $k{=}7$ LLM proposals"), ("rag", "Trajectory RAG"),
             ("autohd", "AutoHD as published"), ("ast_local_propose", "AST memory"),
             ("ast_llm_loc1_propose", r"\quad LLM-written rules"), ("heur_propose", "Fixed rule in LATS"),
             ("autohd_propose", "AutoHD heuristic in LATS"), ("autohd_ast_local_propose", r"\quad + memory tie-breaks")]


def tokens(suite: str, condition: str) -> dict | None:
    runs = seeds(suite, condition)
    return summarize([t for run in runs for t in run]) if runs else None


def cost_table() -> None:
    suites = ["game24", "blocksworld_heldout"]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Game of 24} & \multicolumn{2}{c}{Blocksworld} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r"Method & per task & per solved & per task & per solved \\", r"\midrule"]
    for condition, label in COST_ROWS:
        parts = []
        for suite in suites:
            s = tokens(suite, condition)
            parts += [X, X] if s is None else [f"{s['tokens'] / 1e3:.1f}", f"{s['tokens_per_success'] / 1e3:.1f}"]
        lines.append(label + " & " + " & ".join(parts) + r" \\")
    lines += [r"\midrule"]
    build = [diagnostics(s, "amortization").get("tokens_to_build_memory") for s in suites]
    lines.append(r"Tokens to build the memory (M) & \multicolumn{2}{c}{" + (X if build[0] is None else f"{build[0] / 1e6:.1f}")
                 + r"} & \multicolumn{2}{c}{" + (X if build[1] is None else f"{build[1] / 1e6:.1f}") + r"} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("cost", "\n".join(lines))


ZERO_TOKEN = [("cold", "LATS, cold start"), ("ast_local_propose", "AST memory, local keys"),
              ("ast_propose", "AST memory, whole-state keys"), ("ast_llm_loc1_propose", "AST memory, LLM-written rules"),
              ("heur_propose", "Fixed rule"), ("autohd_propose", "AutoHD heuristic"),
              ("autohd_ast_local_propose", r"\quad + memory tie-breaks")]


def zero_token_table() -> None:
    """The zero-token controls of experiments.diagnostics (llm_free): random proposals instead of the LLM's, a constant
    value, five seeds."""
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Scorer & Game of 24 & Blocksworld \\", r"\midrule"]
    for condition, label in ZERO_TOKEN:
        values = [diagnostics(s, "llm_free").get(condition, {}).get("@30") for s in ("game24", "blocksworld_heldout")]
        lines.append(f"{label} & " + " & ".join(pct(v) for v in values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("zero_token", "\n".join(lines))


GENERALIZATION = [  # (group, label, suite, condition, baseline): success @30, and the difference to the baseline
    ("Transfer", "Countdown: in-domain memory", "countdown", "ast_local_propose", "cold"),
    ("Transfer", r"\quad Game-of-24 memory", "countdown", "ast_local_propose_from_game24", "cold"),
    ("Transfer", r"Countdown 5--6: Game-of-24 memory", "countdown_large", "ast_local_propose_from_game24", "cold"),
    ("Scale", "Memory from 600 train tasks, fixed threshold", "blocksworld_heldout", "ast_local_propose_from_more", "ast_local_propose"),
    ("Scale", r"\quad growing threshold", "blocksworld_heldout", "ast_local_propose_support_from_more", "ast_local_propose"),
    ("Scale", r"\quad LLM-written rules, fixed threshold", "blocksworld_heldout", "ast_llm_loc1_propose_from_more", "ast_llm_loc1_propose"),
    ("Scale", r"\quad LLM-written rules, growing threshold", "blocksworld_heldout", "ast_llm_loc1_propose_support_from_more", "ast_llm_loc1_propose"),
]


def raw_success(suite: str, condition: str) -> tuple | None:
    """Success of a trace name as stored, with no memory source added."""
    if suite not in SUITES:
        return None
    runs = traces(SUITES[suite].run).seeds(suite, condition)
    if not runs:
        return None
    rates = [success_at_budget(t, np.array([30]))[0] for t in runs]
    return float(np.mean(rates)), len(rates)


def generalization_table() -> None:
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Setting & @30 & $\Delta$ \\"]
    group = None
    for g, label, suite, condition, baseline in GENERALIZATION:
        if g != group:
            lines += [r"\midrule", rf"\multicolumn{{3}}{{l}}{{\emph{{{g}}}}} \\"]
            group = g
        mine, base = raw_success(suite, condition), raw_success(suite, baseline)
        lines.append(f"{label} & {X if mine is None else pct(mine[0])} & "
                     f"{X if mine is None or base is None else signed(mine[0] - base[0])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("generalization", "\n".join(lines))


# ---------------------------------------------------------------- verbatim listings for the appendix
ASCII = {"→": "->", "≥": ">=", "≤": "<=", "–": "-", "—": "-", "×": "*", "÷": "/", "’": "'", "‘": "'", "“": '"', "”": '"',
         "…": "..."}


def ascii_only(text: str) -> str:
    """listings cannot typeset most non-ASCII characters that LLM-written comments contain."""
    return "".join(ASCII.get(ch, ch if ord(ch) < 128 else "?") for ch in text)


def selected_source(path: Path) -> str:
    """The LLM's rule code without the role_ and relation_ functions that selection dropped, unless a kept function
    calls them."""
    rules = json.loads(path.read_text(encoding="utf-8"))
    source = rules["source"]
    body = ast.parse(source).body
    defined = {node.name: node for node in body if isinstance(node, ast.FunctionDef)}
    keep, stack = set(), ["entities", "progress", *rules["selected"]]
    while stack:
        name = stack.pop()
        if name in defined and name not in keep:
            keep.add(name)
            stack += [n.id for n in ast.walk(defined[name]) if isinstance(n, ast.Name)]
    return "\n\n".join(ast.get_source_segment(source, node) for node in body
                       if not isinstance(node, ast.FunctionDef) or node.name in keep)


def listings() -> None:
    from astsearch.envs.blocksworld import PROMPTS
    from astsearch.lifting.synthesis import WRITER_PROMPT
    texts = {"prompt_propose_blocksworld.txt": PROMPTS.propose, "prompt_value_blocksworld.txt": PROMPTS.value,
             "prompt_rule_writer.txt": WRITER_PROMPT}
    run = Run("blocksworld")
    for suffix in ("_loc", "_loc_seed1"):      # the pre-specified rule set, and the best one (Table tab:synthesis)
        rules = run.rules / f"blocksworld{suffix}.json"
        texts[f"rules_blocksworld{suffix}.py"] = selected_source(rules) if rules.exists() else "# not synthesized yet"
    heuristic = run.heuristics / "blocksworld.json"
    texts["autohd_blocksworld.py"] = (json.loads(heuristic.read_text(encoding="utf-8"))["source"]
                                      if heuristic.exists() else "# not synthesized yet")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (OUT / name).write_text(ascii_only(text.strip()) + "\n", encoding="utf-8")
    print(f"wrote {len(texts)} listings")


# ---------------------------------------------------------------- numbers quoted in the text
def expanded_moves(suite: str) -> float | None:
    """Mean number of legal moves at the states cold LATS expanded (seed 0)."""
    runs = seeds(suite, "cold")
    if not runs:
        return None
    counts = []
    for t in runs[0]:
        env = make_env(t["task"])
        counts += [len(env.legal_actions(env.parse_state(n["state"]))) for n in t["nodes"] if n["expanded"]]
    return float(np.mean(counts))


def won_lost(suite: str, a: str, b: str) -> tuple[int, int] | None:
    """Tasks that condition a solves within 30 expansions and b does not, and the reverse, summed over shared seeds."""
    runs_a, runs_b = seeds(suite, a), seeds(suite, b)
    if not runs_a or len(runs_a) != len(runs_b):
        return None
    won = lost = 0
    for ta, tb in zip(runs_a, runs_b):
        solved_b = {json.dumps(t["task"], sort_keys=True): t["solved"] for t in tb}
        for t in ta:
            other = solved_b[json.dumps(t["task"], sort_keys=True)]
            won, lost = won + (t["solved"] and not other), lost + (other and not t["solved"])
    return won, lost


def numbers() -> None:
    macros = {}
    for suite, s in SUITE_CODES.items():
        for condition, c in CODES.items():
            for budget, word in BUDGET_WORDS.items():
                result = success(suite, condition, budget)
                macros[f"n{s}{c}{word}"] = X if result is None else pct(result[0])
            t = tokens(suite, condition)
            macros[f"tok{s}{c}"] = X if t is None else f"{t['tokens'] / 1e3:.1f}"
    for suite, s in SUITE_CODES.items():     # every condition against cold LATS: exploratory, uncorrected p
        tests = stored(SUITES[suite].run, "analysis").get("significance", {})
        for condition, c in CODES.items():
            row = tests.get(f"{suite}/{on(condition, suite)} vs cold@30")
            macros[f"e{s}{c}Cold"] = X if row is None else signed(row["effect"])
            macros[f"ci{s}{c}Cold"] = ci(row)
            macros[f"praw{s}{c}Cold"] = X if row is None else pvalue(row["p"])
    for suite, s in SUITE_CODES.items():     # exploratory comparisons between two conditions, uncorrected p
        tests = stored(SUITES[suite].run, "analysis").get("significance", {})
        pairs = [(CODES[a] + CODES[b], f"{on(a, suite)} vs {on(b, suite)}") for a, b in EXPLORATORY]
        for name, pair in pairs + [("Transfer", "ast_local_propose_from_game24 vs ast_local_propose")]:
            row = tests.get(f"{suite}/{pair}@30")
            macros[f"e{s}{name}"], macros[f"ci{s}{name}"] = X if row is None else signed(row["effect"]), ci(row)
            macros[f"praw{s}{name}"] = X if row is None else pvalue(row["p"])
    for suite in ("blocksworld_heldout", "game24"):     # the primary family, Holm-corrected within it
        s = SUITE_CODES[suite]
        for a, b in PRIMARY:
            row, name = primary_row(suite, a, b), CODES[a] + CODES[b]
            macros[f"e{s}{name}"] = X if row is None else signed(row["effect"])
            macros[f"ci{s}{name}"] = ci(row)
            macros[f"p{s}{name}"] = X if row is None else pvalue(row["p_holm"])
            macros[f"praw{s}{name}"] = X if row is None else pvalue(row["p"])
    for name, (suite, trace) in RAW.items():
        result = raw_success(suite, trace)
        macros[name] = X if result is None else pct(result[0])
    moves = expanded_moves("blocksworld_heldout")
    macros["nBWMovesExpanded"] = X if moves is None else f"{moves:.0f}"
    for suite in ("blocksworld_heldout", "game24"):     # mechanism numbers quoted in the text
        s = SUITE_CODES[suite]
        labels, ceiling = diagnostics(suite, "labels"), diagnostics(suite, "ceiling")
        noise = labels["dead_but_solvable"] / labels["verified_dead"] if labels.get("verified_dead") else None
        macros[f"labelNoise{s}"] = pct(noise)
        macros[f"ceilSome{s}"] = pct(ceiling.get("some_llm_proposal_solvable"), 0)
        macros[f"covLocal{s}"] = pct(diagnostics(suite, "coverage").get("ast_local_propose", {}).get("matched"), 0)
        proposals = diagnostics(suite, "proposals")
        macros[f"propLlm{s}"] = pct(proposals.get("llm_proposals_solvable"), 0)
        macros[f"propLegal{s}"] = pct(proposals.get("legal_moves_solvable"), 0)
        for name, code in (("ast_local_propose", "Mem"), ("ast_llm_loc1_propose", "MemLLM"),
                           ("ast_llm_loc1_propose_seed1", "MemLLMSeedOne"), ("ast_llm_loc1_propose_seed2", "MemLLMSeedTwo")):
            row = proposals.get(name, {})
            macros[f"prop{code}{s}"] = pct(row.get("solvable"), 0)
            for key, word in (("m_solvable", "Solvable"), ("m_dead", "Dead")):
                macros[f"propM{word}{code}{s}"] = X if row.get(key) is None else f"{row[key]:.2f}".lstrip("0")
        for (condition, suffix, _), word in zip(SYNTHESES, ("Zero", "One", "Two")):
            rules = synthesis(suite, suffix)
            macros[f"treeAuc{s}{word}"] = X if not rules else f"{rules['heldout_auc']:.2f}".lstrip("0")
        for scorer, code in (("llm", "Llm"), ("ast_local_propose", "Mem"), ("ast_llm_loc1_propose", "MemLLM"),
                             ("ast_llm_loc1_propose_seed1", "MemLLMSeedOne"),
                             ("ast_llm_loc1_propose_seed2", "MemLLMSeedTwo"), ("heur_propose", "Fixed"),
                             ("autohd_propose", "Autohd")):
            value = within_progress_auc(diagnostics(suite, "dead_ends"), scorer)
            macros[f"auc{code}{s}"] = X if value is None else f"{value:.2f}".lstrip("0")
        macros[f"freeMem{s}"] = pct(diagnostics(suite, "llm_free").get("ast_local_propose", {}).get("@30"))
        for name, code in (("ast_llm_loc1_propose", "MemLLM"), ("ast_llm_loc1_propose_seed1", "MemLLMSeedOne"),
                           ("ast_llm_loc1_propose_seed2", "MemLLMSeedTwo")):
            search = stored(SUITES[suite].run, "analysis").get("attribution", {}).get(suite, {}).get(name, {}).get("search", {})
            expansions = sum(v for k, v in search.items() if k.startswith("expansions_of_"))
            macros[f"expShareMem{code}{s}"] = pct(search["expansions_of_memory"] / expansions, 0) if expansions else X
        amortization = diagnostics(suite, "amortization")
        build = amortization.get("tokens_to_build_memory")
        macros[f"buildTok{s}"] = X if build is None else f"{build / 1e6:.1f}"
        even = amortization.get("ast_local_propose", {}).get("tasks_to_break_even")
        macros[f"breakEven{s}"] = X if even is None else f"{even:.0f}"
        for combined, alone, code in (("heur_ast_local_propose", "heur_propose", "Fixed"), ("ast_local_propose", "cold", "Mem")):
            counts = won_lost(suite, combined, alone)
            macros[f"won{code}{s}"], macros[f"lost{code}{s}"] = (X, X) if counts is None else map(str, counts)
        for alone, code in (("heur_propose", "Fixed"), ("autohd_propose", "Autohd")):
            row = diagnostics(suite, "ties").get(alone, {})
            macros[f"tied{code}{s}"] = pct(row.get("tied_at_cut"), 0)
            macros[f"tieAlone{code}{s}"] = pct(row.get("proposals_solvable_alone"))
            macros[f"tieMem{code}{s}"] = pct(row.get("proposals_solvable_tiebreak"))
        calibration = diagnostics(suite, "calibration")
        for name, code in (("ast_local_propose", "Mem"), ("ast_llm_loc1_propose", "MemLLM")):
            row = calibration.get(name, {})
            macros[f"ece{code}{s}"] = X if row.get("ece") is None else f"{row['ece']:.2f}".lstrip("0")
            macros[f"skelSolv{code}{s}"] = pct(row.get("skeleton", {}).get("solvable_share"))
            bins = row.get("bins", [])      # the top bin: m in [0.9, 1]
            binned = sum(b["states"] for b in bins)
            macros[f"topBinShare{code}{s}"] = pct(bins[-1]["states"] / binned, 0) if binned else X
            macros[f"topBinSolv{code}{s}"] = pct(bins[-1]["solvable_share"], 0) if binned else X
        tasks = calibration.get("tasks", {})
        for key, word in (("lost", "lost"), ("gained", "won")):
            counts = tasks.get(key)
            macros[f"{word}SeedsMem{s}"] = X if not counts else ", ".join(map(str, counts[:-1])) + f" and {counts[-1]}"
        paths = tasks.get("first_dead_end_on_path")
        macros[f"deadPathMem{s}"] = X if paths is None else str(sum(v for k, v in paths.items() if k != "none"))
        for key, word in (("llm_unmatched", "Unmatched"), ("memory", "Memory")):
            macros[f"deadPath{word}Mem{s}"] = X if paths is None else str(paths.get(key, 0))
        tally = stored(SUITES[suite].run, "analysis").get("attribution", {}).get(suite, {}).get("ast_local_propose", {})
        macros[f"attrMem{s}"] = pct(tally["moves_from_memory"] / tally["moves"], 0) if tally.get("moves") else X
        macros[f"attrSolvedMem{s}"] = (pct(tally["solved_with_a_non_llm_move"] / tally["solved"], 0)
                                       if tally.get("solved") else X)
    macros["spendTotal"] = f"{LLMClient(offline=True).spent_usd():.0f}" if LLM_CACHE.exists() else X
    lines = [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in sorted(macros.items())]
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in macros), "macro names must be letters only"
    write("numbers", "\n".join(lines))


def main():
    for build in (data_table, main_table, primary_table, ablation_table, mechanism_table, ties_table, synthesis_table,
                  cost_table, zero_token_table, generalization_table, listings, numbers):
        build()


if __name__ == "__main__":
    main()
