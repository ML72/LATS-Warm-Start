"""Figures of a run from its stored traces: one anytime curve per suite, and dead-end detection by progress where
diagnostics.json has it. No API calls.

    python -m experiments.plots --run blocksworld

Each entity keeps one colour in every figure. The numbers behind the curves are in analysis.json and diagnostics.json.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np

from astsearch.metrics import success_at_budget
from astsearch.paths import Run

from experiments.analyze import Traces

BUDGETS = np.arange(1, 31)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# The first six slots of a validated categorical order (light surface), and LATS as the neutral reference. An entity
# keeps its colour in every figure; each figure's colours pass the palette checks together.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
LATS = INK2
# Two panels of (label, colour, line style, conditions that stand for it: the first one present wins). A heuristic
# keeps its colour with and without memory tie-breaks: dashed alone, solid with them.
PANELS = [
    ("Memories and published baselines", [
        ("LATS", LATS, "-", ["cold"]),
        ("AST memory, hand-written rules", SLOTS[0], "-", ["ast_local_propose", "ast_local_propose_from_game24",
                                                           "ast_propose", "ast_propose_from_game24"]),
        ("AST memory, LLM-written rules", SLOTS[1], "-", ["ast_llm_loc1_propose", "ast_llm_loc1_propose_from_game24",
                                                          "ast_llm_propose", "ast_llm_propose_from_game24"]),
        ("AutoHD", SLOTS[2], "-", ["autohd"]),
        ("Trajectory RAG", SLOTS[3], "-", ["rag", "rag_from_game24"]),
    ]),
    ("Heuristics in LATS, alone and with memory tie-breaks", [
        ("LATS", LATS, "-", ["cold"]),
        ("Fixed rule", SLOTS[4], "--", ["heur_propose"]),
        ("Fixed rule + AST memory", SLOTS[4], "-", ["heur_ast_local_propose", "heur_ast_local_propose_from_game24"]),
        ("AutoHD heuristic", SLOTS[5], "--", ["autohd_propose"]),
        ("AutoHD heuristic + AST memory", SLOTS[5], "-", ["autohd_ast_local_propose",
                                                          "autohd_ast_local_propose_from_game24"]),
    ]),
]
SCORERS = [("LLM value", LATS, "llm"), ("AST memory, hand-written rules", SLOTS[0], "ast_local_propose"),
           ("Fixed rule", SLOTS[4], "heur_propose"), ("AutoHD heuristic", SLOTS[5], "autohd_propose")]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 150, "lines.linewidth": 2,
})


def save(fig, run: Run, name: str) -> None:
    run.plots.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(run.plots / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def anytime(data: Traces, suite: str) -> None:
    conditions = set(data.conditions(suite))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (title, entities) in zip(axes, PANELS):
        for label, color, style, candidates in entities:
            condition = next((c for c in candidates if c in conditions), None)
            if condition is None:
                continue
            curves = np.array([success_at_budget(traces, BUDGETS) for traces in data.seeds(suite, condition)])
            ax.plot(BUDGETS, curves.mean(0), color=color, ls=style,
                    label=f"{label} ({len(curves)} seed{'s' * (len(curves) > 1)})")
            if len(curves) > 1:
                ax.fill_between(BUDGETS, curves.min(0), curves.max(0), color=color, alpha=0.12, lw=0)
        ax.set(xlabel="LLM expansions per task", xlim=(1, 30), ylim=(0, 1))
        ax.set_title(title, loc="left", color=INK, fontsize=9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    axes[0].set_ylabel("Test tasks solved")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle(suite, x=0.01, ha="left", color=INK, fontsize=10)
    save(fig, data.run, f"{suite}_anytime")


def dead_ends(run: Run, suite: str, table: dict) -> None:
    groups = sorted((k for k in table if k.startswith("progress_")), key=lambda k: int(k.split("_")[1]))
    progress = [int(k.split("_")[1]) for k in groups]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for label, color, key in SCORERS:
        values = [table[g].get(key) for g in groups]
        if all(v is None for v in values):
            continue
        ax.plot(progress, [np.nan if v is None else v for v in values], color=color, marker="o", markersize=4,
                label=label)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set(xlabel="Progress (numbers or moves left)", ylabel="Dead-end AUC against the oracle", ylim=(0.4, 1.0))
    ax.set_title(f"{suite}: separating solvable states from dead ends", loc="left", color=INK)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    save(fig, run, f"{suite}_dead_ends")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    data = Traces(Run(args.run))
    for suite in data.suites():
        anytime(data, suite)
    if data.run.diagnostics.exists():
        for suite, sections in json.loads(data.run.diagnostics.read_text(encoding="utf-8")).items():
            if "dead_ends" in sections:
                dead_ends(data.run, suite, sections["dead_ends"])
    print(f"figures -> {data.run.plots}")


if __name__ == "__main__":
    main()
