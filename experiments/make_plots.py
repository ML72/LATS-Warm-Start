"""Produce a run's numbers (results/{run}/summary.json) and plots (results/{run}/plots/) from stored traces.

Usage:  python -m experiments.make_plots [--run main]
"""
import argparse
import functools
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astsearch.experiment import load_traces, write_atomic
from astsearch.lifting import WLLifter, load_rules
from astsearch.memory.ast_memory import ASTMemory
from astsearch.metrics import auc, holm, node_scores, paired_effect, success_at_budget, summarize
from astsearch.paths import DEFAULT_RUN, Run

BUDGETS = np.arange(1, 31)
RUN = Run()
# Fixed categorical order (validated reference palette), assigned per entity, never cycled.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150,
})


@functools.lru_cache(maxsize=None)
def seeds(prefix: str) -> list[list[dict]]:
    return [load_traces([p]) for p in sorted(glob.glob(f"{RUN.traces}/{prefix}_s*.jsonl"))]


def pooled(prefix: str) -> list[dict]:
    return [t for s in seeds(prefix) for t in s]


def anytime_plot(conds: dict[str, str], title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for (label, prefix), col in zip(conds.items(), COLORS):
        runs = seeds(prefix)
        if not runs:
            continue
        curves = np.array([success_at_budget(r, BUDGETS) for r in runs])
        m = curves.mean(0)
        ax.plot(BUDGETS, m, color=col, lw=2, label=label)
        if len(runs) > 1:
            ax.fill_between(BUDGETS, curves.min(0), curves.max(0), color=col, alpha=0.12, lw=0)
    ax.set_xlabel("LLM expansion budget per task")
    ax.set_ylabel("Tasks solved")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.legend(loc="lower right", fontsize=8)  # the lower right is empty in every anytime plot
    fig.tight_layout()
    fig.savefig(RUN.plots / fname)
    plt.close(fig)


def bar_panel(conds: dict[str, str], title: str, fname: str) -> dict:
    stats = {label: summarize(pooled(prefix)) for label, prefix in conds.items() if seeds(prefix)}
    metrics = [("success", "Success rate", True), ("tokens", "Tokens / task (k)", False),
               ("dead_end_rate", "Dead-end expansions", True)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    labels = list(stats)
    for ax, (key, name, pct) in zip(axes, metrics):
        vals = [stats[l][key] / (1 if pct else 1000) for l in labels]
        ax.bar(range(len(labels)), vals, color=COLORS[: len(labels)], width=0.7, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0%}" if pct else f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(name, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RUN.plots / fname)
    plt.close(fig)
    return stats


def _roc_curve(y: np.ndarray, s: np.ndarray) -> tuple[list, list, float]:
    th = np.unique(s)[::-1]
    tpr = [0.0] + [((s >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) for t in th]
    fpr = [0.0] + [((s >= t) & (y == 0)).sum() / max((y == 0).sum(), 1) for t in th]
    return fpr, tpr, auc(y, s)


def roc_stats(train_prefix: str, test_prefix: str) -> tuple[dict, dict]:
    """How well the LLM value and the AST memory score separate solvable from dead-end nodes.
    Returns (AUC summary, ROC curves on memory-covered nodes)."""
    lifter = WLLifter(load_rules("handwritten", "arithmetic"))
    mem = ASTMemory.from_traces(load_traces([RUN.traces / f"{train_prefix}.jsonl"]), lifter)
    ns = node_scores(pooled(test_prefix), mem)
    cov = ns["covered"] == 1
    y = ns["y"]
    res = {"n_nodes": int(len(y)), "coverage": float(cov.mean()), "base_rate_solvable": float(y.mean()),
           "auc_llm_all": auc(y, ns["llm"]), "auc_llm_covered": auc(y[cov], ns["llm"][cov]),
           "auc_mem_covered": auc(y[cov], ns["mem"][cov])}
    for d in (1, 2):
        sel = cov & (ns["depth"] == d)
        res[f"auc_llm_depth{d}"] = auc(y[sel], ns["llm"][sel])
        res[f"auc_mem_depth{d}"] = auc(y[sel], ns["mem"][sel])
    curves = {"LLM value": _roc_curve(y[cov], ns["llm"][cov]),
              "AST memory score": _roc_curve(y[cov], ns["mem"][cov])}
    return res, curves


def roc_figure(panels: list[tuple[str, dict]], title: str, fname: str) -> None:
    """Small multiples: one ROC panel per (panel title, curves) pair, shared axes."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.3), sharex=True, sharey=True)
    for ax, (panel_title, curves) in zip(axes, panels):
        for (label, (fpr, tpr, a)), col in zip(curves.items(), (COLORS[1], COLORS[0])):
            ax.plot(fpr, tpr, color=col, lw=2, label=f"{label} (AUC {a:.2f})")
        ax.plot([0, 1], [0, 1], color=GRID, lw=1)
        ax.set_title(panel_title, loc="left", fontsize=10)
        ax.set_xlabel("False positive rate")
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("True positive rate")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RUN.plots / fname)
    plt.close(fig)


def paired(conds: dict[str, str], ref: str, budget: int = 30) -> dict:
    """Task-level effect of each condition against `ref`, Holm-corrected within this comparison."""
    rows = {label: paired_effect(seeds(prefix), seeds(conds[ref]), budget) for label, prefix in conds.items()
            if label != ref and seeds(prefix) and seeds(conds[ref])}
    holm(rows)
    return rows


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=DEFAULT_RUN)
    RUN = Run(parser.parse_args().run)
    RUN.plots.mkdir(parents=True, exist_ok=True)
    summary = {}
    # Colours follow the entity: cold = slot 2 (orange), AST = slot 1 (blue) in every figure.
    g24 = {"AST prior (ours)": "game24_test_ast", "LATS (cold)": "game24_test_cold",
           "Trajectory RAG": "game24_test_rag", "AST prior + memory proposals": "game24_test_ast_propose",
           "Cold + 2 random proposals": "game24_test_cold_random2"}
    g24_abl = {"AST (exact->wl2->wl1->wl0)": "game24_test_ast", "LATS (cold)": "game24_test_cold",
               "Exact states only": "game24_test_ast_exact", "No negative statistics": "game24_test_ast_posonly",
               "Coarse lifting (wl0 only)": "game24_test_ast_wl0"}
    anytime_plot(g24, "Game of 24 (held-out): success vs. search budget", "game24_anytime.png")
    anytime_plot(g24_abl, "Game of 24 (held-out): memory ablations", "game24_ablation_anytime.png")
    summary["game24"] = bar_panel(g24, "Game of 24 (held-out tasks, 2 seeds pooled)", "game24_bars.png")
    summary["game24_ablations"] = bar_panel(g24_abl, "Game of 24 memory ablations (2 seeds pooled)",
                                            "game24_ablation_bars.png")
    summary["game24_paired_vs_cold"] = paired({**g24, **{k: v for k, v in g24_abl.items() if v not in g24.values()}},
                                              "LATS (cold)")

    cd = {"AST prior from Game24": "countdown_test_ast_from_game24", "LATS (cold)": "countdown_test_cold",
          "Traj. RAG from Game24": "countdown_test_rag_from_game24",
          "AST prior + proposals from Game24": "countdown_test_ast_propose_from_game24",
          "AST prior, in-domain memory": "countdown_test_ast_from_countdown"}
    cd_extra = {"LATS (cold)": "countdown_test_cold", "Exact memory from Game24": "countdown_test_ast_exact_from_game24",
                "Cold + 2 random proposals": "countdown_test_cold_random2"}
    anytime_plot(cd, "Countdown (held-out): transfer from Game of 24", "countdown_anytime.png")
    summary["countdown"] = bar_panel(cd, "Countdown (held-out tasks, 2 seeds pooled)", "countdown_bars.png")
    summary["countdown_extra"] = {k: summarize(pooled(v)) for k, v in cd_extra.items() if seeds(v)}
    summary["countdown_paired_vs_cold"] = paired({**cd, **cd_extra}, "LATS (cold)")

    # Dead-end detection: memory built from TRAIN traces, scored on held-out cold-search TEST trees.
    roc_panels = []
    for key, train, test, panel_title in [
            ("game24_value_auc", "game24_train_cold_s0", "game24_test_cold", "Game of 24\n(Game-of-24 memory)"),
            ("countdown_value_auc_from_game24", "game24_train_cold_s0", "countdown_test_cold",
             "Countdown\n(memory from Game of 24)"),
            ("countdown_value_auc_in_domain", "countdown_train_cold_s0", "countdown_test_cold",
             "Countdown\n(in-domain memory)")]:
        if not (RUN.traces / f"{train}.jsonl").exists() or not seeds(test):
            continue
        summary[key], curves = roc_stats(train, test)
        roc_panels.append((panel_title, curves))
    if roc_panels:
        roc_figure(roc_panels, "Separating solvable from dead-end nodes (oracle labels, held-out search trees)",
                   "dead_end_roc.png")

    write_atomic(RUN.summary, json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
