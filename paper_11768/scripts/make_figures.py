"""The paper's figures, from stored results. Matplotlib defaults throughout, with its built-in colour-blind-safe
`petroff6` colours. No API calls.

    python paper_11768/scripts/make_figures.py

Run from the repository root after the steps make_tables.py needs. Also draws Figure 1, the method overview (diagrams.py). A
figure whose data does not exist yet is skipped; the paper shows a placeholder box until it exists.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import diagrams  # noqa: E402  (paper_11768/scripts/diagrams.py, next to this script)
from make_tables import on  # noqa: E402  (trace names of memory conditions on Countdown)
from astsearch.metrics import success_at_budget  # noqa: E402
from astsearch.paths import Run  # noqa: E402
from experiments.analyze import Traces  # noqa: E402
from experiments.suites import SUITES  # noqa: E402

OUT = ROOT / "paper_11768" / "figures"
plt.style.use("petroff6")
BLUE, ORANGE, RED, PURPLE, GRAY = "#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1"
COLUMN, FULL = 3.0, 6.3     # ACL column and text widths, inches

# Every method keeps its colour and line style in every figure: colour names the method family, and a heuristic is
# dashed alone and solid with memory tie-breaks.
STYLE = {
    "cold": ("LATS, cold start", GRAY, "-"),
    "cold_k7": ("LATS, $k{=}7$ LLM proposals", GRAY, "--"),
    "cold_random2": ("LATS + 2 random proposals", GRAY, ":"),
    "ast_local_propose": ("AST memory, hand-written rules", BLUE, "-"),
    "ast_llm_loc1_propose": ("AST memory, LLM rules, synthesis seed 0", BLUE, "--"),
    "ast_llm_loc1_propose_seed1": ("AST memory, LLM rules, synthesis seed 1", BLUE, ":"),
    "ast_propose": ("AST memory, whole-state keys", BLUE, ":"),
    "rag": ("Trajectory RAG", PURPLE, "-"),
    "autohd": ("AutoHD as published", RED, "-."),
    "heur_propose": ("Fixed rule in LATS", ORANGE, "--"),
    "heur_ast_local_propose": ("Fixed rule + memory tie-breaks", ORANGE, "-"),
    "autohd_propose": ("AutoHD heuristic in LATS", RED, "--"),
    "autohd_ast_local_propose": ("AutoHD heuristic + memory tie-breaks", RED, "-"),
}
PANELS = [("(a) Warm starts for LATS", ["cold", "cold_k7", "rag", "autohd", "ast_llm_loc1_propose",
                                        "ast_llm_loc1_propose_seed1", "ast_local_propose"]),
          ("(b) Heuristics in LATS, with and without tie-breaks",
           ["cold", "heur_propose", "heur_ast_local_propose", "autohd_propose", "autohd_ast_local_propose"])]
BUDGETS = np.arange(1, 31)


def seeds(suite: str, condition: str) -> tuple:
    return Traces(Run(SUITES[suite].run)).seeds(suite, condition)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def anytime(suite: str) -> None:
    """Share of tasks solved within b expansions, mean over seeds, with the range over seeds shaded."""
    if not seeds(suite, "cold"):
        return
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7), sharey=True, layout="constrained")
    for ax, (title, conditions) in zip(axes, PANELS):
        for condition in conditions:
            runs = seeds(suite, on(condition, suite))
            if not runs:
                continue
            label, color, style = STYLE[condition]
            curves = np.array([success_at_budget(t, BUDGETS) for t in runs]) * 100
            ax.plot(BUDGETS, curves.mean(0), color=color, ls=style, label=label)
            ax.fill_between(BUDGETS, curves.min(0), curves.max(0), color=color, alpha=0.15, lw=0)
        ax.set(xlabel="LLM expansions", xlim=(1, 30), ylim=(0, 100))
        ax.set_title(title, loc="left", fontsize="medium")
        ax.grid(alpha=0.3)
    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, fontsize="small", frameon=False)
    axes[0].set_ylabel("Tasks solved (%)")
    save(fig, f"anytime_{suite}")


def tokens(suite: str) -> None:
    """Share of tasks solved within a token budget per task: a solved task stops searching, so its tokens are the
    tokens it needed; an unsolved task used its whole expansion budget."""
    conditions = ["cold", "cold_k7", "autohd", "ast_local_propose", "autohd_propose", "autohd_ast_local_propose"]
    if not seeds(suite, "cold"):
        return
    present = {c: seeds(suite, c) for c in conditions if seeds(suite, c)}
    used = {c: [np.array([t["prompt_tokens"] + t["completion_tokens"] for t in traces]) for traces in runs]
            for c, runs in present.items()}
    every = np.concatenate([u for runs in used.values() for u in runs])
    grid = np.logspace(np.log10(every.min()), np.log10(every.max()), 300)
    fig, ax = plt.subplots(figsize=(COLUMN, 2.4), layout="constrained")
    for condition, runs in present.items():
        label, color, style = STYLE[condition]
        curves = [[100 * np.mean(np.array([t["solved"] for t in traces]) & (u <= b)) for b in grid]
                  for traces, u in zip(runs, used[condition])]
        ax.plot(grid / 1e3, np.mean(curves, 0), color=color, ls=style, label=label)
    ax.set(xscale="log", xlabel="Tokens per task (thousands)", ylabel="Tasks solved (%)", ylim=(0, 100),
           xlim=(grid[0] / 1e3, grid[-1] / 1e3))
    ax.grid(alpha=0.3)
    ax.legend(fontsize="x-small", loc="upper left")
    save(fig, f"tokens_{suite}")


def learning_curve() -> None:
    """Success within 30 expansions against the number of source tasks the memory counts: memories from the first 10, 30
    and 100 train tasks (`<source>@<N>`) and from all of them, with cold LATS as a dashed line; bars span the seeds."""
    curves = [("blocksworld_heldout", "blocksworld", 300, "Blocksworld", BLUE),
              ("game24", "game24", 150, "Game of 24", ORANGE)]
    if not any(seeds(suite, f"ast_local_propose_from_{source}@10") for suite, source, *_ in curves):
        return
    fig, ax = plt.subplots(figsize=(COLUMN, 2.3), layout="constrained")
    for suite, source, n_train, label, color in curves:
        points = [(n, f"ast_local_propose_from_{source}@{n}") for n in (10, 30, 100)] + [(n_train, "ast_local_propose")]
        x, values = zip(*[(n, [100 * success_at_budget(t, [30])[0] for t in seeds(suite, c)])
                          for n, c in points if seeds(suite, c)])
        mean = np.array([np.mean(v) for v in values])
        spread = [mean - [min(v) for v in values], [max(v) for v in values] - mean]
        ax.errorbar(x, mean, yerr=spread, color=color, marker="o", capsize=2, label=label)
        cold = seeds(suite, "cold")
        if cold:
            ax.axhline(np.mean([100 * success_at_budget(t, [30])[0] for t in cold]), color=color, ls="--", lw=1,
                       label=f"{label}, cold")
    ax.set(xscale="log", xlabel="Source tasks in the memory", ylabel="Tasks solved (%)", ylim=(0, 100))
    ax.set_xticks([10, 30, 100, 300], labels=["10", "30", "100", "300"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(alpha=0.3)
    ax.legend(fontsize="x-small", loc="lower center", ncols=2)
    save(fig, "learning_curve")


def dead_ends(suite: str) -> None:
    """How well each scorer separates solvable states from dead ends, by moves left."""
    path = Run(SUITES[suite].run).diagnostics
    table = json.loads(path.read_text(encoding="utf-8")).get(suite, {}).get("dead_ends") if path.exists() else None
    if not table:
        return
    groups = sorted((k for k in table if k.startswith("progress_") and table[k]["states"] >= 30),
                    key=lambda k: int(k.split("_")[1]))
    x = [int(k.split("_")[1]) for k in groups]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.3), layout="constrained")
    for key, label, color, style in [("llm", "LLM value", GRAY, "-"), ("ast_local_propose", "AST memory", BLUE, "-"),
                                     ("heur_propose", "Fixed rule", ORANGE, "--"),
                                     ("autohd_propose", "AutoHD heuristic", RED, "--")]:
        y = [table[g].get(key) for g in groups]
        if all(v is None for v in y):
            continue
        ax.plot(x, [np.nan if v is None else v for v in y], color=color, ls=style, marker="o", label=label)
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set(xlabel="Moves left", ylabel="Dead-end AUC", ylim=(0.4, 1.0))
    ax.grid(alpha=0.3)
    ax.legend(fontsize="x-small")
    save(fig, f"dead_ends_{suite}")


def coverage() -> None:
    """Which key level the memory matches at, for states that cold search reaches."""
    rows = []
    for suite in ("game24", "blocksworld_heldout"):
        path = Run(SUITES[suite].run).diagnostics
        table = json.loads(path.read_text(encoding="utf-8")).get(suite, {}).get("coverage", {}) if path.exists() else {}
        for name, keys in (("ast_propose", "whole"), ("ast_local_propose", "local")):
            if name in table:
                rows.append((f"{'BW' if 'blocks' in suite else 'G24'}, {keys}", table[name]["by_level"]))
    if not rows:
        return
    levels = [("exact", "exact state"), ("2", "depth 2"), ("1", "depth 1"), ("0", "depth 0")]
    shades = plt.get_cmap("Blues")(np.linspace(0.85, 0.35, len(levels)))
    fig, ax = plt.subplots(figsize=(COLUMN, 0.35 * len(rows) + 0.9), layout="constrained")
    for i, (label, by_level) in enumerate(rows):
        left = 0.0
        for (suffix, name), shade in zip(levels, shades):
            share = 100 * sum(v for k, v in by_level.items() if k != "None" and k.endswith(suffix))
            ax.barh(i, share, left=left, color=shade, edgecolor="white", label=name if i == 0 else None)
            left += share
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xlim=(0, 100), xlabel="States matched (%)")
    ax.invert_yaxis()
    fig.legend(fontsize="x-small", ncols=4, loc="outside lower center", frameon=False)
    save(fig, "coverage")


def tiebreak_tasks(suite: str) -> None:
    """Tasks that memory tie-breaks win and lose, per seed, at the full budget."""
    pairs = [("heur_propose", "heur_ast_local_propose", "Fixed rule", ORANGE),
             ("autohd_propose", "autohd_ast_local_propose", "AutoHD heuristic", RED)]
    bars = []
    for alone, combined, label, color in pairs:
        runs_alone, runs_combined = seeds(suite, alone), seeds(suite, combined)
        for seed, (a, c) in enumerate(zip(runs_alone, runs_combined)):
            solved_a = {json.dumps(t["task"], sort_keys=True) for t in a if t["solved"]}
            solved_c = {json.dumps(t["task"], sort_keys=True) for t in c if t["solved"]}
            bars.append((f"{label}, seed {seed}", len(solved_c - solved_a), len(solved_a - solved_c), color))
    if not bars:
        return
    fig, ax = plt.subplots(figsize=(COLUMN, 0.25 * len(bars) + 1.0), layout="constrained")
    y = np.arange(len(bars))
    ax.barh(y, [b[1] for b in bars], color=[b[3] for b in bars], label="solved only with tie-breaks")
    ax.barh(y, [-b[2] for b in bars], color=GRAY, label="solved only without")
    ax.axvline(0, color="k", lw=0.8)
    reach = max(max(b[1], b[2]) for b in bars) + 1
    ax.set(yticks=y, yticklabels=[b[0] for b in bars], xlabel="Tasks lost (left), gained (right)", xlim=(-reach, reach))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True, symmetric=True))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.legend(fontsize="x-small", ncols=2, loc="outside lower center", frameon=False)
    save(fig, f"tiebreak_tasks_{suite}")


def draw_stacks(ax, stacks, x0: float, home: set, changed: set, moved: str | None) -> float:
    """Blocksworld stacks as unit squares from x0, bottom to top; returns the x after the last stack. Blocks in their
    goal position are blue; blocks whose labels or edges a move changed have a thick black edge; the moved block is
    orange."""
    for stack in stacks:
        for height, block in enumerate(stack):
            face = ORANGE if block == moved else (BLUE if block in home else "white")
            ax.add_patch(plt.Rectangle((x0, height), 0.9, 0.9, facecolor=face, edgecolor="black",
                                       linewidth=2.0 if block in changed else 0.6))
            ax.text(x0 + 0.45, height + 0.45, block, ha="center", va="center", fontsize="small",
                    color="white" if face in (BLUE, ORANGE) else "black")
        x0 += 1.2
    return x0


def local_key() -> None:
    """One real move from the Blocksworld train trees, before and after, with the blocks its local key describes and the
    counts the memory holds at the finest local level it matches. Picks, among moves that cover a block already in its
    goal position, the one whose lookup is a dead-end skeleton with the most evidence."""
    from astsearch.conditions import CONDITIONS, build_ast_memory
    from astsearch.envs import make_env
    from astsearch.envs.blocksworld import in_place, support
    from astsearch.lifting.lifter import changed_vertices
    from astsearch.runner import load_traces

    run = Run("blocksworld")
    path = run.traces / "blocksworld_train_cold_s0.jsonl"
    if not path.exists():
        return
    trees = load_traces([path])
    memory = build_ast_memory(CONDITIONS["ast_local_propose"], "blocksworld", trees, run)
    lifter = memory.lifter
    best = None
    for t in trees:
        env, by_id = make_env(t["task"]), {n["id"]: n for n in t["nodes"]}
        for n in t["nodes"]:
            if n["terminal"] or n["parent"] is None or not (n["success_below"] or n["verified_dead"]):
                continue
            parent, state = env.parse_state(by_id[n["parent"]]["state"]), env.parse_state(n["state"])
            block, _, dest = n["action"].removeprefix("move ").partition(" onto ")
            placed = in_place(parent.stacks, env.goal_below)
            if dest == "table" or not placed[dest] or env.goal_below[block] == dest:
                continue        # keep moves that cover a block already in its goal position
            hit = memory.lookup(state, env, parent=parent)
            if hit is not None and hit.dead and hit.level in ("loc1", "loc2") and (best is None or hit.neg > best[0].neg):
                best = (hit, env, parent, state, block, dest)
    if best is None:
        return
    hit, env, parent, state, block, dest = best
    before = lifter._graph_compact(parent, env, env.exact_key(parent))
    after = lifter._graph_compact(state, env, env.exact_key(state))
    changed = {after.ids[i].strip("'") for i in changed_vertices(before, after)}
    key = lifter.key(state, env, hit.level, parent)
    assert memory.stats[key] == [0, hit.neg] and block in changed, "figure out of date"

    def shown(stacks):     # the stacks the move or the changed blocks touch
        return [s for s in stacks if set(s) & (changed | {block, dest})]

    def moves(n: int) -> str:
        return f"{n} move{'s' * (n != 1)} left"

    height = 1 + max(len(x) for s in (parent, state) for x in shown(s.stacks))
    width = 1.2 * max(len(shown(s.stacks)) for s in (parent, state))
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.2), layout="constrained")
    titles = (f"before\n{moves(parent.moves_left)}", f"after: {block} onto {dest}\n{hit.neg} dead ends, 0 successes")
    for ax, s, title in zip(axes, (parent, state), titles):
        home = {b for b, ok in in_place(s.stacks, support(env.goal_stacks)).items() if ok}
        draw_stacks(ax, shown(s.stacks), 0.0, home, changed if s is state else set(), block)
        ax.set(xlim=(-0.3, max(width, 3.0)), ylim=(-0.2, height), aspect="equal")
        ax.set_title(title, fontsize="small")
        ax.axis("off")
    save(fig, "local_key")


def main():
    diagrams.main()
    local_key()
    for suite in ("blocksworld_heldout", "game24", "game24_tot", "countdown", "countdown_large"):
        anytime(suite)
    tokens("blocksworld_heldout")
    dead_ends("blocksworld_heldout")
    tiebreak_tasks("blocksworld_heldout")
    coverage()
    learning_curve()


if __name__ == "__main__":
    main()
