"""What the Blocksworld memory learned: the depth-1 local keys with the most evidence. No API calls; make_figures.py
also runs it.

    python paper_11768/scripts/learned_keys.py

Builds the memory with hand-written rules from the Blocksworld train trees. Among loc1 keys with at least MIN_LABELS
labels, it picks the dead-end keys (no successes) with the most dead ends and the success keys with the highest share
of successes (ties: more labels), prints one move from the train trees for each, and draws the top key of each kind
before and after its move (figures/learned_keys.pdf).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from make_figures import COLUMN, draw_stacks, save  # noqa: E402  (next to this script)
from astsearch.conditions import CONDITIONS, build_ast_memory  # noqa: E402
from astsearch.envs import make_env  # noqa: E402
from astsearch.envs.blocksworld import in_place, support  # noqa: E402
from astsearch.lifting.lifter import changed_vertices  # noqa: E402
from astsearch.paths import Run  # noqa: E402
from experiments.suites import SUITES, memory_trees  # noqa: E402

MIN_LABELS = 10     # the memory holds about 1,500 labelled moves; only 6 depth-1 keys reach 20 labels
PER_KIND = 3


def top_keys(stats: dict) -> list[tuple[str, str]]:
    """(kind, key) for the top dead-end keys, then the top success keys, at level loc1."""
    counted = {k: v for k, v in stats.items() if k.startswith("loc1|") and sum(v) >= MIN_LABELS}
    dead = sorted((k for k, (pos, _) in counted.items() if pos == 0), key=lambda k: -counted[k][1])
    success = sorted((k for k, (pos, _) in counted.items() if pos > 0),
                     key=lambda k: (-counted[k][0] / sum(counted[k]), -sum(counted[k])))
    return [("dead end", k) for k in dead[:PER_KIND]] + [("success", k) for k in success[:PER_KIND]]


def examples(trees: list[dict], lifter, wanted: set[str]) -> dict:
    """key -> (env, parent state, state, action) for the first labelled train node with that key."""
    found = {}
    for t in trees:
        env, by_id = make_env(t["task"]), {n["id"]: n for n in t["nodes"]}
        for n in t["nodes"]:
            if n["terminal"] or n["parent"] is None or not (n["success_below"] or n["verified_dead"]):
                continue
            parent, state = env.parse_state(by_id[n["parent"]]["state"]), env.parse_state(n["state"])
            key = lifter.key(state, env, "loc1", parent)
            if key in wanted and key not in found:
                found[key] = (env, parent, state, n["action"])
                if len(found) == len(wanted):
                    return found
    return found


def moves_left(n: int) -> str:
    return f"{n} move{'s' * (n != 1)} left"


def draw(rows: list, memory) -> None:
    """One row per key: the stacks the move touches, before and after, drawn as in Figure 2 (make_figures.local_key),
    except that after the move the moved block takes its status colour, so that a block put in place shows blue."""
    fig = plt.figure(figsize=(COLUMN, 3.2), layout="constrained")
    for sub, (key, (env, parent, state, action)) in zip(fig.subfigures(len(rows), 1), rows):
        pos, neg = memory.stats[key]
        block, _, dest = action.removeprefix("move ").partition(" onto ")
        before = memory.lifter._graph_compact(parent, env, env.exact_key(parent))
        after = memory.lifter._graph_compact(state, env, env.exact_key(state))
        changed = {after.ids[i].strip("'") for i in changed_vertices(before, after)}

        def shown(stacks):     # the stacks the move or the changed blocks touch
            return [s for s in stacks if set(s) & (changed | {block, dest})]

        height = 1 + max(len(x) for s in (parent, state) for x in shown(s.stacks))
        width = 1.2 * max(len(shown(s.stacks)) for s in (parent, state))
        sub.suptitle(f"{action}, {moves_left(parent.moves_left)}: {pos} successes, {neg} dead ends", fontsize="small")
        for ax, s, title in zip(sub.subplots(1, 2), (parent, state), ("before", "after")):
            home = {b for b, ok in in_place(s.stacks, support(env.goal_stacks)).items() if ok}
            draw_stacks(ax, shown(s.stacks), 0.0, home, changed if s is state else set(), block if s is parent else None)
            ax.set(xlim=(-0.3, max(width, 3.0)), ylim=(-0.2, height), aspect="equal")
            ax.set_title(title, fontsize="x-small")
            ax.axis("off")
    save(fig, "learned_keys")


def main():
    run = Run("blocksworld")
    if not (run.traces / "blocksworld_train_cold_s0.jsonl").exists():
        return
    test = SUITES["blocksworld_heldout"].split()[1]
    trees = memory_trees("blocksworld", test, None, run, 1)      # stored train trees: no LLM calls
    memory = build_ast_memory(CONDITIONS["ast_local_propose"], "blocksworld", trees, run)
    keys = top_keys(memory.stats)
    found = examples(trees, memory.lifter, {k for _, k in keys})
    for kind, key in keys:
        env, parent, state, action = found[key]
        print(f"{kind}: {action}, {moves_left(parent.moves_left)}, successes/dead ends {memory.stats[key]}")
    top = [next(key for k, key in keys if k == kind) for kind in ("dead end", "success")]
    draw([(key, found[key]) for key in top], memory)


if __name__ == "__main__":
    main()
