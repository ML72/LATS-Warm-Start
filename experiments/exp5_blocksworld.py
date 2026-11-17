"""Experiment 5: scaled-up Blocksworld. 24-26 blocks in about ten stacks, so a state has about 100 legal moves.
Every task needs a detour (a block set aside to break a deadlock), so greedily placing blocks is not enough, and the
move limit is the optimal plan length, so every other move is a dead end.

Cold LATS on train tasks gives the traces behind every memory and behind the LLM-written rules (synthesize_rules
--domain blocksworld); each condition then runs on disjoint test tasks. Finished trace files are skipped and LLM
calls are cached, so reruns are free. `--extra-train N` adds N more train tasks (another seed, never a test task) and
a memory source "more" built from all train traces: `--conditions ast_local_propose:more`.

Usage:  python -m experiments.exp5_blocksworld --run blocksworld [--conditions cold ast_propose] [--seeds 0]
"""
import json

from astsearch.envs.blocksworld import make_blocksworld_tasks
from astsearch.experiment import experiment_parser, load_split, load_traces, open_run, run_condition, run_grid, write_atomic
from astsearch.metrics import task_id
from astsearch.paths import RESULTS
from astsearch.search.lats import LATSConfig

N_TRAIN, N_TEST = 300, 100
CONDITIONS = ["cold", "ast_propose", "heur_propose", "ast_llm_propose"]
# States are long: at 300 tokens per state, a third of value calls were cut off before their verdicts.
CONFIG = LATSConfig(value_tokens_per_state=600)
# results/blocksworld_v0 is a pilot without the detour filter: 92% of its tasks needed none, and a goal-count rule
# solved 99% of them, so it could not tell a learned memory from that rule.
GENERATOR = dict(n_blocks=(24, 26), n_stacks=(12, 16), walk=(10, 18), optimal=(5, 9), slack=0, min_detours=1)


def make_pool() -> list[dict]:
    return make_blocksworld_tasks(N_TRAIN + N_TEST, seed=0, **GENERATOR)


def extra_train(n: int, exclude: list[dict]) -> list[dict]:
    """n more train tasks from another seed, none of them in `exclude`; stored so that reruns use the same ones."""
    path = RESULTS / "tasks_blocksworld_extra.json"
    if not path.exists():
        taken = {task_id(t) for t in exclude}
        pool = [t for t in make_blocksworld_tasks(n + len(exclude), seed=1, **GENERATOR) if task_id(t) not in taken]
        write_atomic(path, json.dumps(pool[:n], indent=1))
    tasks = json.loads(path.read_text())
    if len(tasks) != n:
        raise SystemExit(f"{path} holds {len(tasks)} tasks, not {n}")
    return tasks


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS, help="condition[:memory source]")
    parser.add_argument("--extra-train", type=int, default=0, help="more train tasks, for the memory source 'more'")
    args = parser.parse_args()
    llm, run = open_run(args, CONFIG)

    train, test = load_split("blocksworld", make_pool, N_TRAIN)
    train_path = run.traces / "blocksworld_train_cold_s0.jsonl"
    if not train_path.exists():
        run_condition("cold", train, train_path, llm, seed=0, workers=args.workers, lats_config=CONFIG, run=run)
    memories = {}
    if args.extra_train:
        extra_path = run.traces / "blocksworld_train_extra_cold_s0.jsonl"
        if not extra_path.exists():
            run_condition("cold", extra_train(args.extra_train, train + test), extra_path, llm, seed=0, workers=args.workers,
                          lats_config=CONFIG, run=run)
        memories["more"] = load_traces([train_path, extra_path])
    run_grid("blocksworld_test", test, args.conditions, llm, run, args.seeds, memories, load_traces([train_path]),
             workers=args.workers, config=CONFIG)
    print(f"tokens this process: {llm.usage.total_tokens}, total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
