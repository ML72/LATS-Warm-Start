"""Experiment 2: cross-environment transfer from Game of 24 to Countdown (run after exp1).

Countdown here: 4 numbers in 1..13, a random target in 25..99, non-negative integer intermediates.
Memory from Game-of-24 traces is queried through the target-relative lifting.

Usage:  python -m experiments.exp2_countdown_transfer [--runs ast_llm:game24 ast_llm_propose:game24]
"""
import random

from astsearch.envs.arithmetic import make_countdown_tasks
from astsearch.experiment import experiment_parser, load_split, load_traces, run_condition
from astsearch.llm import LLMClient
from astsearch.paths import TRACES

N_TRAIN, N_TEST = 100, 100
SEEDS = [0, 1]
RUNS = ["cold", "ast:game24", "ast_exact:game24", "rag:game24", "ast:countdown", "ast_propose:game24", "cold_random2"]


def make_pool() -> list[dict]:
    pool = make_countdown_tasks(N_TRAIN + N_TEST, seed=0, n_numbers=4, target_range=(25, 99), max_solutions=8)
    random.Random(1).shuffle(pool)
    return pool


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--runs", nargs="+", default=RUNS, help="condition[:memory source]")
    args = parser.parse_args()
    llm = LLMClient(model=args.model, offline=args.offline)

    train, test = load_split("countdown", make_pool, N_TRAIN)
    countdown_train = TRACES / "countdown_train_cold_s0.jsonl"
    if not countdown_train.exists():
        run_condition("cold", train, countdown_train, llm, seed=0, workers=args.workers)
    memories = {"game24": load_traces([TRACES / "game24_train_cold_s0.jsonl"]),
                "countdown": load_traces([countdown_train])}

    for seed in SEEDS:
        for run in args.runs:
            condition, _, source = run.partition(":")
            suffix = f"_from_{source}" if source else ""
            out = TRACES / f"countdown_test_{condition}{suffix}_s{seed}.jsonl"
            if not out.exists():
                run_condition(condition, test, out, llm, memories.get(source), seed, args.workers)
    print(f"tokens this process: {llm.usage.total_tokens}, total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
