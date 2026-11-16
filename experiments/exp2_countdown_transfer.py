"""Experiment 2: cross-environment transfer from Game of 24 to Countdown (run after exp1).

Countdown here: 4 numbers in 1..13, a random target in 25..99, non-negative integer intermediates.
Memory from Game-of-24 traces is queried through the target-relative lifting.

Usage:  python -m experiments.exp2_countdown_transfer [--runs cold ast:game24] [--seeds 0 1] [--run main]
"""
import random

from astsearch.envs.arithmetic import make_countdown_tasks
from astsearch.experiment import experiment_parser, load_split, load_traces, open_run, run_condition, run_grid

N_TRAIN, N_TEST = 100, 100
RUNS = ["cold", "ast:game24", "ast_exact:game24", "rag:game24", "ast:countdown", "ast_propose:game24", "cold_random2"]


def make_pool() -> list[dict]:
    pool = make_countdown_tasks(N_TRAIN + N_TEST, seed=0, n_numbers=4, target_range=(25, 99), max_solutions=8)
    random.Random(1).shuffle(pool)
    return pool


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--runs", nargs="+", default=RUNS, help="condition[:memory source]")
    args = parser.parse_args()
    llm, run = open_run(args)

    train, test = load_split("countdown", make_pool, N_TRAIN)
    memories = {"game24": load_traces([run.traces / "game24_train_cold_s0.jsonl"])}
    countdown_train = run.traces / "countdown_train_cold_s0.jsonl"
    if any(spec.endswith(":countdown") for spec in args.runs):
        if not countdown_train.exists():
            run_condition("cold", train, countdown_train, llm, seed=0, workers=args.workers, run=run)
        memories["countdown"] = load_traces([countdown_train])
    run_grid("countdown_test", test, args.runs, llm, run, args.seeds, memories, workers=args.workers)
    print(f"tokens this process: {llm.usage.total_tokens}, total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
