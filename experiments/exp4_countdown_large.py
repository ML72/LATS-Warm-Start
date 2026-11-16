"""Experiment 4: harder Countdown with 5-6 numbers and targets in 100..999 (run after exp1).

Keys include how many numbers are left, so memory from 4-number Game of 24 can only match once a
search is down to four numbers. That makes this a test of how far the abstraction reaches.

Usage:  python -m experiments.exp4_countdown_large [--runs cold ast:game24] [--seeds 0 1] [--run main]
"""
from astsearch.envs.arithmetic import make_large_countdown_tasks
from astsearch.experiment import experiment_parser, load_split, load_traces, open_run, run_grid

N_TEST = 100
RUNS = ["cold", "ast:game24", "ast_propose:game24", "heur_prior", "heur_propose"]


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--runs", nargs="+", default=RUNS, help="condition[:memory source]")
    args = parser.parse_args()
    llm, run = open_run(args)

    _, test = load_split("countdown_large", lambda: make_large_countdown_tasks(N_TEST, seed=0), n_train=0)
    memories = {"game24": load_traces([run.traces / "game24_train_cold_s0.jsonl"])}
    run_grid("countdown_large_test", test, args.runs, llm, run, args.seeds, memories, workers=args.workers)
    print(f"tokens this process: {llm.usage.total_tokens}, total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
