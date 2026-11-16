"""Experiment 3: the standard Game of 24 test split (Tree of Thoughts puzzles 901-1000), run after exp1.

Published results use this split. Any puzzle in it is removed from the memory, so nothing is tested on
tasks it was built from.

Usage:  python -m experiments.exp3_game24_tot [--conditions cold ast_propose] [--seeds 0 1] [--run main]
"""
import urllib.request

from astsearch.envs.arithmetic import tot_tasks
from astsearch.experiment import experiment_parser, load_split, load_traces, open_run, run_grid, without_tasks
from astsearch.paths import DATA

TOT_CSV_URL = "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/master/src/tot/data/24/24.csv"
CONDITIONS = ["cold", "ast", "ast_propose", "heur_prior", "heur_propose"]


def make_pool() -> list[dict]:
    path = DATA / "tot_24.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOT_CSV_URL, path)
    return tot_tasks(path.read_text(encoding="utf-8"))


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    args = parser.parse_args()
    llm, run = open_run(args)

    _, test = load_split("game24_tot", make_pool, n_train=0)
    memory = without_tasks(load_traces([run.traces / "game24_train_cold_s0.jsonl"]), test)
    run_grid("game24_tot_test", test, args.conditions, llm, run, args.seeds, default_memory=memory, workers=args.workers)
    print(f"tokens this process: {llm.usage.total_tokens}, total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
