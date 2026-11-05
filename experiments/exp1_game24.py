"""Experiment 1: in-domain cross-task transfer on hard Game of 24.

Cold LATS on train tasks gives the traces behind every memory, then each condition runs on disjoint
test tasks. Finished trace files are skipped and LLM calls are cached, so reruns are free.

Usage:  python -m experiments.exp1_game24 [--conditions ast_llm ast_llm_propose]
"""
import random

from astsearch.envs.arithmetic import make_game24_tasks
from astsearch.experiment import experiment_parser, load_split, load_traces, run_condition
from astsearch.llm import LLMClient
from astsearch.paths import TRACES

N_TRAIN, N_TEST = 150, 100
SEEDS = [0, 1]
CONDITIONS = ["cold", "rag", "ast", "ast_exact", "ast_posonly", "ast_wl0", "ast_propose", "cold_random2"]


def make_pool() -> list[dict]:
    pool = make_game24_tasks(N_TRAIN + N_TEST, seed=0, max_solutions=8)
    random.Random(1).shuffle(pool)
    return pool


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    args = parser.parse_args()
    llm = LLMClient(model=args.model, offline=args.offline)

    train, test = load_split("game24", make_pool, N_TRAIN)
    train_path = TRACES / "game24_train_cold_s0.jsonl"
    if not train_path.exists():
        run_condition("cold", train, train_path, llm, seed=0, workers=args.workers)
    memory = load_traces([train_path])

    for seed in SEEDS:
        for condition in args.conditions:
            out = TRACES / f"game24_test_{condition}_s{seed}.jsonl"
            if not out.exists():
                run_condition(condition, test, out, llm, memory, seed, args.workers)
    print(f"tokens this process: {llm.usage.total_tokens}, total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
