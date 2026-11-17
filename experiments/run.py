"""Run conditions on a suite's test tasks.

    python -m experiments.run --suite blocksworld --conditions cold ast_local_propose ast_local_propose:more --seeds 0 1

A condition may name the memory source it is built from: on countdown, `ast_propose:game24` counts Game-of-24 train
trees, and its trace file says so (`countdown_test_ast_propose_from_game24_s0.jsonl`). Without a source, a condition
uses its suite's own. Train trees are made on first use. Finished trace files are skipped and LLM replies are cached,
so reruns are free. Conditions are listed in astsearch/conditions.py, suites in experiments/suites.py.
"""
import argparse

from astsearch.conditions import CONDITIONS
from astsearch.paths import Run
from astsearch.runner import llm_arguments, open_run, run_condition

from experiments.suites import SUITES, memory_trees


def main():
    parser = llm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--suite", required=True, choices=SUITES)
    parser.add_argument("--conditions", nargs="+", required=True, help="condition[:memory source]")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--run", help="results/runs/<run>, by default the suite's; a new model needs a new run")
    args = parser.parse_args()

    suite = SUITES[args.suite]
    run = Run(args.run or suite.run)
    for spec in args.conditions:
        if spec.partition(":")[0] not in CONDITIONS:
            parser.error(f"unknown condition {spec!r}")
    llm = open_run(run, args.model, suite.config, args.offline, args.spend_cap)
    _, test = suite.split()
    for seed in args.seeds:
        for spec in args.conditions:
            name, _, source = spec.partition(":")
            out = run.traces / f"{suite.name}_test_{name}{f'_from_{source}' if source else ''}_s{seed}.jsonl"
            if out.exists():
                continue
            condition = CONDITIONS[name]
            trees = None
            if condition.memory in ("ast", "rag") or condition.tiebreak:
                if not (source or suite.memory):
                    raise SystemExit(f"{name} needs a memory source on {suite.name}: write {name}:<source>")
                trees = memory_trees(source or suite.memory, test, llm, run, args.workers)
            run_condition(name, test, out, llm, run, trees, seed, args.workers, suite.config)
    print(f"tokens this process: {llm.usage.total_tokens}, total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
