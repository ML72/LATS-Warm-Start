"""Have an LLM write and evolve a domain's search heuristic: the AutoHD baseline. About 30 LLM calls, once per domain.

    python -m experiments.synthesize_heuristic --suite blocksworld

Validation tasks come from the suite's train tasks, never its test tasks. Writes
results/runs/<run>/heuristics/<domain>.json, which the `autohd*` conditions then load.
"""
import argparse

from astsearch.baselines.autohd import AutoHDConfig, synthesize_heuristic
from astsearch.envs import make_env
from astsearch.paths import Run
from astsearch.runner import llm_arguments, open_run

from experiments.suites import SUITES


def main():
    parser = llm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--suite", required=True, choices=[name for name, s in SUITES.items() if s.n_train])
    parser.add_argument("--generations", type=int, default=AutoHDConfig.generations)
    parser.add_argument("--run", help="results/runs/<run>, by default the suite's")
    args = parser.parse_args()

    suite = SUITES[args.suite]
    run = Run(args.run or suite.run)
    llm = open_run(run, args.model, suite.config, args.offline, args.spend_cap)
    train, _ = suite.split()
    path = run.heuristics / f"{make_env(train[0]).domain}.json"
    if path.exists():
        raise SystemExit(f"{path} exists, and `autohd*` traces in this run depend on it. Use a new --run.")
    result = synthesize_heuristic(llm, train, AutoHDConfig(generations=args.generations))
    result.save(path)
    best = next(c for c in result.candidates if c["name"] == result.best)
    print(f"best: {result.best}, solved {best['solved']}/{result.validation_tasks} validation tasks in "
          f"{best['expansions']:.1f} expansions on average -> {path}")
    print(f"total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
