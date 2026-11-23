"""Have an LLM write a domain's lifting rules from a suite's train trees. A few LLM calls, once per domain.

    python -m experiments.synthesize_rules --suite game24
    python -m experiments.synthesize_rules --suite blocksworld --drafts 3 --score-level loc1 --suffix _loc
    python -m experiments.synthesize_rules --suite blocksworld --drafts 3 --score-level loc1 --suffix _loc_seed1 --seed 1

Writes results/runs/<run>/rules/<domain><suffix>.json: `ast_llm*` conditions read <domain>.json, rules selected on
whole-state keys, and `ast_llm_local*` / `ast_llm_loc1*` read <domain>_loc.json, rules selected on local keys.
`ast_llm_loc1_propose_seed<k>` reads <domain>_loc_seed<k>.json, the same synthesis with --seed k.
"""
import argparse

from astsearch.lifting.synthesis import SynthesisConfig, synthesize_rules
from astsearch.envs import make_env
from astsearch.paths import Run
from astsearch.runner import llm_arguments, open_run

from experiments.suites import SUITES, train_trees


def main():
    parser = llm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--suite", required=True, choices=[name for name, s in SUITES.items() if s.n_train])
    parser.add_argument("--drafts", type=int, default=1, help="independent LLM drafts; the best rule set wins")
    parser.add_argument("--score-level", default="wl1", help='key level rules are scored with: "loc1" suits large states')
    parser.add_argument("--suffix", default="", help='written to rules/<domain><suffix>.json; "_loc" is what llm_loc reads')
    parser.add_argument("--seed", type=int, default=0,
                        help="synthesis seed: the LLM's drafts, the fit/selection/test split and the sampled states")
    parser.add_argument("--workers", type=int, default=32, help="for the train trees, if they are not made yet")
    parser.add_argument("--run", help="results/runs/<run>, by default the suite's")
    args = parser.parse_args()

    suite = SUITES[args.suite]
    run = Run(args.run or suite.run)
    llm = open_run(run, args.model, suite.config, args.offline, args.spend_cap)
    traces = train_trees(suite.name, llm, run, args.workers)
    path = run.rules / f"{make_env(traces[0]['task']).domain}{args.suffix}.json"
    if path.exists():
        raise SystemExit(f"{path} exists, and `ast_llm*` traces in this run depend on it. Use a new --run.")
    rules = synthesize_rules(llm, traces, SynthesisConfig(drafts=args.drafts, score_level=args.score_level,
                                                          seed=args.seed))
    rules.save(path)
    for name, outcome in rules.report.items():
        print(f"{name}: {outcome}")
    print(f"AUC {rules.selection_auc:.3f} on the selection split, {rules.heldout_auc:.3f} held out, "
          f"{len(rules.selected)} rules -> {path}")
    print(f"total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
