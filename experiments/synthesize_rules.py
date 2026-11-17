"""Have an LLM write a domain's lifting rules from past search trees. Costs a few LLM calls, once per domain.

Writes results/{run}/rules/{domain}.json, which the `ast_llm*` conditions of that run then load.

Usage:  python -m experiments.synthesize_rules [--traces PATH ...] [--drafts 3] [--run main]
"""
from pathlib import Path

from astsearch.envs import make_env
from astsearch.experiment import experiment_parser, load_traces, open_run, stored_config
from astsearch.paths import Run
from astsearch.lifting.synthesis import SynthesisConfig, synthesize_rules


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--traces", type=Path, nargs="+")
    parser.add_argument("--drafts", type=int, default=1)
    parser.add_argument("--score-level", default="wl1", help='key level rules are scored with: "loc1" suits large states')
    parser.add_argument("--suffix", default="", help='written to rules/{domain}{suffix}.json; "_loc" is what llm_loc reads')
    args = parser.parse_args()
    llm, run = open_run(args, stored_config(Run(args.run)))     # rule writing runs no search, so it adopts the run's config

    traces = load_traces(args.traces or [run.traces / "game24_train_cold_s0.jsonl"])
    path = run.rules / f"{make_env(traces[0]['task']).domain}{args.suffix}.json"
    if path.exists():
        raise SystemExit(f"{path} exists, and `ast_llm*` traces in this run depend on it. Use a new --run.")
    rules = synthesize_rules(llm, traces, SynthesisConfig(drafts=args.drafts, score_level=args.score_level))
    rules.save(path)
    for name, outcome in rules.report.items():
        print(f"{name}: {outcome}")
    print(f"AUC {rules.selection_auc:.3f} on the selection split, {rules.heldout_auc:.3f} held out, "
          f"{len(rules.selected)} rules -> {path}")
    print(f"total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
