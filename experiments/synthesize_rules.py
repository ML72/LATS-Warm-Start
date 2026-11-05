"""Have an LLM write a domain's lifting rules from past search trees. Costs a few LLM calls, once per domain.

Writes results/rules/{domain}.json, which the `ast_llm*` conditions then load.

Usage:  python -m experiments.synthesize_rules [--traces results/traces/game24_train_cold_s0.jsonl] [--drafts 3]
"""
from pathlib import Path

from astsearch.envs import make_env
from astsearch.experiment import experiment_parser, load_traces
from astsearch.lifting.synthesis import SynthesisConfig, synthesize_rules
from astsearch.llm import LLMClient
from astsearch.paths import RULES, TRACES


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", default=[TRACES / "game24_train_cold_s0.jsonl"])
    parser.add_argument("--drafts", type=int, default=1)
    args = parser.parse_args()

    traces = load_traces(args.traces)
    llm = LLMClient(model=args.model, offline=args.offline)
    rules = synthesize_rules(llm, traces, SynthesisConfig(drafts=args.drafts))

    path = RULES / f"{make_env(traces[0]['task']).domain}.json"
    rules.save(path)
    for name, outcome in rules.report.items():
        print(f"{name}: {outcome}")
    print(f"held-out AUC {rules.heldout_auc:.3f} with {len(rules.selected)} rules -> {path}")
    print(f"total spend ${llm.spent_usd():.3f}")


if __name__ == "__main__":
    main()
