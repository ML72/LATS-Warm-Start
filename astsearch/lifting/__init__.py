"""State abstraction. `load_rules` is the one switch between hand-written and LLM-written rules."""
from ..paths import Run
from .handwritten import HANDWRITTEN
from .lifter import LEVELS, Lifter, WLLifter
from .rules import RuleSet
from .synthesis import SynthesizedRules


def load_rules(kind: str, domain: str, run: Run = Run()) -> RuleSet:
    if kind == "handwritten":
        return HANDWRITTEN[domain]
    if kind == "llm":
        path = run.rules / f"{domain}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `python -m experiments.synthesize_rules` first")
        return SynthesizedRules.load(path).rule_set()
    raise ValueError(f"unknown rule kind: {kind}")
