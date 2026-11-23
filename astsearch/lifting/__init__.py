"""State abstraction. `load_rules` is the one switch between hand-written and LLM-written rules."""
from ..paths import Run
from .handwritten import HANDWRITTEN
from .lifter import LEVELS, LOCAL_LEVELS, WLLifter
from .rules import RuleSet
from .synthesis import SynthesizedRules


def load_rules(kind: str, domain: str, run: Run | None = None) -> RuleSet:
    """"handwritten" rules come with the code. "llm<suffix>" reads {domain}<suffix>.json from the run's rules: "llm"
    is scored on whole-state keys, "llm_loc" on local keys, and "llm_loc_seed1" is "llm_loc" from synthesis seed 1."""
    if kind == "handwritten":
        return HANDWRITTEN[domain]
    if kind.startswith("llm"):
        if run is None:
            raise ValueError("LLM-written rules belong to a run folder; pass the run")
        path = run.rules / f"{domain}{kind[3:]}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `python -m experiments.synthesize_rules` first")
        return SynthesizedRules.load(path).rule_set()
    raise ValueError(f"unknown rule kind: {kind}")
