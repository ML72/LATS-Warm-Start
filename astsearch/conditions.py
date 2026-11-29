"""The registry of experimental conditions, and how each one's warm start and proposers are built.

A condition fixes what scores states during search (an AST memory, a heuristic, a heuristic whose ties a memory breaks,
or nothing), how a memory is built (lifting rules, key chain, thresholds), which proposers add actions to the LLM's,
and which search runs. A new baseline or ablation is one more line in CONDITIONS.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .baselines.autohd import LLMHeuristic, SynthesizedHeuristic
from .baselines.fixed_rules import FIXED_RULES
from .lifting import LEVELS, LOCAL_LEVELS, WLLifter, load_rules
from .lifting.handwritten import LOOKAHEAD
from .memory.ast_memory import ASTConfig, ASTMemory
from .memory.tiebreak import TieBreak
from .metrics import task_id
from .paths import Run
from .search.proposers import MemoryProposer, RandomProposer


@dataclass(frozen=True)
class Condition:
    memory: str | None = None           # None | "ast" | "fixed" | "fixed_ready" | "autohd" | "rag"
    rules: str = "handwritten"          # lifting rules of an AST memory: "handwritten", or "llm<suffix>" for the LLM's
                                        # rules in rules/<domain><suffix>.json ("llm", "llm_loc", "llm_loc_seed1", ...)
    levels: tuple[str, ...] = LEVELS    # its key chain, fine -> coarse
    drop_rules: tuple[str, ...] = ()    # rules removed for an ablation; "lookahead" names the domain's lookahead rules
    use_negative: bool = True           # False: drop dead-end statistics
    min_count: int = 3                  # labels a key needs to count as matched
    min_support: float = 0.0            # ... and at least this many per distinct source task (0: off)
    tiebreak: bool = False              # with a heuristic: an AST memory breaks its ties (memory/tiebreak.py)
    prior: bool = True                  # False: the memory proposes but stays out of PUCT
    proposers: tuple[tuple[str, int], ...] = ()     # ("memory" | "random", actions added per expansion)
    search: str = "lats"                # "lats" | "best_first" (AutoHD's search: no LLM values)
    k: int | None = None                # LLM proposals per expansion, if not the suite's
    labels: str = "tree"                # "tree" | "oracle": what an AST memory counts (oracle: an upper bound)


PROPOSE = (("memory", 2),)
LOCAL_LLM = LOCAL_LEVELS[:-1]   # LLM-written rules define no roles, so loc0 would be one key for every move

CONDITIONS = {
    # Baselines
    "cold": Condition(),                                        # LATS
    "cold_random2": Condition(proposers=(("random", 2),)),      # as many extra proposals as the memory adds, at random
    "cold_k7": Condition(k=7),                                  # as many LLM proposals as LATS and the memory make together
    "rag": Condition(memory="rag"),                             # trajectory RAG
    # AST memory with whole-state keys, exact -> wl2 -> wl1 -> wl0; prior and two proposals per expansion
    "ast_propose": Condition(memory="ast", proposers=PROPOSE),
    "ast_llm_propose": Condition(memory="ast", rules="llm", proposers=PROPOSE),
    # AST memory with local keys, exact -> loc2 -> loc1 -> loc0: a move in its context, for states too large to recur
    "ast_local": Condition(memory="ast", levels=LOCAL_LEVELS),                  # prior only
    "ast_local_propose": Condition(memory="ast", levels=LOCAL_LEVELS, proposers=PROPOSE),
    "ast_llm_local_propose": Condition(memory="ast", rules="llm_loc", levels=LOCAL_LEVELS, proposers=PROPOSE),
    "ast_llm_loc1_propose": Condition(memory="ast", rules="llm_loc", levels=LOCAL_LLM, proposers=PROPOSE),
    # ... with rules from synthesis seeds 1 and 2 (rules/<domain>_loc_seed<k>.json), for robustness to the draw
    "ast_llm_loc1_propose_seed1": Condition(memory="ast", rules="llm_loc_seed1", levels=LOCAL_LLM, proposers=PROPOSE),
    "ast_llm_loc1_propose_seed2": Condition(memory="ast", rules="llm_loc_seed2", levels=LOCAL_LLM, proposers=PROPOSE),
    "ast_local_propose_only": Condition(memory="ast", levels=LOCAL_LEVELS, prior=False, proposers=PROPOSE),
    "ast_local_posonly_propose": Condition(memory="ast", levels=LOCAL_LEVELS, use_negative=False, proposers=PROPOSE),
    "ast_local_nolook_propose": Condition(memory="ast", levels=LOCAL_LEVELS, drop_rules=("lookahead",), proposers=PROPOSE),
    "ast_exact_propose": Condition(memory="ast", levels=("exact",), proposers=PROPOSE),     # no abstraction at all
    "ast_local_propose_oracle": Condition(memory="ast", levels=LOCAL_LEVELS, proposers=PROPOSE, labels="oracle"),
    # ... with a label threshold that grows with the memory: 1% of source tasks (3 at 300 tasks, 6 at 600)
    "ast_local_propose_support": Condition(memory="ast", levels=LOCAL_LEVELS, proposers=PROPOSE, min_support=0.01),
    "ast_llm_loc1_propose_support": Condition(memory="ast", rules="llm_loc", levels=LOCAL_LLM, proposers=PROPOSE,
                                              min_support=0.01),
    # Fixed rules on the memory's features, no traces (baselines/fixed_rules.py)
    "heur_propose": Condition(memory="fixed", proposers=PROPOSE),
    "heur_ready_propose": Condition(memory="fixed_ready", proposers=PROPOSE),
    # AutoHD: an LLM-written heuristic, evolved on train tasks (baselines/autohd.py)
    "autohd": Condition(memory="autohd", search="best_first"),     # as published: best-first over the LLM's proposals
    "autohd_propose": Condition(memory="autohd", proposers=PROPOSE),   # in LATS, as the fixed rules are
    # A heuristic whose ties the memory breaks
    "autohd_ast_local": Condition(memory="autohd", tiebreak=True, levels=LOCAL_LEVELS, search="best_first"),
    "autohd_ast_local_propose": Condition(memory="autohd", tiebreak=True, levels=LOCAL_LEVELS, proposers=PROPOSE),
    "autohd_ast_llm_loc1_propose": Condition(memory="autohd", tiebreak=True, rules="llm_loc", levels=LOCAL_LLM,
                                             proposers=PROPOSE),
    "heur_ast_local_propose": Condition(memory="fixed", tiebreak=True, levels=LOCAL_LEVELS, proposers=PROPOSE),
}


def without_llm(condition: Condition, k: int = 5) -> Condition:
    """A zero-token control for NullLLM: k random proposals stand in for the LLM's."""
    return replace(condition, proposers=(("random", k),) + condition.proposers)


def build_memory(condition: Condition, domain: str, traces: list[dict] | None, run: Run):
    """What the condition scores states with: an AST memory, a heuristic, a heuristic whose ties a memory breaks, or
    None. `traces` are the source trees an AST memory counts."""
    if condition.memory in (None, "rag"):
        return None
    if condition.memory == "ast":
        return build_ast_memory(condition, domain, traces, run)
    heuristic = _heuristic(condition.memory, domain, run)
    return TieBreak(heuristic, build_ast_memory(condition, domain, traces, run)) if condition.tiebreak else heuristic


def _heuristic(kind: str, domain: str, run: Run):
    if kind == "autohd":
        path = run.heuristics / f"{domain}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `python -m experiments.synthesize_heuristic` first")
        return LLMHeuristic(SynthesizedHeuristic.load(path).function())
    rules = load_rules("handwritten", domain)     # fixed rules name hand-written roles and relations
    return FIXED_RULES[domain](rules, ready_weight=0.5) if kind == "fixed_ready" else FIXED_RULES[domain](rules)


def build_ast_memory(condition: Condition, domain: str, traces: list[dict] | None, run: Run) -> ASTMemory:
    if not traces:
        raise ValueError("an AST memory needs traces; without them this condition would silently run cold")
    if condition.labels == "oracle":
        traces = [_oracle_labelled(t) for t in traces]
    drops =[name for rule in condition.drop_rules for name in (LOOKAHEAD[domain] if rule == "lookahead" else (rule,))]
    rules = load_rules(condition.rules, domain, run).without(*drops)
    tasks = len({task_id(t["task"]) for t in traces})
    min_count = max(condition.min_count, round(condition.min_support * tasks))
    config = ASTConfig(use_negative=condition.use_negative, min_count=min_count)
    return ASTMemory.from_traces(traces, WLLifter(rules, condition.levels), config)


def _oracle_labelled(trace: dict) -> dict:
    """A copy of a trace in which every node with a tree label (non-terminal, success-below or verified-dead) takes the
    oracle's label instead, so that a memory counts the same nodes with their true labels."""
    def relabel(n: dict) -> dict:
        if n["terminal"] or not (n["success_below"] or n["verified_dead"]):
            return n
        return {**n, "success_below": n["oracle_solvable"], "verified_dead": not n["oracle_solvable"]}

    return {**trace, "nodes": [relabel(n) for n in trace["nodes"]]}


def build_proposers(condition: Condition, memory, seed: int) -> list:
    return [MemoryProposer(memory, n) if source == "memory" else RandomProposer(n, seed)
            for source, n in condition.proposers]
