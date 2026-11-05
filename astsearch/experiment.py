"""Experiment grid: the condition registry and the parallel runner that writes JSONL traces."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from tqdm import tqdm

from .envs import make_env
from .lifting import LEVELS, WLLifter, load_rules
from .llm import DEFAULT_MODEL
from .memory.ast_memory import ASTConfig, ASTMemory
from .memory.heuristic import RelationHeuristic
from .memory.traj_rag import TrajectoryRAG
from .metrics import default_value_share
from .paths import RESULTS
from .search.lats import LATS, LATSConfig
from .search.proposers import MemoryProposer, RandomProposer
from .tracing import result_to_dict


@dataclass(frozen=True)
class Condition:
    memory: str | None = None                       # None | "ast" | "heuristic" | "rag"
    rules: str = "handwritten"                      # "handwritten" | "llm"
    drop_rules: tuple[str, ...] = ()                # rules removed for an ablation
    levels: tuple[str, ...] = LEVELS                # abstraction chain, fine -> coarse
    use_negative: bool = True                       # False: drop dead-end statistics
    prior: bool = True                              # False: memory proposes but stays out of PUCT
    proposers: tuple[tuple[str, int], ...] = ()     # ("memory" | "random", actions per expansion)


MAX_DEFAULT_VALUE_SHARE = 0.2
MEMORY_2 = (("memory", 2),)
RANDOM_6 = (("random", 6), ("memory", 2))
LOOKAHEAD = ("closes", "mkdiv")     # the hand-written relations that peek one operation ahead

CONDITIONS = {
    # Baselines
    "cold": Condition(),
    "rag": Condition(memory="rag"),
    "cold_random2": Condition(proposers=(("random", 2),)),
    # Hand-written rules, as in the preliminary report
    "ast": Condition(memory="ast"),
    "ast_exact": Condition(memory="ast", levels=("exact",)),
    "ast_posonly": Condition(memory="ast", use_negative=False),
    "ast_wl0": Condition(memory="ast", levels=("wl0",)),
    "ast_propose": Condition(memory="ast", proposers=MEMORY_2),
    "ast_propose_only": Condition(memory="ast", prior=False, proposers=MEMORY_2),
    "ast_nolook": Condition(memory="ast", drop_rules=LOOKAHEAD),
    "ast_nolook_propose": Condition(memory="ast", drop_rules=LOOKAHEAD, proposers=MEMORY_2),
    # LLM-written rules
    "ast_llm": Condition(memory="ast", rules="llm"),
    "ast_llm_propose": Condition(memory="ast", rules="llm", proposers=MEMORY_2),
    # Same features as the memory, no traces
    "heur_prior": Condition(memory="heuristic"),
    "heur_propose": Condition(memory="heuristic", proposers=MEMORY_2),
    # Zero-token controls, for use with NullLLM: random proposals replace the LLM's k = 5
    "random": Condition(proposers=(("random", 5),)),
    "random_ast": Condition(memory="ast", proposers=(("random", 5),)),
    "random_ast_propose": Condition(memory="ast", proposers=(("random", 5), ("memory", 2))),
    "random_heur_propose": Condition(memory="heuristic", proposers=(("random", 5), ("memory", 2))),
    # k = 6 covers every last move, which k = 5 can miss
    "random6_ast_propose": Condition(memory="ast", proposers=RANDOM_6),
    "random6_heur_propose": Condition(memory="heuristic", proposers=RANDOM_6),
    "random6_nolook_propose": Condition(memory="ast", drop_rules=LOOKAHEAD, proposers=RANDOM_6),
    "random6_llm_propose": Condition(memory="ast", rules="llm", proposers=RANDOM_6),
}


def load_traces(paths: list) -> list[dict]:
    traces = []
    for path in paths:
        with open(path) as f:
            traces.extend(json.loads(line) for line in f if line.strip())
    return traces


def build_memory(condition: Condition, domain: str, traces: list[dict] | None):
    if condition.memory in (None, "rag"):
        return None
    rules = load_rules(condition.rules, domain).without(*condition.drop_rules)
    if condition.memory == "heuristic":
        return RelationHeuristic(rules)
    return ASTMemory.from_traces(traces or [], WLLifter(rules, condition.levels),
                                 ASTConfig(use_negative=condition.use_negative))


def build_proposers(condition: Condition, memory, seed: int) -> list:
    return [MemoryProposer(memory, n) if source == "memory" else RandomProposer(n, seed)
            for source, n in condition.proposers]


def run_condition(name: str, tasks: list[dict], out_path: Path | None, llm, memory_traces: list[dict] | None = None,
                  seed: int = 0, workers: int = 16, lats_config: LATSConfig | None = None) -> list[dict]:
    """Run one condition over `tasks` and return its traces, also writing them to `out_path` if given."""
    condition = CONDITIONS[name]
    memory = build_memory(condition, make_env(tasks[0]).domain, memory_traces)
    rag = TrajectoryRAG(memory_traces or []) if condition.memory == "rag" else None
    proposers = build_proposers(condition, memory, seed)
    config = lats_config or LATSConfig()

    def run_task(task: dict) -> dict:
        env = make_env(task)
        agent = LATS(llm, config, memory if condition.prior else None, proposers, name, seed)
        return result_to_dict(agent.run(env, rag.prompt_text(env) if rag else ""), env)

    with ThreadPoolExecutor(workers) as pool:
        traces = list(tqdm(pool.map(run_task, tasks), total=len(tasks), desc=name, disable=out_path is None))
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.writelines(json.dumps(t) + "\n" for t in traces)
        print(f"[{name}] solved {sum(t['solved'] for t in traces)}/{len(traces)}  spend so far ${llm.spent_usd():.3f}")
        if default_value_share(traces) > MAX_DEFAULT_VALUE_SHARE:
            print(f"WARNING [{name}]: {default_value_share(traces):.0%} of LLM values are the parser default, "
                  "so the value function is not being read. Check value_tokens_per_state.")
    return traces


def load_split(name: str, make_pool: Callable[[], list[dict]], n_train: int) -> tuple[list[dict], list[dict]]:
    """Train and test tasks from results/tasks_{name}.json, creating the file on first use."""
    path = RESULTS / f"tasks_{name}.json"
    if not path.exists():
        pool = make_pool()
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"train": pool[:n_train], "test": pool[n_train:]}, indent=1))
    split = json.loads(path.read_text())
    return split["train"], split["test"]


def experiment_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true", help="fail on a cache miss instead of calling the API")
    parser.add_argument("--workers", type=int, default=32)
    return parser
