"""Experiment grid: the condition registry and the parallel runner that writes JSONL traces."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

from tqdm import tqdm

from .envs import ENVIRONMENTS, make_env
from .lifting import LEVELS, WLLifter, load_rules
from .llm import DEFAULT_MODEL, LLMClient
from .memory.ast_memory import ASTConfig, ASTMemory
from .memory.heuristic import RelationHeuristic
from .memory.traj_rag import TrajectoryRAG
from .metrics import default_value_share
from .paths import DEFAULT_RUN, RESULTS, Run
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
    value_tokens: int | None = None                 # overrides LATSConfig.value_tokens_per_state


MAX_DEFAULT_VALUE_SHARE = 0.2
MEMORY_2 = (("memory", 2),)
RANDOM_6 = (("random", 6), ("memory", 2))
LOOKAHEAD = ("closes", "mkdiv")     # the hand-written relations that peek one operation ahead

CONDITIONS = {
    # Baselines
    "cold": Condition(),
    "rag": Condition(memory="rag"),
    "cold_random2": Condition(proposers=(("random", 2),)),
    "cold_capped": Condition(value_tokens=20),      # the preliminary token cap: LLM verdicts mostly go unread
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


def without_tasks(traces: list[dict], tasks: list[dict]) -> list[dict]:
    """Drop traces of the given tasks, so that a memory cannot contain the test set."""
    def identity(task: dict) -> tuple:
        return tuple(sorted(task["numbers"])), task["target"]

    held_out = {identity(t) for t in tasks}
    return [t for t in traces if identity(t["task"]) not in held_out]


def build_memory(condition: Condition, domain: str, traces: list[dict] | None, run: Run = Run()):
    if condition.memory in (None, "rag"):
        return None
    rules = load_rules(condition.rules, domain, run).without(*condition.drop_rules)
    if condition.memory == "heuristic":
        return RelationHeuristic(rules)
    if not traces:
        raise ValueError("an AST memory needs traces; without them this condition would silently run cold")
    return ASTMemory.from_traces(traces, WLLifter(rules, condition.levels), ASTConfig(use_negative=condition.use_negative))


def build_proposers(condition: Condition, memory, seed: int) -> list:
    return [MemoryProposer(memory, n) if source == "memory" else RandomProposer(n, seed)
            for source, n in condition.proposers]


def write_atomic(path: Path, text: str) -> None:
    """A results file's existence marks finished work, so it must never exist half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")     # per process: experiments may run side by side
    temp.write_text(text)
    os.replace(temp, path)


def run_condition(name: str, tasks: list[dict], out_path: Path | None, llm, memory_traces: list[dict] | None = None,
                  seed: int = 0, workers: int = 16, lats_config: LATSConfig | None = None, run: Run = Run()) -> list[dict]:
    """Run one condition over `tasks` and return its traces, also writing them to `out_path` if given."""
    condition = CONDITIONS[name]
    memory = build_memory(condition, make_env(tasks[0]).domain, memory_traces, run)
    if condition.memory == "rag" and not memory_traces:
        raise ValueError("trajectory RAG needs traces; without them this condition would silently run cold")
    rag = TrajectoryRAG(memory_traces) if condition.memory == "rag" else None
    proposers = build_proposers(condition, memory, seed)
    config = lats_config or LATSConfig()
    if condition.value_tokens:
        config = replace(config, value_tokens_per_state=condition.value_tokens)

    def run_task(task: dict) -> dict:
        env = make_env(task)
        agent = LATS(llm, config, memory if condition.prior else None, proposers, name, seed)
        return result_to_dict(agent.run(env, rag.prompt_text(env) if rag else ""), env)

    with ThreadPoolExecutor(workers) as pool:
        traces = list(tqdm(pool.map(run_task, tasks), total=len(tasks), desc=name, disable=out_path is None))
    if out_path is not None:
        write_atomic(Path(out_path), "".join(json.dumps(t) + "\n" for t in traces))
        print(f"[{name}] solved {sum(t['solved'] for t in traces)}/{len(traces)}  spend so far ${llm.spent_usd():.3f}"
              f"  failed calls so far {llm.failed_calls}")
        if default_value_share(traces) > MAX_DEFAULT_VALUE_SHARE:
            print(f"WARNING [{name}]: {default_value_share(traces):.0%} of LLM values are the parser default, "
                  "so the value function is not being read. Check value_tokens_per_state.")
    return traces


def run_grid(prefix: str, tasks: list[dict], specs: list[str], llm, run: Run, seeds: list[int],
             memories: dict[str, list[dict]] | None = None, default_memory: list[dict] | None = None,
             workers: int = 32) -> None:
    """Run each "condition[:memory source]" spec for each seed, skipping trace files that already exist."""
    for seed in seeds:
        for spec in specs:
            condition, _, source = spec.partition(":")
            out = run.traces / f"{prefix}_{condition}{f'_from_{source}' if source else ''}_s{seed}.jsonl"
            if not out.exists():
                memory = memories[source] if source else default_memory
                run_condition(condition, tasks, out, llm, memory, seed, workers, run=run)


def open_run(args: argparse.Namespace) -> tuple[LLMClient, Run]:
    """The client and results folder for a script. Finished trace files are skipped without being read, so a
    folder must hold one set of settings: changing the model, search config or prompts needs a new --run."""
    run = Run(args.run)
    prompts = repr(sorted((name, repr(env.prompts)) for name, env in ENVIRONMENTS.items()))
    settings = {"model": args.model, "search": asdict(LATSConfig()), "prompts": hashlib.sha256(prompts.encode()).hexdigest()}
    path = run.root / "settings.json"
    if not path.exists():
        write_atomic(path, json.dumps(settings, indent=1))
    elif json.loads(path.read_text()) != settings:
        raise SystemExit(f"{path} records different settings. Use a new --run, or delete it if that is intended.")
    return LLMClient(model=args.model, offline=args.offline), run


def load_split(name: str, make_pool: Callable[[], list[dict]], n_train: int) -> tuple[list[dict], list[dict]]:
    """Train and test tasks from results/tasks_{name}.json, creating the file on first use."""
    path = RESULTS / f"tasks_{name}.json"
    if not path.exists():
        pool = make_pool()
        write_atomic(path, json.dumps({"train": pool[:n_train], "test": pool[n_train:]}, indent=1))
    split = json.loads(path.read_text())
    return split["train"], split["test"]


def experiment_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true", help="fail on a cache miss instead of calling the API")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--run", default=DEFAULT_RUN, help="folder under results/ holding this set of results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    return parser
