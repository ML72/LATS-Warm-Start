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
from .lifting import LEVELS, LOCAL_LEVELS, WLLifter, load_rules
from .lifting.handwritten import LOOKAHEAD as LOOKAHEAD_RULES
from .llm import DEFAULT_MODEL, LLMClient
from .memory.ast_memory import ASTConfig, ASTMemory
from .memory.heuristic import HEURISTICS
from .memory.traj_rag import TrajectoryRAG
from .metrics import default_value_share, task_id
from .paths import DEFAULT_RUN, RESULTS, Run
from .search.lats import LATS, LATSConfig
from .search.proposers import MemoryProposer, RandomProposer
from .tracing import result_to_dict


@dataclass(frozen=True)
class Condition:
    memory: str | None = None                       # None | "ast" | "heuristic" | "heuristic_ready" | "rag"
    rules: str = "handwritten"                      # "handwritten" | "llm" | "llm_loc" (rules scored on local keys)
    drop_rules: tuple[str, ...] = ()                # rules removed for an ablation; "lookahead" means the domain's
    levels: tuple[str, ...] = LEVELS                # abstraction chain, fine -> coarse
    use_negative: bool = True                       # False: drop dead-end statistics
    min_count: int = 3                              # labels a key needs to count as matched
    min_support: float = 0.0                        # ... and at least this many per source task (0: off)
    prior: bool = True                             # False: memory proposes but stays out of PUCT
    proposers: tuple[tuple[str, int], ...] = ()     # ("memory" | "random", actions per expansion)
    value_tokens: int | None = None                 # overrides LATSConfig.value_tokens_per_state


MAX_DEFAULT_VALUE_SHARE = 0.2
MEMORY_2 = (("memory", 2),)
RANDOM_6 = (("random", 6), ("memory", 2))
LOOKAHEAD = LOOKAHEAD_RULES["arithmetic"]     # the hand-written relations that peek one operation ahead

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
    "ast_nolook": Condition(memory="ast", drop_rules=("lookahead",)),
    "ast_nolook_propose": Condition(memory="ast", drop_rules=("lookahead",), proposers=MEMORY_2),
    # LLM-written rules
    "ast_llm": Condition(memory="ast", rules="llm"),
    "ast_llm_propose": Condition(memory="ast", rules="llm", proposers=MEMORY_2),
    # Local keys: statistics per move in context, for states too large to recur whole
    "ast_local": Condition(memory="ast", levels=LOCAL_LEVELS),
    "ast_local_propose": Condition(memory="ast", levels=LOCAL_LEVELS, proposers=MEMORY_2),
    "ast_llm_local_propose": Condition(memory="ast", rules="llm_loc", levels=LOCAL_LEVELS, proposers=MEMORY_2),
    # The chain stops at loc1, the level the rules were selected on: rules with no roles leave loc0 a constant key
    "ast_llm_loc1_propose": Condition(memory="ast", rules="llm_loc", levels=LOCAL_LEVELS[:-1], proposers=MEMORY_2),
    # The bar for a key rises with the memory (3 labels at 300 source tasks). At a fixed bar, a larger memory admits
    # more rare keys, whose proposals are mostly wrong: success fell when Blocksworld memories doubled.
    "ast_local_propose_support": Condition(memory="ast", levels=LOCAL_LEVELS, proposers=MEMORY_2, min_support=0.01),
    "ast_llm_loc1_propose_support": Condition(memory="ast", rules="llm_loc", levels=LOCAL_LEVELS[:-1],
                                              proposers=MEMORY_2, min_support=0.01),
    # Same features as the memory, no traces
    "heur_prior": Condition(memory="heuristic"),
    "heur_propose": Condition(memory="heuristic", proposers=MEMORY_2),
    "heur_ready_propose": Condition(memory="heuristic_ready", proposers=MEMORY_2),
    # Zero-token controls, for use with NullLLM: random proposals replace the LLM's k = 5
    "random": Condition(proposers=(("random", 5),)),
    "random_ast": Condition(memory="ast", proposers=(("random", 5),)),
    "random_ast_propose": Condition(memory="ast", proposers=(("random", 5), ("memory", 2))),
    "random_heur_propose": Condition(memory="heuristic", proposers=(("random", 5), ("memory", 2))),
    "random_llm_propose": Condition(memory="ast", rules="llm", proposers=(("random", 5), ("memory", 2))),
    "random_local_propose": Condition(memory="ast", levels=LOCAL_LEVELS, proposers=(("random", 5), ("memory", 2))),
    "random_llm_local_propose": Condition(memory="ast", rules="llm_loc", levels=LOCAL_LEVELS,
                                          proposers=(("random", 5), ("memory", 2))),
    # k = 6 covers every last move, which k = 5 can miss
    "random6_ast_propose": Condition(memory="ast", proposers=RANDOM_6),
    "random6_heur_propose": Condition(memory="heuristic", proposers=RANDOM_6),
    "random6_nolook_propose": Condition(memory="ast", drop_rules=("lookahead",), proposers=RANDOM_6),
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
    def identity(task: dict) -> str:
        if "numbers" in task:       # arithmetic: the same puzzle may carry different metadata in different splits
            return task_id({"numbers": sorted(task["numbers"]), "target": task["target"]})
        return task_id({k: v for k, v in task.items() if k in ("env", "init", "goal", "moves")})

    held_out = {identity(t) for t in tasks}
    return [t for t in traces if identity(t["task"]) not in held_out]


def build_memory(condition: Condition, domain: str, traces: list[dict] | None, run: Run = Run()):
    if condition.memory in (None, "rag"):
        return None
    drops = [name for rule in condition.drop_rules for name in (LOOKAHEAD_RULES[domain] if rule == "lookahead" else (rule,))]
    rules = load_rules(condition.rules, domain, run).without(*drops)
    if condition.memory == "heuristic":
        return HEURISTICS[domain](rules)
    if condition.memory == "heuristic_ready":     # Blocksworld only: also credits blocks one move from their place
        return HEURISTICS[domain](rules, ready_weight=0.5)
    if not traces:
        raise ValueError("an AST memory needs traces; without them this condition would silently run cold")
    tasks = len({task_id(t["task"]) for t in traces})
    min_count = max(condition.min_count, round(condition.min_support * tasks))
    config = ASTConfig(use_negative=condition.use_negative, min_count=min_count)
    return ASTMemory.from_traces(traces, WLLifter(rules, condition.levels), config)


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
             workers: int = 32, config: LATSConfig | None = None) -> None:
    """Run each "condition[:memory source]" spec for each seed, skipping trace files that already exist."""
    for seed in seeds:
        for spec in specs:
            condition, _, source = spec.partition(":")
            out = run.traces / f"{prefix}_{condition}{f'_from_{source}' if source else ''}_s{seed}.jsonl"
            if not out.exists():
                memory = memories[source] if source else default_memory
                run_condition(condition, tasks, out, llm, memory, seed, workers, config, run)


LEGACY_PROMPT_ENVS = ("countdown", "game24")      # runs made before settings kept one prompt hash per environment


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prompt_hashes() -> dict[str, str]:
    return {name: _sha(repr(env.prompts)) for name, env in sorted(ENVIRONMENTS.items())}


def _upgrade(prompts: str | dict) -> dict | None:
    """Per-environment hashes from a settings file, or None if a legacy file's prompts have changed since."""
    if isinstance(prompts, dict):
        return prompts
    legacy = _sha(repr(sorted((name, repr(ENVIRONMENTS[name].prompts)) for name in LEGACY_PROMPT_ENVS)))
    return {name: prompt_hashes()[name] for name in LEGACY_PROMPT_ENVS} if prompts == legacy else None


def open_run(args: argparse.Namespace, config: LATSConfig | None = None) -> tuple[LLMClient, Run]:
    """The client and results folder for a script. Finished trace files are skipped without being read, so a
    folder must hold one set of settings: changing the model, search config or prompts needs a new --run.
    A newly registered environment only adds its prompt hash. `config` is the search config the script will use."""
    run = Run(args.run)
    settings = {"model": args.model, "search": asdict(config or LATSConfig()), "prompts": prompt_hashes()}
    path = run.root / "settings.json"
    stored = json.loads(path.read_text()) if path.exists() else None
    if stored is not None:
        known = _upgrade(stored["prompts"])
        same = known is not None and all(settings["prompts"].get(name) == h for name, h in known.items())
        if not same or {k: v for k, v in stored.items() if k != "prompts"} != {k: v for k, v in settings.items() if k != "prompts"}:
            raise SystemExit(f"{path} records different settings. Use a new --run, or delete it if that is intended.")
    if stored != settings:
        write_atomic(path, json.dumps(settings, indent=1))
    cap = getattr(args, "spend_cap", LLMClient.spend_cap_usd)
    return LLMClient(model=args.model, offline=args.offline, spend_cap_usd=cap), run


def stored_config(run: Run) -> LATSConfig | None:
    """The search config a run folder records, for scripts that only read its traces."""
    path = run.root / "settings.json"
    return LATSConfig(**json.loads(path.read_text())["search"]) if path.exists() else None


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
    parser.add_argument("--spend-cap", type=float, default=LLMClient.spend_cap_usd,
                        help="stop when tracked spend over the whole cache passes this many USD")
    return parser
