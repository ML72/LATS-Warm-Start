"""Running conditions on tasks and storing the traces, inside run folders that keep one set of settings.

Finished trace files are never recomputed, so a run folder must hold results of one model, one search config and one
set of prompts: `open_run` records them on first use and refuses different ones afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

from tqdm import tqdm

from .baselines.rag import TrajectoryRAG
from .conditions import CONDITIONS, build_memory, build_proposers
from .envs import ENVIRONMENTS, make_env
from .llm import DEFAULT_MODEL, LLMClient
from .metrics import default_value_share, task_id
from .paths import TASKS, Run
from .search.best_first import BestFirst
from .search.lats import LATS, LATSConfig
from .tracing import result_to_dict

MAX_DEFAULT_VALUE_SHARE = 0.2


def load_traces(paths: list) -> list[dict]:
    traces = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            traces.extend(json.loads(line) for line in f if line.strip())
    return traces


def write_atomic(path: Path, text: str) -> None:
    """A results file's existence marks finished work, so it must never exist half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")     # per process: experiments may run side by side
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def without_tasks(traces: list[dict], tasks: list[dict]) -> list[dict]:
    """Drop traces of the given tasks, so that a memory cannot contain the test set."""
    def identity(task: dict) -> str:
        if "numbers" in task:       # arithmetic: the same puzzle may carry different metadata in different splits
            return task_id({"numbers": sorted(task["numbers"]), "target": task["target"]})
        return task_id({k: v for k, v in task.items() if k in ("env", "init", "goal", "moves")})

    held_out = {identity(t) for t in tasks}
    return [t for t in traces if identity(t["task"]) not in held_out]


def load_split(name: str, make_pool: Callable[[], list[dict]], n_train: int) -> tuple[list[dict], list[dict]]:
    """Train and test tasks from results/tasks/{name}.json, generating the file on first use."""
    path = TASKS / f"{name}.json"
    if not path.exists():
        pool = make_pool()
        write_atomic(path, json.dumps({"train": pool[:n_train], "test": pool[n_train:]}, indent=1))
    split = json.loads(path.read_text(encoding="utf-8"))
    return split["train"], split["test"]


def run_condition(name: str, tasks: list[dict], out_path: Path | None, llm, run: Run,
                  memory_traces: list[dict] | None = None, seed: int = 0, workers: int = 16,
                  config: LATSConfig | None = None) -> list[dict]:
    """Run one condition over `tasks` and return its traces, also writing them to `out_path` if given."""
    condition = CONDITIONS[name]
    memory = build_memory(condition, make_env(tasks[0]).domain, memory_traces, run)
    if condition.memory == "rag" and not memory_traces:
        raise ValueError("trajectory RAG needs traces; without them this condition would silently run cold")
    rag = TrajectoryRAG(memory_traces) if condition.memory == "rag" else None
    proposers = build_proposers(condition, memory, seed)
    config = config or LATSConfig()
    if condition.k is not None:
        config = replace(config, k=condition.k)

    def run_task(task: dict) -> dict:
        env = make_env(task)
        if condition.search == "best_first":
            agent = BestFirst(llm, config, memory, proposers, name, seed)
        else:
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


def prompt_hashes() -> dict[str, str]:
    return {name: hashlib.sha256(repr(env.prompts).encode()).hexdigest() for name, env in sorted(ENVIRONMENTS.items())}


def open_run(run: Run, model: str, config: LATSConfig, offline: bool = False,
             spend_cap: float = LLMClient.spend_cap_usd) -> LLMClient:
    """The LLM client for a run folder, after checking that the folder holds this model, config and these prompts.
    A newly registered environment only adds its prompt hash."""
    settings = {"model": model, "search": asdict(config), "prompts": prompt_hashes()}
    path = run.root / "settings.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if stored is not None:
        same_prompts = all(settings["prompts"].get(name) == h for name, h in stored["prompts"].items())
        if not same_prompts or stored["model"] != model or stored["search"] != settings["search"]:
            raise SystemExit(f"{path} records different settings. Use a new --run, or delete it if that is intended.")
    if stored != settings:
        write_atomic(path, json.dumps(settings, indent=1))
    return LLMClient(model=model, offline=offline, spend_cap_usd=spend_cap)


def stored_config(run: Run) -> LATSConfig | None:
    """The search config a run folder records, for scripts that only read its traces."""
    path = run.root / "settings.json"
    return LATSConfig(**json.loads(path.read_text(encoding="utf-8"))["search"]) if path.exists() else None


def llm_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Options shared by every script that calls the LLM."""
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true", help="fail on a cache miss instead of calling the API")
    parser.add_argument("--spend-cap", type=float, default=LLMClient.spend_cap_usd,
                        help="stop when tracked spend over the whole cache passes this many USD")
    return parser
