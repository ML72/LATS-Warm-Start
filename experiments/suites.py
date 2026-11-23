"""The evaluation suites. A suite is an environment with a fixed task split; suites in one run share a model, a search
config and the train trees that memories are built from.

    game24             hard Game of 24 (at most 8 solutions): 150 train, 100 test
    game24_tot         Game of 24, the Tree of Thoughts test split (puzzles 901-1000): 100 test
    countdown          Countdown with 4 numbers, targets 25-99 and whole-number steps: 100 train, 100 test
    countdown_large    Countdown with 5-6 numbers and targets 100-999: 100 test
    blocksworld          24-26 blocks, about 160 legal moves where search expands: 300 train, 100 test. This test
                         split informed design choices (local keys, their thresholds), so report final numbers on:
    blocksworld_heldout  100 more Blocksworld test tasks that no design decision has seen
    blocksworld_extra    300 more Blocksworld train tasks, for the memory-size ablation

A memory source names the train trees a memory counts: a suite with train tasks, or "more" for both Blocksworld train
sets. Train trees come from cold LATS and are made on first use.
"""
from __future__ import annotations

import random
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from astsearch.envs.arithmetic import make_countdown_tasks, make_game24_tasks, make_large_countdown_tasks, tot_tasks
from astsearch.envs.blocksworld import make_blocksworld_tasks
from astsearch.metrics import task_id
from astsearch.paths import DATA, Run
from astsearch.runner import load_split, load_traces, run_condition, without_tasks
from astsearch.search.lats import LATSConfig

TOT_CSV_URL = "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/master/src/tot/data/24/24.csv"
# Every Blocksworld task needs a detour (a block set aside to break a deadlock): without one, greedily placing blocks
# is optimal and a goal-count rule solves nearly every task. The move limit is the optimal plan length.
BLOCKSWORLD_TASKS = dict(n_blocks=(24, 26), n_stacks=(12, 16), walk=(10, 18), optimal=(5, 9), slack=0, min_detours=1)


@dataclass(frozen=True)
class Suite:
    name: str
    run: str                                # results/runs/<run>
    make_pool: Callable[[], list[dict]]     # train tasks first, then test; called once, then read from results/tasks/
    n_train: int
    memory: str | None = None               # the memory source of a condition that names none
    config: LATSConfig = field(default_factory=LATSConfig)

    def split(self) -> tuple[list[dict], list[dict]]:
        return load_split(self.name, self.make_pool, self.n_train)


def _shuffled(tasks: list[dict]) -> list[dict]:
    random.Random(1).shuffle(tasks)
    return tasks


def _tot_tasks() -> list[dict]:
    path = DATA / "tot_24.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOT_CSV_URL, path)
    return tot_tasks(path.read_text(encoding="utf-8"))


def _blocksworld_extra() -> list[dict]:
    """300 tasks from another generator seed, none of them a Blocksworld train or test task."""
    taken = {task_id(t) for part in SUITES["blocksworld"].split() for t in part}
    pool = make_blocksworld_tasks(300 + len(taken), seed=1, **BLOCKSWORLD_TASKS)
    return [t for t in pool if task_id(t) not in taken][:300]


def _blocksworld_heldout() -> list[dict]:
    """100 test tasks from a third generator seed, none of them in another Blocksworld suite."""
    taken = {task_id(t) for name in ("blocksworld", "blocksworld_extra") for part in SUITES[name].split() for t in part}
    pool = make_blocksworld_tasks(100 + len(taken), seed=2, **BLOCKSWORLD_TASKS)
    return [t for t in pool if task_id(t) not in taken][:100]


# Blocksworld states are long: at 300 tokens per state, a third of value calls were cut off before their verdicts.
BLOCKSWORLD_CONFIG = LATSConfig(value_tokens_per_state=600)

SUITES = {suite.name: suite for suite in [
    Suite("game24", "arithmetic", lambda: _shuffled(make_game24_tasks(250, seed=0, max_solutions=8)), 150, "game24"),
    Suite("game24_tot", "arithmetic", _tot_tasks, 0, "game24"),
    Suite("countdown", "arithmetic", lambda: _shuffled(make_countdown_tasks(200, seed=0, n_numbers=4, target_range=(25, 99),
                                                                             max_solutions=8)), 100, "countdown"),
    Suite("countdown_large", "arithmetic", lambda: make_large_countdown_tasks(100, seed=0), 0),
    Suite("blocksworld", "blocksworld", lambda: make_blocksworld_tasks(400, seed=0, **BLOCKSWORLD_TASKS), 300,
          "blocksworld", BLOCKSWORLD_CONFIG),
    Suite("blocksworld_heldout", "blocksworld", _blocksworld_heldout, 0, "blocksworld", BLOCKSWORLD_CONFIG),
    Suite("blocksworld_extra", "blocksworld", _blocksworld_extra, 300, config=BLOCKSWORLD_CONFIG),
]}
SOURCES = {"game24": ("game24",), "countdown": ("countdown",), "blocksworld": ("blocksworld",),
           "more": ("blocksworld", "blocksworld_extra")}


def train_trees(name: str, llm, run: Run, workers: int) -> list[dict]:
    """Cold LATS on a suite's train tasks: the trees every memory of that suite is built from."""
    path = run.traces / f"{name}_train_cold_s0.jsonl"
    if not path.exists():
        suite = SUITES[name]
        run_condition("cold", suite.split()[0], path, llm, run, seed=0, workers=workers, config=suite.config)
    return load_traces([path])


def memory_trees(source: str, test: list[dict], llm, run: Run, workers: int) -> list[dict]:
    """The train trees of a memory source, without any of the test tasks. `<source>@<N>` keeps the trees of the
    source's first N distinct train tasks, for the learning curve; train trees are stored in train-split order."""
    source, _, size = source.partition("@")
    if source not in SOURCES:
        raise SystemExit(f"unknown memory source {source!r}; choose from {sorted(SOURCES)}")
    trees = without_tasks([t for name in SOURCES[source] for t in train_trees(name, llm, run, workers)], test)
    if size:
        first = list(dict.fromkeys(task_id(t["task"]) for t in trees))[:int(size)]
        if len(first) < int(size):
            raise SystemExit(f"memory source {source!r} has {len(first)} train tasks, fewer than {size}")
        keep = set(first)
        trees = [t for t in trees if task_id(t["task"]) in keep]
    return trees

