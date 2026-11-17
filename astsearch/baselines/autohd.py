"""AutoHD baseline (Ling et al., 2025, arXiv:2502.19295): the LLM writes a search heuristic as code, and evolves it.

    write   the LLM sees the domain description and sample states, and writes `heuristic(state, goal)`: an estimate of
            the moves still needed, 0 at the goal and float("inf") at a dead end
    check   drop heuristics that crash, vary between runs, hard-code task values, return anything but a non-negative
            number, are constant, or are slow
    score   greedy best-first search over every legal move of some train tasks; fitness is the mean number of
            expansions to reach the goal, an unsolved task counting as the cap
    evolve  each generation keeps the better half and asks the LLM to refine and to rethink each survivor
    freeze  the best heuristic is saved, so search makes no further LLM calls for it

Two adaptations, both in AutoHD's favour. The paper's fitness search lets the LLM propose actions; here the environment
enumerates them, which costs nothing and gives every candidate the same moves to rank. And at test time the LLM
proposes actions as in the paper, but next states come from the environment, as for every method here, rather than
from the LLM's predictions.
"""
from __future__ import annotations

import heapq
import itertools
import json
import math
import numbers
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from ..envs import make_env
from ..envs.base import Environment
from ..sandbox import compile_source, extract_code, flatten, hardcoded_values
from ..memory.ast_memory import ASTConfig, Hit

WRITE_PROMPT = """You are designing a heuristic function for a search agent.

{context}

{task}"""

EVOLVE_PROMPT = """You are improving a heuristic function for a search agent.

{context}

This heuristic solved {solved} of {n} validation tasks, taking {expansions:.1f} expansions on average (fewer is better):
```python
{source}
```
{instruction}

{task}"""

CONTEXT = """Domain:
{domain}

Sample states and goals:
{samples}"""

TASK = """Write a Python function `heuristic(state, goal)` that estimates how many more moves are needed to reach the goal from `state`. The search expands states in order of this estimate, lowest first. Return 0 when the goal is reached, and float("inf") when the goal can no longer be reached.

Constraints:
- Read goal parameters from `goal`. Never hard-code a value from the samples.
- Use plain Python, plus math, itertools and Fraction if needed. No while loops, classes or I/O.
- Keep it fast: at most a few milliseconds per state.

First describe the idea in one sentence, then give one ```python code block."""

INSTRUCTIONS = {
    "refine": "Write an improved version that keeps its idea but changes how it weighs its terms or handles special cases.",
    "rethink": "Write a new heuristic built on a substantially different idea, which could do better.",
}


@dataclass(frozen=True)
class AutoHDConfig:
    initial: int = 4            # heuristics written from scratch
    generations: int = 3        # each adds a refined and a rethought child per survivor
    validation_tasks: int = 20  # train tasks that score each heuristic
    cap: int = 50               # expansions before a validation task counts as unsolved
    n_samples: int = 200        # states for the checks
    shown_samples: int = 6      # of which the prompt shows this many
    max_ms: float = 5.0         # mean time per state above this rejects a heuristic
    max_tokens: int = 4000
    temperature: float = 0.7
    seed: int = 0


@dataclass
class Candidate:
    name: str                   # "init0", or "g2.refine.1": generation, operator, survivor rank
    parent: str | None
    source: str
    rejected: str | None        # why the checks dropped it, or None
    solved: int = 0
    expansions: float = math.inf

    def fitness(self) -> tuple:
        return self.expansions, -self.solved


@dataclass
class SynthesizedHeuristic:
    """A frozen heuristic: the chosen code, and every candidate with its score or the reason it was dropped."""
    domain: str
    model: str
    best: str
    source: str
    validation_tasks: int
    candidates: list[dict]

    def function(self) -> Callable:
        return compile_source(self.source)["heuristic"]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SynthesizedHeuristic":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def cost(function: Callable, state, env: Environment) -> float | None:
    """The heuristic's estimate for `state`, or None if it crashed or returned something unusable."""
    try:
        value = float(function(state, env.goal))
    except Exception:
        return None
    return None if math.isnan(value) or value < 0 else value


class LLMHeuristic:
    """A frozen heuristic as a warm start for search: m = 1 / (1 + h), and a dead end where h is infinite."""

    MAX_CACHED = 200_000

    def __init__(self, function: Callable, config: ASTConfig | None = None):
        self.function, self.cfg = function, config or ASTConfig()
        self._hits: dict[str, Hit | None] = {}      # a state is scored when proposed and again when it becomes a child

    def lookup(self, state, env: Environment, parent=None) -> Hit | None:
        key = env.exact_key(state)
        if key not in self._hits:
            if len(self._hits) > self.MAX_CACHED:
                self._hits.clear()
            h = cost(self.function, state, env)
            self._hits[key] = (None if h is None else Hit(0.0, self.cfg.dead_pseudo, "autohd", 0, 1, True) if math.isinf(h)
                               else Hit(1 / (1 + h), self.cfg.max_pseudo, "autohd", 0, 0, False))
        return self._hits[key]


def best_first_expansions(function: Callable, env: Environment, cap: int) -> int | None:
    """Expansions a greedy best-first search over every legal move needs to reach the goal, or None within `cap`.
    Ties go to the deeper state; states the heuristic calls dead ends, or crashes on, are pruned."""
    order, start = itertools.count(), env.initial_state()
    frontier, seen = [(0.0, 0, next(order), start)], {start}
    for expansion in range(1, cap + 1):
        if not frontier:
            return None
        _, negative_depth, _, state = heapq.heappop(frontier)
        for action in env.legal_actions(state):
            child = env.step(state, action)
            if child in seen:
                continue
            seen.add(child)
            if env.is_success(child):
                return expansion
            h = None if env.is_terminal(child) else cost(function, child, env)
            if h is not None and not math.isinf(h):
                heapq.heappush(frontier, (h, negative_depth - 1, next(order), child))
    return None


def sample_states(envs: list[Environment], n: int, seed: int, max_walk: int = 8) -> list[tuple]:
    """Non-terminal (state, goal) pairs from short random walks, so the checks see states search will see."""
    rng, samples = random.Random(seed), []
    for _ in range(50 * n):
        env = rng.choice(envs)
        state = env.initial_state()
        for _ in range(rng.randint(0, max_walk)):
            actions = env.legal_actions(state)
            if not actions:
                break
            state = env.step(state, rng.choice(actions))
        if not env.is_terminal(state):
            samples.append((state, env.goal))
        if len(samples) == n:
            break
    return samples


def check(source: str, samples: list[tuple], goal_values: set, max_ms: float) -> str | None:
    """Why a heuristic is unusable, or None if it passes."""
    try:
        first, second = compile_source(source), compile_source(source)
    except Exception as error:
        return f"does not compile: {type(error).__name__}: {error}"
    if "heuristic" not in first:
        return "defines no heuristic(state, goal)"
    if hardcoded_values(source, "heuristic", goal_values):
        return "hard-codes task values"
    try:
        start = time.perf_counter()
        values = [first["heuristic"](state, goal) for state, goal in samples]
        ms = 1000 * (time.perf_counter() - start) / len(samples)
        repeated = [second["heuristic"](state, goal) for state, goal in samples]
    except Exception as error:
        return f"crashed: {type(error).__name__}: {error}"
    if not all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in values):
        return "returns something other than a number"
    if any(math.isnan(v) or v < 0 for v in values):
        return "returns a negative number or NaN"
    if values != repeated:
        return "varies between runs"
    if len(set(values)) < 2:
        return "constant on all samples"
    if ms > max_ms:
        return f"too slow: {ms:.1f} ms per state"
    return None


def synthesize_heuristic(llm, tasks: list[dict], config: AutoHDConfig = AutoHDConfig()) -> SynthesizedHeuristic:
    """Write, check, score and evolve heuristics on validation tasks drawn from `tasks`, and return the best."""
    validation = random.Random(config.seed).sample(tasks, min(config.validation_tasks, len(tasks)))
    envs = [make_env(task) for task in validation]
    samples = sample_states(envs, config.n_samples, config.seed)
    goal_values = {v for env in envs for v in flatten(env.goal)}
    shown = "\n".join(f"state={state!r}  goal={goal!r}" for state, goal in samples[:config.shown_samples])
    context = CONTEXT.format(domain=type(envs[0]).describe_domain(), samples=shown)
    candidates: dict[str, Candidate] = {}

    def write(drafts: dict[str, tuple[str, str | None]]) -> None:
        """Ask for every draft of a generation at once, then check and score each: name -> (prompt, parent)."""
        def ask(name: str) -> str:
            return llm.chat([{"role": "user", "content": drafts[name][0]}], temperature=config.temperature,
                            max_tokens=config.max_tokens, sample_key=f"autohd{config.seed}.{name}")[0]

        with ThreadPoolExecutor(len(drafts)) as pool:
            texts = dict(zip(drafts, pool.map(ask, drafts)))
        for name, text in texts.items():
            source = extract_code(text)
            candidate = Candidate(name, drafts[name][1], source, check(source, samples, goal_values, config.max_ms))
            if candidate.rejected is None:
                function = compile_source(source)["heuristic"]
                results = [best_first_expansions(function, env, config.cap) for env in envs]
                candidate.solved = sum(r is not None for r in results)
                candidate.expansions = sum(config.cap if r is None else r for r in results) / len(results)
            candidates[name] = candidate
            print(f"[autohd] {name}: " + (f"rejected, {candidate.rejected}" if candidate.rejected else
                                           f"solved {candidate.solved}/{len(envs)}, {candidate.expansions:.1f} expansions"),
                  flush=True)

    write({f"init{i}": (WRITE_PROMPT.format(context=context, task=TASK), None) for i in range(config.initial)})
    for generation in range(1, config.generations + 1):
        alive = sorted((c for c in candidates.values() if c.rejected is None), key=Candidate.fitness)
        write({f"g{generation}.{operator}.{rank}": (
                   EVOLVE_PROMPT.format(context=context, solved=parent.solved, n=len(envs), expansions=parent.expansions,
                                        source=parent.source.strip(), instruction=instruction, task=TASK), parent.name)
               for rank, parent in enumerate(alive[: max(1, math.ceil(len(alive) / 2))])
               for operator, instruction in INSTRUCTIONS.items()})

    alive = [c for c in candidates.values() if c.rejected is None]
    if not alive:
        raise ValueError(f"no usable heuristic: {[c.rejected for c in candidates.values()]}")
    best = min(alive, key=Candidate.fitness)
    return SynthesizedHeuristic(envs[0].domain, llm.model, best.name, best.source, len(envs),
                                [asdict(c) for c in candidates.values()])
