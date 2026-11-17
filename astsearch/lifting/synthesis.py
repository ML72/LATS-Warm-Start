"""LLM rule synthesis: the LLM writes candidate lifting rules as code, once per domain.

    write     the LLM sees the domain description and sample states, and writes rule functions
    validate  drop rules that crash, vary between runs, hard-code task values or carry no information
    score     greedily keep the rules whose keys best predict tree labels on a selection split
    freeze    the result is saved, so lifting needs no further LLM calls

Only tree-derived labels are used here, never the oracle. Source tasks split three ways: statistics are
fit on one part, rules are chosen on another, and the reported AUC comes from a third that nothing saw.
"""
from __future__ import annotations

import ast
import itertools
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..envs import make_env
from ..envs.base import Environment
from ..metrics import auc, task_id
from .lifter import WLLifter
from .rules import RuleSet
from .sandbox import compile_source

SCORE_LEVEL = "wl1"
SMOOTHING = 2.0                 # pseudo-observations of the base rate when scoring a key
COMMON_CONSTANTS = {0, 1, 2}    # too generic to count as a hard-coded task value

WRITER_PROMPT = """You are designing a state abstraction for a search agent.

The agent counts, for each abstract state, how often it led to success or to a dead end, and reuses those counts on new tasks. Two states from different tasks should share an abstract state when they are strategically equivalent. So describe how objects relate to the goal and to each other, never their concrete values.

Domain:
{domain}

Sample states and goals:
{samples}

Write Python functions, using exactly these signatures:
  entities(state, goal): list of the objects in the state
  progress(state, goal): small integer, how far the episode has advanced
  role_<name>(x, state, goal): True/False or a short label; a property of object x
  relation_<name>(x, y, state, goal): True/False or a short label; a relation between objects x and y

Write about {n_rules} different role_ and relation_ rules, from simple to more insightful. Rules should help tell states that can still reach the goal from dead ends.

Constraints:
- Read goal parameters from `goal`. Never hard-code a value from the samples.
- Labels must come from a small fixed set. Never put concrete values into a label.
- Use plain Python, plus math, itertools and Fraction if needed. No while loops, classes or I/O.

Reply with one ```python code block and nothing else."""


@dataclass(frozen=True)
class SynthesisConfig:
    drafts: int = 1             # independent LLM calls; the best final rule set wins
    n_rules: int = 12           # candidates requested per draft
    max_selected: int = 6
    min_gain: float = 0.002     # held-out AUC gain required to add a rule
    select_share: float = 0.25  # source tasks used to choose rules
    test_share: float = 0.25    # source tasks used only for the reported AUC
    max_samples: int = 300      # states used for validation
    max_labels: int = 12        # more distinct outputs than this means concrete values leaked into labels
    max_tokens: int = 4000
    temperature: float = 0.7
    seed: int = 0
    score_level: str = SCORE_LEVEL     # the key level rules are scored with; "loc1" for large states


@dataclass(frozen=True)
class LabelledNode:
    state: Any
    env: Environment
    success: bool
    parent: Any = None      # the state it was reached from, which local keys need


@dataclass
class SynthesizedRules:
    """A frozen rule set: the LLM's code, which rules survived, and why the others did not."""
    domain: str
    model: str
    source: str
    selected: list[str]
    selection_auc: float        # what selection optimised, so optimistic
    heldout_auc: float          # on tasks unseen by selection
    report: dict[str, str]

    def rule_set(self) -> RuleSet:
        functions = compile_source(self.source)
        kept = {name: _never_raises(functions[name]) for name in self.selected}
        return RuleSet(entities=_never_raises(functions["entities"], []), progress=_never_raises(functions["progress"], 0),
                       roles={k: v for k, v in kept.items() if k.startswith("role_")},
                       relations={k: v for k, v in kept.items() if k.startswith("relation_")}, directed=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SynthesizedRules":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def _never_raises(rule, default=None):
    """Validation samples cannot cover every state, so a rule that fails later simply does not fire."""
    def safe(*args):
        try:
            return rule(*args)
        except Exception:
            return default
    return safe


def labelled_nodes(traces: list[dict]) -> list[LabelledNode]:
    nodes = []
    for trace in traces:
        env, by_id = make_env(trace["task"]), {n["id"]: n for n in trace["nodes"]}
        for n in trace["nodes"]:
            if not n["terminal"] and (n["success_below"] or n["verified_dead"]):
                parent = None if n["parent"] is None else env.parse_state(by_id[n["parent"]]["state"])
                nodes.append(LabelledNode(env.parse_state(n["state"]), env, n["success_below"], parent))
    return nodes


def split_traces(traces: list[dict], config: SynthesisConfig) -> tuple[list[dict], list[dict], list[dict]]:
    """Fit, selection and test traces, split by task so that seeds of one task stay together."""
    tasks = sorted({task_id(t["task"]) for t in traces})
    random.Random(config.seed).shuffle(tasks)
    n_select, n_test = int(len(tasks) * config.select_share), int(len(tasks) * config.test_share)
    select, test = set(tasks[:n_select]), set(tasks[n_select:n_select + n_test])
    parts: tuple[list, list, list] = ([], [], [])
    for t in traces:
        key = task_id(t["task"])
        parts[1 if key in select else 2 if key in test else 0].append(t)
    return parts


def _sample_states(nodes: list[LabelledNode], n: int, seed: int) -> list[tuple]:
    """Distinct (state, goal) pairs, shuffled so every progress level appears early."""
    unique = {(node.state, json.dumps(node.env.goal, sort_keys=True)): node for node in nodes}
    picked = list(unique.values())
    random.Random(seed).shuffle(picked)
    return [(node.state, node.env.goal) for node in picked[:n]]


def writer_prompt(domain: str, samples: list[tuple], n_rules: int, n_shown: int = 6) -> str:
    shown = "\n".join(f"state={state!r}  goal={goal!r}" for state, goal in samples[:n_shown])
    return WRITER_PROMPT.format(domain=domain, samples=shown, n_rules=n_rules)


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return max(blocks, key=len) if blocks else text


def _flatten(value) -> list:
    if isinstance(value, dict):
        return [v for item in value.values() for v in _flatten(item)]
    if isinstance(value, (list, tuple, set)):
        return [v for item in value for v in _flatten(item)]
    return [value]


def _hardcoded_values(source: str, rule: str, goal_values: set) -> set:
    """Goal values appearing as literals in `rule` or in any helper or constant it uses."""
    definitions = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            definitions[node.name] = node
        elif isinstance(node, ast.Assign):
            definitions.update({t.id: node for t in node.targets if isinstance(t, ast.Name)})
    seen, stack, constants = set(), [rule], set()
    while stack:
        name = stack.pop()
        if name in seen or name not in definitions:
            continue
        seen.add(name)
        for node in ast.walk(definitions[name]):
            if isinstance(node, ast.Constant):
                constants.add(node.value)
            elif isinstance(node, ast.Name):
                stack.append(node.id)
    return {c for c in constants if c in goal_values and c not in COMMON_CONSTANTS}


def _rule_outputs(name: str, functions: dict, samples: list[tuple]) -> list:
    rule, outputs = functions[name], []
    for state, goal in samples:
        objects = functions["entities"](state, goal)
        groups = [(x,) for x in objects] if name.startswith("role_") else itertools.permutations(objects, 2)
        outputs += [rule(*group, state, goal) for group in groups]
    return outputs


def validate(source: str, samples: list[tuple], goal_values: set, config: SynthesisConfig) -> dict[str, str | None]:
    """Rule name -> rejection reason, or None if the rule passed."""
    functions, rerun = compile_source(source), compile_source(source)
    verdicts: dict[str, str | None] = {}
    for name in functions:
        if not name.startswith(("role_", "relation_")):
            continue
        try:
            outputs, repeated = _rule_outputs(name, functions, samples), _rule_outputs(name, rerun, samples)
        except Exception as error:
            verdicts[name] = f"crashed: {type(error).__name__}: {error}"
            continue
        hardcoded = _hardcoded_values(source, name, goal_values)
        distinct = set(map(repr, outputs))
        if outputs != repeated:
            verdicts[name] = "varies between runs"
        elif hardcoded:
            verdicts[name] = f"hard-codes task values {sorted(map(str, hardcoded))}"
        elif not all(isinstance(o, (bool, str, type(None))) for o in outputs):
            verdicts[name] = "returns something other than a bool or a label"
        elif len(distinct) < 2:
            verdicts[name] = "constant on all samples"
        elif len(distinct) > config.max_labels:
            verdicts[name] = f"too many labels ({len(distinct)})"
        else:
            verdicts[name] = None
    return verdicts


def heldout_auc(rules: RuleSet, fit: list[LabelledNode], heldout: list[LabelledNode], level: str = SCORE_LEVEL) -> float:
    """How well keys fit on `fit` rank `heldout` labels, averaged within each progress value.

    Pooling across progress values would reward a key for merely knowing how far along the episode is.
    """
    lifter = WLLifter(rules, levels=(level,))
    fit = [node for node in fit if lifter.key(node.state, node.env, level, node.parent) is not None]
    heldout = [node for node in heldout if lifter.key(node.state, node.env, level, node.parent) is not None]
    counts: dict[str, list[int]] = {}
    for node in fit:
        counts.setdefault(lifter.key(node.state, node.env, level, node.parent), [0, 0])[0 if node.success else 1] += 1
    base_rate = float(np.mean([node.success for node in fit]))

    groups: dict[int, list[tuple[bool, float]]] = {}
    for node in heldout:
        pos, neg = counts.get(lifter.key(node.state, node.env, level, node.parent), (0, 0))
        score = (pos + SMOOTHING * base_rate) / (pos + neg + SMOOTHING)
        groups.setdefault(rules.progress(node.state, node.env.goal), []).append((node.success, score))

    weighted, total = 0.0, 0
    for items in groups.values():
        labels, scores = (np.array(column, float) for column in zip(*items))
        value = auc(labels, scores)
        if not np.isnan(value):
            weighted, total = weighted + value * len(items), total + len(items)
    return weighted / total if total else 0.5


def _subset(rules: RuleSet, names: list[str]) -> RuleSet:
    return RuleSet(rules.entities, rules.progress, {k: v for k, v in rules.roles.items() if k in names},
                   {k: v for k, v in rules.relations.items() if k in names}, rules.directed)


def select_rules(rules: RuleSet, fit: list[LabelledNode], heldout: list[LabelledNode],
                 config: SynthesisConfig) -> tuple[list[str], float, dict[str, float]]:
    """Greedy forward selection. Returns (chosen names, final AUC, AUC gain per chosen rule)."""
    candidates = list(rules.roles) + list(rules.relations)
    chosen, best, gains = [], heldout_auc(_subset(rules, []), fit, heldout, config.score_level), {}
    while candidates and len(chosen) < config.max_selected:
        scores = {name: heldout_auc(_subset(rules, chosen + [name]), fit, heldout, config.score_level) for name in candidates}
        name = max(scores, key=scores.get)
        if scores[name] < best + config.min_gain:
            break
        gains[name] = scores[name] - best
        best = scores[name]
        chosen.append(name)
        candidates.remove(name)
    return chosen, best, gains


def _process_draft(source: str, domain: str, model: str, samples: list[tuple], goal_values: set,
                   fit: list[LabelledNode], select: list[LabelledNode], test: list[LabelledNode],
                   config: SynthesisConfig) -> SynthesizedRules:
    functions = compile_source(source)
    missing = {"entities", "progress"} - set(functions)
    if missing:
        raise ValueError(f"draft does not define {sorted(missing)}")
    for name in ("entities", "progress"):
        if _hardcoded_values(source, name, goal_values):
            raise ValueError(f"{name} hard-codes task values")
    for state, goal in samples:     # the schema rules must always work; only role_/relation_ rules are optional
        functions["entities"](state, goal)
        int(functions["progress"](state, goal))

    verdicts = validate(source, samples, goal_values, config)
    passed = [name for name, reason in verdicts.items() if reason is None]
    candidates = RuleSet(functions["entities"], functions["progress"],
                         {n: _never_raises(functions[n]) for n in passed if n.startswith("role_")},
                         {n: _never_raises(functions[n]) for n in passed if n.startswith("relation_")}, directed=True)
    selected, score, gains = select_rules(candidates, fit, select, config)
    report = {name: f"dropped: {reason}" for name, reason in verdicts.items() if reason}
    report.update({name: "dropped: no selection gain" for name in passed if name not in selected})
    report.update({name: f"kept: selection AUC +{gain:.3f}" for name, gain in gains.items()})
    return SynthesizedRules(domain, model, source, selected, score,
                            heldout_auc(_subset(candidates, selected), fit, test, config.score_level), report)


def synthesize_rules(llm, traces: list[dict], config: SynthesisConfig = SynthesisConfig()) -> SynthesizedRules:
    """Run the whole pipeline on tree-labelled traces from one domain."""
    env = make_env(traces[0]["task"])
    fit, select, test = (labelled_nodes(part) for part in split_traces(traces, config))
    samples = _sample_states(fit, config.max_samples, config.seed)
    goal_values = {v for trace in traces for v in _flatten(make_env(trace["task"]).goal)}
    prompt = writer_prompt(type(env).describe_domain(), samples, config.n_rules)

    results, failures = [], []
    for draft in range(config.drafts):
        text, _ = llm.chat([{"role": "user", "content": prompt}], temperature=config.temperature,
                           max_tokens=config.max_tokens, sample_key=f"rules{config.seed}.{draft}")
        try:
            results.append(_process_draft(extract_code(text), env.domain, llm.model, samples, goal_values, fit, select,
                                          test, config))
        except Exception as error:      # the whole draft is unusable; other drafts may not be
            failures.append(f"draft {draft}: {type(error).__name__}: {error}")
    if not results:
        raise ValueError(f"no usable draft: {failures}")
    return max(results, key=lambda result: result.selection_auc)
