"""Domain-agnostic prompt assembly. The templates themselves belong to each environment."""
from __future__ import annotations

import re

from ..envs.base import Environment

VALUE_MAP = {"sure": 1.0, "likely": 0.5, "impossible": 0.02}
DEFAULT_VALUE = 0.3     # used when no verdict can be parsed for a state
BLOCK_VERDICT = re.compile(r"\W*(\d+)\W+(sure|likely|impossible)\W*$")
INLINE_VERDICT = re.compile(r"\W*(\d+)\W*[.:)].*(?<!not )\b(sure|likely|impossible)\W*$")


def propose_prompt(env: Environment, state, k: int, reflections: list[str], memory_text: str = "") -> str:
    lessons = ""
    if reflections:
        lessons = ("\nLessons from earlier failed attempts on this puzzle:\n"
                   + "\n".join(f"- {r}" for r in reflections) + "\n")
    return env.prompts.propose.format(rules=env.rules(), memory=memory_text, reflections=lessons,
                                      state=env.format_state(state), k=k, **env.prompt_fields())


def value_prompt(env: Environment, states: list) -> str:
    items = "\n".join(f"{i + 1}. " + env.prompts.value_item.format(state=env.format_state(s))
                      for i, s in enumerate(states))
    return env.prompts.value.format(rules=env.rules(), items=items, **env.prompt_fields())


def parse_values(text: str, n: int, default: float | None = DEFAULT_VALUE) -> list[float]:
    """Read one verdict per position. Lines of the final VERDICTS block win. Reasoning lines that end in a verdict
    fill the gaps, so a reply cut off early still yields the positions it finished."""
    lowered = text.lower()
    _, marker, block = lowered.rpartition("verdicts")
    values = [default] * n
    for pattern, lines in ((INLINE_VERDICT, lowered), (BLOCK_VERDICT, block if marker else "")):
        for line in lines.splitlines():
            match = pattern.match(line)
            if match and 1 <= int(match.group(1)) <= n:
                values[int(match.group(1)) - 1] = VALUE_MAP[match.group(2)]
    return values


def reflect_prompt(env: Environment, start, steps: list[str]) -> str:
    return env.prompts.reflect.format(rules=env.rules(), start=env.format_state(start),
                                      trajectory="\n".join(steps), **env.prompt_fields())


def trajectory_step(env: Environment, action: str, state) -> str:
    return env.prompts.trajectory_step.format(action=action, state=env.format_state(state))
