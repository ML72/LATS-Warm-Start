"""The Environment interface: all that search, memory and lifting need to know about a domain."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, Hashable, TypeVar

State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action")


@dataclass(frozen=True)
class PromptTemplates:
    """`str.format` templates, filled in by search/prompts.py together with `env.prompt_fields()`."""
    propose: str            # {rules} {memory} {reflections} {state} {k}
    value: str              # {rules} {items}
    value_item: str         # {state}
    reflect: str            # {rules} {start} {trajectory}
    trajectory_step: str    # {action} {state}


class Environment(ABC, Generic[State, Action]):
    """One task of a domain. `task` is the JSON-serialisable dict stored in every trace."""

    domain: str                 # lifting rules are written once per domain
    prompts: PromptTemplates

    def __init__(self, task: dict):
        self.task = task

    # Dynamics
    @abstractmethod
    def initial_state(self) -> State: ...

    @abstractmethod
    def step(self, state: State, action: Action) -> State | None:
        """Next state, or None if the action is illegal."""

    @abstractmethod
    def legal_actions(self, state: State) -> list[Action]: ...

    @abstractmethod
    def is_terminal(self, state: State) -> bool: ...

    @abstractmethod
    def is_success(self, state: State) -> bool: ...

    # Text interface
    @abstractmethod
    def format_state(self, state: State) -> str: ...

    @abstractmethod
    def parse_state(self, text: str) -> State:
        """Inverse of format_state."""

    @abstractmethod
    def parse_actions(self, state: State, text: str) -> list[Action]:
        """Legal, de-duplicated actions found in free-form LLM output."""

    @abstractmethod
    def rules(self) -> str:
        """The task's rules in plain language, shown in every prompt."""

    def prompt_fields(self) -> dict:
        """Extra fields for the prompt templates."""
        return {}

    # What lifting and memory may see
    @property
    @abstractmethod
    def goal(self) -> dict:
        """Goal parameters passed to lifting rules. Must not contain oracle information."""

    @abstractmethod
    def exact_key(self, state: State) -> str:
        """Identity of (state, goal), used by the non-abstract `exact` memory level."""

    @classmethod
    @abstractmethod
    def describe_domain(cls) -> str:
        """Domain rules plus state, action and goal formats, shown to the LLM rule writer."""

    # Trajectory-RAG baseline
    @abstractmethod
    def describe_task(self) -> str: ...

    @abstractmethod
    def task_similarity(self, other: dict) -> float: ...

    # Evaluation only
    @abstractmethod
    def solvable(self, state: State) -> bool:
        """Exhaustive oracle. Never visible to search, memory or rule synthesis."""
