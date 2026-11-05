"""The lifting rule schema: what a domain contributes to the abstraction."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

Entities = Callable[[Any, dict], list]              # (state, goal) -> objects
Progress = Callable[[Any, dict], int]               # (state, goal) -> how far along the episode is
Role = Callable[[Any, Any, dict], Any]              # (x, state, goal) -> bool or short label
Relation = Callable[[Any, Any, Any, dict], Any]     # (x, y, state, goal) -> bool or short label


@dataclass(frozen=True)
class RuleSet:
    """Rules are keyed by name. Labels must describe objects relative to the goal, never concrete values,
    or states from different tasks will not share abstract keys."""
    entities: Entities
    progress: Progress
    roles: Mapping[str, Role]
    relations: Mapping[str, Relation]
    directed: bool = False      # True: relation(x, y) may differ from relation(y, x)

    def without(self, *names: str) -> "RuleSet":
        """Copy without the named rules, for ablations."""
        return replace(self, roles={k: v for k, v in self.roles.items() if k not in names},
                       relations={k: v for k, v in self.relations.items() if k not in names})


def combined_label(rules: Mapping[str, Callable], *args) -> str:
    """Join the labels of all rules that fire. A string is its own label; other truthy values give the rule's name."""
    labels = set()
    for name, rule in rules.items():
        value = rule(*args)
        if value:
            labels.add(value if isinstance(value, str) else name)
    return ",".join(sorted(labels))
