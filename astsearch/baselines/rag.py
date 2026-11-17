"""Trajectory RAG (as in CoPS): the solutions of the most similar solved train tasks are pasted into the proposal prompt."""
from __future__ import annotations

from ..envs import make_env
from ..envs.base import Environment


class TrajectoryRAG:
    def __init__(self, traces: list[dict], top_r: int = 3):
        self.bank = [(t["task"], t["solution"]) for t in traces if t["solved"]]
        self.top_r = top_r

    def prompt_text(self, env: Environment) -> str:
        ranked = sorted(self.bank, key=lambda item: -env.task_similarity(item[0]))[: self.top_r]
        if not ranked:
            return ""
        lines = ["\nSolved examples from other puzzles:"]
        lines += [f"{make_env(task).describe_task()} -> " + "; ".join(solution) for task, solution in ranked]
        return "\n".join(lines) + "\n"
