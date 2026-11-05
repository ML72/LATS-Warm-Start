"""To add a domain: subclass Environment and register it here."""
from .arithmetic import Countdown, Game24
from .base import Environment, PromptTemplates

ENVIRONMENTS: dict[str, type[Environment]] = {"game24": Game24, "countdown": Countdown}


def make_env(task: dict) -> Environment:
    return ENVIRONMENTS[task["env"]](task)
