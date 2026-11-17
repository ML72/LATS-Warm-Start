"""To add a domain: subclass Environment and register it here."""
from .arithmetic import Countdown, Game24
from .base import Environment, PromptTemplates
from .blocksworld import Blocksworld

ENVIRONMENTS: dict[str, type[Environment]] = {"game24": Game24, "countdown": Countdown, "blocksworld": Blocksworld}


def make_env(task: dict) -> Environment:
    return ENVIRONMENTS[task["env"]](task)
