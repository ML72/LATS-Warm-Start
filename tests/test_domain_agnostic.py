"""LATS, memory, proposers and lifting on a domain with no numbers and no target."""
from astsearch.envs.base import Environment, PromptTemplates
from astsearch.lifting import WLLifter
from astsearch.lifting.rules import RuleSet
from astsearch.llm import Usage
from astsearch.memory.ast_memory import ASTMemory
from astsearch.search.lats import LATS, LATSConfig
from astsearch.search.proposers import MemoryProposer
from astsearch.tracing import result_to_dict


class Corridor(Environment[tuple, str]):
    """Walk to the goal room before the moves run out. State: (room, moves left)."""

    domain = "corridor"
    prompts = PromptTemplates(propose="{rules}{memory}{reflections} at {state}, give {k}", value="{rules} judge {items}",
                              value_item="{state}", reflect="{rules} {start} {trajectory}",
                              trajectory_step="{action}->{state}")
    ROOMS = {"a": {"go_b": "b", "go_x": "x"}, "b": {"go_goal": "goal", "go_x": "x"}, "x": {"stay": "x"}}

    def initial_state(self):
        return ("a", self.task["moves"])

    def step(self, state, action):
        room, moves = state
        target = self.ROOMS.get(room, {}).get(action)
        return None if target is None else (target, moves - 1)

    def legal_actions(self, state):
        return list(self.ROOMS.get(state[0], {}))

    def is_terminal(self, state):
        return state[0] == "goal" or state[1] == 0

    def is_success(self, state):
        return state[0] == "goal"

    def format_state(self, state):
        return f"{state[0]}:{state[1]}"

    def parse_state(self, text):
        room, moves = text.split(":")
        return (room, int(moves))

    def parse_actions(self, state, text):
        return [word for word in text.split() if word in self.legal_actions(state)]

    def rules(self):
        return "Reach the goal room."

    @property
    def goal(self):
        return {"room": "goal"}

    def exact_key(self, state):
        return self.format_state(state)

    @classmethod
    def describe_domain(cls):
        return "A corridor of rooms."

    def describe_task(self):
        return "corridor"

    def task_similarity(self, other):
        return 1.0

    def solvable(self, state):
        return self.is_success(state) or (not self.is_terminal(state) and any(
            self.solvable(self.step(state, a)) for a in self.legal_actions(state)))


RULES = RuleSet(entities=lambda state, goal: [state[0]], progress=lambda state, goal: state[1],
                roles={"room": lambda x, state, goal: x}, relations={})


class TrapLLM:
    """Only ever proposes walking into the trap room."""

    def chat(self, messages, **_):
        prompt = messages[0]["content"]
        return ("1: likely\n2: likely" if "judge" in prompt else "go_x stay"), Usage(1, 1)


def test_cold_search_fails_and_labels_a_foreign_domain():
    env = Corridor({"env": "corridor", "moves": 3})
    result = LATS(TrapLLM(), LATSConfig(max_expansions=6)).run(env)
    assert not result.solved
    assert any(n["verified_dead"] for n in result_to_dict(result, env)["nodes"])


def test_memory_proposals_rescue_search_in_a_foreign_domain():
    env = Corridor({"env": "corridor", "moves": 3})
    memory = ASTMemory(WLLifter(RULES))
    for level in memory.lifter.levels:
        memory.stats[memory.lifter.key(("b", 2), env, level)][0] += 3
    agent = LATS(TrapLLM(), LATSConfig(max_expansions=6), memory, [MemoryProposer(memory, 2)])
    agent.run(env)
    assert any(n.source == "memory" and n.state[0] == "b" for n in agent.nodes)
