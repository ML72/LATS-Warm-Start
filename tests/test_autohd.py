"""The AutoHD baseline: heuristic checks, the fitness search, the warm-start scorer and best-first search."""
import math

from astsearch.baselines.autohd import (AutoHDConfig, LLMHeuristic, best_first_expansions, check, sample_states,
                                        synthesize_heuristic)
from astsearch.envs.blocksworld import Blocksworld, BWState
from astsearch.sandbox import compile_source
from astsearch.llm import Usage
from astsearch.search.best_first import BestFirst
from astsearch.search.lats import LATSConfig
from astsearch.tracing import result_to_dict

GOAL_COUNT = '''
def heuristic(state, goal):
    below = {}
    for stack in goal["stacks"]:
        for i, block in enumerate(stack):
            below[block] = stack[i - 1] if i else None
    away = 0
    for stack in state.stacks:
        ok = True
        for i, block in enumerate(stack):
            ok = ok and below[block] == (stack[i - 1] if i else None)
            away += not ok
    return float("inf") if away > state.moves_left else away
'''


def task(init, goal, moves) -> Blocksworld:
    return Blocksworld({"env": "blocksworld", "init": init, "goal": goal, "moves": moves})


SWAP = task([["A", "D"], ["C", "B"]], [["A", "B"], ["C", "D"]], 3)      # needs one detour


def samples():
    return sample_states([SWAP, task([["A", "B", "C"]], [["C", "B", "A"]], 3)], 30, seed=0)


def test_check_accepts_a_sound_heuristic_and_names_what_is_wrong_with_others():
    goal_values = {"A", "B", "C", "D"}
    assert check(GOAL_COUNT, samples(), goal_values, max_ms=50) is None
    assert check("def heuristic(state, goal):\n    return 1 / 0", samples(), goal_values, 50).startswith("crashed")
    assert check("def heuristic(state, goal):\n    return 3", samples(), goal_values, 50) == "constant on all samples"
    assert check("def heuristic(state, goal):\n    return -state.moves_left", samples(), goal_values, 50).startswith(
        "returns a negative")
    assert check("def heuristic(state, goal):\n    return 'far'", samples(), goal_values, 50).startswith("returns something")
    assert check("def h(state, goal):\n    return 1", samples(), goal_values, 50) == "defines no heuristic(state, goal)"


def test_best_first_solves_with_a_good_heuristic_within_the_cap():
    function = compile_source(GOAL_COUNT)["heuristic"]
    expansions = best_first_expansions(function, SWAP, cap=50)
    assert expansions is not None and expansions >= 3
    assert best_first_expansions(function, SWAP, cap=1) is None


def test_scores_map_to_m_and_infinity_to_a_dead_end():
    scorer = LLMHeuristic(compile_source(GOAL_COUNT)["heuristic"])
    start = SWAP.initial_state()
    hit = scorer.lookup(start, SWAP)
    assert math.isclose(hit.m, 1 / (1 + 2)) and not hit.dead     # B and D are misplaced
    assert scorer.lookup(BWState(start.stacks, moves_left=1), SWAP).dead     # two misplaced blocks, one move left
    assert LLMHeuristic(lambda state, goal: 1 / 0).lookup(start, SWAP) is None


class FakeWriter:
    """Writes the goal-count heuristic, except that draft init0 is constant and gets rejected."""
    model = "fake"

    def __init__(self):
        self.keys = []

    def chat(self, messages, **kwargs):
        self.keys.append(kwargs["sample_key"])
        if kwargs["sample_key"].endswith(".init0"):
            return "```python\ndef heuristic(state, goal):\n    return 1\n```", Usage(1, 0)
        return f"Counts misplaced blocks.\n```python\n{GOAL_COUNT}\n```", Usage(1, 0)


def test_synthesis_evolves_from_survivors_and_keeps_the_best():
    tasks = [SWAP.task, task([["A", "B", "C"]], [["C", "B", "A"]], 3).task]
    writer = FakeWriter()
    result = synthesize_heuristic(writer, tasks, AutoHDConfig(initial=2, generations=1, validation_tasks=2, n_samples=20))
    assert len(set(writer.keys)) == len(writer.keys)             # every draft is a fresh sample
    by_name = {c["name"]: c for c in result.candidates}
    assert by_name["init0"]["rejected"] == "constant on all samples"
    assert {"g1.refine.0", "g1.rethink.0"} <= set(by_name)        # one survivor, refined and rethought
    assert result.best != "init0" and "def heuristic" in result.source


class ScriptedLLM:
    """Proposes the same lines at every state; LATS-style parsing keeps only the legal ones."""
    model = "fake"

    def chat(self, messages, **_):
        return "move D onto table\nmove B onto A\nmove D onto C\nmove B onto D\nmove D onto B", Usage(1, 0, 10, 5)


def test_best_first_search_follows_the_heuristic_and_writes_a_trace():
    scorer = LLMHeuristic(compile_source(GOAL_COUNT)["heuristic"])
    result = BestFirst(ScriptedLLM(), LATSConfig(max_expansions=10), scorer).run(SWAP)
    assert result.solved and result.expansions_to_solve == 3
    trace = result_to_dict(result, SWAP)
    assert trace["solved"] and all(n["llm_value"] is None for n in trace["nodes"])
    assert trace["prompt_tokens"] == 10 * result.expansions
