from astsearch.baselines.fixed_rules import RelationHeuristic
from astsearch.envs.arithmetic import countdown, game24
from astsearch.lifting import WLLifter
from astsearch.lifting.handwritten import ARITHMETIC_RULES
from astsearch.memory.ast_memory import ASTConfig, ASTMemory


def trace(env, state_text: str, success: bool, copies: int) -> dict:
    node = {"parent": None, "state": state_text, "terminal": False, "success_below": success,
            "verified_dead": not success}
    return {"task": env.task, "nodes": [{**node, "id": i} for i in range(copies)]}


def memory_with(*traces, config=None) -> ASTMemory:
    return ASTMemory.from_traces(list(traces), WLLifter(ARITHMETIC_RULES), config)


def test_unknown_state_returns_none():
    env = game24([1, 2])
    assert memory_with().lookup(env.make_state([3, 5]), env) is None


def test_repeated_negatives_form_a_dead_end_skeleton():
    env = game24([3, 5, 5])
    hit = memory_with(trace(env, "3 5 5", False, 4)).lookup(env.initial_state(), env)
    assert hit.dead and hit.m == 0.0 and hit.n0 == ASTConfig().dead_pseudo


def test_abstraction_carries_a_dead_end_to_a_new_target():
    source, target = game24([3, 5, 5]), countdown([4, 6, 6], 56)
    hit = memory_with(trace(source, "3 5 5", False, 4)).lookup(target.initial_state(), target)
    assert hit.dead and hit.level == "wl2"


def test_success_keeps_a_state_alive():
    env = game24([3, 8])
    memory = memory_with(trace(env, "3 8", True, 3), trace(env, "3 8", False, 1))
    hit = memory.lookup(env.initial_state(), env)
    assert not hit.dead and hit.m > 0.5


def test_positive_only_memory_never_flags_dead_ends():
    env = game24([3, 5, 5])
    memory = memory_with(trace(env, "3 5 5", False, 4), config=ASTConfig(use_negative=False))
    assert memory.lookup(env.initial_state(), env) is None


def test_heuristic_decides_two_number_states_exactly():
    heuristic = RelationHeuristic(ARITHMETIC_RULES)
    env = game24([3, 8])
    assert heuristic.lookup(env.make_state([3, 8]), env).m == 1.0
    assert heuristic.lookup(env.make_state([3, 7]), env).dead
    assert heuristic.lookup(env.make_state([24]), env) is None


def test_default_value_share_exposes_an_unread_value_function():
    from astsearch.metrics import default_value_share
    from astsearch.search.prompts import DEFAULT_VALUE
    node = {"parent": 0, "terminal": False}
    trace_ = {"nodes": [{**node, "llm_value": DEFAULT_VALUE}, {**node, "llm_value": DEFAULT_VALUE},
                        {**node, "llm_value": 1.0}, {**node, "llm_value": 0.02}]}
    assert default_value_share([trace_]) == 0.5
