from types import SimpleNamespace

from astsearch.envs.arithmetic import countdown, game24
from astsearch.lifting import WLLifter
from astsearch.lifting.handwritten import ARITHMETIC_RULES
from astsearch.lifting.rules import RuleSet, combined_label


def test_states_from_different_tasks_share_abstract_keys():
    lifter = WLLifter(ARITHMETIC_RULES)
    a, b = game24([3, 5, 5]), countdown([4, 6, 6], 56)
    keys_a, keys_b = ({lv: lifter.key(env.initial_state(), env, lv) for lv in lifter.levels} for env in (a, b))
    assert keys_a["exact"] != keys_b["exact"]
    assert all(keys_a[level] == keys_b[level] for level in ("wl2", "wl1", "wl0"))


def test_closes_separates_otherwise_similar_states():
    lifter = WLLifter(ARITHMETIC_RULES)
    env = game24([3, 8])
    assert lifter.key(env.make_state([3, 8]), env, "wl1") != lifter.key(env.make_state([3, 7]), env, "wl1")


def test_without_drops_rules_for_ablations():
    assert set(ARITHMETIC_RULES.without("closes", "mkdiv").relations) == {"eq"}


def test_combined_label_uses_strings_and_rule_names():
    rules = {"flag": lambda: True, "off": lambda: False, "none": lambda: None, "kind": lambda: "big"}
    assert combined_label(rules) == "big,flag"


def test_directed_rules_see_edge_orientation():
    rules = RuleSet(entities=lambda state, goal: list(state), progress=lambda state, goal: len(state),
                    roles={"role": lambda x, state, goal: x[0]},
                    relations={"on": lambda x, y, state, goal: (x, y) == state[:2]}, directed=True)
    env = SimpleNamespace(goal={}, exact_key=str)
    lifter = WLLifter(rules, levels=("wl1",))
    assert lifter.key(("a1", "b1"), env, "wl1") != lifter.key(("b1", "a1"), env, "wl1")
