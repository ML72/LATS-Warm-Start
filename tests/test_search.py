"""LATS: tree-derived labels, repeated states and random proposals."""
from astsearch.envs.arithmetic import game24
from astsearch.llm import NullLLM
from astsearch.search.lats import LATS, LATSConfig
from astsearch.search.proposers import RandomProposer
from astsearch.tracing import result_to_dict


class FixedLLM:
    """Gives the same proposals at every state and the same verdicts for every batch."""

    def __init__(self, proposals: str = "", values: str = ""):
        self.proposals, self.values, self.prompts = proposals, values, []

    def chat(self, messages, **_):
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        return (self.values if "judging positions" in prompt else self.proposals), NullLLM().chat(messages)[1]

    def spent_usd(self):
        return 0.0


def test_a_node_without_usable_proposals_is_not_labelled_dead():
    env = game24([3, 8])
    trace = result_to_dict(LATS(FixedLLM("no moves here"), LATSConfig()).run(env), env)
    assert trace["nodes"][0]["expanded"] and not trace["nodes"][0]["verified_dead"]


def test_failed_children_still_mark_a_node_dead():
    env = game24([3, 7])
    trace = result_to_dict(LATS(FixedLLM("3 + 7\n7 - 3\n3 * 7"), LATSConfig()).run(env), env)
    assert trace["nodes"][0]["verified_dead"]


def test_repeated_states_are_not_expanded_twice():
    env = game24([1, 2, 3, 4])
    proposals = "1 + 2\n2 + 1\n3 + 3\n1 * 3\n3 + 4\n4 + 3\n1 + 3\n3 + 1\n2 * 3\n2 + 2\n6 + 3\n3 + 6\n4 + 2\n2 + 4"
    agent = LATS(FixedLLM(proposals), LATSConfig(max_expansions=15))
    agent.run(env)
    expanded = [n.state for n in agent.nodes if n.expanded]
    assert len(expanded) == len(set(expanded))


def test_repeated_states_cost_no_value_call():
    llm = FixedLLM("1 + 2\n1 + 3", "VERDICTS\n1: likely\n2: likely")
    LATS(llm, LATSConfig(max_expansions=8)).run(game24([1, 2, 3, 3]))
    value_prompts = [p for p in llm.prompts if "judging positions" in p]
    assert len(value_prompts) == len(set(value_prompts))


def test_random_proposals_differ_between_tasks_with_the_same_state():
    """Otherwise one unlucky draw for a common state would fail every task that reaches it."""
    proposer = RandomProposer(3, seed=0)
    draws = set()
    for numbers in ([3, 5, 7, 1], [3, 5, 7, 2], [3, 5, 7, 3], [3, 5, 7, 4], [3, 5, 7, 6]):
        env = game24(numbers)
        draws.add(tuple(map(str, proposer.propose(env, env.parse_state("3 5 7"), []))))
    assert len(draws) > 1
