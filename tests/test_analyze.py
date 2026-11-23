"""The primary family of comparisons, and what search spent its expansions on."""
from experiments.analyze import PRIMARY, PRIMARY_BUDGET, attribution, primary


def test_the_primary_family_is_corrected_on_its_own_and_lists_what_is_missing():
    a, b = PRIMARY[0]
    row = {"effect": 0.1, "ci95": [0.0, 0.2], "p": 0.01, "p_holm": 0.5}
    rows = {f"game24/{a} vs {b}@{PRIMARY_BUDGET}": dict(row), f"game24/{a} vs {b}@10": dict(row)}
    family = primary(rows)["game24"]
    assert family["comparisons"] == {f"{a} vs {b}": {**row, "p_holm": 0.01}}
    assert len(family["missing"]) == len(PRIMARY) - 1 and rows[f"game24/{a} vs {b}@{PRIMARY_BUDGET}"]["p_holm"] == 0.5


class FakeTraces:
    """The part of analyze.Traces that attribution reads: one suite, one condition, one seed."""

    def __init__(self, traces):
        self.traces = traces

    def suites(self):
        return ["game24"]

    def conditions(self, suite):
        return ["ast_local_propose"]

    def seeds(self, suite, condition):
        return [self.traces]


def node(id, parent, source, expanded=False, success=False):
    return {"id": id, "parent": parent, "source": source, "expanded": expanded, "success": success}


def test_attribution_counts_expansions_by_proposer_over_all_trees():
    solved = {"solved": True, "nodes": [node(0, None, None, expanded=True), node(1, 0, "memory", expanded=True),
                                        node(2, 0, "llm"), node(3, 1, "llm", success=True)]}
    unsolved = {"solved": False, "nodes": [node(0, None, None, expanded=True), node(1, 0, "memory"),
                                           node(2, 0, "llm", expanded=True)]}
    tally = attribution(FakeTraces([solved, unsolved]))["game24"]["ast_local_propose"]
    assert (tally["solved"], tally["moves"], tally["moves_from_memory"], tally["solved_with_a_non_llm_move"]) == (1, 2, 1, 1)
    assert tally["search"] == {"expansions_of_memory": 1, "expansions_of_llm": 1}
