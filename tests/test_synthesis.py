import itertools

from astsearch.envs.arithmetic import game24
from astsearch.lifting import WLLifter
from astsearch.lifting.synthesis import SynthesisConfig, SynthesizedRules, split_traces, synthesize_rules
from astsearch.llm import Usage
from astsearch.sandbox import extract_code

CANDIDATES = """```python
def entities(state, goal):
    return list(state)

def progress(state, goal):
    return len(state)

def role_below_target(x, state, goal):
    return x < goal["target"]

def relation_reaches(x, y, state, goal):
    results = {x + y, x - y, y - x, x * y, x / y, y / x}
    return goal["target"] in results

def role_crashes(x, state, goal):
    return 1 / (x - x)

def role_hardcoded(x, state, goal):
    return x == 24

def role_via_helper(x, state, goal):
    return _uses_literal(x)

def _uses_literal(x):
    return x < 24

def role_constant(x, state, goal):
    return True

def role_leaks_value(x, state, goal):
    return str(x)
```"""


class FakeWriter:
    model = "fake"

    def __init__(self):
        self.prompts = []

    def chat(self, messages, **_):
        self.prompts.append(messages[0]["content"])
        return CANDIDATES, Usage(1, 0)


def labelled_traces(n_tasks: int = 40) -> list[dict]:
    """Two-number states labelled as a search would label them; each trace mimics one task's tree."""
    pairs = list(itertools.combinations_with_replacement(range(1, 25), 2))
    traces = []
    for i in range(n_tasks):
        env = game24([1, 2, 3, 4 + i])
        nodes = []
        for j, pair in enumerate(pairs[i::n_tasks]):
            state = env.make_state(pair)
            alive = env.solvable(state)
            nodes.append({"id": j, "parent": None, "state": env.format_state(state), "terminal": False,
                          "success_below": alive, "verified_dead": not alive})
        traces.append({"task": env.task, "nodes": nodes})
    return traces


def run(writer=None) -> SynthesizedRules:
    return synthesize_rules(writer or FakeWriter(), labelled_traces(), SynthesisConfig(max_samples=100))


def test_validation_drops_each_kind_of_bad_rule():
    report = run().report
    assert report["role_crashes"].startswith("dropped: crashed")
    assert "hard-codes" in report["role_hardcoded"]
    assert "hard-codes" in report["role_via_helper"]
    assert report["role_constant"] == "dropped: constant on all samples"
    assert "too many labels" in report["role_leaks_value"]


def test_selection_keeps_the_rule_that_predicts_labels():
    rules = run()
    assert "relation_reaches" in rules.selected
    assert rules.selection_auc > 0.95 and rules.heldout_auc > 0.95


def test_writer_never_sees_oracle_information():
    writer = FakeWriter()
    run(writer)
    assert "n_solutions" not in writer.prompts[0] and "oracle" not in writer.prompts[0]


def test_frozen_rules_round_trip_without_an_llm(tmp_path):
    rules = run()
    rules.save(tmp_path / "rules.json")
    env = game24([3, 8])
    lifter = WLLifter(SynthesizedRules.load(tmp_path / "rules.json").rule_set(), levels=("wl1",))
    assert lifter.key(env.make_state([3, 8]), env, "wl1") != lifter.key(env.make_state([3, 7]), env, "wl1")


def test_a_rule_that_fails_on_an_unseen_state_does_not_fire():
    env = game24([3, 8])
    lifter = WLLifter(run().rule_set(), levels=("wl1",))
    assert lifter.key(env.make_state([0, 0]), env, "wl1")      # x / y raises here


def test_extract_code_handles_fences_and_plain_text():
    assert extract_code("intro\n```python\nx = 1\n```\nbye") == "x = 1\n"
    assert extract_code("x = 1") == "x = 1"


def test_synthesis_splits_by_task_so_seeds_stay_together():
    traces = [{"task": game24([1, 2, 3, i]).task, "seed": seed} for i in range(1, 13) for seed in (0, 1)]
    parts = split_traces(traces, SynthesisConfig())
    assert all(parts) and sum(map(len, parts)) == len(traces)
    tasks = [{tuple(t["task"]["numbers"]) for t in part} for part in parts]
    assert not (tasks[0] & tasks[1] or tasks[0] & tasks[2] or tasks[1] & tasks[2])
