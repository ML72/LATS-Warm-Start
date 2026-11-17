"""One regression test per bug found in the audit and code review, so none can quietly return."""
from argparse import Namespace

import pytest

from astsearch.envs.arithmetic import countdown, game24, make_large_countdown_tasks, tot_tasks
from astsearch.experiment import CONDITIONS, build_memory, open_run, run_condition, without_tasks, write_atomic
from astsearch.lifting.synthesis import SynthesisConfig, split_traces
from astsearch.llm import NullLLM
from astsearch.paths import Run
from astsearch.search.lats import LATS, LATSConfig
from astsearch.search.prompts import DEFAULT_VALUE, VALUE_MAP, parse_values
from astsearch.search.proposers import RandomProposer
from astsearch.tracing import result_to_dict

SURE, LIKELY, DEAD = VALUE_MAP["sure"], VALUE_MAP["likely"], VALUE_MAP["impossible"]


# Value parsing: the model reasons first, and every verdict must still be read correctly.
def test_verdict_block_wins_over_reasoning():
    text = "1. Numbers: 3 8. 3*8=24. **Sure**.\n2. 2 3: nothing works, impossible\n\nVERDICTS\n1: sure\n2: impossible"
    assert parse_values(text, 2) == [SURE, DEAD]


def test_reply_cut_off_before_the_block_keeps_finished_positions():
    text = "1. Numbers: 2, 26. 26-2=24. **Sure**.\n2. Numbers: 8, 65. None are 24. **Impossible**.\n3. Numbers: 6 12 2"
    assert parse_values(text, 3) == [SURE, DEAD, DEFAULT_VALUE]


@pytest.mark.parametrize("line", ["1: unlikely", "1: not sure", "1: unsure", "1. this is not sure"])
def test_negated_verdicts_are_not_read_as_the_opposite(line):
    assert parse_values(line, 1) == [DEFAULT_VALUE]
    assert parse_values("VERDICTS\n" + line, 1) == [DEFAULT_VALUE]


def test_arithmetic_lines_are_not_mistaken_for_positions():
    assert parse_values("3 - 2 = 1, sure", 3) == [DEFAULT_VALUE] * 3


def test_markdown_verdicts_are_read():
    assert parse_values("VERDICTS\n**1**: sure\n2. **Likely**\n3) impossible", 3) == [SURE, LIKELY, DEAD]


def test_out_of_range_indices_are_ignored():
    assert parse_values("VERDICTS\n7: sure", 2) == [DEFAULT_VALUE] * 2


def test_value_budget_leaves_room_to_reason():
    assert LATSConfig().value_tokens_per_state >= 200


# Labels: no proposals is no evidence.
class FixedLLM:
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


# Search: a state already in the tree is not searched again.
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


# Controls: one unlucky draw must not be shared by every task.
def test_random_proposals_differ_between_tasks_with_the_same_state():
    proposer = RandomProposer(3, seed=0)
    state_text = "3 5 7"
    draws = set()
    for numbers in ([3, 5, 7, 1], [3, 5, 7, 2], [3, 5, 7, 3], [3, 5, 7, 4], [3, 5, 7, 6]):
        env = game24(numbers)
        draws.add(tuple(map(str, proposer.propose(env, env.parse_state(state_text), []))))
    assert len(draws) > 1


# Experiment plumbing.
@pytest.mark.parametrize("name", ["ast", "ast_propose", "ast_posonly"])
def test_a_memory_condition_refuses_to_run_without_traces(name):
    with pytest.raises(ValueError):
        build_memory(CONDITIONS[name], "arithmetic", None)


def test_rag_refuses_to_run_without_traces():
    with pytest.raises(ValueError):
        run_condition("rag", [game24([3, 8]).task], None, NullLLM(), workers=1)


def test_write_atomic_leaves_no_partial_file(tmp_path):
    path = tmp_path / "sub" / "trace.jsonl"
    write_atomic(path, "complete")
    assert path.read_text() == "complete" and [p.name for p in path.parent.iterdir()] == ["trace.jsonl"]


def test_processes_starting_together_do_not_collide_on_settings(tmp_path, monkeypatch):
    monkeypatch.setattr("astsearch.paths.RESULTS", tmp_path)
    args = Namespace(run="x", model="model-a", offline=True)
    path = tmp_path / "x" / "settings.json"
    open_run(args)
    before = path.stat().st_mtime_ns
    open_run(args)
    assert path.stat().st_mtime_ns == before


def test_a_run_folder_refuses_mixed_settings(tmp_path, monkeypatch):
    monkeypatch.setattr("astsearch.paths.RESULTS", tmp_path)
    open_run(Namespace(run="x", model="model-a", offline=True))
    open_run(Namespace(run="x", model="model-a", offline=True))
    with pytest.raises(SystemExit):
        open_run(Namespace(run="x", model="model-b", offline=True))


def test_seed_traces_skip_conditions_that_extend_the_name(tmp_path, monkeypatch):
    monkeypatch.setattr("astsearch.paths.RESULTS", tmp_path)
    run = Run("x")
    run.traces.mkdir(parents=True)
    for stem in ("s_test_a_s0", "s_test_a_s1", "s_test_a_support_s0", "s_test_ab_s0"):
        (run.traces / f"{stem}.jsonl").touch()
    assert [p.stem for p in run.seed_traces("s_test_a")] == ["s_test_a_s0", "s_test_a_s1"]


def test_without_tasks_removes_test_puzzles_from_a_memory():
    traces = [{"task": game24([1, 2, 3, 4]).task}, {"task": game24([4, 3, 2, 1]).task}, {"task": game24([5, 6, 7, 8]).task}]
    assert without_tasks(traces, [game24([2, 1, 4, 3]).task]) == traces[2:]


def test_synthesis_splits_by_task_so_seeds_stay_together():
    traces = [{"task": game24([1, 2, 3, i]).task, "seed": seed} for i in range(1, 13) for seed in (0, 1)]
    parts = split_traces(traces, SynthesisConfig())
    assert all(parts) and sum(map(len, parts)) == len(traces)
    tasks = [{tuple(t["task"]["numbers"]) for t in part} for part in parts]
    assert not (tasks[0] & tasks[1] or tasks[0] & tasks[2] or tasks[1] & tasks[2])


# New task sources.
def test_tot_tasks_reads_the_published_split():
    csv_text = "Rank,Puzzles,AMT (s),Solved rate\n900,1 1 1 8,1,1\n901,1 1 4 6,1,1\n1000,3 3 8 8,1,1\n1001,1 2 3 4,1,1\n"
    tasks = tot_tasks(csv_text)
    assert [t["numbers"] for t in tasks] == [[1, 1, 4, 6], [3, 3, 8, 8]] and all(t["env"] == "game24" for t in tasks)


def test_large_countdown_tasks_are_solvable_and_hard():
    tasks = make_large_countdown_tasks(4, seed=0)
    assert {len(t["numbers"]) for t in tasks} == {5, 6}
    for t in tasks:
        env = countdown(t["numbers"], t["target"])
        assert env.solvable(env.initial_state()) and t["solvable_first_move_share"] <= 0.25
