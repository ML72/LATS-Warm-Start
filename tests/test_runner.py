"""Conditions, run folders and trace files."""
import pytest

from astsearch.conditions import CONDITIONS, build_memory, without_llm
from astsearch.envs.arithmetic import game24
from astsearch.llm import NullLLM
from astsearch.paths import Run
from astsearch.runner import open_run, run_condition, without_tasks, write_atomic
from astsearch.search.lats import LATSConfig


@pytest.mark.parametrize("name", ["ast_local", "ast_propose", "ast_local_posonly_propose", "autohd_ast_local_propose"])
def test_a_memory_condition_refuses_to_run_without_traces(name, tmp_path, monkeypatch):
    monkeypatch.setattr("astsearch.paths.RESULTS", tmp_path)
    with pytest.raises((ValueError, FileNotFoundError)):
        build_memory(CONDITIONS[name], "arithmetic", None, Run("x"))


def test_rag_refuses_to_run_without_traces():
    with pytest.raises(ValueError):
        run_condition("rag", [game24([3, 8]).task], None, NullLLM(), Run("x"), workers=1)


class ProposingLLM(NullLLM):
    """Proposes the same eight distinct moves at every state, and records its prompts."""

    def __init__(self):
        self.prompts = []

    def chat(self, messages, **kwargs):
        self.prompts.append(messages[0]["content"])
        return "1 + 2\n1 + 3\n1 + 4\n2 + 3\n2 + 4\n3 + 4\n2 * 3\n3 * 4", super().chat(messages)[1]


def test_a_condition_can_set_its_own_number_of_llm_proposals():
    llm = ProposingLLM()
    trace = run_condition("cold_k7", [game24([1, 2, 3, 4]).task], None, llm, Run("x"), workers=1,
                          config=LATSConfig(max_expansions=1))[0]
    assert "Propose 7 different" in llm.prompts[0] and len(trace["nodes"]) == 1 + 7


def test_zero_token_controls_replace_the_llm_with_random_proposals():
    control = without_llm(CONDITIONS["ast_propose"])
    assert control.proposers == (("random", 5), ("memory", 2)) and control.memory == "ast"


def test_write_atomic_leaves_no_partial_file(tmp_path):
    path = tmp_path / "sub" / "trace.jsonl"
    write_atomic(path, "complete")
    assert path.read_text() == "complete" and [p.name for p in path.parent.iterdir()] == ["trace.jsonl"]


def test_processes_starting_together_do_not_collide_on_settings(tmp_path, monkeypatch):
    monkeypatch.setattr("astsearch.paths.RESULTS", tmp_path)
    path = Run("x").root / "settings.json"
    open_run(Run("x"), "model-a", LATSConfig(), offline=True)
    before = path.stat().st_mtime_ns
    open_run(Run("x"), "model-a", LATSConfig(), offline=True)
    assert path.stat().st_mtime_ns == before


def test_a_run_folder_refuses_mixed_settings(tmp_path, monkeypatch):
    monkeypatch.setattr("astsearch.paths.RESULTS", tmp_path)
    open_run(Run("x"), "model-a", LATSConfig(), offline=True)
    with pytest.raises(SystemExit):
        open_run(Run("x"), "model-b", LATSConfig(), offline=True)
    with pytest.raises(SystemExit):
        open_run(Run("x"), "model-a", LATSConfig(value_tokens_per_state=600), offline=True)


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


def test_a_sized_memory_source_keeps_the_first_train_tasks(tmp_path, monkeypatch):
    import json

    from experiments.suites import memory_trees

    monkeypatch.setattr("astsearch.paths.RESULTS", tmp_path)
    run = Run("x")
    run.traces.mkdir(parents=True)
    tasks = [game24([1, 2, 3, n]).task for n in (4, 5, 6, 7, 8)]
    traces = [{"task": t, "nodes": []} for t in (tasks[0], tasks[0], tasks[1], tasks[2], tasks[3], tasks[4])]
    (run.traces / "game24_train_cold_s0.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    assert memory_trees("game24@2", [], None, run, 1) == traces[:3]
    assert len(memory_trees("game24", [], None, run, 1)) == 6
    with pytest.raises(SystemExit):
        memory_trees("game24@6", [], None, run, 1)
