"""Stored runs must replay exactly. Any drift in prompts, search or lifting shows up here, at no API cost."""
import pytest

from astsearch.experiment import load_traces, run_condition
from astsearch.llm import LLMClient
from astsearch.paths import Run

RUN = Run()

RUNS = [("cold", "countdown_test_cold_s0", None),
        ("rag", "countdown_test_rag_from_game24_s0", "game24_train_cold_s0"),
        ("ast", "countdown_test_ast_from_game24_s0", "game24_train_cold_s0"),
        ("ast_propose", "countdown_test_ast_propose_from_game24_s0", "game24_train_cold_s0"),
        ("cold_random2", "countdown_test_cold_random2_s0", None)]


@pytest.mark.parametrize("condition,stored,memory", RUNS)
def test_replay_matches_stored_trace(condition, stored, memory):
    if not (RUN.traces / f"{stored}.jsonl").exists():
        pytest.skip(f"needs {stored} from a previous run")
    expected = load_traces([RUN.traces / f"{stored}.jsonl"])[:15]
    memory_traces = load_traces([RUN.traces / f"{memory}.jsonl"]) if memory else None
    traces = run_condition(condition, [t["task"] for t in expected], None, LLMClient(offline=True), memory_traces,
                           seed=0, workers=4)
    assert traces == expected
