"""Stored runs must replay exactly from the LLM cache. Any drift in prompts, search, lifting, memory or heuristics shows up
here, at no API cost. A case is skipped when its traces or task split are not on disk."""
import pytest

from astsearch.conditions import CONDITIONS
from astsearch.llm import LLMClient
from astsearch.paths import TASKS, Run
from astsearch.runner import load_traces, run_condition, without_tasks

from experiments.suites import SOURCES, SUITES

# (suite, condition, tasks replayed): Blocksworld memories score every legal move, so fewer tasks
CASES = [("game24", "cold", 15), ("game24", "ast_local_propose", 15), ("game24", "ast_propose", 15),
         ("game24", "rag", 15), ("game24", "heur_propose", 15), ("game24", "autohd", 15), ("game24", "autohd_propose", 15),
         ("blocksworld_heldout", "cold", 3), ("blocksworld_heldout", "ast_local_propose", 2),
         ("blocksworld_heldout", "ast_llm_loc1_propose", 2), ("blocksworld_heldout", "autohd", 3),
         ("blocksworld_heldout", "autohd_propose", 2), ("blocksworld_heldout", "autohd_ast_local_propose", 2)]


@pytest.mark.parametrize("suite,name,n", CASES)
def test_replay_matches_stored_trace(suite, name, n):
    run = Run(SUITES[suite].run)
    stored = run.traces / f"{suite}_test_{name}_s0.jsonl"
    if not stored.exists() or not (TASKS / f"{suite}.json").exists():
        pytest.skip(f"needs {stored.name} from a previous run")
    expected = load_traces([stored])[:n]
    trees = None
    if CONDITIONS[name].memory in ("ast", "rag") or CONDITIONS[name].tiebreak:
        paths = [run.traces / f"{part}_train_cold_s0.jsonl" for part in SOURCES[SUITES[suite].memory]]
        trees = without_tasks(load_traces(paths), SUITES[suite].split()[1])
    traces = run_condition(name, [t["task"] for t in expected], None, LLMClient(offline=True), run, trees, seed=0,
                           workers=4, config=SUITES[suite].config)
    assert traces == expected
