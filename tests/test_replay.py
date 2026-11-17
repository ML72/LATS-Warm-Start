"""Stored runs must replay exactly from the LLM cache. Any drift in prompts, search, lifting, memory or heuristics shows up
here, at no API cost. A case is skipped when its traces or task split are not on disk."""
import pytest

from astsearch.conditions import CONDITIONS
from astsearch.llm import LLMClient
from astsearch.paths import TASKS, Run
from astsearch.runner import load_traces, run_condition, without_tasks

from experiments.suites import SOURCES, SUITES

# (suite, condition[:memory source], tasks replayed): Blocksworld memories score every legal move, so fewer tasks
CASES = [("countdown", "cold", 15), ("countdown", "ast_propose:game24", 15), ("game24", "ast", 15),
         ("game24", "ast_propose", 15), ("game24", "rag", 15), ("game24", "heur_propose", 15), ("game24", "autohd", 15),
         ("game24", "autohd_propose", 15), ("game24_tot", "ast_propose", 15), ("blocksworld", "cold", 3),
         ("blocksworld", "ast_local_propose", 2), ("blocksworld", "ast_llm_loc1_propose", 2), ("blocksworld", "autohd", 3),
         ("blocksworld", "autohd_propose", 2), ("blocksworld", "autohd_ast_local_propose", 2)]


@pytest.mark.parametrize("suite,spec,n", CASES)
def test_replay_matches_stored_trace(suite, spec, n):
    run, name, source = Run(SUITES[suite].run), *spec.partition(":")[::2]
    stored = run.traces / f"{suite}_test_{name}{f'_from_{source}' if source else ''}_s0.jsonl"
    if not stored.exists() or not (TASKS / f"{suite}.json").exists():
        pytest.skip(f"needs {stored.name} from a previous run")
    expected = load_traces([stored])[:n]
    trees = None
    if CONDITIONS[name].memory in ("ast", "rag") or CONDITIONS[name].tiebreak:
        paths = [run.traces / f"{part}_train_cold_s0.jsonl" for part in SOURCES[source or SUITES[suite].memory]]
        trees = without_tasks(load_traces(paths), SUITES[suite].split()[1])
    traces = run_condition(name, [t["task"] for t in expected], None, LLMClient(offline=True), run, trees, seed=0,
                           workers=4, config=SUITES[suite].config)
    assert [without_completion_tokens(t) for t in traces] == [without_completion_tokens(t) for t in expected]


def without_completion_tokens(trace: dict) -> dict:
    """Before the cache kept the first reply, two processes asking one prompt at once could each keep their own
    reply's length: a stored trace may then count other completion tokens than the cached reply it replays. Prompts,
    replies and the whole search must still match exactly."""
    return {k: v for k, v in trace.items() if k != "completion_tokens"}
