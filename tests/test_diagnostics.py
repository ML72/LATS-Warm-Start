"""Diagnostics that need no traces: dead-end AUC on the states a memory matches."""
import numpy as np

from experiments.diagnostics import _matched


def test_matched_scores_only_states_the_memory_matched_and_mixes_q_as_lats_does():
    # Two progress values; the memory matches every state but the last, which it would rank wrongly.
    table = {"y": np.array([1, 0, 1, 0, 1, 0, 0]), "progress": np.array([1, 1, 1, 2, 2, 2, 2]),
             "llm": np.array([1.0, 0.5, 0.5, 1.0, 0.02, 0.5, 1.0]),
             "mem": np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.99]), "mem_n0": np.array([4, 4, 4, 4, 4, 4, 0.0])}
    out = _matched(table, "mem")
    assert out["states"] == 6
    assert out["memory"] == 1.0                     # the unmatched state, ranked wrongly, is left out
    assert out["llm"] == (0.75 * 3 + 0.0 * 3) / 6   # one tie at progress 1, every pair wrong at progress 2
    assert out["fresh_q"] == 1.0                    # four pseudo-visits of m outweigh one visit of the value
