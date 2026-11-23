"""Scaled-up Blocksworld: dynamics, parsing, the optimal-length oracle, task generation, lifting and the fixed rule."""
import random
import string

import pytest

from astsearch.baselines.fixed_rules import GoalCountHeuristic
from astsearch.conditions import Condition, build_memory
from astsearch.envs import make_env
from astsearch.envs.blocksworld import (Blocksworld, BWState, Move, all_moves, apply_move, canonical, make_blocksworld_tasks,
                                        optimal_moves, parse_move, random_stacks)
from astsearch.lifting import LOCAL_LEVELS, WLLifter
from astsearch.lifting.handwritten import BLOCKSWORLD_RULES
from astsearch.lifting.lifter import changed_vertices
from astsearch.memory.ast_memory import ASTMemory, Hit
from astsearch.memory.tiebreak import TieBreak
from astsearch.paths import Run

RUN = Run("unused")     # hand-written rules need no run folder


def task(init, goal, moves) -> Blocksworld:
    return Blocksworld({"env": "blocksworld", "init": init, "goal": goal, "moves": moves})


def bfs(start, goal) -> int:
    frontier, seen, depth = [start], {start}, 0
    while goal not in frontier:
        depth += 1
        frontier = [t for s in frontier for t in (apply_move(s, m) for m in all_moves(s)) if t not in seen and not seen.add(t)]
    return depth


def test_oracle_matches_breadth_first_search():
    rng = random.Random(0)
    for _ in range(150):
        blocks = list(string.ascii_uppercase[:rng.randint(2, 6)])
        a, b = (random_stacks(blocks, rng.randint(1, len(blocks)), rng) for _ in range(2))
        assert optimal_moves(a, b) == bfs(a, b)


def test_a_deadlock_costs_an_extra_move():
    # B should sit on A and D on C, but each sits on the other's support: one block must visit the table first.
    assert optimal_moves(canonical([["A", "D"], ["C", "B"]]), canonical([["A", "B"], ["C", "D"]])) == 3


def test_moves_and_terminal_states():
    env = task([["A", "B"], ["C"]], [["A"], ["C", "B"]], 1)
    start = env.initial_state()
    assert set(map(str, env.legal_actions(start))) == {"move B onto C", "move C onto B", "move B onto table"}
    assert env.step(start, Move("A", "C")) is None                       # A is not on top
    end = env.step(start, Move("B", "C"))
    assert env.is_terminal(end) and env.is_success(end) and env.legal_actions(end) == []
    miss = env.step(start, Move("B", "table"))
    assert env.is_terminal(miss) and not env.is_success(miss) and not env.solvable(miss)


def test_state_text_round_trips():
    env = task([["B", "A"], ["C"]], [["A", "B", "C"]], 4)
    state = env.step(env.initial_state(), Move("A", "C"))
    assert env.parse_state(env.format_state(state)) == state and isinstance(state, BWState)


@pytest.mark.parametrize("line, move", [
    ("move U onto I Z Y", Move("U", "Y")), ("1. Move C from [T C] onto [M F]", Move("C", "F")),
    ("move C onto the table", Move("C", "table")), ("move Y to a new stack", Move("Y", "table")),
    ("**move C onto F**", Move("C", "F")), ("Move block C onto block F", Move("C", "F")),
    ("- move A onto B, which frees C", Move("A", "B")), ("move C", None), ("nothing here", None)])
def test_moves_are_read_from_free_text(line, move):
    assert parse_move(line) == move


def test_parse_keeps_legal_distinct_moves_only():
    env = task([["I", "Z", "Y"], ["M", "F"], ["U"]], [["I", "Z", "Y", "U"], ["M"], ["F"]], 3)
    proposals = "move U onto I Z Y\nmove U onto Y\nmove U onto table\nmove Z onto U\nmove F onto table"
    assert env.parse_actions(env.initial_state(), proposals) == [Move("U", "Y"), Move("F", "table")]


def test_generated_tasks_have_the_requested_difficulty():
    tasks = make_blocksworld_tasks(5, seed=3, n_blocks=(10, 12), n_stacks=(4, 6), walk=(6, 10), optimal=(4, 6), slack=1)
    for t in tasks:
        env = make_env(t)
        assert 4 <= t["optimal_moves"] <= 6 and t["moves"] == t["optimal_moves"] + 1 and t["detours"] >= 1
        assert env.solvable(env.initial_state()) and not env.is_success(env.initial_state())


def test_relabelled_states_share_abstract_keys():
    lifter = WLLifter(BLOCKSWORLD_RULES)
    a = task([["A", "B"], ["C"]], [["A"], ["C", "B"]], 2)
    b = task([["X", "Y"], ["Q"]], [["X"], ["Q", "Y"]], 2)
    keys_a, keys_b = ({lv: lifter.key(env.initial_state(), env, lv) for lv in lifter.levels} for env in (a, b))
    assert keys_a["exact"] != keys_b["exact"] and all(keys_a[lv] == keys_b[lv] for lv in ("wl2", "wl1", "wl0"))


def test_goal_count_rule_flags_too_few_moves_and_ranks_progress():
    env = task([["A", "B"], ["C"]], [["A"], ["C", "B"]], 1)
    heuristic = GoalCountHeuristic(BLOCKSWORLD_RULES)
    start = env.initial_state()
    assert heuristic.lookup(BWState(start.stacks, 0), env).dead
    better, worse = env.step(start, Move("B", "C")), env.step(start, Move("C", "B"))
    assert heuristic.lookup(better, env) is not None and not heuristic.lookup(BWState(better.stacks, 1), env).dead
    assert heuristic.lookup(BWState(better.stacks, 1), env).m > heuristic.lookup(BWState(worse.stacks, 1), env).m


# Local keys: a move in context, which recurs across tasks even when whole states never do.


def test_a_move_changes_the_block_and_both_supports():
    env = task([["A", "B"], ["C"], ["D"]], [["A"], ["C", "B"], ["D"]], 1)
    lifter = WLLifter(BLOCKSWORLD_RULES, LOCAL_LEVELS)
    start = env.initial_state()
    before, after = lifter._graph_compact(start, env, "s"), lifter._graph_compact(env.step(start, Move("B", "C")), env, "t")
    assert sorted(after.ids[i] for i in changed_vertices(before, after)) == ["'A'", "'B'", "'C'"]


def test_the_same_move_in_a_bigger_task_has_the_same_local_key():
    small = task([["A", "B"], ["C"]], [["A"], ["C", "B"]], 1)
    big = task([["Q", "R"], ["S"], ["T", "U"], ["V"]], [["Q"], ["S", "R"], ["T", "U"], ["V"]], 1)
    lifter = WLLifter(BLOCKSWORLD_RULES, LOCAL_LEVELS)
    keys = []
    for env, move in ((small, Move("B", "C")), (big, Move("R", "S"))):
        start = env.initial_state()
        after = env.step(start, move)
        keys.append({lv: lifter.key(after, env, lv, start) for lv in lifter.levels})
    assert keys[0]["exact"] != keys[1]["exact"]
    assert all(keys[0][level] == keys[1][level] for level in ("loc2", "loc1", "loc0"))
    assert WLLifter(BLOCKSWORLD_RULES).key(small.initial_state(), small, "wl1") != \
        WLLifter(BLOCKSWORLD_RULES).key(big.initial_state(), big, "wl1")


def _move_trace(labels: int) -> dict:
    """A trace in which the move B onto C, on a winning path, is seen `labels` times."""
    small = task([["A", "B"], ["C"]], [["A"], ["C", "B"]], 1)
    start = small.initial_state()
    child = small.step(start, Move("B", "C"))
    node = {"terminal": False, "success_below": True, "verified_dead": False}
    return {"task": small.task, "nodes": [{**node, "id": 0, "parent": None, "state": small.format_state(start)}]
            + [{**node, "id": i, "parent": 0, "state": small.format_state(child)} for i in range(1, labels + 1)]}


def test_local_memory_needs_the_parent_and_transfers_across_tasks():
    memory = ASTMemory.from_traces([_move_trace(3)], WLLifter(BLOCKSWORLD_RULES, LOCAL_LEVELS))
    big = task([["Q", "R"], ["S"], ["T", "U"], ["V"]], [["Q"], ["S", "R"], ["T", "U"], ["V"]], 1)
    big_start = big.initial_state()
    big_child = big.step(big_start, Move("R", "S"))
    assert memory.lookup(big_child, big) is None
    hit = memory.lookup(big_child, big, parent=big_start)
    assert hit is not None and hit.level in ("loc2", "loc1") and hit.m > 0.5


def test_min_support_raises_the_bar_per_distinct_source_task():
    big = task([["Q", "R"], ["S"], ["T", "U"], ["V"]], [["Q"], ["S", "R"], ["T", "U"], ["V"]], 1)
    start = big.initial_state()
    child = big.step(start, Move("R", "S"))
    condition = Condition(memory="ast", levels=LOCAL_LEVELS, min_support=4.0)       # one source task: 4 labels
    default = Condition(memory="ast", levels=LOCAL_LEVELS)
    assert build_memory(default, "blocksworld", [_move_trace(3)], RUN).lookup(child, big, parent=start) is not None
    assert build_memory(condition, "blocksworld", [_move_trace(3)], RUN).lookup(child, big, parent=start) is None
    # A second trace of the same task adds labels but no source task.
    assert build_memory(condition, "blocksworld", [_move_trace(3)] * 2, RUN).lookup(child, big, parent=start) is not None


def test_the_memory_breaks_ties_but_never_overrides_the_heuristic():
    memory = ASTMemory.from_traces([_move_trace(3)], WLLifter(BLOCKSWORLD_RULES, LOCAL_LEVELS))
    big = task([["Q", "R"], ["S"], ["T", "U"], ["V"]], [["Q"], ["S", "R"], ["T", "U"], ["V"]], 1)
    start = big.initial_state()
    known, other = big.step(start, Move("R", "S")), big.step(start, Move("U", "V"))   # the memory has seen only R onto S

    class Scores:
        def __init__(self, m_other: float, dead: bool = False):
            self.m_other, self.dead = m_other, dead

        def lookup(self, state, env, parent=None):
            return Hit(self.m_other if state == other else 0.5, 4.0, "stub", 0, 0, self.dead)

    tied = TieBreak(Scores(m_other=0.5), memory)
    assert tied.lookup(known, big, parent=start).m > tied.lookup(other, big, parent=start).m
    ranked = TieBreak(Scores(m_other=0.51), memory)
    assert ranked.lookup(other, big, parent=start).m > ranked.lookup(known, big, parent=start).m
    assert TieBreak(Scores(m_other=0.5, dead=True), memory).lookup(known, big, parent=start).dead
