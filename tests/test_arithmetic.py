from fractions import Fraction

from astsearch.envs import make_env
from astsearch.envs.arithmetic import Action, Countdown, Game24, countdown, game24


def test_oracle_on_known_positions():
    env = game24([3, 3, 8, 8])
    assert env.solvable(env.initial_state())        # 8 / (3 - 8 / 3)
    assert not env.solvable(env.make_state([3, 5, 5]))


def test_countdown_rejects_fractions_and_negatives():
    env = countdown([1, 2], 3)
    state = env.initial_state()
    assert env.step(state, Action(Fraction(1), "/", Fraction(2))) is None
    assert env.step(state, Action(Fraction(1), "-", Fraction(2))) is None
    assert env.step(state, Action(Fraction(1), "+", Fraction(2))) == (Fraction(3),)


def test_game24_allows_fractions():
    env = game24([1, 2])
    assert env.step(env.initial_state(), Action(Fraction(1), "/", Fraction(2))) == (Fraction(1, 2),)


def test_parse_actions_keeps_legal_distinct_steps():
    env = game24([2, 3, 4])
    actions = env.parse_actions(env.initial_state(), "2 + 3 = 5\n3 + 2 = 5\n7 * 7 = 49\nnot a step\n4 × 3 = 12")
    assert [str(a) for a in actions] == ["2 + 3", "4 * 3"]


def test_state_text_round_trip():
    env = game24([1, 2])
    state = env.make_state([Fraction(3, 2), 7])
    assert env.parse_state(env.format_state(state)) == state


def test_make_env_dispatches_on_task():
    assert isinstance(make_env(game24([1, 2, 3, 4]).task), Game24)
    assert isinstance(make_env(countdown([1, 2, 3, 4], 50).task), Countdown)
