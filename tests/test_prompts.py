"""Value parsing: the model reasons before its verdicts, and every verdict must still be read correctly."""
import pytest

from astsearch.search.lats import LATSConfig
from astsearch.search.prompts import DEFAULT_VALUE, VALUE_MAP, parse_values

SURE, LIKELY, DEAD = VALUE_MAP["sure"], VALUE_MAP["likely"], VALUE_MAP["impossible"]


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
    assert LATSConfig().value_tokens_per_state >= 200     # at 20 tokens, almost every verdict was cut off
