"""Phase 7m: line shape, the break rule and attribution."""

import numpy as np

from bodyshadow.shadow import backline as bl


def test_shape_of_a_flat_line():
    d = np.array([[30.0, 30.0, 30.0, 30.0]])
    y = np.array([[-20.0, -5.0, 5.0, 20.0]])
    s = bl.shape(d, y)
    assert s["height"][0] == 30.0
    assert s["stagger"][0] == 0.0
    assert s["max_gap"][0] == 15.0


def test_shape_ignores_players_without_a_position():
    d = np.array([[30.0, np.nan, 34.0, 32.0]])
    y = np.array([[-20.0, np.nan, 5.0, 10.0]])
    s = bl.shape(d, y)
    assert s["height"][0] == 32.0
    assert s["stagger"][0] == 4.0
    assert s["max_gap"][0] == 25.0


def test_modal_count():
    assert bl.modal_count(np.array([4, 4, 4, 3, 0]), 3, 5) == 4
    assert bl.modal_count(np.array([2, 2, 2]), 3, 5) is None
    assert bl.modal_count(np.array([0, 0]), 3, 5) is None


def run(behind: list[int], poss=None, known=None, frames=None):
    b = np.array(behind, dtype=bool)
    f = np.arange(b.size) * 2 if frames is None else np.array(frames)
    p = np.zeros(b.size, dtype=int) if poss is None else np.array(poss)
    k = np.ones(b.size, dtype=bool) if known is None else np.array(known, dtype=bool)
    return bl.break_starts(f, p, b, k, 3, 4, 2).tolist()


def test_a_break_needs_the_hold():
    assert run([0, 0, 0, 0, 1, 1, 1, 0]) == [4]
    assert run([0, 0, 0, 0, 1, 1, 0, 0]) == []


def test_a_break_needs_a_clear_lead_in():
    assert run([0, 0, 1, 1, 1, 0]) == []
    assert run([1, 0, 0, 1, 1, 1, 0]) == []


def test_two_separated_breaks_count_twice():
    assert run([0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1]) == [4, 11]


def test_a_long_stay_behind_counts_once():
    assert run([0, 0, 0, 0, *[1] * 12]) == [4]


def test_a_new_possession_resets_the_lead_in():
    assert run([0, 0, 0, 0, 1, 1, 1], poss=[0, 0, 0, 1, 1, 1, 1]) == []


def test_an_unknown_line_blocks_the_lead_in():
    assert run([0, 0, 0, 0, 1, 1, 1], known=[1, 0, 1, 1, 1, 1, 1]) == []


def test_a_frame_gap_blocks_the_run():
    assert run([0, 0, 0, 0, 1, 1, 1], frames=[0, 2, 4, 6, 8, 10, 14]) == []


def test_nearest_player_skips_missing():
    y = np.array([[-20.0, np.nan, 10.0], [-20.0, 0.0, 10.0]])
    assert bl.nearest_player(y, np.array([0.0, 1.0])).tolist() == [2, 1]
    assert bl.nearest_player(y, np.array([-18.0, -9.0])).tolist() == [0, 1]


def test_break_in_window_needs_the_same_possession():
    f, p = np.array([10, 10]), np.array([1, 2])
    out = bl.break_in_window(f, p, np.array([30]), np.array([1]), 50)
    assert out.tolist() == [True, False]


def test_break_in_window_is_exclusive_at_the_start_inclusive_at_the_end():
    p = np.ones(3, int)
    out = bl.break_in_window(np.array([30, 29, 0]), p, np.array([30]), np.array([1]), 30)
    assert out.tolist() == [False, True, True]
    assert bl.break_in_window(np.array([0]), np.ones(1), np.array([31]), np.ones(1), 30).tolist() == [False]  # fmt: skip


def test_recent_break():
    out = bl.recent_break(np.array([29, 30, 60, 61]), np.array([30]), 30)
    assert out.tolist() == [False, True, True, False]
