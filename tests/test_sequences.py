import polars as pl
import pytest

from bodyshadow.io import sequences as sq
from bodyshadow.io.schemas import Sequences

HOME, AWAY = 11, 22


def _meta() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": [1], "home_team_id": [HOME], "away_team_id": [AWAY],
            "pitch_length_m": [104.0], "pitch_width_m": [68.0],
            "home_side_p1": ["left_to_right"], "home_side_p2": ["right_to_left"],
            "p1_start_frame": [10], "p1_end_frame": [99], "p2_start_frame": [100], "p2_end_frame": [199],
        }
    ).cast({"pitch_length_m": pl.Float32, "pitch_width_m": pl.Float32})  # fmt: skip


def _phases(rows: list[tuple]) -> pl.DataFrame:
    """rows: (phase_index, period, frame_start, frame_end, team, lead_to_shot)."""
    idx, period, fs, fe, team, shot = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "match_id": [1] * len(rows), "phase_index": idx, "period": period, "frame_start": fs,
            "frame_end": fe, "team_in_possession_id": team, "phase_type": ["create"] * len(rows),
            "lead_to_shot": shot,
        },
        schema={
            "match_id": pl.Int32, "phase_index": pl.Int32, "period": pl.Int8, "frame_start": pl.Int32,
            "frame_end": pl.Int32, "team_in_possession_id": pl.Int32, "phase_type": pl.String,
            "lead_to_shot": pl.Boolean,
        },
    )  # fmt: skip


ROWS = [
    (0, 1, 10, 40, HOME, False),  # -> 1 same team, touching: phase_change
    (1, 1, 40, 70, HOME, False),  # -> 2 other team, gap 0: possession_loss
    (2, 1, 70, 90, AWAY, True),  # possession led to a shot, last of it: shot
    (3, 1, 95, 99, HOME, False),  # 5 frames: micro, dropped
    (4, 2, 100, 130, HOME, False),  # -> 5 gap 40 > 30: stoppage
    (5, 2, 170, 199, HOME, False),  # period_end
]


@pytest.fixture
def built(tmp_cfg):
    return sq.build_sequences(sq.phase_sequences(_phases(ROWS)), None, _meta(), tmp_cfg)


def test_one_sequence_per_phase(built):
    seqs, stats = built
    Sequences.validate(seqs)
    assert seqs["sequence_id"].to_list() == [0, 1, 2, 4, 5]
    assert set(seqs["source"].cast(pl.String)) == {"phase"}
    assert stats["phases"] == 6 and stats["sequences"] == 5


def test_possession_groups_same_team_phases(built):
    seqs, _ = built
    assert seqs["possession_id"].to_list()[:3] == [0, 0, 1]


def test_possession_breaks_on_gap(built):
    seqs, _ = built
    # 4 starts a new possession (new period), 5 another (same team, 40-frame gap > 30)
    assert seqs["possession_id"].to_list()[3:] == [3, 4]


def test_micro_sequences_dropped(built):
    seqs, stats = built
    assert 3 not in seqs["sequence_id"].to_list() and stats["micro_dropped"] == 1


def test_end_reasons(built):
    seqs, _ = built
    assert seqs["end_reason"].cast(pl.String).to_list() == [
        "phase_change", "possession_loss", "shot", "stoppage", "period_end",
    ]  # fmt: skip
    assert set(seqs["end_reason"].cast(pl.String)) <= set(sq.END_REASONS)


def test_defending_team_is_complement(built):
    seqs, _ = built
    for att, dfn in seqs.select("attacking_team_id", "defending_team_id").iter_rows():
        assert {att, dfn} == {HOME, AWAY}


def test_owned_windows_give_boundary_frame_to_later_sequence(built):
    seqs, _ = built
    w = sq.owned_windows(seqs).select("sequence_id", "own_start", "own_end").rows()
    assert w == [(0, 10, 39), (1, 40, 69), (2, 70, 90), (4, 100, 130), (5, 170, 199)]


def test_unknown_attacking_team_raises(tmp_cfg):
    with pytest.raises(ValueError, match="attacking team"):
        sq.build_sequences(sq.phase_sequences(_phases([(0, 1, 10, 40, 99, False)])), None, _meta(), tmp_cfg)  # fmt: skip


def test_fallback_assigns_close_player_team(tmp_cfg):
    frames = pl.DataFrame({"period": [1] * 5, "frame": [20, 21, 22, 23, 24]}).cast(
        {"period": pl.Int8, "frame": pl.Int32}
    )
    # f20: HOME player 1.0 m away; f21: AWAY player 0.5 m; f22: nearest 2.0 m (> 1.5);
    # f23: ball undetected; f24: ball off the pitch
    ball = pl.LazyFrame(
        {"frame": [20, 21, 22, 23, 24], "x_cm": [0, 0, 0, 0, 6000], "y_cm": [0] * 5,
         "is_detected": [True, True, True, False, True]},
        schema={"frame": pl.Int32, "x_cm": pl.Int16, "y_cm": pl.Int16, "is_detected": pl.Boolean},
    )  # fmt: skip
    tracking = pl.LazyFrame(
        {"frame": [20, 20, 21, 21, 22, 23, 24], "player_id": [1, 2, 1, 2, 1, 1, 1],
         "x_cm": [100, 300, 400, 50, 200, 10, 6000], "y_cm": [0] * 7},
        schema={"frame": pl.Int32, "player_id": pl.Int32, "x_cm": pl.Int16, "y_cm": pl.Int16},
    )  # fmt: skip
    players = pl.DataFrame({"player_id": [1, 2], "team_id": [HOME, AWAY]}, schema={"player_id": pl.Int32, "team_id": pl.Int32})  # fmt: skip
    control = sq.ball_control(tracking, ball, players, frames, _meta(), tmp_cfg)
    assert control["team_id"].to_list() == [HOME, AWAY, None, None, None]


def test_fallback_needs_min_consecutive_frames(tmp_cfg):
    teams = [None, HOME, HOME, HOME, AWAY, AWAY, HOME, None, AWAY, AWAY, AWAY, AWAY, None, None]
    control = pl.DataFrame(
        {"period": [2] * len(teams), "frame": list(range(200, 200 + len(teams))), "team_id": teams},
        schema={"period": pl.Int8, "frame": pl.Int32, "team_id": pl.Int32},
    )
    fb = sq.fallback_sequences(control, 1, tmp_cfg)
    # HOME holds from its 3-frame run (201) through AWAY's 2-frame touch until AWAY's 4-frame run
    # (208); each sequence ends at its team's last contact (206, 211), not at the stretch end
    assert fb.select("frame_start", "frame_end", "attacking_team_id").rows() == [
        (201, 206, HOME), (208, 211, AWAY),
    ]  # fmt: skip
    assert fb["sequence_id"].to_list() == [sq.FALLBACK_ID_OFFSET, sq.FALLBACK_ID_OFFSET + 1]
    seqs, stats = sq.build_sequences(sq.phase_sequences(_phases(ROWS)), fb, _meta(), tmp_cfg)
    Sequences.validate(seqs)
    assert stats["fallback_sequences"] == 0  # both shorter than min_sequence_frames = 10


def test_fallback_does_not_hold_through_dead_ball(tmp_cfg):
    # HOME controls 300-303, then nobody for 60 frames (a stoppage), then HOME again 364-366
    teams = [HOME] * 4 + [None] * 60 + [HOME] * 3 + [None] * 20
    control = pl.DataFrame(
        {"period": [2] * len(teams), "frame": list(range(300, 300 + len(teams))), "team_id": teams},
        schema={"period": pl.Int8, "frame": pl.Int32, "team_id": pl.Int32},
    )
    fb = sq.fallback_sequences(control, 1, tmp_cfg)
    # contacts more than possession_gap_frames (30) apart split; no sequence covers the dead time
    assert fb.select("frame_start", "frame_end").rows() == [(300, 303), (364, 366)]


def test_uncovered_frames(tmp_cfg):
    unc = sq.uncovered_frames(_phases(ROWS), _meta())
    assert unc["frame"].to_list() == [91, 92, 93, 94] + list(range(131, 170))
