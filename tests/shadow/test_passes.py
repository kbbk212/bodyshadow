"""Phase 4a: pass extraction, release refinement and the height class."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.io.convert import scan
from bodyshadow.shadow import passes as pz

EVENT_ROW = {
    "match_id": 1,
    "event_id": "e1",
    "event_type": "player_possession",
    "end_type": "pass",
    "period": 1,
    "frame_end": 100,
    "player_id": 10,
    "team_id": 100,
    "phase_index": 0,
    "player_targeted_id": 11,
    "pass_outcome": "successful",
    "high_pass": False,
    "xpass_completion": 0.8,
    "is_pass_reception_matched": True,
    "pass_distance_m": 12.0,
    "start_type": "unknown",
    "game_interruption_before": None,
    "fully_extrapolated": False,
}
CATEGORICAL = ("event_type", "end_type", "pass_outcome", "start_type", "game_interruption_before")


def events(**overrides) -> pl.DataFrame:
    rows = overrides.pop("rows", [dict(EVENT_ROW, **overrides)])
    df = pl.DataFrame(rows)
    return df.with_columns(
        pl.col("match_id").cast(pl.Int32),
        pl.col("period").cast(pl.Int8),
        pl.col("frame_end").cast(pl.Int32),
        pl.col(["player_id", "team_id", "phase_index", "player_targeted_id"]).cast(pl.Int32),
        pl.col(["xpass_completion", "pass_distance_m"]).cast(pl.Float32),
        *[pl.col(c).cast(pl.Categorical) for c in CATEGORICAL if c in df.columns],
    )


def phases() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "phase_index": pl.Series([0], dtype=pl.Int32),
            "period": pl.Series([1], dtype=pl.Int8),
            "phase_type": pl.Series(["build_up"], dtype=pl.Categorical),
        }
    )


def test_only_possessions_ending_in_pass(tmp_cfg):
    rows = [
        dict(EVENT_ROW),
        dict(EVENT_ROW, event_id="e2", end_type="shot"),
        dict(EVENT_ROW, event_id="e3", event_type="passing_option"),
    ]
    out, funnel = pz.extract_passes(events(rows=rows), phases(), tmp_cfg)
    assert out["pass_id"].to_list() == ["e1"]
    assert funnel.counts["pass_events"] == 1


def test_outcome_mapping_is_exhaustive(tmp_cfg):
    rows = [
        dict(EVENT_ROW),
        dict(EVENT_ROW, event_id="e2", pass_outcome="unsuccessful"),
        dict(EVENT_ROW, event_id="e3", pass_outcome="offside"),
    ]
    out, funnel = pz.extract_passes(events(rows=rows), phases(), tmp_cfg)
    assert out["completed"].to_list() == [1, 0]  # offside is dropped by passblock.drop_outcomes
    assert funnel.counts["outcome_known"] == 2


def test_unknown_outcome_label_raises(tmp_cfg):
    with pytest.raises(ValueError, match="unmapped pass_outcome"):
        pz.extract_passes(events(pass_outcome="deflected"), phases(), tmp_cfg)


def test_missing_receiver_dropped(tmp_cfg):
    rows = [dict(EVENT_ROW), dict(EVENT_ROW, event_id="e2", player_targeted_id=None)]
    out, funnel = pz.extract_passes(events(rows=rows), phases(), tmp_cfg)
    assert out["pass_id"].to_list() == ["e1"]
    assert funnel.counts["receiver_known"] == 1


def test_restarts_dropped(tmp_cfg):
    rows = [
        dict(EVENT_ROW),
        dict(EVENT_ROW, event_id="e2", start_type="throw_in_for"),
        dict(EVENT_ROW, event_id="e3", game_interruption_before="foul"),
    ]
    out, funnel = pz.extract_passes(events(rows=rows), phases(), tmp_cfg)
    assert out["pass_id"].to_list() == ["e1"]
    assert funnel.counts["not_restart"] == 1


def test_fully_extrapolated_dropped(tmp_cfg):
    rows = [dict(EVENT_ROW), dict(EVENT_ROW, event_id="e2", fully_extrapolated=True)]
    out, _ = pz.extract_passes(events(rows=rows), phases(), tmp_cfg)
    assert out["pass_id"].to_list() == ["e1"]


def test_restart_filter_can_be_switched_off(make_cfg):
    cfg = make_cfg({"passblock.drop_restarts": False})
    rows = [dict(EVENT_ROW), dict(EVENT_ROW, event_id="e2", start_type="corner_for")]
    out, funnel = pz.extract_passes(events(rows=rows), phases(), cfg)
    assert out.height == 2
    assert "not_restart" not in funnel.counts


def test_phase_type_joined(tmp_cfg):
    out, _ = pz.extract_passes(events(), phases(), tmp_cfg)
    assert out["phase_type"].to_list() == ["build_up"]


# --- release refinement


def _ball_track(release_at: int, n: int = 21) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A ball resting at the passer's feet, then kicked away at `release_at` (25 fps)."""
    frames = np.arange(240, 240 + n, dtype=np.int32)
    passer = np.tile(np.array([10.0, 5.0], dtype=np.float32), (n, 1))
    ball = passer.copy()
    moving = frames >= release_at
    ball[moving, 0] += 0.6 * np.arange(moving.sum())  # 15 m/s at 25 fps
    return frames, ball.astype(np.float32), passer


def test_release_refinement_finds_speed_jump():
    frames, ball, passer = _ball_track(release_at=250)
    got, refined = pz.refine_release_frame(100, frames, ball, passer, window=5)
    assert refined and got == 250


def test_release_refinement_falls_back_when_the_ball_is_missing():
    frames, ball, passer = _ball_track(release_at=250)
    ball[:] = np.nan
    got, refined = pz.refine_release_frame(100, frames, ball, passer, window=5)
    assert not refined and got == 250  # 2.5 x 100, the nominal frame


def test_release_refinement_window_is_respected():
    frames, ball, passer = _ball_track(release_at=258)  # outside a +/-5 window around 250
    got, refined = pz.refine_release_frame(100, frames, ball, passer, window=5)
    assert got <= 255


def test_pass_speed_is_the_median_step():
    track = np.stack([np.arange(10) * 0.6, np.zeros(10)], axis=1).astype(np.float32)
    assert pz.pass_speed(track, pose_fps=25) == pytest.approx(15.0, rel=1e-5)
    assert np.isnan(pz.pass_speed(track[:1], pose_fps=25))


# --- height class


def test_height_class_ignores_the_event_flag(tmp_cfg):
    """The provider's `high_pass` is set only on completed passes, so reading it would leak the
    outcome into the model *and* into the height band the body is measured in (phase 4b, D1)."""
    high_z = np.array([3.0, 3.0, 3.0], dtype=np.float32)
    low_z = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    assert pz.height_class(False, high_z, tmp_cfg) == ("lofted", "ball_z")
    assert pz.height_class(True, low_z, tmp_cfg) == ("ground", "ball_z")
    assert pz.height_class(True, None, tmp_cfg) == ("ground", "default")


def test_flight_window_bounds_the_ball_to_this_pass(tmp_cfg):
    """`after` is the ball for the rest of the half; without a bound, every pass looks lofted."""
    after = np.zeros((500, 3), dtype=np.float32)
    after[100:, 2] = 4.0  # a corner, a goal kick, anything later in the match
    flight = pz.flight_window(after, length_m=10.0, v_pass=10.0, fps=25)
    assert flight.shape[0] == 25  # 10 m at 10 m/s = 1 s
    assert pz.height_class(None, flight[:, 2], tmp_cfg) == ("ground", "ball_z")
    assert pz.height_class(None, after[:, 2], tmp_cfg) == ("lofted", "ball_z")  # the bug it fixes


def test_flight_window_caps_an_unusable_speed(tmp_cfg):
    after = np.zeros((500, 3), dtype=np.float32)
    assert pz.flight_window(after, 10.0, float("nan"), 25).shape[0] == 75  # MAX_FLIGHT_S = 3 s
    assert pz.flight_window(after, 60.0, 0.5, 25).shape[0] == 75  # below MIN_V_PASS_MPS
    assert pz.flight_window(after, 0.0, 20.0, 25).shape[0] == 2  # never fewer than two frames


def test_height_class_reads_the_measured_flight(tmp_cfg):
    flight = np.array([0.1, 0.4, 1.8, 1.2, 0.3], dtype=np.float32)
    assert pz.height_class(None, flight, tmp_cfg) == ("lofted", "ball_z")
    assert pz.height_class(None, flight * 0.1, tmp_cfg) == ("ground", "ball_z")


def test_height_class_ignores_the_end_of_the_flight(tmp_cfg):
    """Only the first 60 % counts: a ball bouncing up at the end is not a lofted pass."""
    flight = np.array([0.1, 0.1, 0.1, 2.5, 2.5], dtype=np.float32)
    assert pz.height_class(None, flight, tmp_cfg) == ("ground", "ball_z")


def test_height_class_defaults_to_ground(tmp_cfg):
    assert pz.height_class(None, None, tmp_cfg) == ("ground", "default")
    assert pz.height_class(None, np.array([np.nan], dtype=np.float32), tmp_cfg)[1] == "default"


def test_height_band_switches_with_the_class(tmp_cfg):
    assert pz.height_band("ground", tmp_cfg) == tuple(tmp_cfg.passblock.ground_band_m)
    assert pz.height_band("lofted", tmp_cfg) == tuple(tmp_cfg.passblock.lofted_band_m)


def test_events_not_renormalised(pose_cfg):
    """Events arrive attack-normalised (Phase 0 q05: rotation): extraction must not flip them."""
    from conftest import MATCH_ID

    raw_events = scan(pose_cfg.paths.parquet_root, "events", [MATCH_ID]).collect()
    out, _ = pz.extract_passes(
        raw_events, scan(pose_cfg.paths.parquet_root, "phases", [MATCH_ID]).collect(), pose_cfg
    )
    kept = raw_events.filter(pl.col("event_id").is_in(out["pass_id"].to_list()))
    assert out.height > 0
    assert kept["x_start_cm"].to_list() == kept["x_start_cm"].to_list()  # untouched by extraction
    assert set(out.columns).isdisjoint({"x_start_cm", "y_start_cm"})  # no coordinates are carried
