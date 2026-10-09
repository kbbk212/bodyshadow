import numpy as np
import polars as pl
import pytest

from bodyshadow.surrogate.targets import attach_targets, select_2hz


def _times(frames: np.ndarray, fps: int, players=(1, 2)) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": np.ones(frames.size * len(players), np.int32),
            "player_id": np.repeat(np.array(players, np.int32), frames.size),
            "frame": np.tile(frames, len(players)).astype(np.int32),
            "t_s": np.tile(frames / fps, len(players)).astype(np.float32),
        }
    )


def _spacing(df: pl.DataFrame) -> np.ndarray:
    return np.concatenate(
        [np.diff(np.sort(g["t_s"].to_numpy())) for _, g in df.group_by("player_id")]
    )


def test_select_2hz_spacing_10hz():
    frames = np.arange(0, 600, 2)  # 5 Hz targets on a 10 fps clock (even frames), 60 s
    out = select_2hz(_times(frames, 10), 2.0)
    gaps = np.round(_spacing(out).astype(np.float64), 3)
    assert set(gaps.tolist()) <= {0.4, 0.6}
    assert gaps.mean() == pytest.approx(0.5, abs=0.01)
    inner = out.filter(pl.col("t_s") < 59.5)  # the last tick (60 s) lies past the data
    assert set((inner["frame"] % 10).to_list()) <= {0, 4, 6}
    assert out.height == pytest.approx(2 * 2 * 60, abs=4)


def test_select_2hz_spacing_25hz():
    frames = np.arange(0, 25 * 60)  # every frame of a 25 fps source, 60 s
    out = select_2hz(_times(frames, 25), 2.0)
    gaps = _spacing(out)
    assert np.all((gaps > 0.47) & (gaps < 0.53))
    assert gaps.mean() == pytest.approx(0.5, abs=0.005)


def test_select_2hz_does_not_borrow_across_gaps():
    frames = np.r_[np.arange(0, 40, 2), np.arange(100, 140, 2)]  # 4 s, a 6 s hole, 4 s
    out = select_2hz(_times(frames, 10, players=(1,)), 2.0)
    assert not out.filter((pl.col("t_s") > 4.0) & (pl.col("t_s") < 10.0)).height


KEYS = {"match_id": [1, 1, 1, 1], "frame": [0, 2, 4, 6], "player_id": [5, 5, 5, 5]}


def _feats():
    return pl.LazyFrame(
        KEYS
        | {
            "t_s": [0.0, 0.2, 0.4, 0.6],
            "x_m": [0.0] * 4,
            "y_m": [0.0] * 4,
            "ball_x_m": [0.0] * 4,
            "ball_y_m": [5.0] * 4,  # the ball is straight ahead along +y
        }
    )


def test_nan_targets_dropped_and_counted():
    occ = pl.LazyFrame(
        {
            "match_id": [1, 1, 1, 1, 1],
            "frame": [0, 2, 4, 6, 8],  # frame 8: a target without a feature row
            "player_id": [5] * 5,
            "omega": [0.0, None, 0.2, 0.1, 0.3],
            "projected_width_m": [0.5, None, 0.6, 0.55, 0.5],
            "facing_cos": [0.0, None, 1.0, 0.0, 1.0],
            "facing_sin": [1.0, None, 0.0, -1.0, 0.0],
            "culled": [True, False, False, False, False],
        }
    )
    dv = pl.LazyFrame(
        {"match_id": [1, 1], "frame": [4, 6], "player_id": [5, 5], "dV": [0.01, None]}
    )
    out, counts = attach_targets(_feats(), occ, dv)
    assert counts["dropped_unusable_body"] == 1
    assert counts["targets_without_features"] == 1
    assert counts["usable"] == out.height == 3
    assert counts["in_delta_v"] == 2 and counts["dV_null_contact"] == 1
    out = out.sort("frame")
    assert out["omega"].null_count() == 0
    assert out["in_delta_v"].to_list() == [False, True, True]
    # facing along +y = straight at the ball; along +x = 90 degrees to its right
    assert out["facing_rel_cos"].to_list() == pytest.approx([1.0, 0.0, -1.0], abs=1e-6)
    assert out["facing_rel_sin"].to_list() == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
