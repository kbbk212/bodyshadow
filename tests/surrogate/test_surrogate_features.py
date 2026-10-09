import numpy as np
import polars as pl
import pytest
from conftest import MATCH_ID

from bodyshadow.geometry import (
    GoalFrame,
    capsules_from_keypoints,
    goal_grid,
    occlusion_frame,
)
from bodyshadow.io.schemas import SurrogateFeatures
from bodyshadow.surrogate import features as F
from bodyshadow.value.canonical import canonical_facing, canonical_keypoints

L = 105.0


@pytest.fixture
def goal(tmp_cfg):
    return GoalFrame.canonical(tmp_cfg, L)


def _rows(n: int = 1, **cols) -> pl.DataFrame:
    """Defender rows with neutral defaults; keyword columns override (scalars broadcast)."""
    base = {
        "match_id": 1, "frame": np.arange(n) * 2, "player_id": 10, "x": 0.0, "y": 0.0,
        "vx": 0.0, "vy": 0.0, "speed": 0.0, "heading_cos": np.nan, "heading_sin": np.nan,
        "heading_valid": False, "accel_long": 0.0, "accel_lat": 0.0, "bx": 10.0, "by": 0.0,
        "bz": 0.11, "bvx": 0.0, "bvy": 0.0,
    }  # fmt: skip
    base |= cols
    out = {}
    for k, v in base.items():
        arr = np.broadcast_to(np.asarray(v), (n,)).copy()
        out[k] = arr.astype(np.float32) if arr.dtype.kind == "f" else arr
    df = pl.DataFrame(out)
    return df.with_columns(pl.col("match_id", "frame", "player_id").cast(pl.Int32))


def test_closing_speed_sign(goal):
    toward = F.motion_features(_rows(vx=2.0, speed=2.0, heading_cos=1.0, heading_sin=0.0), goal)
    away = F.motion_features(_rows(vx=-2.0, speed=2.0, heading_cos=-1.0, heading_sin=0.0), goal)
    ball_runs_off = F.motion_features(_rows(bvx=5.0), goal)
    assert toward["closing_speed_ball"][0] == pytest.approx(2.0)
    assert away["closing_speed_ball"][0] == pytest.approx(-2.0)
    assert ball_runs_off["closing_speed_ball"][0] == pytest.approx(-5.0)
    assert toward["approach_cos"][0] == pytest.approx(1.0)
    assert toward["heading_ball_cos"][0] == pytest.approx(1.0)


def test_heading_relative_angles(goal):
    # running along +y with the ball at +x: the ball is to the right of the heading (sin < 0)
    out = F.motion_features(_rows(vy=3.0, speed=3.0, heading_cos=0.0, heading_sin=1.0), goal)
    assert out["heading_ball_cos"][0] == pytest.approx(0.0, abs=1e-6)
    assert out["heading_ball_sin"][0] == pytest.approx(-1.0)
    # the own goal is at +x as well (x = +L/2)
    assert out["heading_goal_sin"][0] == pytest.approx(-1.0)
    still = F.motion_features(_rows(), goal)
    assert still["approach_cos"][0] is None and still["heading_ball_cos"][0] is None


def test_perp_and_along_on_line(goal):
    out = F.geometry_features(_rows(x=42.5, y=3.0, bx=32.5, by=0.0), goal)
    assert out["along_ball_goal_line"][0] == pytest.approx(0.5)
    assert out["perp_ball_goal_line"][0] == pytest.approx(3.0)
    assert out["dist_ball"][0] == pytest.approx(np.hypot(10.0, 3.0))
    assert out["dist_goal"][0] == pytest.approx(np.hypot(10.0, 3.0))


def test_in_goal_cone(goal):
    xs, ys = np.array([42.5, 42.5, 42.5, 30.0, 53.0]), np.array([0.0, 1.8, 3.0, 0.0, 0.0])
    out = F.geometry_features(_rows(5, x=xs, y=ys, bx=32.5, by=0.0), goal)
    # half-width at x = 42.5 is 3.66 / 2: on the axis yes, 1.8 m yes, 3 m no; behind ball no;
    # behind the goal line no
    assert out["in_goal_cone"].to_list() == [True, True, False, False, False]


def test_density_counts(goal):
    d = _rows(1, x=40.0, y=0.0, bx=30.0, by=0.0).with_columns(
        pl.lit(1, pl.Int64).alias("attacking_team_id"), pl.lit(2, pl.Int64).alias("team_id")
    )
    everyone = pl.DataFrame(
        {
            "frame": [0] * 6,
            "player_id": [10, 11, 12, 13, 20, 21],
            "team_id": [2, 2, 2, 2, 1, 1],
            "is_gk": [False, False, False, True, False, False],
            "x": [40.0, 43.0, 35.0, 52.0, 41.0, 30.0],
            "y": [0.0, 0.0, 20.0, 0.0, 0.0, 0.0],
        }
    ).with_columns(pl.col("x", "y").cast(pl.Float32), pl.col("frame", "player_id").cast(pl.Int32))
    out = F.density_features(d, everyone, goal, radius_m=5.0)
    assert out["dist_nearest_attacker"][0] == pytest.approx(1.0)
    assert out["dist_nearest_teammate"][0] == pytest.approx(3.0)
    assert out["n_att_within_r"][0] == 1  # 20 at 1 m; 21 at 10 m
    assert out["n_def_within_r"][0] == 1  # 11 at 3 m; self never counts
    assert out["n_def_between_ball_goal"][0] == 1  # 11 in the cone; 12 wide; keeper 13 excluded


def test_in_camera_view_quadrilateral():
    # at y = 0 the footprint spans |x| < 5.5 m: 7 m is outside the narrowing side
    d = _rows(3, x=0.0, y=0.0).with_columns(
        pl.Series("raw_x", [0.0, 7.0, 0.0]), pl.Series("raw_y", [0.0, 0.0, 0.0]),
        pl.Series("frame", [0, 0, 2], dtype=pl.Int32),
        pl.Series("player_id", [1, 2, 3], dtype=pl.Int32),
    )  # fmt: skip
    # a trapezoid (perspective footprint) around the origin, cm; frame 2 has no footprint
    cam = pl.DataFrame(
        {
            "frame": [0],
            "cam_x_tl": [-800],
            "cam_y_tl": [500],
            "cam_x_tr": [800],
            "cam_y_tr": [500],
            "cam_x_br": [300],
            "cam_y_br": [-500],
            "cam_x_bl": [-300],
            "cam_y_bl": [-500],
        }  # fmt: skip
    ).with_columns(pl.col("frame").cast(pl.Int32))
    out = F.camera_view(d, cam).sort("frame", "player_id")
    assert out["in_camera_view"].to_list() == [True, False, None]


def test_canonical_omega_matches_geometry_engine(tmp_cfg, goal):
    grid = goal_grid(goal, 74, 25)
    ball = np.array([36.0, 2.0, 0.11], np.float32)
    xy = np.array([[45.0, 1.0], [10.0, 20.0]], np.float32)  # in the cone / far outside it
    d = _rows(2, x=xy[:, 0], y=xy[:, 1], bx=ball[0], by=ball[1], bz=ball[2]).with_columns(
        pl.Series("frame", [0, 0], dtype=pl.Int32), pl.Series("player_id", [1, 2], dtype=pl.Int32)
    )
    out = F.canonical_features(d, goal, grid, tmp_cfg).sort("player_id")

    stance = tmp_cfg.anthropometry.canonical_stance
    names = F.kp_names(tmp_cfg)
    kp = canonical_keypoints(xy, canonical_facing(xy, ball, goal, "ball"), names, stance)
    caps, _ = capsules_from_keypoints(kp, names, tmp_cfg, scale=np.ones(2, np.float32))
    expected = occlusion_frame(ball, caps, grid, tmp_cfg).omega
    assert out["canonical_omega"].to_numpy() == pytest.approx(expected)
    assert expected[0] > 0.05 and expected[1] == 0.0
    assert 0.3 < out["canonical_width_m"][0] < 0.7


def test_phase_of_play_labels(tmp_cfg, goal):
    seqs = pl.DataFrame(
        {
            "sequence_id": [1, 2, 3, 4],
            "possession_id": [1, 2, 3, 3],
            "period": [1, 1, 1, 1],
            "frame_start": [0, 101, 400, 500],
            "frame_end": [100, 300, 499, 900],
            "attacking_team_id": [1, 2, 1, 1],
            "phase_type": ["build_up", "create", "set_play", "finish"],
        }
    )
    ctx = F.sequence_context(seqs, tmp_cfg)
    kinds = dict(zip(ctx["sequence_id"].to_list(), ctx["poss_kind"].to_list(), strict=True))
    assert kinds == {1: "restart", 2: "turnover", 3: "restart", 4: "restart"}

    fps = 10
    frames = [10, 120, 200, 450, 520, 800]
    seq_of = [1, 2, 2, 3, 4, 4]
    d = _rows(6, frame=np.array(frames), bx=0.0).with_columns(
        pl.Series("sequence_id", seq_of, dtype=pl.Int64),
        pl.Series("ball_speed", np.zeros(6, np.float32)),
        pl.Series("ball_detected", [True] * 6),
    )
    out = F.context_features(d, ctx, goal, tmp_cfg, fps).sort("frame")
    assert out["phase_of_play"].to_list() == [
        "set_piece",  # 1 s after the kick-off restart
        "transition",  # 1.9 s after a turnover
        "open_play",  # 9.9 s after it: past transition_window_s
        "set_piece",  # SkillCorner set_play
        "open_play",  # 12 s into the possession that began with the set play
        "open_play",
    ]
    assert out["seq_elapsed_s"].to_list() == pytest.approx([1.0, 1.9, 9.9, 5.0, 2.0, 30.0])
    assert out["ball_zone"][0] == "middle_third"


def test_ball_zone_boundaries(tmp_cfg, goal):
    ctx = pl.DataFrame(
        {
            "sequence_id": [1],
            "seq_start": [0],
            "phase_type": ["create"],
            "poss_start": [0],
            "poss_kind": ["continuation"],
        }  # fmt: skip
    )
    bx = np.array([40.0, 40.0, 20.0, 0.0, -30.0])
    by = np.array([0.0, 25.0, 0.0, 0.0, 0.0])
    d = _rows(5, bx=bx, by=by).with_columns(
        pl.lit(1, pl.Int64).alias("sequence_id"),
        pl.lit(0.0, pl.Float32).alias("ball_speed"),
        pl.lit(True).alias("ball_detected"),
    )
    out = F.context_features(d, ctx, goal, tmp_cfg, 10).sort("frame")
    assert out["ball_zone"].to_list() == [
        "box", "final_third", "final_third", "middle_third", "first_third",
    ]  # fmt: skip
    assert out["ball_base_value"][0] > out["ball_base_value"][2] > 0
    assert out["ball_base_value"][4] == 0


def test_match_features_on_fixture(pose_cfg):
    df = F.match_features(pose_cfg, MATCH_ID)
    assert df.height > 0
    assert df.columns == [*F.KEY_COLS, *F.AUX_COLS, *F.FEATURES]
    assert set(df["phase_type"].unique()) <= {"build_up", "create", F.FALLBACK}
    # the phases table: home attacks in phase 0, so only away outfield players defend there
    p0 = df.filter(pl.col("sequence_id") == 0)
    assert set(p0["player_id"].unique()) <= {202, 203}
    assert 201 not in df["player_id"].to_list() and 101 not in df["player_id"].to_list()  # keepers
    assert not df.filter(pl.col("player_id") == 203)["is_detected"].any()
    assert (df["frame"] % 2 == 0).all()
    floats = [c for c, dt in df.schema.items() if dt == pl.Float64]
    assert floats == []
    SurrogateFeatures.validate(df)
    X, names = F.as_matrix(df)
    assert X.dtype == np.float32 and X.shape[0] == df.height and "phase_type=create" in names
