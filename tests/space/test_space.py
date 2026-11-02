"""Phase 7i: danger targets and surface, control field, remove-one, ghost guards."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.space import control, danger, ghost

P = {"reaction_s": 0.3, "v_max_mps": 7.0, "reach_m": 0.7, "tau_s": 0.5}


def labels(n=60, poss=lambda f: 1) -> pl.DataFrame:
    rows = [(f, poss(f), 11, f * 10, 0) for f in range(0, n, 2)]
    return pl.DataFrame(rows, schema={"frame": pl.Int32, "possession_id": pl.Int32, "attacking_team_id": pl.Int32, "ball_x_cm": pl.Int32, "ball_y_cm": pl.Int32}, orient="row")  # fmt: skip


def test_shot_target_window_and_same_possession():
    shots = pl.DataFrame({"frame": [40], "possession_id": [1]})
    t = danger.shot_targets(labels(), shots, 10).sort("frame")
    d = dict(zip(t["frame"], t["shot"], strict=True))
    assert d[30] and d[38] and not d[28] and not d[40] and not d[42]
    other = danger.shot_targets(
        labels(poss=lambda f: 1 if f < 36 else 2),
        shots.with_columns(pl.lit(2).alias("possession_id")),
        10,
    ).sort("frame")
    e = dict(zip(other["frame"], other["shot"], strict=True))
    assert not e[30] and e[38]  # frame 30 is another possession


def test_thinning_rates():
    f = pl.DataFrame({"f": list(range(0, 40, 2))})
    assert f.filter(danger.thinned(pl.col("f"), 2))["f"].to_list() == [0, 4, 10, 14, 20, 24, 30, 34]
    assert f.filter(danger.thinned(pl.col("f"), 1))["f"].to_list() == [0, 10, 20, 30]


def test_surface_learns_near_goal_is_dangerous_and_holds_a_match_out():
    rng = np.random.default_rng(0)
    n = 20000
    x, y = rng.uniform(-52, 52, n), rng.uniform(-34, 34, n)
    p = 1 / (1 + np.exp(-(0.12 * x - 3.0 - 0.05 * np.abs(y))))
    rows = pl.DataFrame(
        {"match_id": rng.integers(1, 4, n), "x_m": x, "y_m": y, "shot": rng.random(n) < p}
    )
    s = danger.fit_surface(rows)
    assert set(s.coef) == {1, 2, 3}
    near, far = (
        s.at(1, np.array([45.0]), np.array([0.0])),
        s.at(1, np.array([-45.0]), np.array([0.0])),
    )
    assert near[0] > 0.7 > 0.05 > far[0]
    assert s.at(1, np.array([30.0]), np.array([10.0])) == pytest.approx(
        s.at(1, np.array([30.0]), np.array([-10.0]))
    )


def test_surface_save_and_load(tmp_path):
    rng = np.random.default_rng(1)
    rows = pl.DataFrame(
        {
            "match_id": rng.integers(1, 3, 4000),
            "x_m": rng.uniform(-50, 50, 4000),
            "y_m": rng.uniform(-30, 30, 4000),
            "shot": rng.random(4000) < 0.2,
        }
    )
    s = danger.fit_surface(rows)
    s.save(tmp_path / "d.npz")
    t = danger.Surface.load(tmp_path / "d.npz")
    assert t.at(2, np.array([10.0]), np.array([5.0])) == pytest.approx(
        s.at(2, np.array([10.0]), np.array([5.0]))
    )


def field():
    grid = control.pitch_grid(20.0, 10.0, 2.0)
    att = control.influence(np.array([[-5.0, 0.0]]), np.zeros((1, 2)), grid, P)
    dfd = control.influence(np.array([[5.0, 0.0], [0.0, 4.0]]), np.zeros((2, 2)), grid, P)
    return grid, att, dfd


def test_control_falls_as_a_defender_approaches():
    grid, att, _ = field()
    cell = np.argmin(((grid - np.array([5.0, 0.0])) ** 2).sum(axis=1))
    near = control.influence(np.array([[5.0, 0.0]]), np.zeros((1, 2)), grid, P)
    far = control.influence(np.array([[-9.0, 0.0]]), np.zeros((1, 2)), grid, P)
    assert att[0, cell] / (att[0, cell] + near[0, cell]) < att[0, cell] / (
        att[0, cell] + far[0, cell]
    )


def test_remove_one_fast_path_equals_recompute_and_raises_exposure():
    grid, att, dfd = field()
    weights = np.ones(grid.shape[0], np.float32)
    a, d = att.sum(axis=0), dfd.sum(axis=0)
    fast = control.remove_one(a, d, dfd, weights)
    for i in range(2):
        assert fast[i] == pytest.approx(control.exposure(a, d - dfd[i], weights), rel=1e-5)
        assert fast[i] > control.exposure(a, d, weights)


def test_defender_at_their_ghost_has_zero_value():
    grid, att, dfd = field()
    weights = np.ones(grid.shape[0], np.float32)
    a, d = att.sum(axis=0), dfd.sum(axis=0)
    same = control.replace_one(a, d, dfd, dfd, weights)
    assert same == pytest.approx(np.full(2, control.exposure(a, d, weights)), rel=1e-5)


def test_zero_danger_pitch_gives_zero_exposure():
    grid, att, dfd = field()
    assert control.exposure(att.sum(axis=0), dfd.sum(axis=0), np.zeros(grid.shape[0])) == 0.0


def test_attack_flip_symmetry():
    grid = control.pitch_grid(20.0, 10.0, 2.0)
    a = control.influence(np.array([[3.0, 2.0]]), np.array([[1.0, 0.5]]), grid, P)
    b = control.influence(np.array([[-3.0, -2.0]]), np.array([[-1.0, -0.5]]), -grid, P)
    assert a == pytest.approx(b)


def test_turning_cost_lowers_influence_and_nan_velocity_is_still():
    grid = control.pitch_grid(20.0, 10.0, 2.0)
    xy = np.array([[0.0, 0.0]])
    assert (
        control.influence(xy, np.zeros((1, 2)), grid, P, np.array([0.3]))
        < control.influence(xy, np.zeros((1, 2)), grid, P)
    ).all()
    assert control.influence(xy, np.full((1, 2), np.nan), grid, P) == pytest.approx(
        control.influence(xy, np.zeros((1, 2)), grid, P)
    )


def test_ball_weight():
    g = np.array([[0.0, 0.0], [25.0, 0.0]], np.float32)
    w = control.ball_weight(g, np.array([0.0, 0.0]), 25.0)
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(np.exp(-1.0))
    assert (control.ball_weight(g, np.array([0.0, 0.0]), None) == 1).all()


def test_ghost_guard_and_design_has_no_own_data():
    with pytest.raises(ValueError, match="own data"):
        ghost.assert_no_own_columns(["ball_x", "dx"])
    rows = pl.DataFrame(
        {c: [1.0, 2.0] for c in ghost.CONTEXT_NUMERIC}
        | {c: ["a", "b"] for c in ghost.CONTEXT_CATS}
        | {"x_m": [9.0, 9.0], "dx": [1.0, 1.0]}
    )
    _, names = ghost.design(rows)
    assert "x_m" not in names and "dx" not in names and "role=a" in names


def test_context_row_excludes_the_defender_by_construction():
    ball = np.array([10.0, 0.0])
    att = np.array([[11.0, 0.0], [20.0, 0.0], [12.0, 1.0], [14.0, 0.0]])
    mates = np.array([[0.0, 0.0], [2.0, 4.0]])
    r = ghost.context_row(ball, np.zeros(2), att, mates, np.zeros((2, 2)))
    assert r[4:6] == [1.0, 0.0] and r[6:8] == [2.0, 1.0]  # nearest attackers relative to the ball
    assert r[10:14] == [-9.0, 2.0, 2.0, 4.0]


def test_ghost_folds_never_train_on_the_player(tmp_cfg):
    rng = np.random.default_rng(2)
    n = 2000
    players = rng.integers(0, 20, n)
    rows = pl.DataFrame(
        {"match_id": rng.integers(1, 3, n), "frame": np.arange(n), "player_id": players, "dx": rng.normal(0, 1, n), "dy": rng.normal(0, 1, n),
         **{c: rng.normal(0, 1, n) for c in ghost.CONTEXT_NUMERIC}, **{c: rng.choice(["a", "b"], n) for c in ghost.CONTEXT_CATS}}
    )  # fmt: skip
    # a player's dx equal to a large per-player constant cannot be predicted out of fold
    rows = rows.with_columns((pl.col("player_id") * 10.0).alias("dx"))
    out = ghost.fit_ghost(rows, tmp_cfg)
    assert out.height == n
    err = np.abs(out["gx_rel"].to_numpy() - rows["dx"].to_numpy())
    assert np.median(err) > 10.0
