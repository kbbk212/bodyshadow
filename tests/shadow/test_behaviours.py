"""Phase 7j: behaviour definitions: geometry, team context, arrival, run tracking and the O10 guard."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.shadow import behaviours as bh
from bodyshadow.shadow.engage import assert_no_provider_fields

HALF = 50.0


def unit(ex, ey, cx=30.0, cy=10.0) -> pl.DataFrame:
    return pl.DataFrame(
        {"event_id": ["e"], "frame": [10], "player_id": [1], "team_id": [2], "ex": [ex], "ey": [ey],
         "carrier_x_m": [cx], "carrier_y_m": [cy]},
        schema_overrides={"frame": pl.Int32, "player_id": pl.Int32, "team_id": pl.Int32},
    )  # fmt: skip


def test_blocking_line_and_showing_outside():
    on_line = bh.engagement_geometry(unit(40.0, 5.0), HALF).row(0, named=True)
    assert on_line["e2"] == pytest.approx(1.0)  # between the carrier and the goal centre
    behind = bh.engagement_geometry(unit(20.0, 15.0), HALF).row(0, named=True)
    assert behind["e2"] == pytest.approx(-1.0)
    assert on_line["e7"] is True and behind["e7"] is False  # 5 m vs 15 m from the centre line


def feats(rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"frame": pl.Int32, "player_id": pl.Int32, "team_id": pl.Int32,
                                      "x_m": pl.Float32, "y_m": pl.Float32}, orient="row")  # fmt: skip


def test_team_context_cover_and_counts():
    u = unit(32.0, 10.0)
    f = feats([
        (10, 1, 2, 32.0, 10.0),  # the engager, 2 m from the carrier
        (10, 3, 2, 38.0, 10.0),  # goal side of the engager, 6 m away: cover
        (10, 4, 2, 31.0, 13.0),  # closer to the carrier, not goal side
        (10, 5, 9, 33.0, 10.0),  # the other team: never counted
        (11, 6, 2, 33.0, 10.0),  # another frame: never counted
    ])  # fmt: skip
    r = bh.team_context(u, f, HALF).row(0, named=True)
    assert r["cover_dist_m"] == pytest.approx(6.0)
    assert r["n_within_3"] == 1 and r["n_within_5"] == 2 and r["n_within_8"] == 3
    no_cover = bh.team_context(u, f.filter(pl.col("player_id") != 3), HALF).row(0, named=True)
    assert no_cover["cover_dist_m"] is None


def test_first_within_reads_the_event_window_only():
    eng = pl.DataFrame({"event_id": ["e"], "frame": [10], "frame_end": [20], "player_id": [1], "carrier_id": [9]},
                       schema_overrides={"frame": pl.Int32, "frame_end": pl.Int32, "player_id": pl.Int32, "carrier_id": pl.Int32})  # fmt: skip
    rows = []
    for f in range(0, 40, 2):
        dist = {8: 2.0, 16: 2.0, 30: 1.0}.get(f, 8.0)
        rows += [(f, 9, 0, 0), (f, 1, int(dist * 100), 0)]
    t = pl.DataFrame(rows, schema={"frame": pl.Int32, "player_id": pl.Int32, "x_cm": pl.Int16, "y_cm": pl.Int16}, orient="row")  # fmt: skip
    assert bh.first_within(eng, t, 3.0, 2)["frame"].to_list() == [
        16
    ]  # not 8 (before), not 30 (after)


def kin(fn) -> pl.DataFrame:
    rows = []
    for f in range(0, 60):
        for pid, (x, y, vx, vy) in fn(f).items():
            rows.append((f, pid, x, y, vx, vy, True))
    return pl.DataFrame(
        rows, schema=["frame", "player_id", "x", "y", "vx", "vy", "is_detected"], orient="row"
    )


def scene(f):
    t = f / 10
    # runner goes +x at 5 m/s; the defender follows at 5 m/s after standing still for 0.5 s
    moved = max(0.0, t - 0.5)
    return {
        1: (10.0 + 5 * t, 0.0, 5.0, 0.0),
        2: (12.0 + 5 * moved, 0.0, 5.0 if t >= 0.5 else 0.0, 0.0),
    }


def test_run_behaviours_gap_goal_side_and_reaction(tmp_cfg):
    ta = bh.TrackArrays(kin(scene))
    r = bh.run_behaviours(ta, 1, 2, 0, 1.0, HALF, 1.5, tmp_cfg)
    assert r["dist_start_m"] == pytest.approx(2.0)
    assert r["r1"] == pytest.approx(-1.5, abs=0.01)  # the gap goes from 2.0 m to 0.5 m
    assert r["r3"] == pytest.approx(0.5, abs=0.11)
    assert r["goal_side_at_f0"] is True and r["r2"] is False  # the runner has passed the defender


def test_goal_side_holds_for_both_attack_directions(tmp_cfg):
    def mirrored(f):
        return {k: (-v[0], -v[1], -v[2], -v[3]) for k, v in scene(f).items()}

    a = bh.run_behaviours(bh.TrackArrays(kin(scene)), 1, 2, 0, 1.0, HALF, 1.5, tmp_cfg)
    b = bh.run_behaviours(bh.TrackArrays(kin(mirrored)), 1, 2, 0, -1.0, HALF, 1.5, tmp_cfg)
    for k in ("r1", "r2", "r3", "goal_side_at_f0"):
        assert a[k] == pytest.approx(b[k])


def test_reaction_censored_and_missing_position(tmp_cfg):
    still = lambda f: {1: (10.0 + 0.5 * f, 0.0, 5.0, 0.0), 2: (12.0, 0.0, 0.0, 0.0)}  # noqa: E731
    r = bh.run_behaviours(bh.TrackArrays(kin(still)), 1, 2, 0, 1.0, HALF, 1.5, tmp_cfg)
    assert r["r3"] == pytest.approx(1.5)
    assert bh.run_behaviours(bh.TrackArrays(kin(still)), 1, 99, 0, 1.0, HALF, 1.5, tmp_cfg) is None


def test_onset_needs_the_hold():
    blip = np.array([0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0])
    assert bh.onset_time(blip, 0.1, 1.0, 3) == pytest.approx(0.4)


def test_run_fields_are_blocked_from_design_matrices():
    for bad in ("targeted", "received", "dangerous"):
        with pytest.raises(ValueError, match="O10"):
            assert_no_provider_fields(["r1", bad])
