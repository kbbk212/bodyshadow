"""Phase 7f: effective reach from pose (horizontal hip-to-foot distance, usable frames near the ball)."""

import polars as pl
import pytest

from bodyshadow.io.joints import JOINTS
from bodyshadow.pose import reach


def test_reach_samples_and_quantile():
    hip, toe, heel = JOINTS.index("midHip"), JOINTS.index("rBigToe"), JOINTS.index("lHeel")
    rows = []
    for f in range(0, 40, 2):
        ext = 100 if f < 38 else 50  # a 1.0 m leg extension on most frames
        rows += [(f, 7, hip, 0, 0), (f, 7, toe, ext, 0), (f, 7, heel, 0, 20)]
    pose = pl.DataFrame(rows, schema=["frame", "player_id", "kp", "x_cm", "y_cm"], orient="row",
                        schema_overrides={"kp": pl.Int8, "x_cm": pl.Int16, "y_cm": pl.Int16})  # fmt: skip
    cov = pl.DataFrame({"frame": list(range(0, 40, 2)), "player_id": [7] * 20,
                        "usable": [True] * 19 + [False], "dist_ball_m": [1.0] * 20})  # fmt: skip
    s = reach.reach_samples(pose, cov, 3.0)
    assert s.height == 19  # the unusable frame is gone
    assert s["reach_m"].max() == pytest.approx(1.0)
    per = reach.effective_reach(s, 0.95, 10)
    assert per["reach_m"][0] == pytest.approx(1.0) and reach.population_reach(per) == pytest.approx(
        1.0
    )
    far = cov.with_columns(pl.lit(5.0).alias("dist_ball_m"))
    assert reach.reach_samples(pose, far, 3.0).height == 0
