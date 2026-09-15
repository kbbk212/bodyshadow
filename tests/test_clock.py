import polars as pl
import pytest

from bodyshadow.io import clock


def test_pose_frame_multiple_of_5_maps_to_even_frame():
    df = pl.DataFrame({"pf": [0, 5, 10, 124795, 3]}).with_columns(
        clock.pose_to_frame(pl.col("pf")).alias("f")
    )
    assert df["f"].to_list() == [0, 2, 4, 49918, None]
    back = pl.DataFrame({"f": [0, 2, 49918, 49795]}).with_columns(
        clock.frame_to_pose(pl.col("f")).alias("pf")
    )
    assert back["pf"].to_list() == [
        0,
        5,
        124795,
        124487,
    ]  # odd frames floor, as in the provider sample


def test_t_s_from_match_periods_not_timestamp():
    periods = clock.periods_frame([{"period": 1, "start_frame": 10, "end_frame": 99},
                                   {"period": 2, "start_frame": 100, "end_frame": 199}])  # fmt: skip
    df = (
        pl.DataFrame(
            {"frame": [10, 35, 100, 150], "period": [1, 1, 2, 2]},
            schema={"frame": pl.Int32, "period": pl.Int8},
        )
        .join(periods, on="period")
        .with_columns(clock.t_s(pl.col("frame"), pl.col("start_frame"), 10).alias("t"))
    )
    assert df["t"].to_list() == pytest.approx([0.0, 2.5, 0.0, 5.0])
    assert df["t"].dtype == pl.Float32
