"""Derived-table schemas (02 §6.4): the checks later stages rely on."""

import polars as pl
import pytest

from bodyshadow.io import schemas


def _sequences(**over) -> pl.DataFrame:
    row = {
        "match_id": 1, "sequence_id": 5, "possession_id": 2, "period": 1, "frame_start": 100,
        "frame_end": 150, "attacking_team_id": 10, "defending_team_id": 20,
        "phase_type": "build_up", "end_reason": "possession_loss", "source": "phase",
    } | over  # fmt: skip
    return pl.DataFrame([row]).cast(
        {
            "match_id": pl.Int32, "sequence_id": pl.Int32, "possession_id": pl.Int32,
            "period": pl.Int8, "frame_start": pl.Int32, "frame_end": pl.Int32,
            "attacking_team_id": pl.Int32, "defending_team_id": pl.Int32,
            "phase_type": pl.Categorical, "end_reason": pl.Categorical, "source": pl.Categorical,
        }
    )  # fmt: skip


def test_valid_sequences_pass():
    schemas.Sequences.validate(_sequences())


@pytest.mark.parametrize(
    "over",
    [{"defending_team_id": 10}, {"frame_end": 99}, {"source": "guess"}, {"period": 3}],
)
def test_bad_sequences_raise(over):
    with pytest.raises(Exception):  # noqa: B017 - pandera raises SchemaError subclasses
        schemas.Sequences.validate(_sequences(**over))


def test_five_hz_tables_reject_odd_frames():
    df = pl.DataFrame(
        {"match_id": [1, 1], "frame": [0, 3], "player_id": [9, 9], "kp": [0, 0],
         "x_cm": [1, 1], "y_cm": [1, 1], "z_cm": [1, 1], "p90_err_mm": [None, 80],
         "flag_bone": [0, 0], "flag_swap": [False, False], "interpolated": [False, True],
         "ground_offset_cm": [None, -4]},
    ).cast(
        {"match_id": pl.Int32, "frame": pl.Int32, "player_id": pl.Int32, "kp": pl.Int8,
         "x_cm": pl.Int16, "y_cm": pl.Int16, "z_cm": pl.Int16, "p90_err_mm": pl.UInt16,
         "flag_bone": pl.UInt8, "ground_offset_cm": pl.Int16}
    )  # fmt: skip
    with pytest.raises(Exception, match="frame_is_even"):
        schemas.PoseClean.validate(df)
    schemas.PoseClean.validate(df.head(1))


def test_no_float64_in_any_schema():
    for name, model in {**schemas.RAW_TABLES, **schemas.DERIVED_TABLES}.items():
        dtypes = [str(c.dtype) for c in model.to_schema().columns.values()]
        assert "Float64" not in dtypes, name
