import numpy as np
import polars as pl
import pytest

from bodyshadow.io import dtypes


def test_cm_roundtrip_error_below_half_cm():
    x = np.linspace(-52.5, 52.5, 1001)
    cm = (pl.Series(x) * 100).round(0).cast(pl.Int16).to_numpy()
    assert np.max(np.abs(dtypes.cm_to_m(cm) - x)) <= 0.005 + 1e-5  # half a cm + float32 epsilon
    assert dtypes.cm_to_m(cm).dtype == np.float32


def test_int16_overflow_raises():
    with pytest.raises(dtypes.DtypeError):
        dtypes.assert_int16_range(pl.DataFrame({"x": [0.0, 354.01]}), ["x"])
    dtypes.assert_int16_range(pl.DataFrame({"x": [-327.0, 327.0]}), ["x"])


def test_no_float64_after_enforce():
    with pytest.raises(dtypes.DtypeError):
        dtypes.assert_no_float64(pl.DataFrame({"a": [1.0]}))
    dtypes.assert_no_float64(pl.DataFrame({"a": pl.Series([1.0], dtype=pl.Float32)}))
