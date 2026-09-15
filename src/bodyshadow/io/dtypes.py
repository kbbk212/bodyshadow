"""Dtype policy: int16 centimetres on disk, float32 metres in memory, never float64.

Conversions between centimetres and metres happen only in `io/`.
"""

import numpy as np
import polars as pl

INT16_MIN, INT16_MAX = -32768, 32767


class DtypeError(ValueError):
    """A value does not fit its on-disk dtype, or a forbidden dtype was produced."""


def m_to_cm_i16(expr: pl.Expr) -> pl.Expr:
    """Metres (float) → int16 centimetres, rounded. Overflow is checked by `assert_int16_range`."""
    return (expr * 100.0).round(0).cast(pl.Int16, strict=True)


def cm_to_m(a: np.ndarray) -> np.ndarray:
    """int16 centimetres → float32 metres (NaN-preserving if `a` is already float)."""
    return a.astype(np.float32) / np.float32(100.0)


def assert_int16_range(df: pl.DataFrame, metre_cols: list[str]) -> None:
    """Raise if any metre value would overflow int16 centimetres (±327.67 m)."""
    for c in metre_cols:
        s = df[c]
        if s.null_count() == s.len():
            continue
        lo, hi = s.min(), s.max()
        if lo * 100 < INT16_MIN or hi * 100 > INT16_MAX:
            raise DtypeError(f"column {c}: range [{lo}, {hi}] m overflows int16 centimetres")


def assert_no_float64(df: pl.DataFrame | pl.LazyFrame) -> None:
    schema = df.collect_schema() if isinstance(df, pl.LazyFrame) else df.schema
    bad = [name for name, dt in schema.items() if dt == pl.Float64]
    if bad:
        raise DtypeError(f"float64 columns are forbidden on disk: {bad}")
