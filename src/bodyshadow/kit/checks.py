"""The kit's checks (phase 8, `implementation_plans/phase08_metric_kit.md` §5).

Input is one defender metric per player per match (`UNITS_COLUMNS`). The checks:

- **C0 exposure:** how many players have two qualifying matches, and whether values pile up at a bound;
- **C1 stability:** odd vs even matches in time, split-half `r_full` with a player bootstrap; variant (a) raw,
  (b) position removed, (c) position and team-match removed. Phases 7f–7m used exactly this test;
- **C2 power:** the chance C1 (b) passes if players truly differ by a given share of the spread;
- **C3 placebo:** C1 (b) on a column that should not carry the player;
- **C4 outcome:** the player's value from their other matches against the outcome in the held-out match.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.metrics import reliability as R
from bodyshadow.shadow.payoff import h2_mdc

UNITS_COLUMNS: dict[str, type[pl.DataType]] = {
    "match_id": pl.Int64,
    "player_id": pl.Int64,
    "team_id": pl.Int64,
    "position_group": pl.String,
    "match_order": pl.Int64,
    "value": pl.Float64,
    "weight": pl.Float64,
}
OUTCOME_COLUMNS: dict[str, type[pl.DataType]] = {
    "match_id": pl.Int64,
    "player_id": pl.Int64,
    "outcome": pl.Float64,
}
VARIANTS = ("a", "b", "c")


class KitInputError(ValueError):
    """The input table does not meet the kit's contract."""


def _require(df: pl.DataFrame, columns: dict[str, type[pl.DataType]], name: str) -> pl.DataFrame:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KitInputError(f"{name}: missing column(s) {missing}; expected {list(columns)}")
    try:
        return df.with_columns([pl.col(c).cast(t) for c, t in columns.items()])
    except Exception as e:  # noqa: BLE001 - re-raised with the table's name
        raise KitInputError(f"{name}: a column has the wrong type ({e})") from e


def validate_units(units: pl.DataFrame, placebo: Sequence[str] = ()) -> pl.DataFrame:
    """Cast to the contract and reject duplicates, a player in two teams in one match, and bad weights."""
    d = _require(units, UNITS_COLUMNS, "units")
    for c in placebo:
        if c not in d.columns:
            raise KitInputError(f"units: placebo column {c!r} not found")
        d = d.with_columns(pl.col(c).cast(pl.Float64))
    if d.select(pl.struct("match_id", "player_id").is_duplicated().any()).item():
        raise KitInputError("units: more than one row for a (match_id, player_id)")
    if (d["weight"] <= 0).any() or d["weight"].is_null().any():
        raise KitInputError("units: every weight must be positive")
    if d.select(pl.col("match_order").n_unique().over("match_id").max()).item() > 1:
        raise KitInputError("units: one match has two different match_order values")
    return d.with_columns(pl.col("position_group").fill_null("unknown"))


def validate_outcome(outcome: pl.DataFrame) -> pl.DataFrame:
    d = _require(outcome, OUTCOME_COLUMNS, "outcome")
    if d.select(pl.struct("match_id", "player_id").is_duplicated().any()).item():
        raise KitInputError("outcome: more than one row for a (match_id, player_id)")
    return d


def variants(units: pl.DataFrame, col: str = "value") -> pl.DataFrame:
    """Add (a) raw, (b) position removed and (c) position and team-match removed, weighted by exposure.

    The team-match mean is the `team_mean` column when given (studies computed it over all of the team's
    moments), otherwise the weighted mean of `col` over the table's players of that team in that match.
    """
    w = pl.col("weight")
    d = units.with_columns(pl.col(col).alias("a"))
    if "team_mean" not in d.columns or col != "value":
        d = d.with_columns(((pl.col("a") * w).sum().over("match_id", "team_id") / w.sum().over("match_id", "team_id")).alias("team_mean"))  # fmt: skip

    def centred(c: str) -> pl.Expr:
        return pl.col(c) - (pl.col(c) * w).sum().over("position_group") / w.sum().over(
            "position_group"
        )

    return (
        d.with_columns((pl.col("a") - pl.col("team_mean")).alias("_c"))
        .with_columns(centred("a").alias("b"), centred("_c").alias("c"))
        .drop("_c")
    )


def _units(d: pl.DataFrame, variant: str) -> pl.DataFrame:
    return d.select(
        "player_id",
        pl.col("match_order").alias("order"),
        pl.col(variant).cast(pl.Float64).alias("value"),
        pl.col("weight").cast(pl.Float64),
    )


def bootstrap_r_full(a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """Player bootstrap of `r_full`, drawn in the same order as Phase 7f's loop so results match it."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(reps)):
        i = rng.integers(0, a.size, a.size)
        if a.size > 2 and np.std(a[i]) > 0 and np.std(b[i]) > 0:
            vals.append(R.r_full_of(a[i], b[i]))
    v = np.asarray(vals)
    return v[np.isfinite(v)]


def stability(d: pl.DataFrame, variant: str, cfg: Config, reps: int | None = None) -> dict:
    """C1 on one variant. Passes when the one-sided lower percentile of `r_full` is above 0 (Phase 7f's rule)."""
    k = cfg.kit
    h = R.halves(_units(d, variant), "odd_even", float(k.min_half_weight), 2)
    a, b = h["a"].to_numpy(), h["b"].to_numpy()
    res = R.split_half(a, b)
    vals = bootstrap_r_full(a, b, int(k.bootstrap_reps) if reps is None else reps, int(k.seed))
    q = float(k.one_sided_q)
    p = np.percentile(vals, [100 * q, 2.5, 97.5, 100 * (1 - q)]) if vals.size else [np.nan] * 4
    matches = (
        d.filter(pl.col("player_id").is_in(h["player_id"].implode())).group_by("player_id").len()
    )
    m_med = float(matches["len"].median()) if matches.height else float("nan")

    def need(r: float, target: float) -> float:
        return (
            float("inf")
            if not np.isfinite(r) or r <= 0
            else float(R.lengthening_for(r, target) * m_med)
        )

    r = res["r_full"]
    return {
        **res, "p_lo_one_sided": float(p[0]), "lo95": float(p[1]), "hi95": float(p[2]), "p_hi_one_sided": float(p[3]),
        "passes": bool(np.isfinite(p[0]) and p[0] > 0), "matches_per_player_median": m_med,
        "matches_needed_0_5": need(r, 0.5), "matches_needed_0_8": need(r, 0.8), "halves": h,
    }  # fmt: skip


def exposure(units: pl.DataFrame, cfg: Config) -> dict:
    """C0: how much the table can show, and whether values pile up at a bound (Phase 7g's cap)."""
    k = cfg.kit
    per_player = units.group_by("player_id").len()
    v = units["value"]
    lo, hi = v.min(), v.max()
    at_bound = float(((v == lo) | (v == hi)).mean()) if units.height else 0.0
    h = R.halves(_units(variants(units), "b"), "odd_even", float(k.min_half_weight), 2)
    return {
        "player_matches": units.height,
        "players": per_player.height,
        "matches": units["match_id"].n_unique(),
        "players_two_matches": int((per_player["len"] >= 2).sum()),
        "players_qualifying": h.height,
        "matches_per_player_median": float(per_player["len"].median())
        if per_player.height
        else 0.0,
        "matches_per_player_max": int(per_player["len"].max()) if per_player.height else 0,
        "share_at_bound": at_bound,
        "bound_warning": bool(at_bound >= float(k.bound_warn)),
        "enough": bool(h.height >= int(k.min_players)),
    }


def power(h: pl.DataFrame, cfg: Config) -> dict[float, float]:
    """C2: add a player effect of `s` SD of the position-removed values to both halves; share passing C1.

    Halves are weighted means, so a constant per player moves both by the same amount: the halves are built once.
    """
    k, pw = cfg.kit, cfg.kit.power
    a, b = h["a"].to_numpy(), h["b"].to_numpy()
    if a.size < 3:
        return {float(s): float("nan") for s in pw["shifts_sd"]}
    sd = float(np.std(np.concatenate([a, b]), ddof=1))
    rng = np.random.default_rng(int(k.seed) + 1)
    q = float(k.one_sided_q)
    reps, boots = int(pw["reps"]), int(pw["bootstrap_reps"])
    out = {}
    for s in pw["shifts_sd"]:
        hits = 0
        for _ in range(reps):
            u = rng.normal(0.0, float(s) * sd, a.size)
            idx = rng.integers(0, a.size, (boots, a.size))
            x, y = (a + u)[idx], (b + u)[idx]
            x = x - x.mean(axis=1, keepdims=True)
            y = y - y.mean(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (x * y).sum(axis=1) / np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))
                full = 2 * r / (1 + r)
            full = full[np.isfinite(full)]
            hits += bool(full.size and np.percentile(full, 100 * q) > 0)
        out[float(s)] = hits / reps
    return out


def outcome_link(d: pl.DataFrame, outcome: pl.DataFrame, cfg: Config) -> dict:
    """C4: the player's weighted mean value over their other matches against the outcome in this match.

    Both are centred on position group. Orient the outcome so that a good metric goes with a higher outcome.
    """
    k = cfg.kit
    j = d.select("match_id", "player_id", "position_group", "a", "weight").join(outcome, on=["match_id", "player_id"], how="inner")  # fmt: skip
    by = {int(p): g for (p,), g in d.group_by(["player_id"])}
    rows = []
    for m, p, g, o in j.select("match_id", "player_id", "position_group", "outcome").iter_rows():
        other = by[int(p)].filter(pl.col("match_id") != m)
        if other.height:
            rows.append((int(p), g, float(np.average(other["a"].to_numpy(), weights=other["weight"].to_numpy())), float(o)))  # fmt: skip
    if len(rows) < 4:
        return {
            "n_rows": len(rows),
            "n_players": len({r[0] for r in rows}),
            "r": float("nan"),
            "positive": False,
        }
    t = pl.DataFrame(rows, schema={"player_id": pl.Int64, "position_group": pl.String, "x": pl.Float64, "y": pl.Float64}, orient="row")  # fmt: skip
    t = t.with_columns(
        (pl.col(c) - pl.col(c).mean().over("position_group")).alias(c) for c in ("x", "y")
    )
    x, y = t["x"].to_numpy(), t["y"].to_numpy()
    uniq, codes = np.unique(t["player_id"].to_numpy(), return_inverse=True)
    members = [np.flatnonzero(codes == i) for i in range(uniq.size)]
    rng = np.random.default_rng(int(k.seed))
    vals = []
    for _ in range(int(k.bootstrap_reps)):
        i = np.concatenate([members[j] for j in rng.integers(0, uniq.size, uniq.size)])
        if x[i].std() > 0 and y[i].std() > 0:
            vals.append(np.corrcoef(x[i], y[i])[0, 1])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
    r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    return {"r": r, "lo95": float(lo), "hi95": float(hi), "n_rows": x.size, "n_players": int(uniq.size), "mdc": h2_mdc(int(uniq.size)), "positive": bool(np.isfinite(r) and r > 0 and lo > 0)}  # fmt: skip
