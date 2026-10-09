"""How much the defender ranking moves when the assumptions move (phase 5b).

Two kinds of axis:

- **fast** (aim prior, location term, keeper): the blocked cells do not depend on them, so they are
  replayed from the hits store (`HitsReplay`) without a ray test;
- **recompute** (radii, torso shape, ball height, ground anchoring, joint jitter, canonical
  facing): they change the bodies or the rays, so `scripts.compute_xgppos` runs again under a
  config override into its own stage.

Every run is compared with the default ranking on the defenders ranked by default: Spearman rho,
top-n overlap (|A and B| / n) and the median absolute rank change.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import qmc, spearmanr

from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import GoalGrid, solid_angle_weights
from bodyshadow.value.aim import aim_prior, placement
from bodyshadow.value.hits_store import HitsChunk, recompute_dv
from bodyshadow.value.keeper import keeper_coverage
from bodyshadow.value.shot_value import location_base

# axis -> (config section block, key); fast axes are replayed, the rest recomputed
FAST_AXES = {
    "post_weight": ("aim", "post_weight"),
    "sigma_y_m": ("aim", "sigma_y_m"),
    "low_bias": ("aim", "low_bias"),
    "b_angle": ("v_params", "b_angle"),
    "c_dist": ("v_params", "c_dist"),
    "s_max": ("keeper", "s_max"),
    "sigma_k0_m": ("keeper", "sigma_k0_m"),
}
RECOMPUTE_AXES = {
    "radius_multiplier": "anthropometry.radius_multiplier",
    "torso_mode": "anthropometry.torso_mode",
    "ball_z_mode": "geometry.ball_z_mode",
    "ground_anchor": "pose.ground_anchor",
    "joint_jitter": "value.joint_jitter",
    "canonical_facing": "anthropometry.canonical_stance.facing",
    "canonical_anchor": "anthropometry.canonical_stance.anchor",
}


@dataclass(frozen=True)
class Params:
    """The fast-axis assumptions as plain dicts (the config blocks they come from)."""

    aim: dict
    v_params: dict
    keeper: dict
    max_shot_distance_m: float

    @classmethod
    def from_cfg(cls, cfg) -> "Params":
        return cls(
            aim=cfg.geometry.aim_prior.to_dict(),
            v_params=cfg.value.v_params.to_dict(),
            keeper=cfg.value.keeper.to_dict(),
            max_shot_distance_m=float(cfg.value.max_shot_distance_m),
        )

    def with_values(self, values: Mapping[str, float]) -> "Params":
        blocks = {
            "aim": dict(self.aim),
            "v_params": dict(self.v_params),
            "keeper": dict(self.keeper),
        }
        for axis, v in values.items():
            block, key = FAST_AXES[axis]
            blocks[block][key] = float(v)
        return Params(**blocks, max_shot_distance_m=self.max_shot_distance_m)

    def value_block(self) -> dict:
        return {"v_params": self.v_params, "max_shot_distance_m": self.max_shot_distance_m}


class HitsReplay:
    """Every stored chunk of a stage, packed, with its match's goal: re-weights per `Params`."""

    def __init__(self, chunks: list[HitsChunk], goals: dict[int, tuple[GoalFrame, GoalGrid]]):
        self.chunks = [c for c in chunks if c.row_frame.size]
        self.goals = goals

    def sums(self, p: Params) -> pl.DataFrame:
        """Per `(match_id, player_id)`: `sum_dV` over stored rows (multiply by `dt` for seconds)."""
        value = p.value_block()
        placements = {m: placement(grid, p.aim) for m, (_, grid) in self.goals.items()}
        mids, pids, dvs = [], [], []
        for ch in self.chunks:
            goal, grid = self.goals[ch.match_id]
            m = placements[ch.match_id]
            q = np.stack([aim_prior(m, solid_angle_weights(b, grid)) for b in ch.ball])
            s = np.stack(
                [
                    keeper_coverage(grid, b, None if np.isnan(k).any() else k, p.keeper)
                    for b, k in zip(ch.ball, ch.keeper, strict=True)
                ]
            )
            base = np.array([location_base(b, goal, value) for b in ch.ball])
            dv, _ = recompute_dv(ch, q, s, base)
            mids.append(np.full(dv.size, ch.match_id, np.int32))
            pids.append(ch.player_id)
            dvs.append(dv)
        df = pl.DataFrame(
            {
                "match_id": np.concatenate(mids),
                "player_id": np.concatenate(pids).astype(np.int32),
                "dV": np.concatenate(dvs),
            }
        )
        return df.group_by("match_id", "player_id").agg(pl.col("dV").sum().alias("sum_dV"))


def ranking_from_sums(
    sums: pl.DataFrame, default: pl.DataFrame, dt: float, value: str = "xgppos_per90"
) -> pl.DataFrame:
    """A ranking table shaped like `default` (exposure and the `ranked` flag kept) for new sums."""
    return (
        default.select("match_id", "player_id", "ranked", "usable_defensive_s", "defensive_s_per90")
        .join(sums, on=["match_id", "player_id"], how="left")
        .with_columns(
            (
                pl.col("sum_dV").fill_null(0.0) * dt / pl.col("usable_defensive_s")
                * pl.col("defensive_s_per90")
            ).alias(value)
        )
    )  # fmt: skip


def ranking_stability(
    default: pl.DataFrame, other: pl.DataFrame, top_n: int, value: str = "xgppos_per90"
) -> dict[str, float]:
    """Spearman rho, top-n overlap and median |rank change| over the defenders ranked by default."""
    keys = ["match_id", "player_id"]
    a = default.filter(pl.col("ranked")).select(*keys, pl.col(value).alias("a"))
    both = a.join(other.select(*keys, pl.col(value).alias("b")), on=keys, how="left").with_columns(
        pl.col("b").fill_null(0.0)
    )
    n = both.height
    if n < 2:
        return {
            "rho": float("nan"),
            "top_overlap": float("nan"),
            "median_rank_change": float("nan"),
        }
    ra = both["a"].rank("ordinal", descending=True).cast(pl.Int64).to_numpy()
    rb = both["b"].rank("ordinal", descending=True).cast(pl.Int64).to_numpy()
    k = min(top_n, n)
    rho = float(spearmanr(both["a"].to_numpy(), both["b"].to_numpy()).statistic)
    return {
        "rho": rho,
        "top_overlap": float(np.sum((ra <= k) & (rb <= k)) / k),
        "median_rank_change": float(np.median(np.abs(ra - rb))),
    }


def axis_range(values) -> tuple[float, float] | tuple[str, str]:
    """`(low, high)` of a sweep list: numeric min/max, or the non-default categorical values."""
    vals = list(values)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return float(min(vals)), float(max(vals))
    return vals[0], vals[-1]


def lhs_draws(axes: Mapping[str, tuple[float, float]], n: int, seed: int) -> list[dict]:
    """`n` Latin-hypercube draws over the numeric `(low, high)` ranges of `axes`, jointly."""
    names = list(axes)
    unit = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    lo = np.array([axes[a][0] for a in names])
    hi = np.array([axes[a][1] for a in names])
    pts = lo + unit * (hi - lo)
    return [dict(zip(names, row.tolist(), strict=True)) for row in pts]
