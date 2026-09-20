"""Synthetic pass-level tables with a planted body effect (phase 8a's MDE mode, used by 4b).

This is the *pass/outcome* part of the Phase 8a generator and nothing else: no tracking, no pose,
no rendering. It writes the modelling table directly, in the layout Phase 4a produces, so that
hundreds of replicates at the real sample size run in minutes and the Phase 4b pipeline can be run
on them unchanged. The full generator (tracking + pose + events in the SkillCorner raw layout)
lands in Phase 8a; when it does, this module keeps the same planted-effect parameterisation.

The planted model is the one `configs/synth.yaml` declares:

    P(complete) = sigmoid(b0 + beta1 * min_j gap_body_j + b2 * length)

`gap_body = perp_dist - width_union / 2`. The baseline model is given `perp_dist` and a constant
width, so the *only* information the body-aware model has beyond it is the per-defender width
variation — exactly the real-data situation. With `beta1 = 0` the outcome does not depend on the
body at all, which is the null case the pipeline must fail to detect.

`b0` is solved per replicate so that the mean completion probability matches the requested base
rate: the effect size and the base rate are then independent knobs.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

# Marginals fitted to the real pass set (docs/phase4_data.md sections 1 and 4, 16 Sep):
# measured lane width p5-p95 0.35-1.01 m with median 0.65 m, and lane distances whose first slot
# sits a metre or two from the line. Lognormal in both cases - both are positive and right-skewed.
WIDTH_LOG_MEAN = np.log(0.65)
WIDTH_LOG_SD = 0.32
PERP_LOG_MEAN = np.log(1.8)
PERP_LOG_SD = 0.85
SENTINEL_PERP_M = 30.0
PAD_RATE = 0.25  # share of slots with no lane defender at all, by slot depth
LENGTH_LOG_MEAN = np.log(13.0)
LENGTH_LOG_SD = 0.45
B2_LENGTH = -0.03  # configs/synth.yaml beta.b2


@dataclass(frozen=True)
class SynthPasses:
    """A replicate: the modelling table plus the parameters that generated it."""

    table: pl.DataFrame
    beta1: float
    b0: float
    base_rate: float


def _solve_intercept(linear: np.ndarray, target: float) -> float:
    """The `b0` that makes `mean(sigmoid(b0 + linear))` equal `target`, by bisection.

    Monotone in `b0`, so 60 halvings are far more than enough and there is nothing to converge to
    badly; the bracket is wide enough for any base rate we would ever plant.
    """
    lo, hi = -50.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if float(np.mean(1.0 / (1.0 + np.exp(-(mid + linear))))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def generate_passes_only(
    n_passes: int,
    base_rate: float,
    n_possessions: int,
    beta1: float,
    rng: np.random.Generator,
    k: int = 3,
    n_matches: int = 2,
) -> SynthPasses:
    """One replicate of `n_passes` passes grouped into `n_possessions` possessions.

    Possession sizes are drawn from a geometric-like distribution and then the passes are dealt to
    them, so the cluster structure the bootstrap has to cope with (a few long possessions, many
    short ones) is present rather than uniform.
    """
    if n_passes < 1 or n_possessions < 1:
        raise ValueError("n_passes and n_possessions must both be positive")

    weights = rng.gamma(shape=1.5, scale=1.0, size=n_possessions)
    possession = rng.choice(n_possessions, size=n_passes, replace=True, p=weights / weights.sum())
    match_id = (possession % n_matches).astype(np.int32) + 900001

    length = np.exp(rng.normal(LENGTH_LOG_MEAN, LENGTH_LOG_SD, n_passes)).astype(np.float32)
    data: dict[str, np.ndarray] = {
        "match_id": match_id,
        "pass_id": np.array([f"s{i:06d}" for i in range(n_passes)]),
        "possession_id": possession.astype(np.int32),
        "length_m": length,
        "v_pass_mps": rng.normal(14.0, 3.0, n_passes).clip(4.0, 30.0).astype(np.float32),
        "angle_to_goal": rng.uniform(-np.pi, np.pi, n_passes).astype(np.float32),
        "origin_x_m": rng.uniform(-45.0, 45.0, n_passes).astype(np.float32),
        "origin_y_m": rng.uniform(-30.0, 30.0, n_passes).astype(np.float32),
        "pressure_passer_m": np.exp(rng.normal(np.log(3.0), 0.6, n_passes)).astype(np.float32),
        "pressure_receiver_m": np.exp(rng.normal(np.log(3.0), 0.6, n_passes)).astype(np.float32),
        "height_class": np.where(rng.random(n_passes) < 0.26, "lofted", "ground"),
    }

    gap_body = np.full((n_passes, k), np.inf, dtype=np.float64)
    n_real = np.zeros(n_passes, dtype=np.int32)
    for j in range(k):
        padded = rng.random(n_passes) < PAD_RATE * (j + 1) / k
        perp = np.exp(rng.normal(PERP_LOG_MEAN, PERP_LOG_SD, n_passes)) + 0.2 * j
        width = np.exp(rng.normal(WIDTH_LOG_MEAN, WIDTH_LOG_SD, n_passes))
        perp = np.where(padded, SENTINEL_PERP_M, perp)
        data[f"perp_dist_{j + 1}"] = perp.astype(np.float32)
        data[f"along_{j + 1}"] = rng.uniform(0.0, 1.0, n_passes).astype(np.float32)
        data[f"margin_{j + 1}"] = rng.normal(0.0, 0.6, n_passes).astype(np.float32)
        data[f"closing_mps_{j + 1}"] = rng.normal(0.0, 1.5, n_passes).astype(np.float32)
        data[f"width_union_{j + 1}"] = np.where(padded, np.nan, width).astype(np.float32)
        data[f"cos_phi_{j + 1}"] = np.where(
            padded, np.nan, rng.uniform(-1.0, 1.0, n_passes)
        ).astype(np.float32)
        data[f"sin_phi_{j + 1}"] = np.where(
            padded, np.nan, rng.uniform(-1.0, 1.0, n_passes)
        ).astype(np.float32)
        data[f"padded_{j + 1}"] = padded
        data[f"body_usable_{j + 1}"] = ~padded
        gap_body[:, j] = np.where(padded, np.inf, perp - width / 2.0)
        n_real += (~padded).astype(np.int32)

    min_gap = np.min(np.where(np.isfinite(gap_body), gap_body, SENTINEL_PERP_M), axis=1)
    linear = beta1 * min_gap + B2_LENGTH * length
    b0 = _solve_intercept(linear, base_rate)
    p = 1.0 / (1.0 + np.exp(-(b0 + linear)))

    data["completed"] = (rng.random(n_passes) < p).astype(np.int8)
    data["n_def_in_lane"] = n_real.astype(np.int8)
    data["body_ok"] = np.ones(n_passes, dtype=bool)
    data["body_ok_strict"] = n_real == k
    data["n_padded"] = (k - n_real).astype(np.int8)

    # NaN is how numpy carries "no body here"; the real tables carry null, and every consumer
    # downstream distinguishes the two, so convert once at the boundary.
    table = pl.DataFrame(data).with_columns(
        pl.col(pl.Float32).fill_nan(None), pl.col(pl.Float64).fill_nan(None)
    )
    return SynthPasses(table=table, beta1=beta1, b0=b0, base_rate=base_rate)


def planted_gap_swing_m() -> float:
    """Half the p10-p90 spread of the planted body width, in metres.

    The size a planted `beta1` actually has depends on how much `gap_body` moves, and `gap_body`
    moves by half the width. This is the multiplier that turns `beta1` (logit per metre of gap)
    into "logits between a p10-wide and a p90-wide defender", which is how the analysis plan and
    the results doc state the MDE.
    """
    z = 1.2815515655446004  # the standard normal 90th percentile
    p10 = float(np.exp(WIDTH_LOG_MEAN - z * WIDTH_LOG_SD))
    p90 = float(np.exp(WIDTH_LOG_MEAN + z * WIDTH_LOG_SD))
    return (p90 - p10) / 2.0
