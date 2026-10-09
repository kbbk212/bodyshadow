"""Variance partition of a per-match metric: player within team, team, match-to-match (phase 7).

    y_{m,p} = mu + team_t + player_{p|t} + e_{m,p}

fitted with `statsmodels` MixedLM (groups = team, a variance component for player within team).
`ICC_player` is the share of variance that belongs to the player: the quantity that says whether a
metric describes *the defender* rather than his team or the day. If MixedLM fails, a one-way
ANOVA ICC over players is returned and labelled as the fallback.
"""

import warnings

import numpy as np
import polars as pl


def icc_mixed(df: pl.DataFrame, y: str = "value") -> dict:
    """`df`: `player_id, team_id, <y>` (one row per match-player). Variance components + ICCs."""
    import statsmodels.formula.api as smf

    pdf = df.select(pl.col(y).cast(pl.Float64).alias("y"), "player_id", "team_id").to_pandas()
    pdf["player_id"] = pdf["player_id"].astype(str)
    pdf["team_id"] = pdf["team_id"].astype(str)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mixedlm("y ~ 1", pdf, groups="team_id", re_formula="1",
                                vc_formula={"player": "0 + C(player_id)"})  # fmt: skip
            fit = model.fit(reml=True, method=["lbfgs", "powell"])
        if not fit.converged:
            raise RuntimeError("MixedLM did not converge")
        s_team = float(fit.cov_re.iloc[0, 0])
        s_player = float(fit.vcomp[0])
        s_resid = float(fit.scale)
        method = "mixedlm"
    except Exception as exc:  # noqa: BLE001 - any fitting failure takes the documented fallback
        out = icc_oneway(df, y)
        out["fallback_reason"] = str(exc)
        return out
    total = s_team + s_player + s_resid
    return {
        "method": method,
        "var_team": s_team,
        "var_player": s_player,
        "var_resid": s_resid,
        "icc_player": s_player / total if total > 0 else float("nan"),
        "icc_team": s_team / total if total > 0 else float("nan"),
        "n_rows": df.height,
        "n_players": df["player_id"].n_unique(),
        "n_teams": df["team_id"].n_unique(),
    }


def icc_oneway(df: pl.DataFrame, y: str = "value") -> dict:
    """ICC(1) over players from the one-way ANOVA mean squares (unbalanced: n0 correction)."""
    g = df.group_by("player_id").agg(pl.col(y).mean().alias("m"), pl.len().alias("n"))
    grand = float(df[y].mean())
    k, N = g.height, df.height
    ssb = float((g["n"] * (g["m"] - grand) ** 2).sum())
    ssw = float(df.join(g, on="player_id").select(((pl.col(y) - pl.col("m")) ** 2).sum()).item())
    msb, msw = ssb / max(k - 1, 1), ssw / max(N - k, 1)
    n0 = (N - float((g["n"] ** 2).sum()) / N) / max(k - 1, 1)
    s_player = max((msb - msw) / n0, 0.0) if n0 > 0 else float("nan")
    total = s_player + msw
    return {"method": "oneway_anova", "var_team": float("nan"), "var_player": s_player,
            "var_resid": msw, "icc_player": s_player / total if total > 0 else float("nan"),
            "icc_team": float("nan"), "n_rows": N, "n_players": k,
            "n_teams": df["team_id"].n_unique() if "team_id" in df.columns else None}  # fmt: skip


def bootstrap_icc(df: pl.DataFrame, reps: int, seed: int, y: str = "value") -> dict:
    """Cluster bootstrap over teams, refitting each time; copies of a team get fresh ids."""
    rng = np.random.default_rng(seed)
    teams = np.array(sorted(df["team_id"].unique().to_list()))
    vals, team_vals, failures = [], [], 0
    for _ in range(reps):
        picks = rng.choice(teams, size=teams.size, replace=True)
        parts = [
            df.filter(pl.col("team_id") == t).with_columns(
                pl.lit(j, pl.Int64).alias("team_id"),
                (pl.col("player_id").cast(pl.Int64) * 1000 + j).alias("player_id"),
            )
            for j, t in enumerate(picks)
        ]
        res = icc_mixed(pl.concat(parts), y)
        if res["method"] != "mixedlm":
            failures += 1
            continue
        vals.append(res["icc_player"])
        team_vals.append(res["icc_team"])

    def ci(v: list[float]) -> tuple[float, float]:
        a = np.asarray([x for x in v if np.isfinite(x)])
        return tuple(np.percentile(a, [2.5, 97.5]).tolist()) if a.size else (np.nan, np.nan)

    (plo, phi), (tlo, thi) = ci(vals), ci(team_vals)
    return {"icc_player_lo": plo, "icc_player_hi": phi, "icc_team_lo": tlo, "icc_team_hi": thi,
            "boot_failures": failures, "boot_reps": reps}  # fmt: skip
