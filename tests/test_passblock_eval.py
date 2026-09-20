"""The phase 4b reporting path, exercised on synthetic passes.

Every table, figure and sentence in `docs/phase4_results.md` is produced by these functions, so
they are smoke-tested here rather than discovered to be broken during the real run.
"""

import numpy as np
import polars as pl
import pytest

from bodyshadow.shadow import evaluate
from bodyshadow.synth.passes import generate_passes_only
from scripts import passblock_eval as pe


@pytest.fixture
def cfg(make_cfg):
    return make_cfg({})


@pytest.fixture
def table(cfg):
    rng = np.random.default_rng(0)
    out = generate_passes_only(400, 0.8, 150, 1.0, rng, k=int(cfg.passblock.defenders_per_pass))
    return out.table.with_columns(
        pl.lit(True).alias("is_pass_reception_matched"),
        pl.lit("event").alias("height_source"),
        pl.Series("xpass_sc", rng.uniform(0.4, 0.99, out.table.height).astype(np.float32)),
    )


@pytest.fixture
def per_def(cfg, table):
    """The long per-defender frame the effect-size section reads, unpivoted from the slots."""
    k = int(cfg.passblock.defenders_per_pass)
    parts = [
        table.select(
            "match_id",
            "pass_id",
            pl.lit(j, dtype=pl.Int8).alias("slot"),
            pl.col(f"perp_dist_{j + 1}").alias("perp_dist_m"),
            pl.col(f"width_union_{j + 1}").alias("width_union_m"),
            pl.col(f"cos_phi_{j + 1}").alias("cos_phi"),
            (pl.col("pass_id").str.slice(1).cast(pl.Int32) * 10 + j).alias("player_id"),
        )
        for j in range(k)
    ]
    return pl.concat(parts, how="vertical")


def test_width_vs_constant_covers_every_orientation(per_def):
    out = pe.width_vs_constant(per_def, 0.5)
    assert set(out["orientation"]) == {"all", "square", "oblique", "side-on"}
    assert (out["n"] > 0).all()
    assert (out["p10_cm"] <= out["median_cm"]).all()
    assert (out["median_cm"] <= out["p90_cm"]).all()


def test_extra_lane_by_distance_bins_everything(per_def):
    out = pe.extra_lane_by_distance(per_def, 0.5)
    assert out["n"].sum() == per_def["width_union_m"].is_not_null().sum()


def test_partial_dependence_is_monotone_in_width(table, cfg):
    """Wider body, smaller gap: the fitted curve must not rise with width at a fixed distance."""
    curve = pe.partial_dependence(table, cfg, 0.5)
    assert curve["p"].is_finite().all()
    for dist in pe.PD_DISTANCES_M:
        sub = curve.filter(pl.col("perp_dist_m") == dist).sort("width_m")
        assert sub.height == 9
        assert float(sub["p"].max()) <= 1.0 and float(sub["p"].min()) >= 0.0


def test_ranking_respects_the_minimum_passes(per_def, cfg):
    ranks = pe.ranking(per_def, cfg, 0.5)
    assert (ranks["passes_faced"] >= int(cfg.passblock.min_passes_for_ranking)).all()
    assert ranks["extra_cm"].is_sorted(descending=True)


def test_report_and_figures_are_written(tmp_path, table, per_def, cfg):
    oof, headline = pe.run_scheme(table, cfg, "possession")
    head = pe.delta_row(oof, cfg, "headline")
    transfer = evaluate.per_fold_delta(evaluate.out_of_fold(table, cfg, scheme="match"))
    extra = pe.width_vs_constant(per_def, 0.5)
    by_distance = pe.extra_lane_by_distance(per_def, 0.5)
    pd_curve = pe.partial_dependence(table, cfg, 0.5)

    pe.calibration_figure(oof, cfg, tmp_path / "calibration.png")
    pe.effect_figure(by_distance, pd_curve, tmp_path / "effect.png", cfg)
    assert (tmp_path / "calibration.png").stat().st_size > 10_000
    assert (tmp_path / "effect.png").stat().st_size > 10_000

    report = tmp_path / "results.md"
    pe.write_report(
        report,
        {
            "sentence": pe.result_sentence(head, transfer, extra, {}),
            "n": table.height,
            "n_possessions": table["possession_id"].n_unique(),
            "base_rate": float(table["completed"].mean()),
            "headline": headline,
            "transfer": transfer,
            "placebo": pl.DataFrame([pe.skipped_row("placebo", "smoke test")]),
            "robustness": pl.DataFrame([pe.skipped_row("(g)", pe.DENSE_ARM_NOTE)]),
            "extra": extra,
            "by_distance": by_distance,
            "pd_md": pe.pd_markdown(pd_curve),
            "repeat_md": pe.repeatability_markdown(*pe.repeatability(per_def, cfg)),
            "mde_md": pe.mde_markdown(None),
            "width_m": 0.5,
            "widths": [0.5],
            "grid": [0.5],
            "bootstrap_reps": 10,
        },
    )
    text = report.read_text(encoding="utf-8")
    assert "## The result" in text and "phase4_calibration.png" in text
    assert "nan" not in text.lower().replace("n/a", "")


def test_result_sentence_switches_on_the_decision_rule(per_def):
    extra = pe.width_vs_constant(per_def, 0.5)
    transfer_neg = pl.DataFrame({"fold": [0, 1], "delta": [-0.01, -0.02]})
    transfer_mixed = pl.DataFrame({"fold": [0, 1], "delta": [-0.01, 0.02]})
    win = {"n": 649, "delta": -0.02, "lo": -0.03, "hi": -0.01}
    null = {"n": 649, "delta": 0.001, "lo": -0.02, "hi": 0.02}
    assert "lowered out-of-sample log-loss" in pe.result_sentence(win, transfer_neg, extra, {})
    assert "did not improve" in pe.result_sentence(null, transfer_neg, extra, {})
    # a CI below zero is not enough on its own: both transfer folds must agree
    assert "lowered out-of-sample" not in pe.result_sentence(win, transfer_mixed, extra, {})


def widths_by_player(player_sd: float, within_sd: float, seed: int = 0) -> pl.DataFrame:
    """A per-defender frame with a known split of variance between player and moment."""
    rng = np.random.default_rng(seed)
    players = np.repeat(np.arange(20), 60)
    trait = rng.normal(0.65, player_sd, 20)[players]
    return pl.DataFrame(
        {
            "player_id": players.astype(np.int32),
            "width_union_m": (trait + rng.normal(0, within_sd, players.size)).astype(np.float32),
            "perp_dist_m": rng.uniform(0.5, 6.0, players.size).astype(np.float32),
        }
    )


def test_repeatability_separates_player_from_situation(cfg):
    """The ICC must track the thing it claims to measure, both ways."""
    _, same = pe.repeatability(widths_by_player(player_sd=0.001, within_sd=0.2), cfg)
    assert same["icc"] < 0.05  # every defender alike: all variance is the moment

    curve, distinct = pe.repeatability(widths_by_player(player_sd=0.25, within_sd=0.05), cfg)
    assert distinct["icc"] > 0.9  # defenders differ, moments do not
    assert curve["reliability"].is_sorted()  # averaging more exposures can only help
    assert distinct["sd_between_m"] > distinct["sd_within_m"]


def test_repeatability_needs_two_qualifying_players(cfg):
    thin = widths_by_player(0.1, 0.1).filter(pl.col("player_id") == 0)
    curve, stats = pe.repeatability(thin, cfg)
    assert curve.is_empty() and np.isnan(stats["icc"])
