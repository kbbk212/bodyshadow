# Phase 4b analysis plan (pre-registration)

**Written and committed before the first out-of-sample number was computed.** Everything below is
fixed in advance: the comparison set, the two feature sets, the estimator and its hyperparameters,
the cross-validation schemes, the metric, the confidence-interval method, the decision rule and the
minimum detectable effect. Any later change is logged in section 9, **Deviations**, with a reason
and with both results reported.

The question is narrow and worth stating plainly: *every spatial model in football treats a
defender as a dot. If we replace that dot with the body the defender actually occupies, measured
from 3D pose, does out-of-sample pass-completion prediction improve?* A null answer is a result. It
is written up as one, and the decision rule below is what decides which sentence gets written.

---

## 1. Data and comparison set

Source table: `pass_model_table`, built by `scripts/build_pass_features.py` (Phase 4a), for the two
matches with 3D pose. Details of its construction and the inclusion bias it carries are in
[phase4_data.md](phase4_data.md).

The comparison set is `body_ok == True`: every **real** lane slot has a usable body at the release
instant. A padded slot (fewer than `k = 3` defenders near the lane) has nothing to measure, so it
counts as usable — this is the Phase 0 q10 convention.

| | |
|---|---|
| Passes in the comparison set | **649** of 1,502 |
| Possessions | 311 (`possession_id` is per match, so it is made match-unique first) |
| Completion rate | 0.804 |
| Matches | 2, with four different teams and no player in common |

The included set is **not** a random sample of passes: pose exists only where the camera looked.
Included passes are shorter (13.0 m vs 15.3 m) and more often in the final third (35 % vs 14 %)
than excluded ones. Every result below is conditional on that set, and the report says so.

## 2. The two feature sets

Both models see the same passes, the same defenders and the same slots. Slots are ordered by
`perp_dist` alone, which uses no pose, so slot assignment cannot differ between them.

Pass-level features, in both sets:

`length_m`, `v_pass_mps`, `cos_angle_to_goal`, `sin_angle_to_goal`, `origin_x_m`, `origin_y_m`,
`n_def_in_lane`, `pressure_passer_m`, `pressure_receiver_m`, `is_lofted`.

Per defender slot `j = 1..3`:

| | BASE (point player) | BODY (measured body) |
|---|---|---|
| lane clearance | `gap_base_j = perp_dist_j − w/2` | `gap_body_j = perp_dist_j − width_union_j/2` |
| lane geometry | `along_j`, `margin_j`, `closing_mps_j` | the same |
| orientation | — | `cos_phi_j`, `sin_phi_j` |

`width_union_j` is the projected width of the defender's capsule body across the lane in the pass's
height band (Phase 3c's `projected_width`, the same function `compute_occlusion` calls). `phi` is
the angle between the defender's chest-facing vector and the inward lane normal, encoded as its
cosine and sine — no raw angle reaches a model.

So BODY replaces the constant-width gap with the measured-width gap and adds orientation. Nothing
else differs. BODY carries six more columns than BASE; that cost is part of the comparison, not an
artefact to be corrected away.

**Padded slots** take `gap_body = gap_base` and `cos_phi = sin_phi = 0`. A slot with no defender
cannot make the two models disagree.

## 3. The baseline gets its best constant

`w`, the constant shadow width, is **tuned inside each outer training fold** by inner 4-fold
possession-grouped CV over `passblock.fixed_width_grid = [0.2, 0.3, …, 1.0]` m, minimising
log-loss. The held-out passes never influence it, not even through a hyperparameter.

This matters more than it sounds. Phase 4a measured lane widths with median 0.65 m against the
0.50 m constant the literature assumes; if we left the baseline at 0.50 m, part of any "body-aware"
win would just be the better constant. The tuned baseline is the strongest point-player model we
can build from the same data, and that is what BODY has to beat.

## 4. Estimator

`passblock.estimator: logistic` — an sklearn `Pipeline`:

1. median imputation (fitted on training folds only);
2. natural cubic spline expansion (`SplineTransformer`, `n_knots = 4`, `degree = 3`,
   **quantile knots**, linear extrapolation) of the gap and margin features — the ones with an
   expected non-linear effect;
3. standardisation of every column;
4. `LogisticRegression`, L2, `C = 1.0`, `max_iter = 2000`, `random_state = 7`.

Quantile knots, not uniform: padded slots sit at a 30 m sentinel, and a uniform basis over
[0.2, 30] would spend all four knots on empty space and leave the metre or two where real defenders
actually stand as one flat interval.

Robustness estimator: XGBoost, `n_estimators = 300, max_depth = 3, learning_rate = 0.05`, fixed.
Reported in the robustness table, on the same folds. The same estimator family is always used for
both feature sets.

## 5. Cross-validation

- **Headline:** `GroupKFold`-style split on `possession_id`, 5 folds, seeded, groups shuffled and
  packed into row-balanced folds (`surrogate/splits.grouped_kfold`). Possessions are the natural
  independence unit within a match: adjacent passes of one possession share defenders in nearly the
  same places. Possession ids are per match in the source data, so they are made match-unique
  first — otherwise possession 17 of one fixture and possession 17 of the other would land on
  opposite sides of a split.
- **Transfer check:** leave-one-match-out, 2 folds. Each trains on one fixture and tests on another
  with four different teams. Reported per fold, never pooled into the headline.
- Both schemes assert that no group appears in both train and test and that every row is tested
  exactly once.

Same-match leakage of team style across possessions is possible under the headline scheme. That is
exactly what the transfer check is for, and the report says so rather than pretending otherwise.

Folds are generated **once per scheme** and shared by both models, so every difference is paired.

## 6. Metrics and confidence intervals

**Primary metric: out-of-sample log-loss under possession-grouped CV.** Secondary: Brier score,
ROC-AUC, expected calibration error over 10 quantile bins.

The reported quantity is the paired difference `Δ = metric_body − metric_base`. Log-loss and Brier
are negatively oriented, so `Δ < 0` means the body-aware model won.

**CI: cluster bootstrap, stratified by match, 1,000 replicates.** Possessions — not passes — are
resampled with replacement, and each match contributes exactly as many possessions as it has.
Passes inside a possession are correlated, so resampling passes would understate uncertainty;
stratifying holds the two fixtures' weights fixed. The percentile interval is taken at 2.5/97.5,
and the point estimate always comes from the observed rows, never from the bootstrap mean.

**This interval covers sampling of possessions within these two matches and nothing else.** It says
nothing about match-to-match variation. The transfer check is the only evidence on that, and the
report repeats this sentence.

## 7. Minimum detectable effect

Estimated **before any real-data model was fitted**, by `scripts/passblock_mde.py`. Synthetic
replicates (`bodyshadow.synth.passes.generate_passes_only`, the pass/outcome part of the Phase 8a
generator) are drawn at the real design — N = 649, completion 0.804, 311 possessions, the real
measured-width marginal (median 0.65 m, p5–p95 0.35–1.01 m) — with a planted effect

    P(complete) = sigmoid(b0 + beta1 · min_j gap_body_j + b2 · length)

and the **exact** pipeline of sections 3–6 is run on each replicate. A replicate counts as detected
when its 95 % CI of `Δ log-loss` lies entirely below 0 — the same rule the real data faces. The MDE
is the smallest `beta1` detected in ≥ 80 % of replicates.

`beta1` is restated in coachable units as the percentage-point difference in completion between
facing a p10-wide and a p90-wide nearest defender (a 0.274 m swing in `gap_body`, so
≈ 4.4 pp per unit of `beta1` at an 0.80 base rate).

### Result (150 replicates per effect, 57 minutes, `outputs/phase4/mde.json`)

| planted `beta1` (logit per m of gap) | p10→p90 body, pp | power | median `Δ log-loss` |
|---|---|---|---|
| 0 | 0.0 | 0.00 | +0.0107 |
| 2 | 8.6 | 0.00 | +0.0066 |
| 4 | 17.3 | 0.03 | +0.0020 |
| 8 | 34.5 | 0.19 | −0.0150 |
| 16 | 69.0 | 0.73 | −0.0480 |
| 32 | 138.1 | 0.95 | −0.0690 |

**MDE at 80 % power: `beta1` = 32.** The percentage-point column is a local linear approximation
(`beta1 · 0.274 · p(1−p)`), so it is only meaningful while it stays well inside 0–100; above
`beta1` ≈ 8 it has left the range a probability can occupy. That is the finding, not a defect of
the arithmetic: **the effect this design can reliably detect is larger than any effect that could
exist.** A defender's body would have to change completion probability by more than the whole
0–100 % range between a p10-wide and a p90-wide stance for 649 passes to find it at 80 % power.

Two supporting numbers:

- A model that predicts the base rate for every pass scores **0.495** log-loss. The `Δ` the design
  needs (0.048 at `beta1` = 16, and it still only reaches 73 % power there) is a tenth of the
  entire distance between knowing nothing and predicting perfectly.
- At small planted effects the median `Δ` is **positive** — BODY does slightly *worse* than BASE at
  `beta1` = 0, 2 and 4. That is the variance cost of six extra columns at N = 649, not a bug: a
  probe with an oracle model handed `min_j gap_body` directly beats one handed `min_j gap_base` by
  only 0.011 log-loss at `beta1` = 4, and our pipeline has to learn that from 649 rows. The body's
  extra information is a ±11 cm perturbation on a lane distance that varies by metres.

**Consequence, recorded before the real data was touched.** This is the branch
`phase04b_models_and_evaluation.md` step 0 anticipated: *"If the MDE is implausibly large … the
pose matches alone cannot answer the question, and the Phase 6 replication becomes the main test."*

- The headline comparison is still run exactly as specified, and reported exactly as it comes out.
  A `Δ log-loss` near zero with a CI straddling it is now the **expected** result, and it is
  reported as "this design cannot answer the question", not as "the body does not matter".
- Phase 4's contribution to the project is therefore the **descriptive** half: how much measured
  body geometry differs from the point-player constant, in centimetres, and by orientation
  (sections 6 and 7 of the results). That half is well powered — it needs no outcome variance at
  all.
- The **Phase 6 replication on the 18 tracking-only matches** is promoted from optional to the
  main outcome test for the one-sentence claim. `phase06b` §H already carries it.
- No feature, metric or subset is changed in response to this. The design stays as written; only
  the expectation of what it can show is now stated up front.

## 8. Decision rule, fixed in advance

**Body-aware wins if and only if** the possession-grouped, match-stratified 95 % CI of
`Δ log-loss` lies entirely below 0 **and** both cross-match transfer folds have `Δ < 0`.

Anything else is "not shown to beat the baseline", and the null template in
`phase04b_models_and_evaluation.md` step 16 is what gets written. Specifically:

| Outcome | What is reported |
|---|---|
| CI below 0 **and** both transfer folds negative | Positive result |
| CI below 0, transfer folds disagree | "Not shown to transfer across teams" — both reported |
| CI straddles 0 | Null, stated next to the MDE |
| CI above 0 | Negative; check placebo and pipeline first, then report it |

No feature is added, no metric is swapped and no subset is chosen after seeing a number. If the
temptation arises, it goes in section 9 and **both** results are reported.

## 9. Planned checks

- **Placebo.** `width_union_j`, `cos_phi_j` and `sin_phi_j` are shuffled **within match** and the
  body-aware CV re-run. If the "gain" survives the shuffle it is not coming from the body, and the
  pipeline is broken. Reported either way.
- **Robustness arms**, each with `Δ log-loss` and CI: (a) `is_pass_reception_matched` only;
  (b) ground passes with an event height flag only; (c) XGBoost; (d) `k = 2` and `k = 4`; (e) each
  match alone; (f) SkillCorner's `xpass_sc` as a reference — its log-loss on the same rows, and
  `BASE + logit(xpass_sc)` vs `BODY + logit(xpass_sc)`; (g) a data-density arm at
  `stream.subsample_hz: 25` with `stream.defender_radius_m: 30`. Arms that are not run are printed
  in the table with the reason, not dropped.
- **Pipeline sanity, tested in CI** (`tests/shadow/test_models.py`): on synthetic passes whose
  completion depends on `gap_body`, the body-aware model beats the baseline with a CI clear of 0;
  on synthetic passes that depend only on distance and length, it does not. The pipeline can find
  an effect that is there and does not invent one that is not — which is what makes a null
  credible.

## 10. Deviations

### D1 — `high_pass` is outcome-conditioned; pass height now comes from the ball, and `is_lofted` is not a model feature (20 Sep 2026)

**Found** on the first real-data run, by the absolute numbers rather than by the comparison: the
baseline reached ROC-AUC 0.947 and log-loss 0.2262, beating SkillCorner's own `xpass_sc` (0.3082)
on the same rows. Published pass models sit near 0.78 AUC. That is not a good model, it is a leak.

**Cause.** SkillCorner sets the `high_pass` flag on 1,447 of 1,523 successful passes and on **none**
of the 313 unsuccessful ones. In the 649-pass comparison set, every pass with a non-null flag was
completed and the rest completed 16 % of the time, so `height_source == "event"` *was* the label.
An ablation confirmed it: `is_lofted` alone scored 0.185 log-loss / 0.933 AUC, better than all
other features together.

This contaminated two places, and the second is the worse one:

1. `is_lofted` as a model feature — leaked the answer into both models equally.
2. **`height_band`** — the height window the defender's body is measured in. Incomplete passes were
   being measured in the 2.2 m lofted band and completed ones in the 0.6 m ground band, so
   `width_union` itself was confounded with the outcome. The body-aware model did not win, so this
   did not manufacture a positive result; it could have.

**Changes.** `shadow/passes.height_class` now derives the class from the tracked ball's own flight
and never reads `high_pass` (which stays in the `passes` table as a reported column). A second,
latent bug surfaced once the flag was gone: `height_class` was handed the ball for *the rest of the
half* and took 60 % of that, so 648 of 649 passes came back "lofted". `shadow/passes.flight_window`
now bounds the window to `length / speed`, capped at 3 s. Phase 4a's features were rebuilt and the
whole of Phase 4b re-run. `is_lofted` is **not** restored as a model feature: pass height is still
measured partly after the release, and it is needed for the height band, not for prediction.

**Both ways.** The contaminated run is not reported as a result, because its baseline was reading
the label. For the record it gave `Δ log-loss = +0.0099` (95 % CI −0.0034 to +0.0246) — a null, the
same direction as the corrected run below. The leak inflated *both* models equally and did not
change the sign of the comparison.

### D2 — `possession_id` made match-unique in the MDE simulation too (20 Sep 2026)

The first MDE run resampled 311 possession clusters, the count the raw column gives. Possession ids
are numbered per match, so the true count is 389. The simulation was re-run with the corrected
structure. Fewer, larger clusters make the interval wider, so the first run was if anything
conservative; the conclusion did not move.

### D3 — figure palette (presentation only)

The plan asked for "baseline grey, body-aware accent". A grey series fails the `dataviz` skill's
chroma floor for a data mark, so the figures use the project's validated categorical pair —
baseline blue `#2a78d6`, body-aware orange `#eb6834` — with different markers as secondary
encoding. No analysis consequence.

---

Artefacts: `docs/phase4_results.md`, `docs/figures/phase4_{calibration,effect}.png`,
`outputs/phase4/{mde.json,oof.parquet,ranking.parquet,results.json}`.
Reproduce with `uv run python -m scripts.passblock_mde --config configs/paths.yaml` followed by
`uv run python -m scripts.passblock_eval --config configs/paths.yaml`.
