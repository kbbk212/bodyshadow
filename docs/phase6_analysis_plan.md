# Phase 6b analysis plan (pre-registration)

**Written before any surrogate model was fitted or scored (9 Oct 2026).** The training table, the
models and their hyperparameters, the two cross-validation schemes, the baselines, the metrics, the
confidence-interval method and the decision rules are fixed here. Any later change is logged in
section 9, **Deviations**, with a reason and with both results reported.

The question: *the body quantities Phases 3 and 5 measured from 3D pose — how much of the goal a
defender blocks (Ω), how wide they are across the shot (width), what that body adds to threat
reduction over a standard body (dV), which way they face — can they be recovered from 2D tracking
alone?* If yes, the method reaches all 20 matches and anyone's tracking data. If not, that is the
finding: pose carries information 2D tracking does not. Either answer is written up.

---

## 1. Data

`surrogate_train` (Phase 6a, [phase6_features.md](phase6_features.md)): the two pose matches,
usable bodies only, thinned to 2 Hz per player — **91,999 rows, 58 players** (1925299: 45,951 / 30;
1996435: 46,048 / 28). Rows per target:

| target | rows used | definition |
|---|---|---|
| Ω (`omega`) | all | share of the goal's solid angle the body blocks, seen from the ball |
| width (`projected_width_m`) | non-null | body width across the ball->goal direction |
| dV | `in_delta_v` and non-null (20,993) | measured minus canonical body, threat units; shooting zone only. Outside it the surrogate predicts 0 by definition |
| facing (`facing_rel_cos/sin`) | non-null | body facing relative to the tracked defender->ball direction (for the optional §H only) |

Inputs: the 33 features of the `FEATURES` registry, nothing else, through
`surrogate.features.as_matrix` (booleans 0/1, categoricals one-hot with the **training fold's**
levels, nulls native to XGBoost). Keys, `AUX_COLS` and targets are never inputs (tested in 6a).

## 2. Models — fixed

XGBoost, `tree_method=hist`, `nthread=6`, `random_state = surrogate.seed (13)`, and for every model
(user decision 9 Oct, before any score):

`n_estimators 400, max_depth 4, learning_rate 0.05, min_child_weight 20, reg_lambda 5,
subsample 0.8, colsample_bytree 0.8`.

No tuning of any kind — not on test folds, not nested. No early stopping (it would need a
validation split taken from the single training match).

- **Ω — hurdle.** `P(Ω > 0)` by `XGBClassifier` (log-loss), `E[Ω | Ω > 0]` by `XGBRegressor`
  (squared error) on the positive training rows; prediction `p · μ`, clipped to [0, 1]. A single
  `XGBRegressor` on all rows is reported as an appendix row.
- **width** — `XGBRegressor`.
- **dV — hurdle** on shooting-zone rows: `P(dV ≠ 0)` × `E[dV | dV ≠ 0]` (dV can be negative; the
  regressor is unrestricted).
- **facing** — two `XGBRegressor`s for cos and sin, renormalised to a unit vector.

## 3. Cross-validation — the only two schemes

- **LOMO (headline):** leave one match out, `surrogate/splits.leave_one_group_out(match_id)` —
  2 folds, each a cross-team transfer (the fixtures share no team). **Both fold values are always
  reported**; the pooled out-of-fold value is reported beside them, never instead.
- **Player-KFold:** `grouped_kfold(player_id, 5, seed)` — generalisation to unseen bodies.

No random split is ever computed; the evaluation API has no such option (tested).

## 4. Baselines — same folds, same rows

| | Ω | width | dV | facing |
|---|---|---|---|---|
| B0 mean | training-fold mean | same | same | training-fold mean vector, renormalised |
| B1 distance | XGBoost on `dist_ball` alone (settings of §2; hurdle where the target has one) | same | same | same |
| B2 canonical body | `canonical_omega` (no fit) | `canonical_width_m` | 0 | facing the ball (cos 1, sin 0) |

B2 is what a point-player model with a fixed body says. Beating it is what shows that 2D motion
carries body information.

## 5. Metrics and intervals

Per target × scheme × model: **R² and MAE**, per fold and pooled out-of-fold; Ω also the hurdle
classifier's AUC and R² on `Ω > 0` rows; facing the median angular error (degrees).

Intervals: R² **differences** (surrogate − B1, surrogate − B2) on the pooled LOMO out-of-fold
predictions, possession-cluster bootstrap stratified by match (`metrics/scoring.py`, the Phase 4b
function; possessions made match-unique first), `surrogate.bootstrap_reps` = 1000, 95 % percentile.

## 6. Decision rules — fixed in advance

For each of Ω, width and dV:

1. **"2D tracking recovers body information beyond position"** iff the surrogate − B2 R²
   difference has a 95 % lower bound > 0 **and** both LOMO folds are positive. Same rule against B1
   for "beyond distance to the ball".
2. Folds of opposite sign → **"match-dependent, inconclusive"**, whatever the pooled value says.
3. **Small lift** (README sentence required, criterion 2): the surrogate − B1 difference is below
   0.05 R² or its interval includes 0. The sentence is drafted in `docs/phase6_results.md`.
4. **Where not to trust it** (`docs/surrogate_limits.md`): every context of the error decomposition
   (phase of play, ball zone, distance-to-ball and speed bins, `heading_valid`, `is_detected`,
   `in_camera_view`, held-out match) where LOMO MAE exceeds `surrogate.limits_rel_mae_threshold`
   (0.5) × the target's standard deviation.
5. **League-wide xGPpos** (6b step 16): Spearman ρ between LOMO-predicted and measured per-player
   xGPpos over the ranked players, with a bootstrap-over-players 95 % interval. League-wide per-player
   numbers go to Phase 7 as **rankings** only if the lower bound is > 0; otherwise they are reported
   as descriptive output with that caveat, and the claim is raised with the user before any wording
   changes (standing rule: the claim follows the evidence, but ask).

Stated in advance for dV: the training table has **56 rows with |dV| > 0.01** (about 28 per LOMO
fold), the close-range frames Phase 5 found carry the ranking. A dV R² will be dominated by them; it
is reported with that count beside it.

## 7. Planned checks

- Hurdle vs single regressor for Ω (appendix row).
- **What carries the surrogate** (6b step 13): the surrogate refitted without the motion family
  (LOMO, Ω and width). If motion adds little over geometry + context, the results say so.
- SHAP (final models on all pose data, 5,000 rows stratified by `phase_of_play`) with and without
  `in_camera_view` (it partly encodes *where pose exists*).
- Covariate shift: adversarial validation, training rows vs the 18 other matches' rows; the
  application is restricted to the covered region and the excluded share reported.

## 8. What is not decided here

Whether §H (pass-blocking replication on the 18 matches) runs depends on time to 12 Nov; if it
runs, it gets its own pre-registration (`docs/phase6_replication_plan.md`) first.

## 9. Deviations

### D1 — a rescaled canonical-body baseline, post-hoc (9 Oct 2026, after the first run)

The first run showed B2 for width at R² −3.2: the canonical body (arms down, ~0.34–0.59 m across)
is systematically narrower than measured bodies in play (median 0.79 m), so "surrogate beats B2"
for width mostly measures that offset. Added **B2 rescaled**: the canonical answer passed through a
linear fit `a + b · B2` on the training fold (for dV, where B2 ≡ 0, it is the training mean). It is
reported beside every pre-registered model with its own bootstrap interval, **never used by a
decision rule**: the verdicts in the results are the pre-registered ones. The descriptive trust
statement in `surrogate_limits.md` requires beating both.

### D2 — covariate-shift folds, a bug fix (9 Oct 2026, after the first run)

Section 7 does not fix the folds. The first run used 5 match-grouped folds; three held only
application matches and were scored by models trained with both pose matches as positives, the
other two by models with one. Pooling those scores mixes base rates and gave AUCs of 0.44 (all rows)
and 0.31 (covered region) — below 0.5, an artefact, not a finding. Fixed: one fold per pose match,
each with a share of the application matches, so every model has the same class balance.

### D3 — bootstrap implementation (no change of method)

Section 5 names the Phase 4b function. Its replicates hold resampled row arrays (~0.7 GB for 92k
rows x 1000 replicates, more than the laptop has free), so `surrogate.evaluate.bootstrap_r2_deltas`
computes the same stratified possession-cluster bootstrap from per-cluster sums. A test checks it
against `metrics.scoring.cluster_bootstrap_delta` (same point estimate, interval within 0.02).
