# Phase 7c analysis plan (pre-registration) — does facing pay off?

**Written 23 Oct 2026, before any Phase 7c code exists and before any number relating facing to an
outcome has been computed.** Units, outcome, covariates, models, the power simulation, thresholds,
arms, the placebo and the decision rule are fixed here. Any later change goes to section 10,
**Deviations**, with a reason, and both results are reported.

**What was seen before this plan.** Only counts and column names (section 2). Nothing that relates
facing, width or any body habit to what a ball carrier achieves has been computed, in scratch or
otherwise. No threshold below was chosen from a data number.

The question: *Phase 7 found that how square a defender faces the ball (F) is a stable habit of the
player (r_full 0.88 across matches, 0.61 with position removed). Is a better habit better
defending? When a defender engages the ball carrier, does facing the ball more squarely go with less
forward progress for the carrier, at that moment (H1) and as a habit measured on the defender's
other matches (H2)?*

No causal claim is made. Facing is partly a response to the situation (section 8), and every
result is worded as an association.

---

## 1. Units

### 1.1 Engagements

- Every `on_ball_engagement` event (SkillCorner dynamic events) whose `event_subtype` is in
  `engage.subtypes` = `[pressure, pressing, counter_press, recovery_press]`. Subtype `other` is an
  arm (section 5).
- **Engager** = the event's `player_id`. **Carrier** = `player_in_possession_id`.
- **Unit frame** `f0` = the even (5 Hz) frame nearest `frame_start`, ties to the earlier one. At
  10 fps this is never more than 0.1 s away, which is `engage.facing_max_lag_s`.
- **Dropped, each counted in the results:**
  - the engager is a goalkeeper, or is not an outfield player of the team out of possession;
  - the engager has no `surrogate_pred` row at `f0`, or the row has `usable = false` (not detected
    or not in camera view), so `facing_cos_hat` is null;
  - the carrier has no tracking row at `f0`;
  - `f0` has no `frame_labels` sequence, or its `attacking_team_id` is not the carrier's team;
  - the ball position needed for the outcome is missing (section 1.2).
- One defender can have several engagements in one possession, and several defenders can engage in
  the same possession. Each is a unit; dependence is handled by clustering on possessions.

### 1.2 Primary outcome `progress_m`

- **Ball position:** `frame_labels.ball_{x,y}_cm` at 5 Hz. It is normalised so the attacking team
  plays toward +x, which makes "toward the defending goal" = +x for both teams and both halves.
- **End frame** `f1` = the earliest of:
  - `f0 + engage.horizon_s` (5.0 s);
  - the last 5 Hz frame before the first frame whose label is null (a stoppage: outside every
    sequence) or whose `attacking_team_id` differs from the carrier's team (a possession change);
  - the end of the period.
- `progress_m = ball_x(f1) − ball_x(f0)`, in metres, signed. Negative means the ball went back.
- `progress_truncated = f1 < f0 + horizon`.
- If the ball position is null at `f0` or `f1`, the nearest non-null labelled frame inside
  `[f0, f1]` within `engage.ball_gap_s` (0.4 s) is used. Otherwise the unit is dropped and counted.
- The outcome uses tracking only. No provider judgement enters it.

### 1.3 Secondary and descriptive outcomes

- **Secondary** (reported with intervals, never deciding):
  - `force_backward` (provider flag on the engagement);
  - `lost_3s`: some 5 Hz frame in `(f0, f0 + engage.lost_window_s]` (3 s) is labelled with the
    engager's team as `attacking_team_id`.
- **Descriptive only** (counts and rates by facing quintile, no test): `beaten_by_possession`,
  `beaten_by_movement`, `stop_possession_danger`, `reduce_possession_danger`,
  `pressing_chain_end_type`. At about 1 % prevalence (section 2) the `beaten_*` flags cannot carry
  a test.

### 1.4 Exposure: facing at the moment

- `facing_cos` = `surrogate_pred.facing_cos_hat` of the engager at `f0`: the cosine of the angle
  between the predicted body facing and the defender→ball direction. 1 is square to the ball.
- It is a prediction from tracking (Phase 6b, median error 12.9°), available on all 20 matches. On
  the two pose matches the final model saw these defenders' pose during training, so the arm in
  section 5 also uses the measured facing there.

### 1.5 Covariates (fixed list; nothing is added after the result is seen)

All covariates are taken at `f0`, from tracking or derived tables:

| Covariate | Definition |
|---|---|
| `dist_carrier_m` | engager→carrier distance |
| `goal_side` | engager closer than the carrier to the centre of the defending goal (tracking; **not** the provider's `goal_side_start`) |
| carrier location | natural cubic splines of the carrier's normalised x (4 df) and \|y\| (3 df), quantile knots |
| `carrier_speed` | the carrier's speed, by the Phase 6a kinematics (`surrogate/kinematics.py`) on 10 fps tracking |
| `closing_speed` | `surrogate_features.closing_speed_ball` of the engager |
| `n_def_between` | `surrogate_features.n_def_between_ball_goal` |
| phase of play | `sequences.phase_type` of the owning sequence; null (fallback sequences) is its own level |
| subtype | engagement subtype dummies |
| position group | the engager's `players.position_group` dummies |
| match | match fixed effects |

**Column-name guard:** no provider outcome field (`force_backward`, `beaten_*`, `*_danger`,
`pressing_chain_*`, `lead_to_*`, `xthreat`, `xpass_completion`, `high_pass`, `pass_outcome`,
`possession_danger`, `xloss_*`) may appear in any design matrix. A test enforces it (O10 rule).

## 2. What was seen before this plan

| Seen | When / source | Use |
|---|---|---|
| 17,400 `on_ball_engagement` events over 20 matches: pressure 4,622, recovery_press 4,019, pressing 3,813, other 3,324, counter_press 1,622; median 26 per player-match, 51 per player | 16 Oct, raw `dynamic_events.csv`, counts only | Feasibility |
| `beaten_by_possession` 189 (1.1 %), `beaten_by_movement` 188, `stop_possession_danger` 264, `reduce_possession_danger` 536, `force_backward` 1,014 (5.8 %) | same | Why `beaten_*` are descriptive only |
| 1,955 engagements in the two pose matches | same | Size of the measured-facing arm |
| The raw file has `player_in_possession_id`, `associated_player_possession_event_id`, `goal_side_start`, `angle_of_engagement`, `interplayer_distance_start`, `pressing_chain_end_type`, `force_backward`, `beaten_*`, `*_possession_danger` | 23 Oct, header only | Step B contract |
| Phase 7: F r_full 0.88 [0.81, 0.93], position removed 0.61 [0.35, 0.77]; ICC_player 0.72; position ε² 0.65 | Phase 7 results | F is a trait; position must be removed in H2 |
| Phase 6b: facing median error 12.9° (34° for a mean baseline) | Phase 6b results | Exposure quality; attenuation arm |

## 3. Power first (written to the results before H1 is computed)

### 3.1 H1 simulation

1. Fit the H1 model **without** `facing_cos` on the real units. This gives fitted values `ŷ` and
   residuals `e`. The script does not print or store any coefficient of facing at this stage.
2. For each planted effect `b` in `engage.mde_effects` = `[0, 0.25, 0.5, 1.0, 2.0]` metres of
   progress per +0.1 cos, and for each of `engage.mde_reps` = 200 replicates, build the synthetic
   outcome
   `y* = ŷ − 10·b·(facing_cos − mean facing_cos) + e·s`.
   `s` is a Rademacher sign drawn once per possession (a wild cluster bootstrap), so the residuals
   keep their real within-possession correlation and their real spread.
3. Run the **exact** H1 test (section 4.1) on each replicate. To keep the runtime bounded, the
   simulation uses `engage.mde_bootstrap_reps` = 400 bootstrap draws (the real test uses 2,000).
   A replicate is "detected" when the 95 % CI upper bound is below 0.
4. Report:
   - power at each `b`;
   - the false-positive rate at `b = 0` (expected ≈ 2.5 %);
   - each `b` also in standardised units: (SD of progress per SD of facing), so a reader can judge
     whether it is believable.

### 3.2 H2 approximation

H2's minimum detectable correlation at 80 % power, two-sided α = 0.05. It uses the Fisher z
approximation with the number of distinct players as the effective n. Labelled an approximation.

### 3.3 Gate

If H1 power is < 0.5 at `b = 1.0` m per 0.1 cos, H1 and H2 are still run and reported. They are
then described as **underpowered**, not as nulls. This follows the phase plan's §8.1. The plan's §3
also says "report and stop", and §8.1 takes precedence.

## 4. Primary tests

### 4.1 H1: the moment

- **Model:** OLS, one row per unit:
  `progress_m ~ facing_cos + covariates (1.5)`. The coefficient is reported per +0.1 cos
  (β/10, metres).
- **Interval:** 95 % percentile CI from a cluster bootstrap. Clusters are possessions made unique
  across matches (`shadow.evaluate.with_unique_possessions`), stratified by match
  (`metrics.scoring.cluster_resamples`), `engage.bootstrap_reps` = 2,000 refits.
- **Transfer:** leave-one-match-out refits (20). Report the share with a negative facing
  coefficient.
- **Placebo:** see 4.3.
- **H1 positive** iff all of:
  1. the point estimate is negative (more square → less progress);
  2. the 95 % CI upper bound is < 0;
  3. ≥ `engage.lomo_sign_share` = 0.8 of the leave-one-match-out coefficients are negative;
  4. the placebo CI includes 0.

### 4.2 H2: the habit, out of match

- **Residual model:** the H1 model **without** `facing_cos`, fitted once on all units. A unit's
  residual is the progress it conceded beyond what its situation predicts. Facing at the moment is
  not in this model, so the habit is not partialled out of its own channel.
- **Player-match rows:** `(match, player)` with ≥ `engage.min_units` = 10 units in that match.
  - `R` = the mean residual over those units.
  - `F_other` = the Phase 7 F habit (`scripts.validate.habits`: mean `facing_cos_hat` over covered
    frames). It is the covered-seconds-weighted mean over the player's **other** matches with
    ≥ `validation.min_exposure_per_match_s` = 600 s covered. A row needs ≥ 1 such match.
- **Position removed:** `R` and `F_other` are each centred on their position group's mean over the
  H2 rows. This is the Phase 7 D1 procedure, here applied before the result.
- **Statistic:** Pearson r between centred `F_other` and centred `R`, with Spearman alongside, plus
  the same without position removed.
- **Interval:** 95 % CI by bootstrap over **players** (`engage.bootstrap_reps`). A player's rows are
  resampled together.
- **H2 positive** iff the position-removed r is negative and its 95 % CI upper bound is < 0.
- **Leakage test:** `F_other` for a row never reads the row's own match.

### 4.3 Placebo (negative control)

- For each unit, the **placebo defender** is the engager's outfield teammate who:
  - is detected, with a usable `facing_cos_hat` at `f0`;
  - is at least `engage.placebo_min_dist_m` = 8 m from the carrier;
  - is, among those, the nearest to the carrier.
- The H1 model is refitted with the placebo defender's facing in place of the engager's, and the
  placebo defender's distance to the carrier as one extra covariate. The engager's covariates are
  unchanged.
- Units without a placebo defender are left out of this fit only, and counted.
- Expected: CI includes 0. If it does not, facing at the moment is picking up something team-wide
  (for example the whole team turning to the ball), and H1 cannot be read as the engager's body.

## 5. Arms (reported beside the primary, none decides)

| Arm | Change |
|---|---|
| Horizon | 3 s and 8 s instead of 5 s |
| Binary outcome | logit of `progress_m ≥ engage.progress_threshold_m` (10 m) on the same terms |
| Subtype `other` | included |
| Detected carrier | units whose carrier is detected at `f0` |
| Width in place of facing | `width_hat` at the moment (H1); W habit from other matches (H2) |
| Speed habit | S from other matches in place of F (H2), the comparator trait |
| F same match | F from the held-out match itself (H2, descriptive; not leakage-free) |
| Measured facing | pose matches only: measured `facing_rel_cos` (pose, usable bodies) in place of the prediction (H1; small sample) |
| Attenuation-corrected | H1 coefficient ÷ γ, where γ is the slope of measured `facing_rel_cos` on the LOMO-predicted facing over Phase 6b training rows within 5 m of the ball (regression calibration) |
| Secondary outcomes | `force_backward` and `lost_3s`: logit on the H1 terms, same cluster bootstrap |

## 6. Descriptive results (reported, never deciding)

- Unit counts at each drop step; truncation share; `progress_m` distribution by subtype.
- A figure of mean covariate-adjusted `progress_m` (the H2 residual) by `facing_cos` decile, with
  cluster-bootstrap bars.
- **Reverse causation check:** the Spearman correlations of `facing_cos` with carrier speed and with
  `surrogate_features.ball_base_value` (the location value of the ball). If either |ρ| > 0.5, the
  results say that facing tracks the carrier's threat, and the reading leans on H2.
- Agreement of the tracking `goal_side` with the provider's `goal_side_start` (cross-tab), which is
  used here only as a check.
- The descriptive provider outcomes (1.3) by facing quintile.

## 7. Decision ladder

| H1 | H2 | Verdict | What changes |
|---|---|---|---|
| positive | positive | **positive** | Propose to the user that the README trait paragraph gain "and defenders who face the play more concede less progress". **Ask first**: the headline is settled at Phase 9 |
| positive | not positive | moment, not player | One line in the results; no README change |
| not positive | any | negative | "Facing is a stable habit with no detectable payoff at this sample", reported as such. If the gate (3.3) failed, worded "underpowered" instead |

## 8. Threats, stated in advance

- **Reverse causation.** Defenders square up because the carrier is facing forward and dangerous.
  The covariates (carrier location, speed, goal side, defenders behind) and the placebo address
  part of it. H2 uses other matches, so a moment-level response cannot produce it. The wording stays
  associational.
- **Prediction error** in `facing_cos` (12.9°) attenuates H1 toward 0. Hence the attenuation arm
  and the measured-facing arm.
- **Position.** F differs strongly by position (ε² 0.65), and so does where engagements happen.
  Position is a covariate in H1 and is removed in H2.
- **Selection.** Units need a detected, in-camera engager. Engagements far from the camera are
  missing; the drop counts are reported.

## 9. Interfaces

- **Code:**
  - `shadow/engage.py`: `engagement_units`, `ball_progress`, `covariates`, plus the column-name
    guard;
  - `scripts/build_engagements.py`: table `engagements`, checkpointed per match;
  - `scripts/facing_eval.py`: MDE, then H1, H2, placebo, arms → `docs/phase7c_results.md`,
    `docs/figures/phase7c_*.png`, `outputs/phase7c/results.json`.
- **Config:** new section `engage` (`configs/engage.yaml`), registered in plan 02 §6.3:
  `subtypes, facing_max_lag_s, horizon_s, horizon_arms_s, ball_gap_s, progress_threshold_m,
  lost_window_s, min_units, placebo_min_dist_m, mde_effects, mde_reps, mde_bootstrap_reps,
  bootstrap_reps, lomo_sign_share, spline_df_x, spline_df_y, seed`.
- **Contract (step B):** the `events` table gains the engagement fields as outcomes and descriptors
  only. Each new field is cross-tabbed against `progress_m ≥ 10 m` and against `pass_outcome`
  before `facing_eval` runs; any field set on only one outcome is listed in `00_data_source.md`.
- **Reused:** `metrics.scoring.cluster_resamples`, `shadow.evaluate.with_unique_possessions`,
  `metrics.reliability`, `scripts.validate.habits`.

## 10. Deviations

**Implementation clarifications (23 Oct, written with the code, before the first real-data run of
`facing_eval`).** None changes a definition, threshold, test or the decision rule above; each fixes
a detail this plan left open. `build_engagements` had already run (unit counts, coverage and the
leak cross-tab were seen; no facing-vs-outcome number).

- **C1 – drop order.** The drop rules are applied as not outfield defender → `f0` label not the
  carrier's team → carrier missing → facing missing → ball missing. A unit counts under the first
  rule it fails. Rows with a missing covariate would be dropped (complete cases), but at build time
  none were.
- **C2 – bootstrap by cluster sums.** The design is fixed, so each replicate's coefficient is
  computed from per-possession `X'X` and `X'y` blocks weighted by the replicate's draw counts. A
  test checks that this equals refitting OLS on the resampled rows. A dummy level missing from a
  replicate is handled with a pseudo-inverse, and facing stays identified.
- **C3 – MDE draws.** The 400 bootstrap draws are drawn once and shared by every simulated
  replicate. Only the outcome changes between replicates.
- **C4 – H2 residual model.** The H1 model without facing (with match fixed effects) is fitted
  once on all primary units.
  - A player-match's position group is the mode over its units.
  - Habits come from `scripts.validate.habits`, cached to `outputs/phase7c/`.
- **C5 – where the code lives.** The models are in `shadow/payoff.py` (tested), and
  `scripts/facing_eval.py` only orchestrates.
- **C6 – attenuation γ.** Phase 6b stored the facing errors, not the predictions. The LOMO facing
  models are refitted with the 6b code (same features, same XGBoost settings) to get
  out-of-sample predicted cosines, and `dist_ball ≤ 5 m` selects the rows.
- **C7 – logit arms.** Weighted Newton refits on the same bootstrap draws; replicates that fail to
  converge are counted and reported.
- **C8 – figure.** The decile intervals come from a possession bootstrap of each decile's mean
  residual (1,000 draws).
- **C9 – leak check.** `stop_possession_danger` is set only on engagements whose possession did not
  end in a successful pass (0 of 10,196), so it is an outcome marker (`00_data_source.md` O12).
  It was never a covariate, and nothing changes.
