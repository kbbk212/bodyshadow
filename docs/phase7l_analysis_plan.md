# Phase 7l analysis plan (pre-registration) — body position learned from 3D, tested on 2D

**Written 2 Nov 2026, before any Phase 7l code exists.** No body position has been estimated from
tracking at this training size, and no body position has been compared with any outcome on the 18
tracking-only matches. Definitions, gates, thresholds and the decision rule are fixed here. Later changes go
to section 9, **Deviations**, with both results reported.

**Question.** *Can ordinary tracking recover a defender's body position, learned from the two 3D matches, in a
match it never saw? And across the 18 other matches, does that position go with the ball carrier getting less
far, comparing each defender with themselves?*

**What was seen before this plan:**
- **Phase 7k, on the two pose matches, with outcomes (per SD):** side-on +1.20, crouch +0.42, lean +0.11, stance width
  −0.48, stagger −0.93, twist −0.11, facing −0.34 (placebo −0.99). Those two matches are therefore not fresh.
- **7k's small bridge (about 450 training rows):** out-of-match R² side-on +0.07 / +0.12, crouch −0.01 / −0.10, lean +0.06
  / +0.14, stance −0.26 / −0.27, stagger −0.10 / −0.14, twist −0.03 / +0.01, facing −0.10 / −0.13; player-mean
  correlations crouch +0.47, side-on +0.43. Judged too weak to decide, since it failed even on facing.
- **Counts on the 18 matches, no outcome:** 8,059 covered close-range moments, 231 players, 347 player-matches with ≥ 10
  moments, 87 players with ≥ 2 such matches.
- Phases 6, 7, 7c–7f as reported.

**Stated in advance:** a pass means tracking recovers the position well enough to test, not that the estimate is the body.
Results are associations.

---

## 1. Measures

Phase 7k's definitions (`pose/posture.py`): P1 side-on, P2 crouch, P3 lean, P4 stance width, P5 stagger, P6 twist (fresh), and P7
facing (positive control and replication only). Predicted direction on progress: lower for P1, P2, P4, P5, P7; none for P3, P6.

## 2. Bridge (first; can stop the phase)

- **Training rows:** `surrogate_train` rows (2 Hz, usable bodies, both pose matches) with `dist_ball` ≤
  `posture.transfer.train_ball_m` = 15 m. Targets are the measures with `d` toward the **ball**, since a carrier exists only in
  possession frames.
- **Inputs:** the Phase 6a `FEATURES` registry; tracking only.
- **Model:** one gradient-boosted regressor per measure, Phase 6's fixed settings (`surrogate.model.make_model`). Train on one pose
  match, predict the other, both ways.
- **Evaluation rows:** the held-out match's kept 7k moments (`closeups`, variant `3m`), against the measure toward the **carrier**.
- **R²** is against the held-out rows' own mean.

**Gates, in order:**

| Gate | Rule |
|---|---|
| **G0, positive control** | P7 reaches R² ≥ 0.2 both ways. If not, the bridge test is treated as broken: stop and investigate before reading any other measure as a verdict |
| **G1, transfer** | A measure passes with R² ≥ `min_r2` = 0.2 both ways |
| **G2, more than movement** | R² beats a linear baseline by ≥ `min_gain_r2` = 0.05 both ways. Baseline inputs: speed, `accel_long`, `accel_lat`, `heading_ball_cos`, `heading_ball_sin` (a null heading is 0, with `heading_valid` as an input), fitted on the same training rows |

**Reported, deciding nothing:** the per-player correlation of predicted vs measured means (≥ 5 moments); the calibration slope γ
(measured on predicted) per fold; R² on all held-out rows within 15 m of the ball.

**If no fresh measure passes G1 and G2, the phase stops.** Facing alone does not continue.

## 3. Moments on the 18 matches

- 7k's moment rule (3 m, 2 s gap) from tracking, on every match.
- **Kept when:** the frame's label is the carrier's team; the defender is detected and covered (`surrogate_pred.usable`); the
  outcome and every covariate exist. Each drop is counted; kept and dropped moments are compared on carrier location and speed.
- **Estimates:** on the 18 matches, from final models trained on both pose matches. On the pose matches, from the model that did not
  see that match. Every estimate is out of sample.

## 4. Power first (written to the results before Q1)

For each measure continuing: fit the model without it, then plant {0, 0.25, 0.5, 1, 2} m per SD of the estimate (wild cluster bootstrap,
Rademacher per possession), 200 replicates, 1,000 draws each. Detected: two-sided p < 0.05 / k, with k the number of fresh measures
continuing. **Gate:** power < 0.5 at 0.5 m per SD means a not-supported measure is called **underpowered**.

## 5. Q1 (18 matches only)

`progress_m ~ estimate (per SD) + dist_carrier_m + goal_side + carrier_speed + closing_speed + n_def_between + defender_speed + accel_long +
accel_lat + carrier x spline (4 df) + carrier |y| spline (3 df) + phase of play + match fixed effects + player fixed effects`

Possession-cluster bootstrap stratified by match, 2,000 draws. p = 2 × the smaller tail share. Holm across the fresh measures continuing.
Also reported divided by γ (per SD of the measured body, with γ's fold range).

**A measure is supported only if all of these hold:**
1. it passes G1 and G2;
2. its Holm-adjusted p < 0.05;
3. it has the predicted direction (P3, P6: either);
4. the sign is the same in two pre-fixed halves of the 18 matches (balanced by team; seed `halves_seed` = 41), and in ≥ 80 % of
   leave-one-match-out fits;
5. the negative-control outcome (progress in the 2 s before the moment) has a 95 % CI including 0;
6. the placebo (the same estimate for the nearest detected, covered teammate ≥ 8 m from the carrier, with that teammate's distance added)
   has a 95 % CI including 0;
7. dose-response: at least 3 of 4 quintile steps move in the estimate's direction.

P7 is reported as a replication only. **Other labels:** *does not transfer* (fails G1); *movement in disguise* (fails G2); *situation effect*
(meets 2–4, fails a control); *opposite to coaching*; *underpowered*; *not shown*.

## 6. T1 (trait; supported measures only)

Per (match, player), the mean estimate over all covered defensive frames, weighted by frames. Phase 7f's one-sided test: the 5th percentile
of the bootstrap `r_full` above 0, on raw, position removed, and position and team-match removed, with matches needed.

## 7. Decision ladder

| Bridge | Q1 | T1 (position removed) | T1 (+ team-match) | Outcome |
|---|---|---|---|---|
| no fresh measure passes | – | – | – | **Stop.** These positions do not transfer at this training size |
| ≥ 1 passes | none supported | – | – | Report the table and the effects ruled out. No claim |
| ≥ 1 passes | ≥ 1 supported | fail | any | A pooled finding, not a player trait |
| ≥ 1 passes | ≥ 1 supported | pass | fail | The same, plus a stable habit not separable from the team's game |
| ≥ 1 passes | ≥ 1 supported | pass | pass | **Body-positioning candidate.** Propose it to the user; add it to 7j. Ask before any README or plan change |

## 8. Arms (reported, none decides)

Bridge: training rows at all distances. Test: all 20 matches; without acceleration; without player effects; `close_m` 2 / 4 m; `lost_3s`. A check on
real bodies on the pose matches: the coefficient with measured vs estimated values on the same moments.

**Interfaces.** `src/bodyshadow/surrogate/posture.py`, `scripts/posture_bridge.py`, `scripts/build_closeups_2d.py` (table `closeups_2d`),
`scripts/posture_scale_eval.py` → `docs/phase7l_results.md`, `outputs/phase7l/`; config `posture.transfer`.

## 9. Deviations

**G0 failed (2 Nov), investigated as §2 requires; no definition, threshold or test changed.** Facing's out-of-match R² at the
moments was +0.04 / +0.10. The diagnostic in `docs/phase7l_results.md` used body measurements only, no outcome. It found no bug: the
error size is about the same on all rows within 3 m of the ball and at the moments, while the share of variation explained falls at
first arrival. No fresh measure passes G1 and G2, so **per §2 the phase stops at the bridge**, and the 18 matches stay untouched by
any body-position test.

Lean reached +0.19 / +0.18 against the 0.2 bar; the bar is not lowered.
