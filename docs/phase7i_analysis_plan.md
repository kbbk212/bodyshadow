# Phase 7i analysis plan (pre-registration) — dangerous-space value

**Written 2 Nov 2026, before any Phase 7i code exists and before any control field, danger surface or player value has been computed.**
Definitions, constants, thresholds and the decision rule are fixed here. **No constant below is tuned on V1, T1 or T2.** Later changes go to section 9,
**Deviations**, with both results reported.

**Question.** *At every moment, how much dangerous space does a defender take away, compared with where a typical player in that role would stand? Does the danger
measure track real shots, is a defender's value stable across matches beyond position and team, and does it predict real danger in another match?*

**Stated in advance:**
- "Danger" comes from a model anchored to real shots. A defender's value is a model quantity, not goals conceded.
- A high value means better positioned than a typical player. It does not see tackling or duels.
- In a typical moment only 14–17 of the 22 players are detected; the others are provider estimates. This is the main data risk.

**What was seen before this plan** (counts only, for this phase's quantities):
- 499 shots (about 25 per match); 330,151 labelled 5 Hz frames (about 16,500 per match; 95 % ball detected, 1.5 % ball null); about 98 % of labelled frames list all 22 players
  (three matches checked); median detected 14–17 of 22 (p10 8–12).
- 82 % of in-radius defender-frames are detected; 3D reach 0.70 m (7f).
- No danger surface or control value has been computed. **Phases 7c–7l's other results are known:** no measure so far passes as an individual performance metric.

**Changes from the plan file, made here before any data:**
- The ghost uses the lineup role (`players.role_name`, e.g. left vs right back), not only the position group. Without it a ghost cannot know which side a full back plays.
- In the body-aware variant, a defender without a usable facing gets the mean turning cost: the plan's exclusion rule would remove almost every frame, since a frame has ten defenders.
- T2's power is the Fisher-z minimum detectable correlation. Arms run at 1 Hz; the 5 Hz arm is dropped.

---

## 1. Danger surface

- **Target:** for each labelled frame at `space.hz` = 2 Hz with a ball position, does the attacking team shoot within the next `danger.window_s` = 10 s, in the same possession?
- **Model:** logistic regression on ball location only: restricted cubic splines of attack-normalised x (5 df) and |y| (3 df), and their products. **Leave-one-match-out:** no match scores itself.
- **No players and no provider danger field** enters (`xthreat`, `possession_danger`).
- **Reported:** out-of-match calibration by decile, AUC, and the surface as a figure.

## 2. Control and exposure

**Frames:** labelled, 2 Hz, all 22 listed, ball position known. Positions and velocities (Phase 6a kinematics) from tracking, attack-normalised; a player without a velocity is treated as still. The grid is the pitch at 2 m.

For player `i` and cell `c`:

`T_i(c) = reaction_s + max(0, |c − (x_i + v_i · reaction_s)| − reach_m) / v_max`, `w_i(c) = exp(−T_i(c) / tau_s)`

`P_att(c) = Σ_att w / (Σ_att w + Σ_def w)`, the keeper counting for the defence.

**Exposure:** `E = Σ_c D(c) · A(c) · P_att(c)`, with `D` the held-out match's surface and `A(c) = exp(−|c − ball| / ball_reach_m)`.

**Declared constants, not fitted:** `reaction_s` 0.3, `v_max` 7 m/s (Phase 4a), `reach_m` 0.70 (7f), `tau_s` 0.5, `ball_reach_m` 25 m, `turn_cost_s` 0.3.

## 3. The ghost and the player value

- **Ghost:** gradient-boosted regressors predict defender `i`'s position relative to the ball. Inputs: ball position and velocity; role; phase of play; the three attackers nearest the ball, relative to the ball; the centroid, depth and width of `i`'s team **without `i`**; the mean velocity of that group. Never `i`'s own position, velocity or past.
- **Folds grouped by player** (5 folds): a defender's ghost never learned from that defender.
- **Reported:** ghost error (m) by position group, against a baseline of the role's mean offset from the ball.
- **Value over ghost (primary):** `DSV_i = E(i at their ghost) − E`. **Positive: the attack controls less danger than if a typical player stood there.** Others stay in place.
- **Remove-one (descriptive):** `E(without i) − E`.
- **Per (match, player):** mean `DSV` × 100 over frames where `i` is detected, on the pitch and outfield. A player-match qualifies with ≥ `space.min_frames` = 600 (5 min).
- **Variants:** (a) raw; (b) position removed; (c) team-match removed, then position removed (Phase 7e's).

## 4. Tests

### Power first (written to the results before V1, T1, T2)
Add `u_p ~ N(0, s · SD)` per player to the qualifying player-match values, with SD the spread of (b) and `s` in {0, 0.25, 0.5, 1}: 200 replicates, T1's rule on (b), 500 draws. **Gate:** power < 0.5 at `s` = 0.5 means a failing T1 is called **underpowered**. T2: minimum detectable |r|, Fisher z, distinct players, 80 % power.

### V1 (gate: does the danger measure mean anything?)
Logistic regression of shot within 10 s on standardised `E` and `D(ball)`, over all 2 Hz frames. Possession-cluster bootstrap stratified by match (2,000 refits). Leave-one-match-out signs.

**Negative control:** the same model with `E` taken from another frame of the same match, in another possession, in the same twentieth of `D(ball)` (seed fixed). This breaks the link between player positions and the moment while keeping the ball's location.

**V1 passes** when the coefficient of `E` is positive, its 95 % CI excludes 0, the sign holds in ≥ 80 % of leave-one-match-out fits, and the negative control's CI includes 0.

### T1 (trait)
Phase 7f's test on (a), (b), (c): chronological odd vs even matches among players with ≥ 2 qualifying matches, weighted by frames; `r_full`; bootstrap over players, 2,000 draws. **Passes on a variant when the 5th percentile of `r_full` is above 0.** Matches needed for 0.5 and 0.8.

### T2 (does it pay?)
In each frame the defender with the highest remove-one value is **responsible**. Per (match, player) with ≥ 10 responsible frames: the mean of (shot within 10 s − `D(ball)`) over those frames. Predictor: the player's mean `DSV` from their **other** qualifying matches, frame-weighted (`payoff.h2_rows`). Both centred on position group; Pearson r; bootstrap over players, 2,000 draws. **T2 positive** when r < 0 and the 95th percentile of its bootstrap is below 0.

### B (body-aware)
Add `turn_cost_s · (1 − facing_cos_hat) / 2` to each defender's arrival time. Compare V1's leave-one-match-out log-loss with and without it, on the same frames, by possession bootstrap of the difference. **"Body-aware" is used only if the improvement's 95 % CI excludes 0.** Also the Spearman between per-player values with and without it; and, on the two pose matches, predicted vs measured facing in the cost (descriptive).

## 5. Descriptive (never deciding)
ICC; position ε²; Spearman of (b) with the F, W, S habits, 7e's PCOE and 7f's IOE; team value vs shots conceded per 90 (40 team-matches); remove-one's position ε², expected to be large; the season-level physical file only if a usable join exists.

## 6. Decision ladder

| V1 | T1 (b) | T1 (c) | T2 | Outcome |
|---|---|---|---|---|
| fail | any | any | any | Modelled dangerous space does not track real shots. A limit; no performance claim |
| pass | fail | – | any | A valid team-level danger measure, not an individual trait (or **underpowered**, per the gate) |
| pass | pass | fail | any | Stable, not separable from the team's game |
| pass | pass | pass | not positive | **A stable individual positioning value, not shown to reduce real danger.** A candidate with an unproven link |
| pass | pass | pass | positive | **Individual performance candidate.** Propose it to the user. Ask before any README or plan change |

No per-player ranking is published without the last row and the user's decision.

## 7. Risks checked by arms (at 1 Hz; none decides)
`tau_s` 0.3 / 0.8; `reach_m` 0 / 0.5; `ball_reach_m` 15 / 40 / no limit; danger window 5 / 15 s; ghost folds by match; undetected defenders credited; frames with ≥ 15 detected players only. **If T1 appears only on low-detection frames, it may reflect the provider's estimator, not the player**, and the report says so.

## 8. Interfaces
`src/bodyshadow/space/{danger,control,ghost}.py`; `scripts/build_danger_surface.py` (`outputs/phase7i/danger_*.npz`); `scripts/build_space_values.py` (tables `space_frames`, `space_values`, checkpointed per match; arms under `outputs/phase7i/arms/`); `scripts/space_eval.py` → `docs/phase7i_results.md`, `docs/figures/phase7i_*.png`, `outputs/phase7i/results.json`; config section `space`.

## 9. Deviations

**Implementation clarifications (2 Nov, written with the code, before the first run of `space_eval`).** None changes a definition, threshold, test or the
decision rule.

- **C1 – ghost velocity.** A ghost moves with the defender's actual velocity, so value over ghost compares position only. A still ghost against a moving player would
  build in a bias.
- **C2 – 2 Hz on the 5 Hz grid.** Frames at 0.0 and 0.4 s of each second (ties to the earlier frame, as `select_2hz`); 1 Hz is the first of those.
- **C3 – all 22 listed.** Exactly 22 tracked players; frames after a red card are dropped.
- **C4 – T1's half floor.** `ioe_eval.t1` keeps its 30-unit half minimum; since a qualifying player-match has ≥ 600 frames, it never binds.
- **C5 – shot's possession.** Through the shot event's phase and `sequences`; a shot with no matching sequence is left out of the target.
- **C6 – role.** `players.role_name` includes "Substitute", which carries no side or line; those players' ghosts rely on the position group and the situation. The ghost report shows
  the cost.
- **D1 – checks after the run, reported as such (no definition, threshold or test changed).** The negative control's fail led to the rank correlation of exposure with ball danger
  (0.93), which explains it. Reach arms almost equal the base because a shared reach cancels outside the reach radius (correlation of exposures > 0.9999; max difference 0.018 on a mean of 10.2): no bug.
  The power table adds the shift to real values, so its 0 SD row is not a false-positive rate.
- **C7 – arms' thresholds.** At 1 Hz a player-match qualifies with ≥ 300 frames (the same 5 min). V1 in arms uses 300 bootstrap refits.
