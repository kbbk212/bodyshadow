# Phase 7b analysis plan (pre-registration) — the defender shadow

**Written 9 Oct 2026, before any real-data run of the Phase 7b code.** Definitions, variants,
thresholds, tests, confidence-interval methods and the decision rule for the headline are fixed
here. Any later change goes to section 9, **Deviations**, with a reason, and both results are
reported.

**Not written blind.** A scratch prototype was run on 9 Oct, on a looser definition, before this
plan existed. Its numbers are listed in section 2 so the reader knows what was seen. One test (H1)
is therefore a **confirmation** of a number already seen. The other two (H2, H3) are open: the
prototype measured body width across the wrong direction, and the pass-choice test was not run.
No threshold below was chosen from a prototype number.

The question: *every spatial model in football treats a defender as a dot. A defender who closes a
passing lane prevents the pass, so the lane never appears among the passes played, which is the
only thing the Phase 4 test could see. If we count every lane a defender closes, at every opponent
possession, is that a stable property of the defender? How many more lanes does the measured body
close than a dot? And do passers actually avoid closed lanes?*

---

## 1. Definitions

### 1.1 Instants (one per opponent possession)

- Every `player_possession` event (SkillCorner dynamic events), at its `frame_start` (10 fps).
- Dropped: restarts (the Phase 4a rule on `start_type` / `game_interruption_before`), events
  flagged `fully_extrapolated`, and instants where the ball carrier is missing from tracking or not
  detected at that frame.
- No outcome-conditioned field is read (no `high_pass`, `pass_outcome`, `xpass_completion`,
  `xthreat`). `end_type` and `player_targeted_id` are read only to build the H3 choice sets.

### 1.2 Lanes

- From the lane origin to **every outfield teammate** of the carrier: never the carrier, never a
  keeper. The provider's `passing_option` list is **not** used, because it is selected against
  shadowed lanes (section 2).
- **Origin:** the tracked ball at the instant if it is detected, otherwise the carrier's position
  (counted and reported).
- **Length:** between 5 m and 60 m (the Phase 4a pass-length bounds).
- **Positions:** tracking on the 18 tracking-only matches. On the two pose matches, the same position
  source Phase 4a uses, for **every** variant, so variants differ only in width.

### 1.3 Closing a lane

- A defender (outfield, opposing team) is **on** a lane when `0 < along < 1` (between origin and
  receiver) and the perpendicular distance `d` is below 2 m.
- The defender **closes** the lane under width `w` iff `d < w/2 + 0.11 m` (the ball's radius).
- Credit goes only to **detected** defenders.

### 1.4 Widths (the variants)

| Variant | Width `w` | Where |
|---|---|---|
| **dot** | 0.30 m (the Phase 4b tuned constant, the reference of "+35 cm") | all 20 matches |
| **habit** | the player's mean predicted width (`surrogate_pred.width_hat`, covered frames, that match) × `c` | all 20 matches |
| **measured** | the measured body's width across the **lane direction**, ground band 0–0.6 m (`projected_width` union, as in Phase 4a), pose interpolated to the instant between the two bracketing 5 Hz frames | pose matches |
| **canonical** | the Phase 5a canonical body at the measured pelvis, facing the ball, same direction and band | pose matches |

- `c` is the single number the league metric takes from 3D. It is fitted as mean measured lane width
  ÷ mean measured `projected_width_m` over the same defender-instants on one pose match, checked on
  the other (both folds reported), then pooled.
- A measured or canonical width is **null** when the body is unusable (the Phase 2 rule), never
  replaced by the dot.

### 1.5 Per-defender metric

- `possessions_faced`: instants at which the defender is on the pitch, in tracking and detected.
- `rate_v = lanes closed under variant v ÷ possessions_faced`.
- A `(match, player)` **qualifies** with `possessions_faced ≥ 100`.
- Across matches, a player's value is the possession-weighted mean of their qualifying matches.
- **Position removed:** a value minus its `position_group` mean over qualifying player-matches (the
  Phase 7 deviation D1 procedure).

## 2. What was seen before this plan (exploratory prototype, 9 Oct)

How the prototype differed from section 1:
- instants from the provider's passing-option possession start;
- no detection filter;
- lanes from 1 m;
- width = `occlusion.projected_width_m`, which is measured across the ball→goal direction at full
  height.

| Check | Seen |
|---|---|
| Provider option list | listed options have a defender within 1 m of the lane on 19 % of lanes vs 34 % for unlisted teammates, in every length band (153,153 lanes, 16,954 possessions, 20 matches) |
| Across-match r_full, rate with a 0.39 m half-width | 0.93 [0.90, 0.95], 129 players; 0.30 m dot 0.90; position removed 0.50 [0.24, 0.69] |
| Overlap with Phase 7 habits within position (Spearman) | width 0.20, facing 0.25, speed 0.21 |
| Position medians (lanes per possession) | CF 0.26, Mid 0.23, Wide 0.17, FB 0.06, CB 0.05 |
| Body vs 0.30 m dot (pose, ball→goal width, median 0.77 m) | 2,300 vs 1,194 lanes closed (×1.93); per-player ρ 0.97 |
| Crude choice rates near the lane (pose) | 6.0 % (body-only band), 6.5 % (dot), 6.7 % (near, not closed); 250 lanes differ between body and a median-width disc |
| Provider `xthreat` | location (3 m grid) explains R² 0.38; moves with lane coverage; only on listed options |

## 3. Primary tests

### H1: trait (confirmation)

- **Players:** those with ≥ 2 qualifying matches.
- **Split:** matches in chronological order, odd vs even; each half is the possession-weighted mean of
  `rate_dot`.
- **Statistics:** `r_half` = Pearson (Spearman reported alongside); `r_full` = Spearman-Brown.
- **Interval:** 95 % CI by bootstrap over players (2000 reps).
- **Robustness:** mean `r_full` over 200 random halvings of each player's matches; Spearman-Brown
  prophecy (matches needed for 0.8).
- **Also:** the same test with **position removed**.
- **Passes** when the CI lower bound is > 0 for `rate_dot` **and** for position-removed `rate_dot`.

### H2: undercount (pose matches)

- **Rows:** lane-defender rows where the defender is detected and the measured width is not null.
- **Statistic:** `R = lanes closed (measured) ÷ lanes closed (dot)`, a ratio of sums.
- **Interval:** 95 % CI by possession-cluster bootstrap. Possessions are runs of same-team phases,
  made unique across matches, and the bootstrap is stratified by match (2000 reps), as in Phase 4b.
- **Passes** when the CI lower bound is > 1.
- **Reported beside it:**
  - canonical ÷ dot, and measured ÷ canonical (size vs posture);
  - R by distance from the ball (0–5, 5–10, 10–20, 20+ m);
  - the usable share of lane-defender rows by distance band, with an inclusion-bias table.

### H3: pass choice (all 20 matches)

- **Choice sets:** one per instant whose possession ends in a pass (`end_type == pass`, any pass
  outcome: choosing comes before the outcome, so nothing is filtered on it). The alternatives are
  that instant's lanes, and the chosen one is `player_targeted_id`. Instants whose target is not
  among the lanes (outside the length bounds, a keeper, missing) are dropped and counted.
- **Model:** conditional logit (statsmodels `ConditionalLogit`, grouped by instant):
  `chosen ~ closed_dot + log(lane length) + forward component of the lane (m, toward the attacked
  goal) + receiver pressure (m to the nearest defender) + receiver detected`.
  `closed_dot` = the lane is closed by at least one defender under the dot. **No covariate is added
  after the result is seen.**
- **Interval:** 95 % CI for β(`closed_dot`) by cluster bootstrap over **matches** (20 clusters,
  2000 reps). Failed fits are counted; if they exceed 5 %, the fallback is a logit with instant fixed
  effects, reported as the fallback.
- **Passes** when the CI upper bound is < 0 (passers avoid closed lanes, given length, direction and
  pressure).
- **Descriptive, no power claimed:** the same model on the pose matches with `closed_measured`, and
  with both flags together.

## 4. Descriptive results (reported, never deciding)

- **H4 ranking.** Spearman, per qualifying player-match:
  - pose matches: `rate_measured` vs `rate_dot`, and `rate_measured` vs `rate_canonical`;
  - league: `rate_habit` vs `rate_dot`.
  - Expected from the prototype: ρ ≥ 0.9, meaning the body changes the level, not the order.
- **`rate_habit`:** H1 statistics, as for `rate_dot`.
- **ICC:** MixedLM, player within team (as in Phase 7), for `rate_dot` and `rate_habit`; cluster
  bootstrap over teams (200 reps, refit, failures counted).
- **Position groups:** Kruskal–Wallis H with ε². Expectation stated, and already seen: forwards and
  midfielders above full-backs and centre-backs. It is a first-line screening habit.
- **Team level (40 team-matches):** team mean `rate_dot` vs opponent passes completed into the
  final third per possession, and vs shots conceded per 90; Spearman ρ with a bootstrap over teams.
  No causal reading: pressing teams both shadow more and face shorter possessions.

## 5. Secondary arms (reported beside the primary, never deciding)

- **Instant:** the pass moment (`frame_end` of possessions ending in a pass); every 5 Hz frame inside
  the possession (rate per second; pose matches only if it is too slow).
- **Receiver must be detected.**
- **Dot width** 0.50 m.
- **Measured body at full height** instead of the ground band.
- **Origin** always the carrier.
- **Threat-weighted rate:** each lane weighted by a location look-up of the provider's `xthreat`
  (mean over listed options in 3 m bins of the receiver location, attack-normalised). Descriptive
  only, because the provider's option list is selected (section 2).

## 6. Decision ladder and the headline

| H1 | H2 | H3 | verdict | headline |
|---|---|---|---|---|
| pass | pass | pass | **positive** | **changed** (user decision, 9 Oct) |
| pass | pass | fail | partial | unchanged; results doc: "a stable trait that a point-player model undercounts by about X %, not shown to deter passes"; wording goes to the user |
| pass | fail | – | partial | unchanged; results doc: "a stable trait measurable from tracking; the body does not change it measurably"; to the user |
| fail | – | – | negative | unchanged; reported as a null |

On **positive**, one clause is added to the headline in force, with X = the H2 point estimate of
`(R − 1) × 100`, rounded to 5 %:

> … and from ordinary tracking we measure the passing lanes a defender closes — a habit that stays
> stable for the same defender across matches and that a point-player model undercounts by about
> X %.

- If the choice between the original and the alternate headline is still open, the clause goes into
  both, and the user picks.
- If H4's ρ(measured, dot) ≥ 0.9, no wording may imply that the body reorders defenders. The clause
  above does not.

## 7. What is not tested

- Whether closing lanes prevents goals. No xG exists, and the team-level check (n = 40) is the only
  contact with outcomes.
- Whether the body changes *who* closes the most lanes. That is H4, descriptive, and expected to
  say "barely".
- Lofted passes, which travel over a shadow. The metric is a ground-lane measure and is labelled
  as one.

## 8. Interfaces

- **Code:** `shadow/cover.py` (instants, lanes, lane defenders, closing rule, habit calibration,
  per-player-match rates), `shadow/choice.py` (choice sets, conditional logit, match bootstrap),
  `scripts/build_cover_shadow.py` (tables `cover_lanes`, `cover_shadow`, `cover_exposure`),
  `scripts/shadow_eval.py` (everything → `docs/phase7b_results.md`,
  `docs/figures/phase7b_{shadow,choice}.png`, `outputs/phase7b/`).
- **Config:** the new section `configs/shadow.yaml`.
- **Reused:** the Phase 7 reliability and ICC functions.

## 9. Deviations

**Implementation clarifications (9 Oct, written with the code, before any real-data run of it).**
None changes a definition, threshold, test or the decision rule above; each fixes a detail this
plan left open.

- **C1 – conditional-logit fitter.** H3 is fitted by a vectorised Newton-Raphson on the exact
  conditional likelihood (`shadow/choice.py`), not by statsmodels' `ConditionalLogit`, which loops
  over choice sets in Python and is too slow for 2000 bootstrap refits. A test checks that the two
  give the same coefficients and log-likelihood on synthetic sets. A replicate "fails" when Newton
  does not converge in 50 iterations.
- **C2 – habit width.** `c` needs both pose matches, so `width_habit_m` is joined at evaluation
  time instead of being stored per lane-defender row. To fit `c`, the lane-defender rows carry
  `occlusion.projected_width_m` at the 5 Hz frame at or before the instant.
- **C3 – canonical body.** Built in Phase 5's joint layout (the provider joints minus
  `stream.drop_keypoints`), fixed height, radius scale 1: the Phase 5 counterfactual body.
- **C4 – pose-match positions.** Instants at odd tracking frames read the pose-file tracking at
  `pose_frame = frame × 5 // 2` (0.04 s early), as Phase 4a's tracking-to-pose mapping does.
  `pose_clean` keypoints are put back to raw and re-normalised with the instant's own attack sign:
  at a turnover the frame's sequence can belong to the other team.
- **C5 – H3 on the pose matches (descriptive).** Uses only choice sets in which every credited lane
  defender has a measured body, so "not closed by the body" never means "body unusable".
- **C6 – H4 same-row twin.** Beside the pre-registered ρ(`rate_measured`, `rate_dot`), the dot rate
  restricted to the rows the measured body could judge is also reported, because `rate_measured`
  counts nothing where the body is unusable.
- **C7 – threat-weighted arm.** The location look-up uses the provider's `passing_option` rows
  (`x_start`, `y_start`, `xthreat`) from the raw events CSV; lanes store the receiver's normalised
  location for it.
