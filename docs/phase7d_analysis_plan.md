# Phase 7d analysis plan (pre-registration) — the presser's body

**Written 23 Oct 2026, before any Phase 7d code exists or any number of this phase was computed.**
Units, widths, statistics, thresholds and the decision rules are fixed here. Later changes go to
section 10, **Deviations**, with both results reported.

**Two parts.**
- **Q1–Q4** are the planned descriptive questions (`implementation_plans/phase07d_presser_body.md`):
  what a pressing defender's body takes away.
- **P1–P3** were added on 23 Oct at the user's request, to tie the press to **performance**:
  - does closing the carrier's forward lane at the press go with less progress (P1)?
  - is a defender's rate of doing so a stable trait (P2)?
  - does that rate predict the progress the defender concedes in another match (P3)?

**What was seen before this plan.**
- **Phase 7b:** measured/dot 1.42, canonical/dot 1.03, choice β −0.46, H4 ρ 0.96.
- **Phase 7c:** the engagement table and its counts; facing vs progress, −0.53 m per +0.1 cos with a
  placebo of −0.27; the 7c leak cross-tab.
- **Phase 7e's plan** (written the same day, not yet run).

Nothing about the presser's lanes, the forward lane or any press rate has been computed.

---

## 1. Units and geometry

### 1.1 Press instants

- **Instants:** Phase 7c's `engagements` rows that are kept (`drop_reason` null), of subtype
  pressure, pressing, counter_press or recovery_press (`other` is an arm). The presser is the
  engager.
- **Instant frame:** the event's `frame_start` (10 fps), not 7c's 5 Hz `f0`.
- **Positions:**
  - pose-file tracking on the two pose matches, tracking on the other 18 (7b's `positions`,
    unchanged);
  - off-pitch players removed (`stream.on_pitch`, O11);
  - normalised to the carrier's attack.
- **Dropped and counted:**
  - the carrier or presser has no position at the instant;
  - the carrier is not detected (7b's `require_detected.carrier`);
  - the presser is not detected.

### 1.2 Lanes and closing

- **Lanes:** 7b's `carrier` origin to every outfield teammate of the carrier, 5–60 m
  (`cover.teammate_lanes`, unchanged).
- **On a lane / closing:** 7b's rule (`cover.lane_defenders`, `cover.closed`: `d < w/2 + 0.11 m`)
  for every outfield defender. Each lane-defender row is flagged `is_presser`.
- **Widths:**
  - dot `shadow.dot_width_m` (0.30 m; arm 0.50 m);
  - pose matches only: measured (ground band, interpolated between the bracketing 5 Hz frames,
    Phase 2 usability), full height (arm) and canonical (7b `instant_bodies`, unchanged).
- **Forward lane:** the lane to the teammate with the largest `forward_m` among those ahead of the
  carrier (`forward_m > 0`). An instant with no teammate ahead has no forward lane, and is counted.
  - Arm: the lane to the teammate with the highest Phase 5 location value (`value.shot_value`
    `ball_base_value` at the receiver), which uses location only.
- **The carrier's next action:** the possession linked by `associated_player_possession_event_id`
  (from 7c step B).
  - `chosen` = that possession ends in a pass to this lane's receiver (`end_type == pass`,
    `player_targeted_id`).
  - Engagements without a linked possession are dropped from Q2 only, and counted.
  - Never `high_pass` (O10).

## 2. Q1: undercount at the press (pose matches)

- **Rows:** presser lane rows with a usable measured body.
- **Statistic:** `R_press = lanes closed by the presser (measured) ÷ (dot)`, a ratio of sums, and
  `measured ÷ canonical`.
- **Interval:** 95 % CI by possession-cluster bootstrap stratified by match, 2,000 draws
  (`metrics.scoring.cluster_bootstrap_ratio`, 7b's H2 method).
- **Breakdowns:** by subtype, and by presser-carrier distance band (0–2, 2–4, 4–8, 8+ m).
- **Q1 positive:** the `R_press` CI lower bound is above 1. "Posture matters more at the press"
  only if the measured ÷ canonical CI lies above 7b's 1.38.

## 3. Q2: does the press body steer the pass (pose matches)

- **Choice sets:** instants whose linked possession ends in a pass whose target is among the lanes.
- **Model:** 7b's conditional logit (`shadow.choice`):
  `chosen ~ closed_by_presser + closed_by_other + log(lane_m) + forward_m + receiver_pressure_m +
  receiver_detected`.
  - Flags use the measured body.
  - `closed_by_other` = at least one other defender closes the lane.
- **Interval:** 95 % CI by match-cluster bootstrap. With two pose matches that is too few clusters,
  so a possession-cluster bootstrap stratified by match (2,000) is used.
- **Q2 positive:** β(closed_by_presser) < 0 with the CI excluding 0. "The press body steers more
  than other bodies" only if β(presser) − β(other) < 0 with the CI excluding 0.
- **Fallback:** under 500 choice sets, the model is fitted with `closed_by_presser` only, and that
  is reported.
- **League-wide arm:** the same model on all 20 matches with dot flags.

## 4. Q3 and Q4: descriptive

- **Q3:**
  - forward-lane closure rate by subtype (dot, 20 matches; measured, pose);
  - the measured presser body angle vs the provider's `angle_of_engagement` (circular correlation,
    descriptive only);
  - `force_backward` and `lost_3s` rates by forward lane closed by the presser vs not (rates with
    CIs, no causal reading).
- **Q4, the 2D bridge (pose matches):**
  - Predict "presser closes the forward lane (measured)" from tracking-only inputs:
    - the presser's perpendicular distance to the forward lane;
    - its position along the lane;
    - the presser-carrier distance;
    - 7c's `facing_cos` and `closing_speed`.
  - Logistic regression, leave-one-match-out over the two matches; report AUC and how it compares
    with dot closure alone.

## 5. P1: does closing the forward lane go with less progress? (all 20 matches)

- **Rows:** 7c primary analysis rows with a forward lane at the instant.
- **Model:** Phase 7c's H1 regression with two exposures in place of facing:
  `progress_m ~ fwd_closed_presser + fwd_closed_other + 7c covariates`.
  - `fwd_closed_presser`: the presser closes the forward lane (dot).
  - `fwd_closed_other`: some other defender does.
- **Interval:** 95 % CI from the match-stratified possession bootstrap (`shadow.payoff`, 2,000);
  leave-one-match-out signs.
- **P1 positive:** β(presser) < 0, its CI excludes 0, and ≥ 80 % of leave-one-match-out fits are
  negative. β(presser) − β(other) is reported with a CI; it decides nothing.
- **Arms:** measured instead of dot (pose matches); 0.50 m dot; the location-value forward lane;
  horizon 3 s / 8 s.

## 6. P2: is the press-closing rate a trait? (all 20 matches)

- **Per `(match, player)`:**
  - `close_rate` = the share of the player's P1 rows in which they close the forward lane (dot);
  - weight = rows;
  - qualifies with ≥ 10 rows.
- **Test:** Phase 7e's T1 split-half, on (b) position removed and (c) position and team-match
  removed (the team-match mean `close_rate` over the team's rows in that match).
- **P2 positive:** the (b) lower bound is above 0. "Individual" also needs (c).

## 7. P3: does the rate predict performance in another match? (all 20 matches)

- **Rows:** per `(match, player)` with ≥ 10 units.
  - The outcome is Phase 7e's `PCOE` in that match.
  - The predictor is `close_rate` from the player's **other** matches, row-weighted, with ≥ 10 rows
    each (7c's H2 design, `shadow.payoff.h2_rows`).
- **Statistic:** both sides centred on their position group; Pearson r with a player bootstrap
  (2,000).
- **P3 positive:** r < 0 (closing more goes with conceding less) and the CI excludes 0. A leakage
  test checks that the predictor never reads the row's own match.

## 8. Decision ladders

**Body (Q):**

| Q1 | Q2 | Outcome |
|---|---|---|
| + | + | Propose to the user: "a pressing defender's body closes X % more passing options than a dot, and carriers avoid them", plus a Phase 9 figure. Ask first |
| + | − | The body closes more at the press, but no evidence it changes the pass: descriptive |
| − | any | At the press, a dot is as good as the body: useful for clubs without pose data |

**Performance (P):**

| P1 | P2 | P3 | Outcome |
|---|---|---|---|
| + | + | + | **Press-quality candidate metric**: propose to the user as a defender performance measure from tracking. Ask first |
| + | + | − | A stable, outcome-linked press habit that does not show up in conceded progress across matches: descriptive |
| + | − | any | A moment-level effect, not a player trait |
| − | any | any | Closing the forward lane at the press is not tied to progress here |

No per-presser ranking is published at any outcome.

## 9. Interfaces

- **Code:**
  - `shadow/press.py`: instants from `engagements`, forward lane, presser crediting, P-rows;
  - `scripts/build_press_shadow.py`: tables `press_lanes` and `press_shadow`, all 20 matches,
    bodies on the pose matches, checkpointed per match;
  - `scripts/press_eval.py`: Q1–Q4, P1–P3, arms → `docs/phase7d_results.md`,
    `docs/figures/phase7d_*.png`, `outputs/phase7d/results.json`.
- **Config:** a `press` mapping inside the `engage` section (`subtypes, lost_window_s,
  settle_offset_s, distance_bands_m, min_rows, dot_width_arm_m`). The plan file named
  `shadow.press`; `engage` keeps 7b's stage hashes unchanged.
- **Arm "settled presser":** the instant at `frame_start + 0.4 s`. It is run only if time allows
  before the 12 Nov hard stop, and its absence is reported.

## 10. Deviations

**Implementation clarifications (23 Oct, written with the code, before the first real-data run of
`press_eval`).** None changes a definition, threshold, test or the decision rule above.

What had been seen by then:
- `build_press_shadow` had run: instant counts and funnel, and how many presser rows have a measured
  body. No closure rate, ratio or outcome was computed.
- **Phase 7e had run.** PCOE is not stable across matches: r_full −0.16 [−0.53, +0.14] with position
  removed. This limits what P3 can show, and P3 is kept exactly as pre-registered.

- **C1 – Q2 sets.** With measured flags, a set is dropped if any lane defender in it has no measured
  width, so "not closed" never means "body unusable" (7b's C5).
  - `closed_by_other` with the dot never has nulls.
- **C2 – Q2 bootstrap.** A possession-cluster bootstrap stratified by match, written on top of 7b's
  `choice.clogit` core. 7b's `bootstrap_choice` is unstratified. Non-converged replicates are
  counted.
- **C3 – Q3 angle.** The provider does not document the reference frame of `angle_of_engagement`.
  The descriptive comparison is the Spearman correlation of 7c's measured facing cosine (vs the
  ball) with `cos(angle_of_engagement)`.
- **C4 – Q4 rows.** The bridge uses only instants where the presser stands within 2 m of the
  forward lane (`press_shadow` rows). Farther away no width closes it; those instants are counted.
- **C5 – P1 units.** The exposures are binary, so P1 coefficients are metres of progress, closed vs
  not, rather than per +0.1.
- **C6 – figure.** The figure shows Q1 by distance band and P1's coefficients. The figure of one
  representative press (plan file §E) is left to Phase 9.
- **C7 – settled-presser arm.** Not run (allowed by §9).
- **C8 – detection.** Press instants drop an undetected carrier (7b's rule) and an undetected
  presser, both counted.
