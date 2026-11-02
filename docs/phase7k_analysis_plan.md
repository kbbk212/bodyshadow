# Phase 7k analysis plan (pre-registration) — body positioning at close range

**Written 2 Nov 2026, before any Phase 7k code exists and before any body position other than facing
has been computed or compared with any outcome.** Measures, the moment, outcomes, controls, thresholds
and the decision rule are fixed here. Later changes go to section 10, **Deviations**, with both results
reported.

**Question.** *When a defender gets close to the ball carrier, which real 3D body position goes with
the carrier getting less far, comparing each defender with themselves?*

**What this cannot do, stated in advance:** rank players across matches (each player is in one pose
match); prove cause (a defender may crouch because of the situation); see small effects (two matches).
**An underpowered result is the likeliest outcome**: rough standard error about 0.65 m per SD, so only
about 2 m per SD is reliably visible.

**What was seen before this plan** (2 Nov, coverage and distances only):
- At the start of a provider engagement the defender is a median 6.6 m from the carrier (p10 3.6, p90
  9.8), which is why the moment below is not the engagement start.
- Close-range moments with a usable body before the remaining filters: 926 (453 + 473), 58 players, 40
  with ≥ 10 moments.
- Provider engagements reaching 3 m with a usable body: 705 (2 m: 388; 4 m: 976).
- Joint presence at usable frames: hips, knees, shoulders, neck 100 %; ankles 97.5–98.6 %.
- **Seen from Phase 7c, with an outcome:** measured facing vs progress at the engagement start, −0.24
  [−0.41, −0.07] m per +0.1 cos on 1,464 units. Facing is therefore a replication here.
- Also Phases 7b, 7d, 7e and 7f as reported.

---

## 1. The moment

- **Possessions:** every `player_possession` event with a known player and team; 5 Hz (even) frames from
  `frame_start` to `frame_end`; a frame shared by two events belongs to the earlier one.
- **Close-range moment:** the first such frame at which an outfield player of the other team is within
  `posture.close_m` = 3.0 m of the carrier (tracking positions), with no frame of that defender
  within 3 m in the previous `posture.gap_s` = 2.0 s.
- **Kept when all of these hold; each drop is counted, in this order:**
  1. the frame's `frame_labels` attacking team is the carrier's;
  2. the defender has a `surrogate_features` row at the frame (in radius, defensive phase) and is
     detected;
  3. Phase 2's `pose_coverage.usable` holds at the frame;
  4. the outcome exists (§3);
  5. every covariate exists (§4).
- Included and excluded moments are compared on carrier location and defender speed.

## 2. The body positions

From `pose_clean` (5 Hz, ground-anchored) at the moment. `d` is the horizontal unit vector from the
defender's `midHip` to the carrier. The carrier's position comes from the pose file's tracking
(`pose_tracking`, the geometry source for pose matches, O3), put in the same normalised frame. `L` is
the player's median thigh length plus median shank length (`player_bone_medians`, mean of left and
right). A missing joint gives a null, never zero.

| # | Measure | Definition | Prediction |
|---|---|---|---|
| P1 | Side-on | \|cos\| of the angle between the hip line (`lHip→rHip`, horizontal) and `d`. 0 = square, 1 = side-on | higher: less progress |
| P2 | Crouch | 1 − z(`midHip`) ÷ L | higher: less progress |
| P3 | Lean | horizontal offset of `neck` from `midHip` along `d` ÷ the 3D `midHip`–`neck` distance. + toward the carrier | none (two-sided) |
| P4 | Stance width | horizontal `lAnkle`–`rAnkle` distance ÷ L | higher: less progress |
| P5 | Stagger | \|cos\| of the angle between the ankle line (horizontal) and `d` | higher: less progress |
| P6 | Twist | absolute angle between the shoulder line and the hip line (horizontal), folded to 0–90° | none (two-sided) |
| P7 | Facing *(replication)* | cos between `occlusion`'s measured facing and `d` | higher: less progress |

## 3. Outcomes

- **Primary:** `progress_m`: forward change of the tracked ball over 5 s from the moment, truncated at a
  possession change, stoppage or period end (Phase 7c's `ball_progress`, tracking only).
- **Secondary:** `lost_3s` (linear probability, same model). Descriptive: shot within 10 s.
- **Negative-control outcome:** forward change of the ball over the 2 s **before** the moment, walking
  back only while the attacking team is unchanged. Null when there is no earlier frame (dropped from that
  fit only, and counted).

## 4. Model

One OLS per measure, per SD of the measure over the fit's rows:

`outcome ~ measure + dist_carrier_m + goal_side + carrier_speed + closing_speed + n_def_between +
defender_speed + carrier x spline (4 df) + carrier |y| spline (3 df) + phase of play + match fixed effects
+ player fixed effects`

- All covariates are from tracking at the moment (Phase 7c's definitions plus `defender_speed`). No
  provider outcome or descriptor enters (`assert_no_provider_fields`).
- Players with one moment add nothing to the same-player comparison but stay in the fit.
- **Interval:** possession-cluster bootstrap stratified by match, 2,000 draws (`payoff.ClusterBoot`).
- **p-value:** 2 × the smaller bootstrap tail share. **Holm** across the fresh measures that pass the gate
  (P1–P6; P7 is outside the count).

## 5. Gate (G0, computed first, per measure)

- **Noise:** the median absolute change between consecutive 5 Hz frames of the same player, both usable,
  both at speed < `posture.still_speed_mps` = 0.5 m/s. On these frames `d` is taken toward the ball, since
  there is no carrier moment.
- **Spread:** the SD of the measure over the kept moments.
- **Passes** when spread ÷ noise ≥ `posture.gate_snr` = 2. A failing measure is reported as "not measurable
  at this pose accuracy" and leaves Q1–Q3 and the Holm count.

## 6. Power first (written to the results before Q1 runs)

For each measure that passes, 200 replicates per planted effect in {0, 0.5, 1, 2, 3} m per SD: fit the model
without the measure, then `y* = fitted − b·z + residual·s`, with `s` a Rademacher sign per possession.
Each replicate runs the exact interval with 1,000 draws. **Detected** means two-sided p < 0.05 / k, where `k`
is the Holm count (Holm's strictest step). **Gate:** power < 0.5 at 1 m per SD means a not-supported measure is
called **underpowered**. The false-positive rate at 0 is reported.

## 7. Tests

### Q1 (pooled)
**A measure is supported only if all of these hold:**
1. it passes the gate;
2. its Holm-adjusted p < 0.05;
3. it has the predicted direction (P3, P6: either, as found);
4. the coefficient has the same sign in each match fitted alone (the two matches share no team);
5. the negative-control 95 % CI includes 0;
6. the placebo 95 % CI includes 0, where defined: P2, P3, P7, the same measure for the defender's nearest
   teammate ≥ 8 m from the carrier (detected, usable body), adding that teammate's distance as a covariate;
7. dose-response: mean residual of the model without the measure, by quintile of the measure, moves in the
   direction of the estimate in at least 3 of 4 steps.

P7 is reported as a **replication** whatever it shows; it cannot be "supported".

**Other labels:** *not measurable* (fails the gate); *situation effect* (meets 2–4, fails a control);
*opposite to coaching* (meets 2 and 4, the predicted direction reversed); *underpowered* (§6); *not shown*.
For every measure, the 95 % CI is reported as the range of effects not ruled out.

### Q2 (within a match; descriptive)
Per player, moments in time order, odd vs even (≥ 5 each half): `r_full`, raw and with the position-group mean
removed, player bootstrap (2,000). Worded "within a game", never as a trait.

### Q3 (bridge)
For each measure passing the gate: gradient-boosted regression (`surrogate.model.make_model`, Phase 6's fixed
settings) on the Phase 6a tracking features at the moments. Train on one pose match, test on the other, both
ways. **Passes** when the out-of-match R² ≥ 0.2 in both directions. The per-player correlation of predicted vs
measured means is reported beside it.

## 8. Decision ladder

| Q1 | Q3 | Outcome |
|---|---|---|
| none supported | any | Report the table. If underpowered, state the largest effect not ruled out. No coaching claim |
| ≥ 1 supported | fails | **A 3D-only finding:** "this body position goes with conceding less, on real bodies, in two matches". Ask the user before any README change |
| ≥ 1 supported | passes | The same, and the position is proposed for Phase 7j's list, before 7j is pre-registered |

No per-player ranking is produced at any outcome.

## 9. Arms (reported, none decides)

| Arm | Change |
|---|---|
| Distance | `close_m` 2 m and 4 m |
| Provider moments | kept primary-subtype engagements, at their first frame within 3 m during the event |
| Settled | the body 0.4 s after the moment (outcome and covariates stay at the moment) |
| No player effects | player fixed effects replaced by position-group dummies |
| No speed | without `defender_speed` |
| Advancing carrier | carriers whose x rose over the previous 0.4 s |
| Knee bend | P2 replaced by the mean hip-knee-ankle angle |

**Interfaces.** `src/bodyshadow/pose/posture.py`, `src/bodyshadow/shadow/closeups.py`, `scripts/build_closeups.py`
(table `closeups`), `scripts/posture_eval.py` → `docs/phase7k_results.md`, `docs/figures/phase7k_*.png`,
`outputs/phase7k/results.json`; config section `posture`.

## 10. Deviations

**Implementation clarifications (2 Nov, written with the code, before the first run of `posture_eval`).**
None changes a definition, threshold, test or the decision rule. `build_closeups` had already run: moment
counts and drop reasons were seen (922 kept: 450 + 472), no body position or outcome.

- **C1 – fixed effects.** Each player is in one pose match, so match effects are nested in player effects; with
  player effects the match dummies are omitted (the same model). The "no player effects" arm uses match and
  position-group dummies.
- **C2 – coefficient scale.** "Per SD" uses the SD over that fit's rows.
- **C3 – dose-response direction.** The steps are counted in the direction of the fitted coefficient.
- **C4 – worked example.** The figure draws the kept moments nearest the 10th and 90th percentile of crouch (P2),
  fixed now whatever Q1 shows.
- **C5 – shot within 10 s.** Reported as the rate in the bottom and top third of each measure, no test.
