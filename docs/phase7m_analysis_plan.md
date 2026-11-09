# Phase 7m analysis plan (pre-registration) — the back line

**Written 9 Nov 2026, before any Phase 7m code exists and before any line measure or line break has been computed.** Moments, the break rule, gates, thresholds and the decision rule are fixed here. Later changes go to section 8, **Deviations**, with both results reported.

**Scope (user, 9 Nov).** The cup's theme covers "the way players and teams defend". This phase asks the defending question at the level of the **back line**, and then inside it. 2D tracking only, all 20 matches.

**Question.** *Does a team's back line concede more or fewer line breaks than the situation predicts, and is that a stable property of the team that goes with conceding shots? Does the line's shape at a given moment change how likely a break is? Inside a line, is a defender's share of the breaks a stable property of the defender?*

**What was seen before this plan** (coverage only, no line measure and no break): 13 teams with 7, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1 matches. `Central Defender` and `Full Back` give a line of 3 to 5 players, usually 4 or 5. All of a line's players are genuinely detected on only 35–44 % of defending frames (6 matches checked); the rest are the provider's estimates. From earlier phases: no individual defender metric survived Phases 4–7l, 7g, 7h; 36 central defenders and 47 full backs, median 2 matches each, so **the individual test is likely underpowered**; and with at most 12 teams having two matches, **the team test is too**. Power is computed and stated first.

**Provider fields are outcomes only (O10, O12–O14).** Nothing the provider labels enters a measure or a situation model. `oop_phase_type` is not used as a covariate, because the block it names is the thing being measured.

---

## 1. Frames and the line

- **Frames:** 5 Hz, in-play frames with a defending team (`frame_labels`), ball detected, sequences with `phase_type` other than `set_play`.
- **Back line:** the defending team's on-pitch `Central Defender` and `Full Back` players with a position at that frame. The frame is kept only if the count equals that team's most common count in that match, and is between 3 and 5. A substitute has no position group, so this drops frames where a replacement left a hole in the line.
- **Depth:** metres from the team's own goal line, attack-normalised with `coords.attack_sign`.
- **Measured frames:** every line player `is_detected`. Shape measures use measured frames only.

**Shape measures,** per measured frame: `height_m` (mean depth of the line); `stagger_m` (deepest minus highest player); `max_gap_m` (largest gap in y between neighbouring players, sorted by y); `to_mid_m` (mean depth of detected `Midfield` players minus `height_m`, null without one).

## 2. Line break

Using every line player's position, detected or estimated:

**Ball behind:** ball depth is at least `backline.behind_margin_m` = 1.0 m below the line's lowest depth.

**A break begins** at the first frame of a run of at least `backline.hold_frames` = 3 consecutive ball-behind frames (0.6 s), when the ball was not behind on any frame in the previous `backline.clear_s` = 2 s of the same possession, and at least 2 s of that possession have been observed.

**Responsible defender:** the line player nearest in y to the ball at the frame the break begins.

## 3. Moments

At 1 Hz, on measured frames with the ball not behind the line and no break begun in the previous 3 s. Each moment has `break_5s` (a break by this attack begins in the next 5 s) and `shot_10s` (`closeups.shot_within`).

**Expected break:** leave-one-match-out logistic of `break_5s` on restricted cubic splines of ball depth and |ball y| (4 and 3 df) and their product. No players, no provider field. Line-break over expected per 100 moments is **LBOE** = 100 × mean(`break_5s` − expected), positive meaning worse.

## 4. Gates and tests

### G1, the break is a real danger (gate)
Logistic of `shot_10s` on the same situation terms plus `break_5s`, possession bootstrap, 2,000 draws. **Passes when the 95 % CI of the odds ratio lies above 1.** A failure ends the phase as `detector_invalid`.

### Power first (written to the results before T1)
Team: add `u ~ N(0, s · SD)` per team to the team-match values, `s` in {0, 0.25, 0.5, 1}, 200 replicates, T1's rule, 500 draws. Individual: the same per player. **Gate:** power below 0.5 at 0.5 SD means a failing test is **underpowered**. The 0 row is the real data passing or failing. T2: minimum detectable |r|.

### T1 (team trait)
Per team-match with at least 200 moments: LBOE. (a) raw; (b) **opponent removed:** minus the mean LBOE the opponent produced in its other matches. Phase 7f's test: chronological odd vs even matches, teams with at least 2 qualifying matches, bootstrap over teams, 2,000 draws. **Passes on (b) when the 5th percentile of `r_full` is above 0.** Matches needed reported.

### T2 (does it go with conceding shots?)
LBOE from a team's **other** matches against shots conceded per 100 moments in the held-out match, both raw, Pearson r, bootstrap over teams, 2,000 draws. **Positive when r > 0 and its 95 % CI excludes 0.**

### T3 (does shape change the chance of a break?)
Moment-level logistic of `break_5s` on the situation terms, team dummies and standardised `stagger_m`, `max_gap_m`, `to_mid_m`, `height_m` together. Possession bootstrap, 2,000 draws. Coached direction: a wider gap, more stagger, more distance to midfield mean **more** breaks; each of those three **passes when its 98.33 % CI (Bonferroni over 3) lies above 1**. `height_m` has no coached direction and is reported only.

**Negative control:** the same with the **attacking team's own** back-line shape at that frame (estimated positions allowed), which cannot physically stop this attack. A measure whose control also passes in the same direction is `not_specific`.

### T4 (inside the line: the individual test)
Per (match, defender): `breaks` (breaks they are responsible for) and `exposure` (moments they are the line player nearest in y to the ball). **Expected** = the team-match's breaks × the defender's share of the team-match's exposure, so the team's total cancels out. Value: 100 × (`breaks` − expected) / `exposure`, at least 100 exposure moments. (a) raw, (b) position group removed. T1's rule on players with at least 2 qualifying matches.

**Negative control:** the same, attributing each break to the player nearest in y to the **mirrored** ball position (y → −y). A real measure should lose its stability; a role artefact keeps it.

## 5. Decision ladders (first matching row in each; the three are reported separately)

**Team.**

| G1 | T1 (b) | T2 | Outcome |
|---|---|---|---|
| fail | – | – | `detector_invalid` |
| pass | fail | – | `team_not_stable` (`team_not_stable_underpowered` under its gate) |
| pass | pass | not positive | `team_stable_no_link` |
| pass | pass | positive | **`team_metric_candidate`**: propose it to the user |

**Shape,** per measure: `supported`, `not_specific` (control passes too), or `not_supported`.

**Individual.**

| T4 (b) | Control (b) | Outcome |
|---|---|---|
| fail | – | `individual_not_stable` (`individual_not_stable_underpowered` under its gate) |
| pass | passes with `r_full` at least the real one | `role_artefact` |
| pass | otherwise | **`individual_candidate`**: propose it to the user; not validated against an outcome |

No per-team or per-player ranking is published without the user's decision.

## 6. Arms (reported, none decides)

Moments allowing 3 detected line players; `behind_margin_m` 0 and 3 m; break window 3 and 8 s; **line keeping**, each defender's mean depth minus the line mean over measured frames, with position removed, under T1's rule.

## 7. Interfaces

`src/bodyshadow/shadow/backline.py`, `scripts/build_backline.py` (tables `backline_moments`, `backline_breaks`), `scripts/backline_eval.py` → `docs/phase7m_results.md`, `outputs/phase7m/results.json`; config section `backline`; tests `tests/shadow/test_backline.py`, `tests/test_backline_eval.py`.

## 8. Deviations

Clarifications only, written after the moments and breaks tables were built and **before any gate, trait test or summary of them was computed**. The build logged each match's count of moments and breaks, so about 25 breaks per match (about 12 per team-match) was seen. The rule was not changed.

- **C1, the situation's product term** is ball depth × |ball y|, both linear. Terms are standardised using the training rows.
- **C2, shots conceded per 100 moments** is 100 × the mean of `shot_10s` over the team-match's moments.
- **C3, the mirrored control** mirrors both the breaks and the exposure, so the expected share stays consistent.
- **C4, T1 and T4's halves** need at least 30 moments per half, 7f's `min_half_opportunities`; seed and the 5th-percentile rule are 7f's.
- **C5, the logistic** is fitted by Newton steps with a ridge of 1e-6, warm-started in the bootstrap, equivalent to 7f's near-unpenalised fit.
- **C6, T3's team dummies** are the defending team's. Moments need all four shape measures, so moments with no detected midfielder drop out.

**Post hoc, written after seeing the results and before running it, deciding nothing:**

- **D1, the 3-detected arm.** The arm that allows 3 detected line players gave team `r_full` +0.83, 5th percentile +0.27 (12 teams), the only team version to pass, among six versions tried. Added: (a) T2 on that arm's LBOE; (b) Spearman, over team-matches, of that LBOE with the share of its moments that have the whole line detected, because camera coverage differs between matches and could produce a false team effect. Any lead is post hoc on the same 20 matches.
