# Phase 7h analysis plan (pre-registration) — head scanning

**Written 9 Nov 2026, before any Phase 7h code exists and before any head angle has been computed.** Moments, the scan rule, gates, thresholds and the decision rule are fixed here. Later changes go to section 8, **Deviations**, with both results reported.

**Neither result can transfer to 2D tracking:** ordinary tracking has one point per player and no head. The pose data covers 2 matches, four different teams and no shared player, so stability can only be tested **within a match**. **This phase cannot produce a league-wide defender metric or a per-player ranking, whatever the outcome.** The most it can claim is descriptive.

**Question.** *Can head scanning be measured from the 3D pose data? If so, does a defender's scanning rate hold steady within a match, beyond position and general body movement? Does scanning before an opponent's pass go with intercepting it?*

**What was seen before this plan:** no head angle and no scan count. Known: pose joint error is about 11 cm (median of `p90_mae_cm`), ears are about 15 cm apart, and the provider's pose is already smooth (Phase 2); 7f's interceptions are rare (about 0.7 counted per player-match), so **the link to interceptions is likely underpowered**; 7g's median was blinded by its 1.5 s cap, so this plan uses means and a power simulation that respects the floor at zero scans. The U.S. Soccer "visual exploratory behaviour" code named in the cup's resources was read for definitions: it has no scan rule and uses a 120° field of view.

**Changes from the plan file (`phase07h_feet_and_scanning.md`), made here before any data:**
- **Head only.** The foot-stance half was replaced by Phase 7k (2 Nov).
- **New gate G2, a positive control (§3).** The plan's two gates test internal consistency only, and both head yaws use the same three joints. G2 asks whether the head points at the ball more than the torso does.
- **New controls:** an earlier-window placebo for the interception link, and the same swing rule on the torso for stability, so that a general movement habit is not read as scanning (7g's lesson).
- **Config** is a new section `scanning`, not `engage.body_detail`, so 7c–7f's stage hashes stay unchanged.
- **Names:** `pose/head.py`, `scripts/build_head_scans.py`, table `head_scans`, `scripts/head_scan_eval.py`.

---

## 1. Moments

- **Passes:** Phase 7f's kept opponent passes (same filters and release frame).
- **Defenders:** outfield players of the other team, on the pitch at release (`io.stream.on_pitch`), with pose-file position within `scanning.max_dist_ball_m` = 30 m of the ball at release.
- **Data:** the raw 25 fps `pose` table (5 Hz `pose_clean` is too slow for head turns), with no smoothing. A joint with `p90_err_mm` above `pose.max_joint_err_cm` counts as missing. Missing joints never become zero.
- **Window:** the `scanning.window_s` = 4 s ending at release (pose frame = 2.5 × tracking frame). A moment needs at least `scanning.min_pose_share` = 80 % of window frames with a valid head yaw and ball bearing, otherwise it is dropped and counted. Each drop is counted.

## 2. Measures

- **Head yaw (primary):** horizontal direction from the ear midpoint to the nose (`yaw_nose`). **Second method:** the normal to the ear-to-ear line, signed by the nose (`yaw_ears`). **Torso yaw:** the normal to the shoulder line, signed by the nose minus the neck.
- **Angle to the ball:** `x(t) = |wrap(yaw(t) − bearing(t))|`, in degrees, with `bearing` from the ear midpoint to the ball's pose-file position.
- **Scan (swing):** a local maximum `p` of `x` such that, with `s` the last earlier frame where `x ≤ x(p) − 45°` and `e` the first later frame where `x ≤ x(p) − 45°`: both exist, every frame from `s` to `e` is valid, no frame between them exceeds `x(p)` (ties take the first), and `e − s ≤ 1.5 s`. Parameters `scan_min_swing_deg` = 45, `scan_max_return_s` = 1.5. Swings do not overlap (the search resumes at `e`). The whole swing must lie inside the window.
- **`scans`:** the count of swings in the window.

## 3. Gates (all three must pass; a failure ends the phase as "not measurable at this pose accuracy")

Over on-pitch outfield player-frames with a valid nose and both ears, both matches; "still" means pose-file speed below 0.5 m/s, from the displacement over 5 frames.

- **G0a, jitter:** median |Δ`yaw_nose`| between consecutive frames while still is at most 10°/frame.
- **G0b, agreement:** median |`yaw_nose` − `yaw_ears`| is at most 20°.
- **G2, positive control (new):** per moment, `d` = median head angle to the ball minus median torso angle to the ball, over the window. The mean of `d` must be below 0, with its possession-bootstrap 95 % CI entirely below 0. A head that does not track the ball better than the chest does is not measuring gaze.

**Reported, not deciding:** the share of joint-bearing frames with all three head joints; head-joint `p90_err_mm`; jitter and agreement when the head points toward +y and toward −y (the camera's side is not in the data, so both are shown; a large gap suggests accuracy depends on facing the camera).

**A passing gate shows consistency, not accuracy.** There is no ground truth for head direction in this data.

## 4. Tests

**Descriptive:** scans per moment by position; share of moments with 0 scans; distribution of player-match means.

### Power first (written to the results before T1)
Each player gets a rate factor `exp(u_p)`, `u_p ~ N(0, s)`, `s` in {0, 0.1, 0.25, 0.5}. At moment level, factor below 1 thins counts binomially; above 1 adds Poisson counts at the player's own excess rate, so the floor at zero is respected. 200 replicates, T1's rule, 500 draws. **Gate:** power below 0.5 at `s` = 0.25 means a failing T1 is **underpowered**. The `s` = 0 row is the real data passing or failing, not a false-positive rate.

### T1 (within-match stability)
Per (match, player) with at least `min_units_half` = 10 moments in each half: chronological odd vs even moments, mean `scans` per half. (a) raw; (b) position group removed from each half. `r_full` by Spearman-Brown, bootstrap over player-matches, 2,000 draws. **Passes when the 95 % lower bound of (b) is above 0.** This is a ceiling, not a trait: nothing here can show stability across matches.

**Torso control:** the same on `torso_swings` (the swing rule on the torso's angle to the ball), same moments.

### T2 (does scanning go with intercepting?)
Moments joined to 7f's primary rows (`ioe_eval.select`: detected, ground passes, margin at least −1 s). Logistic of `intercepted` on 7f's margin spline plus standardised `scans`. Possession bootstrap, 2,000 draws. **T2 is positive when the 95 % CI of the odds ratio per SD lies above 1.** **Placebo:** the same with `scans_early`, the count in the 4 s before the main window (−8 to −4 s); scanning long before the pass should not matter as much.

**Power:** from the bootstrap SE, the power at an odds ratio of 1.5 per SD, `Φ(ln 1.5 / SE − 1.96)`, and the minimum detectable odds ratio at 80 %. Power below 0.5 at 1.5 means a failing T2 is **underpowered**.

## 5. Decision ladder (first matching row)

| Gates | T1 (b) | Torso | T2 | Placebo | Outcome |
|---|---|---|---|---|---|
| any fails | – | – | – | – | `not_measurable`: not measurable at this pose accuracy |
| pass | fails | – | any | – | `not_stable` (`not_stable_underpowered` under its power gate) |
| pass | passes | `r_full` at least the head's | any | – | `movement_habit`: general body movement, not scanning |
| pass | passes | lower | not positive | – | `stable_no_link` (`stable_no_link_underpowered` under its power gate) |
| pass | passes | lower | positive | CI above 1 | `not_specific`: goes with interceptions, not specifically before the pass |
| pass | passes | lower | positive | otherwise | `descriptive_finding`: a candidate Phase 9 figure, offered to the user |

No outcome produces a ranking, and every README or plan change is the user's decision.

## 6. Arms (reported, none decides)

- **Off-ball share:** share of window frames with head angle to the ball above 60° (the U.S. Soccer half-angle). Continuous, so it has no floor at zero. T1 and T2 as above.
- **Neck only:** the swing rule on |head − torso| instead of the angle to the ball.
- **`min_swing`** 30° and 60°.
- **Margin:** OLS of `margin_s` on standardised `scans`, with position and match dummies, possession bootstrap.

## 7. Interfaces

`src/bodyshadow/pose/head.py`, `scripts/build_head_scans.py` (table `head_scans`), `scripts/head_scan_eval.py` → `docs/phase7h_results.md`, `outputs/phase7h/results.json`; config section `scanning`; tests `tests/pose/test_head.py`, `tests/test_head_scan_eval.py`.

## 8. Deviations

Clarifications only, written after the `head_scans` table was built and **before any gate, stability test or summary of the scan counts was computed**:

- **C1, "still".** Pose-file speed is the displacement from 2 frames before to 2 frames after (5 frames, 0.16 s).
- **C2, window length.** The 4 s window has 101 frames, both ends included. The earlier window is the 101 frames ending where the main window starts, under the same 80 % rule; `scans_early` is null otherwise.
- **C3, T1's torso comparison.** The torso's `r_full` is compared with the head's on the same moments, those with a usable torso (at least 80 % of frames). The deciding T1 (b) uses every moment.
- **C4, torso and neck.** The torso's angle to the ball uses the ear midpoint as its origin, so head and torso share one bearing.
- **C5, the funnel's `not_on_pitch`** counts squad players outside their tracking window, so about 40 % of defender rows drop there by design.

**Post hoc, written after seeing T1 and before running it, deciding nothing:**

- **D1, overlapping windows.** Registered T1 gave `r_full` +0.95 on scans. That split is flawed: windows are 4 s long and passes come about that often, so odd and even moments often contain the same head turns, which inflates agreement. The plan file said odd/even *possessions*, and this pre-registration narrowed it to moments without noticing. The ladder's result is reported unchanged and is not trustworthy on its own. Added, for scans and torso swings, position removed, at least 10 moments per half, same bootstrap: (a) **no shared frames:** per player, keep moments greedily so windows never overlap, then odd vs even; (b) **early vs late:** each player's moments split in time at the middle; (c) **measurement check:** per player-match, Spearman of mean scans with the player's median still-frame head jitter and mean distance to the ball, then (a) again with jitter and distance also removed from each half (OLS with position dummies). Any lead is post hoc on these two matches, with nothing left to confirm it.
