# Phase 7g analysis plan (pre-registration) — reaction speed

**Written 2 Nov 2026, before any Phase 7g code exists and before any reaction measure has been computed.** Moments, onset rules, gates, thresholds and the decision rule are fixed
here. Later changes go to section 8, **Deviations**, with both results reported.

**Question.** *How quickly does a defender start moving toward where the ball is going after an opponent's pass? Is that a stable property of the player beyond position and team, and is it more
than a general movement habit? Does it go with winning the ball?*

**What was seen before this plan:** no reaction measure. Known: 7f's interceptions over expected are not stable and were underpowered (power 0.23), 7e's PCOE is not stable, so **T2's outcomes are noise-dominated and a null there says
little**; Phase 7's speed habit is stable (r_full 0.80); tracking detection is about 63 % of player-frames; about 650–800 kept passes per match.

**Changes from the plan file, made here before any data:**
- **New control, the pre-pass placebo (§3).** The same rule on the 1.5 s before the pass. A defender cannot react to a pass not yet played, so if the measure behaves the same there, it is movement, not reaction.
- **Dropped:** the "turnovers as moments" arm.
- Config is a new section `reaction`, so 7c–7f's stage hashes stay unchanged.

---

## 1. Moments

- **Passes:** Phase 7f's kept opponent passes: same filters, release frame (ball nearest the passer), ball speed, and intended path end (the receiver's position extrapolated; never the provider's reception point, O13). Lofted passes included.
- **Defenders:** outfield players of the other team, **detected at every 10 fps frame from release to 1.5 s later**, since an undetected player's position is the provider's estimate and an onset can't be read from it; and within `reaction.max_dist_m` = 20 m of the path end at release.
- Each drop is counted.

## 2. Onset (2D, tracking)

`u` = unit vector from the defender at release to the path end. `along(t) = v(t) · u` from Phase 6a kinematics.

**Latency:** the first time after release at which `along(t) − along(0)` reaches `reaction.dv_mps` = 1.0 m/s and stays there for ≥ `reaction.hold_s` = 0.3 s, linearly interpolated between frames. **Censored** at 1.5 s when never reached; censored moments count as 1.5 s. Lower = faster.

## 3. Pre-pass placebo

The same rule on the 1.5 s **ending at release**: defender detected throughout, `u` toward the same path end from their position 1.5 s earlier. Latency there cannot be a reaction to this pass.

**Reported:** the share of moments with an onset, real vs placebo; T1 on the placebo latency.

## 4. Gates

**G1, reaction exists:** the share with an onset is higher in the real window than in the placebo, with a possession-bootstrap 95 % CI of the difference above 0. If it fails, the measure is reported as "no reaction signal", and T1 and T2 are descriptive.

**G0, validated against the body (pose matches):** 3D onset from the raw 25 fps pose: the first time the hip or shoulder facing (the normal to the joint line, signed by the nose) rotates toward `u` faster than `reaction.yaw_rate_dps` = 90°/s, or the pelvis's acceleration along `u` exceeds `reaction.acc_mps2` = 2 m/s², each held for 0.12 s; both signals smoothed by Savitzky-Golay; censored at 1.5 s.
- Spearman ρ with the 2D latency, and the median difference.
- **G0 passes** at ρ ≥ 0.5 with the bootstrap 95 % lower bound above 0.3.
- **G0 decides wording only:** "validated against the body" or "tracking latency, not validated".

## 5. Tests

### Power first (written to the results before T1)
As 7i: add `u_p ~ N(0, s · SD)` per player to the position-removed values, `s` in {0, 0.25, 0.5, 1}, 200 replicates, T1's rule, 500 draws. **Gate:** power < 0.5 at 0.5 SD means a failing T1 is **underpowered**. The 0 SD row is the real data failing or passing, not a false-positive rate. T2: minimum detectable |r|.

### T1 (trait)
Per (match, player) with ≥ `reaction.min_moments` = 30 moments: median latency. Phase 7f's test on (a) raw, (b) position removed, (c) position and team-match removed: chronological odd vs even matches, players with ≥ 2 qualifying matches, bootstrap over players, 2,000 draws. **Passes on a variant when the 5th percentile of `r_full` is above 0.** Matches needed. The same on the placebo latency.

### T2 (does it go with winning the ball?)
Median latency from the player's **other** qualifying matches vs IOE per 100 opportunities (7f) in the held-out match, both centred on position group, Pearson r, bootstrap over players, 2,000 draws. **T2 positive** when r < 0 and its 95 % CI excludes 0. PCOE (7e) is reported the same way (expected r > 0), and decides nothing.

### Descriptive (never deciding)
- **Moment level:** logistic of `intercepted` on latency and 7f's margin spline. **Mechanically inflated**, since an interceptor must move toward the ball; no claim rests on it.
- ICC; position ε²; Spearman of (b) with the F, W, S habits, 7e, 7f and 7i's value.

## 6. Decision ladder

| G1 | T1 (b) | T1 (c) | Placebo | T2 | Outcome |
|---|---|---|---|---|---|
| fail | any | any | any | any | No reaction signal in tracking |
| pass | fail | – | any | any | Not a stable individual trait at this data scale (or **underpowered**, per the gate) |
| pass | pass | any | passes (b) with r_full ≥ the real one | any | **A movement habit, not a reaction:** it is as stable before the pass as after |
| pass | pass | fail | otherwise | any | Stable, not separable from the team's game |
| pass | pass | pass | otherwise | not positive | **A stable reaction trait with no shown payoff.** Descriptive, like the Phase 7 habits |
| pass | pass | pass | otherwise | positive | **Anticipation candidate.** Propose it to the user; ask before any README or plan change |

No per-player ranking is published without the last row and the user's decision.

## 7. Arms (reported, none decides)

`dv_mps` 0.5 / 1.5; moments within 10 m of the path end; direction toward the ball's actual position 1 s after release; the 3D latency's within-match split-half (pose matches, odd vs even moments).

**Interfaces.** `src/bodyshadow/shadow/reaction.py`, `scripts/build_reactions.py` (table `reactions`), `scripts/reaction_eval.py` → `docs/phase7g_results.md`, `docs/figures/phase7g_*.png`, `outputs/phase7g/results.json`; config section `reaction`.

## 8. Deviations

Clarifications only, written after the latency table was built and **before any gate, trait test or summary of the latencies was computed**:

- **C1, hold inside the window.** The hold has to finish inside the 1.5 s, in the real and the placebo window alike, so the latest possible onset is 1.2 s. Anything later is censored at 1.5 s.
- **C2, G1's rows.** The two shares compare the same moments: those that also have a placebo. Possessions are resampled within each match, as in 7c–7j.
- **C3, G0's bootstrap** is over possessions on the same footing, 2,000 draws. A pose window is usable when every joint has at least 80 % of its frames; gaps are filled linearly. The 3D hold is 3 frames at 25 fps.
- **C4, team-match in (c).** The team-match term is the median latency over all of that team's moments in that match, the median counterpart of 7f's team mean. Position centring is weighted by moments, as in 7e and 7f.
- **C5, T1's half.** A half needs at least 30 moments, 7f's `min_half_opportunities`; bootstrap seed and the 5th-percentile rule are 7f's.
- **C6, T2's other matches.** The median is over the player's pooled moments from their other qualifying matches. IOE and PCOE are the raw per-match values from 7f and 7e (variant a), then centred on position group with the latency.
- **C7, the moment-level logistic** uses 7f's primary rows (detected, not lofted, inside the margin window) and its restricted cubic spline, on the moments that join to them. It is a point estimate only.

**Post hoc, written after seeing T1 and before running it:**

- **D1, the cap.** 93.1 % of player-matches have a median latency at the 1.5 s cap, because most moments have no onset. The pre-registered median therefore hardly varies, and the power simulation, which shifts the final values, never meets the cap, so its 1.00 overstates the test. The ladder's result is reported unchanged. Added, deciding nothing: T1, placebo and T2 on the **mean** of the capped latency; the same on moments within 10 m of the path end, including the median, because that arm's placebo was not in the plan; G1 on those moments; and a power simulation in which the player effect (SD 0.1 s and 0.25 s) moves each moment's latency before the cap. Any lead from D1 is post hoc on the same 20 matches, with no held-out data left to confirm it.
- **D1, addition, after seeing its first power table.** Moving every moment gave power 1.00, because it also pulls moments with no onset under the cap, which hands the median a variation a real difference in reaction speed would not produce. Added the same simulation moving only the moments with an onset. Both are reported.
