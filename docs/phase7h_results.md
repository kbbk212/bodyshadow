# Phase 7h results: head scanning

**This measure cannot transfer to 2D tracking, and there is no league-wide metric or player ranking here, whatever the outcome.** Two matches, four teams, no shared player. Pre-registration: `docs/phase7h_analysis_plan.md`.

**Verdict:** **Measurable and stable within a match, with no shown link to interceptions.**

## Measurement gates

| Gate | Result | Bar | Passes |
|---|---|---|---|
| G0a jitter while still (°/frame, median) | 3.02 | ≤ 10 | True |
| G0b nose vs ear method (°, median) | 2.9 | ≤ 20 | True |
| G2 head minus torso angle to the ball (°, mean of moments) | -14.4 [-14.7, -14.1] | below 0 | True |

Median angle to the ball: head 15°, torso 29°. Jitter p90 9.6°/frame (189,893 still frames of 3,008,863); agreement p90 7.7°.
Head joints available on 99.7% of joint-bearing frames; median provider error (p90, mm): [{'nose': 73.0, 'lEar': 68.0, 'rEar': 67.0}, {'nose': 73.0, 'lEar': 68.0, 'rEar': 67.0}].
By where the head points: toward +y jitter 3.12, agreement 3.0°; toward −y jitter 2.94, agreement 2.8°.

A passing gate shows the signal is consistent, not that it is accurate. The data has no ground truth for head direction.

## What was counted

8,238 moments, 58 defenders. A defender makes 0.77 scans in the 4 s before a pass (49% of moments have none). Player-match means, p10 / p50 / p90: 0.48 / 0.73 / 1.19 (54 player-matches with at least 20 moments). Head off the ball by over 60°: 6% of the time. Torso swings 0.35; scans in the earlier window 0.83.

| Position | Moments | Scans per 4 s | No scan |
|---|---|---|---|
| Center Forward | 1,367 | 0.74 | 51% |
| Central Defender | 1,078 | 0.67 | 56% |
| Full Back | 999 | 0.75 | 53% |
| Midfield | 2,850 | 0.85 | 43% |
| Wide Attacker | 1,944 | 0.74 | 49% |

## Power (written before T1)

A rate factor per player, SD on the log scale, 54 player-matches. The 0 row is the real data passing or failing, so 1.00 there says only that the flawed split below passes without any added effect: this table cannot show that the test is sensitive (see D1).

| SD | Power |
|---|---|
| 0.00 | 1.00 |
| 0.10 | 1.00 |
| 0.25 | 1.00 |
| 0.50 | 1.00 |

## T1: within-match stability (a ceiling, not a trait)

**Read with D1 below.** Odd and even moments often share the same head turns because their 4 s windows overlap, so this table is inflated.

| Measure | Player-matches | r_full | 95 % CI | Lower bound > 0 |
|---|---|---|---|---|
| Scans, raw | 54 | +0.95 | [+0.91, +0.97] | True |
| **Scans, position removed (decides)** | 54 | +0.95 | [+0.91, +0.97] | True |
| Scans, same moments as torso | 54 | +0.95 | [+0.91, +0.97] | True |
| Torso swings, position removed | 54 | +0.90 | [+0.82, +0.96] | True |
| Off-ball share, position removed | 54 | +0.81 | [+0.71, +0.89] | True |
| Neck only, position removed | 54 | +0.80 | [+0.68, +0.88] | True |
| Swing 30°, position removed | 54 | +0.97 | [+0.94, +0.98] | True |
| Swing 60°, position removed | 54 | +0.86 | [+0.75, +0.92] | True |

## T2: scanning and interceptions

| Exposure | Rows | Interceptions | Odds ratio per SD | 95 % CI | Power at 1.5 | Min detectable |
|---|---|---|---|---|---|---|
| **Scans (decides)** | 3,470 | 26 | 0.76 | [0.46, 1.03] | 0.51 | 1.77 |
| Earlier window (placebo) | 2,796 | 18 | 0.63 | [0.33, 0.91] | 0.35 | 2.07 |
| Off-ball share | 3,470 | 26 | 0.93 | [0.61, 1.21] | 0.61 | 1.66 |

Margin arm: +0.008 s per SD of scans [-0.023, +0.039], 3,470 rows.

The registered exposure points the opposite way to coaching advice (more scanning, fewer interceptions) and its interval includes 1. It rests on 26 interceptions. The earlier-window placebo is further from 1 than the real window, so any pattern here belongs to the situation, not to scanning just before the pass.

## D1, post hoc, deciding nothing: stability without shared frames

Written to the plan's Deviations after seeing T1 and before running this. 5,488 of 8,238 moments remain once windows never overlap. Position removed.

| Split | Player-matches | r_full | 95 % CI | Lower bound > 0 |
|---|---|---|---|---|
| Scans, no shared frames | 52 | +0.78 | [+0.63, +0.88] | True |
| Scans, early vs late | 54 | +0.84 | [+0.73, +0.91] | True |
| Scans, no shared frames, jitter and distance removed | 52 | +0.74 | [+0.58, +0.85] | True |
| Torso, no shared frames | 52 | +0.65 | [+0.30, +0.83] | True |
| Torso, early vs late | 54 | +0.77 | [+0.62, +0.86] | True |

Measurement check, 54 player-matches: Spearman of mean scans with the player's own still-frame head jitter +0.48 (jitter p10 / p90 2.7 / 3.5°/frame), with mean distance to the ball -0.06.

Any lead here is post hoc on two matches, with nothing left to confirm it. Stability inside one match is a ceiling: it cannot show a trait across matches.
