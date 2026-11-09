# Phase 7m results: the back line

2D tracking only, all 20 matches. Pre-registration: `docs/phase7m_analysis_plan.md`.

**Team:** **Stability not shown, and the test is underpowered:** this says little either way.

**Individual, inside the line:** **Not a stable property of the defender at this data scale.**

## What was measured

296,689 defending frames (5 Hz); a usable line on 89.4% of them; every line player detected on 33.5%. 18,905 moments (1 Hz, whole line detected), 498 line breaks, 40 team-matches, 13 teams.

**Selection.** Shape can be measured only when the whole line is detected, which favours moments the camera covers.

## G1: is a break dangerous?

Shots follow within 10 s on 36.5% of moments before a break, against 7.3% otherwise. Odds ratio given the situation 5.34 [4.23, 6.72]. Passes: True.

## Power (written before T1 and T4)

Added effect in SDs. The 0 row is the real data passing or failing.

| SD | Team (b) | Individual (b) |
|---|---|---|
| 0.00 | 0.00 | 0.00 |
| 0.25 | 0.03 | 0.10 |
| 0.50 | 0.41 | 0.56 |
| 1.00 | 0.88 | 0.96 |

## T1: is it a team property? (40 team-matches)

| Measure | Units | r_full | 95 % CI | 5th percentile | Passes | Matches for 0.8 |
|---|---|---|---|---|---|---|
| LBOE raw | 12 | +0.56 | [-0.56, +0.86] | -0.18 | False | 9 |
| **LBOE, opponent removed (decides)** | 12 | +0.43 | [-1.72, +0.87] | -1.11 | False | 16 |

## T2: does it go with conceding shots in other matches?

r = -0.10 [-0.41, +0.41], 39 team-matches, 12 teams. Minimum detectable |r| at 80 % power: 0.73. Positive: False.

## T3: does shape change the chance of a break?

Odds ratio per SD, given the situation and the team, 18,846 moments, 1,543 with a break; 98.33 % intervals.

| Measure | Odds ratio | Interval | Outcome |
|---|---|---|---|
| stagger_m | 0.75 | [0.63, 0.90] | not_supported |
| max_gap_m | 0.98 | [0.86, 1.11] | not_supported |
| to_mid_m | 0.91 | [0.80, 1.04] | not_supported |
| height_m | 6.98 | [4.90, 9.95] | reported only |

Negative control: the **attacking** team's own back line at the same moment (17,397 moments).

| Measure | Odds ratio | Interval |
|---|---|---|
| stagger_m | 1.06 | [0.90, 1.25] | |
| max_gap_m | 1.01 | [0.86, 1.18] | |
| to_mid_m | 0.84 | [0.72, 0.98] | |
| height_m | 0.40 | [0.32, 0.50] | |

## T4: inside the line

| Measure | Units | r_full | 95 % CI | 5th percentile | Passes | Matches for 0.8 |
|---|---|---|---|---|---|---|
| Share of breaks, raw | 20 | +0.51 | [-0.67, +0.88] | -0.34 | False | 8 |
| **Share of breaks, position removed (decides)** | 20 | +0.30 | [-0.64, +0.78] | -0.38 | False | 18 |
| Mirrored control, position removed | 19 | +0.04 | [-1.77, +0.74] | -1.26 | False | 185 |

85 defender-matches with at least 100 moments nearest the ball's channel; 3 breaks attributed per defender-match at the median.

## Arms (none decides)

| Measure | Units | r_full | 95 % CI | 5th percentile | Passes | Matches for 0.8 |
|---|---|---|---|---|---|---|
| LBOE opponent removed, 3 detected | 12 | +0.83 | [+0.01, +0.98] | +0.27 | True | 2 |
| Margin 0 m | 12 | +0.64 | [-0.56, +0.92] | -0.21 | False | 7 |
| Margin 3 m | 12 | +0.56 | [-1.26, +0.92] | -0.73 | False | 10 |
| Window 3 s | 12 | +0.57 | [-1.51, +0.89] | -1.02 | False | 9 |
| Window 8 s | 12 | +0.54 | [-1.52, +0.89] | -1.02 | False | 10 |
| Line keeping, position removed | 48 | -0.17 | [-1.57, +0.53] | -1.19 | False | inf |

## D1, post hoc, deciding nothing: the 3-detected arm

Written to the plan's Deviations after seeing the results and before running this. That arm is the only team version of six to pass, on 12 teams, and its interval reaches almost to 0.

Link to shots conceded in other matches: r = -0.15 [-0.42, +0.32], 39 team-matches, 12 teams.

Camera coverage: Spearman of the team-match's LBOE with the share of its moments with the whole line detected -0.03, 40 team-matches (share p10 / p90 61% / 80%).

**Height and stagger are partly built in.** A break is defined against the line's deepest player. At a given ball position, a higher line is closer to being passed, and a staggered line has a deeper last man, so `height_m` and `stagger_m` are tied to the break rule. Neither supports a coaching claim.
