# Phase 7 analysis plan (pre-registration)

**Written before any Phase 7 number was computed (9 Oct 2026),** after the user re-centred the phase
on the project's scope: *does any defender metric survive as a stable property of the player?*
Metrics, samples, thresholds, tests and the decision ladder for the headline are fixed here; later
changes go to section 8, **Deviations**.

What Phases 4-6 left: the body adds measurable geometry (lane width +35 cm over the assumed
constant, width varies threefold); per-defender rankings from the two pose matches are fragile
(pass-lane width ICC 0.017 at 87 passes per defender; xGPpos ranking moves under realistic joint
error); 2D tracking does not recover dV, but it does recover part of body **width** (LOMO R² 0.20,
carried by motion features) and body **facing** (median error 12.9°). So the one candidate for a
league-wide defender metric is a **body habit estimated from movement** — and the test is whether
it is stable for the same defender across matches and whether it tracks the measured body.

---

## 1. Metrics

Per `(match, player)`, over the player's **covered** defender-frames (detected, in camera view, in
radius, defensive phase; `surrogate_pred.usable`), 5 Hz:

| | metric | definition | role |
|---|---|---|---|
| **W** | width habit | mean predicted body width across the ball->goal direction (`width_hat`, m) | **headline candidate** |
| **F** | facing habit | mean predicted cos(body facing vs the defender->ball direction) — how square to the ball the body is | second candidate |
| S | speed | mean tracked speed over the same frames | **yardstick**: a pure movement habit |
| M2 | surrogate xGPpos per 90 | Phase 6b, `league_xgppos_per90` | descriptive only (Phase 6 rule 5: not rankings) |

Per player, across matches: the exposure-weighted mean of the per-match values.

Measured (pose matches, one match per player):

| | metric | definition |
|---|---|---|
| W_meas | measured width habit | mean `occlusion.projected_width_m` over usable 5 Hz rows |
| F_meas | measured facing habit | mean `facing_rel_cos` over the `surrogate_train` rows |
| M1 | measured xGPpos | Phase 5b, per possession (`aggregate.per_possession`) |
| M3 | measured lane-width trait | mean `width_union_m − passblock.fixed_shadow_width_m` over passes faced (Phase 4a, slot defenders with usable bodies) |

## 2. Thresholds (fixed now)

- A `(match, player)` counts when it has ≥ `validation.min_exposure_per_match_s` = 600 s (10 min)
  of covered time. Covered time per player-match: median 11 min, so this keeps about half.
- **`validation.min_minutes_per_half` changes 90 → 10**, and now means *covered* minutes. The 90
  was written before the data existed, for total defensive minutes; covered time is ~11 min per
  match, so 90 would require ~8 matches per player (fewer than 20 players qualify). Decided here,
  before any result.
- Within-match (pose metrics): ≥ `validation.min_exposure_per_half_s` = 300 s usable exposure in
  each half (M1); ≥ 5 passes faced in each half (M3; a pass is one observation, not seconds).

## 3. Tests

1. **Across-match split-half** (W, F, S, M2). Players with ≥ 2 qualifying matches; matches in
   chronological order, half A = odd, half B = even, each half the exposure-weighted mean;
   both halves ≥ 10 covered minutes. `r_half` = Pearson (Spearman alongside), `r_full` =
   Spearman-Brown. 95 % CI by bootstrap over players (2000). Robustness: mean `r_full` over 200
   random halvings of each player's matches. Report n players and matches per player beside
   every number, and the Spearman-Brown prophecy: matches needed for `r_full` = 0.8.
2. **Bridge to the measured body** (W, F). Pose-match players with ≥ 1 qualifying tracking-only
   match. Prediction for those matches comes from the **LOMO model that never saw the player's pose
   match** (trained on the other pose match only). Correlate W (other matches) with W_meas (pose
   match); same for F. Also the **partial correlation controlling for S** (the player's mean speed
   in those matches). Bootstrap over players (2000).
3. **ICC** (W, F, S, M2): MixedLM `y ~ 1`, groups = team, variance component player-within-team,
   on qualifying `(match, player)` rows; `ICC_player`, `ICC_team`; cluster bootstrap over teams
   (200, refit; convergence failures counted). Fallback if MixedLM fails: one-way ANOVA ICC over
   players, reported as the fallback.
4. **Within-match split-half** (M1, M3): odd/even possessions, same statistics; stated as "stable
   within a game", never as a trait.
5. **Position groups** (`players.position_group`): W, F (league) and M1 (pose, small panel);
   Kruskal-Wallis H with ε². Expectation stated in advance: none strong for W/F — they describe
   how a body moves, and every position runs; central defenders should differ from forwards on M1.
6. **Face validity**: top 20 players by W (≥ 2 qualifying matches), with a bootstrap CI over their
   matches; two sentences on plausibility. Labelled as a description of a body habit, not of
   defending quality. No M1/M2 top list (user decision 9 Oct: no per-defender shot-blocking
   ranking is claimed; Phase 6 rule 5).
7. **Team level** (40 team-matches): M2 (team sum per 90) and W (team mean) vs shots and goals
   conceded per 90 of defensive time; Spearman ρ with a bootstrap over teams. Expected sign for M2:
   negative. No causal language; deep-defending teams have both more exposure and more shots
   against.

## 4. Decision ladder for the headline (applied to W, then F)

| (a) across-match `r_full` lower bound > 0 | (b) bridge r lower bound > 0 | (c) bridge partial r (given S) lower bound > 0 | sentence |
|---|---|---|---|
| yes | yes | yes | "a stable, body-linked defender trait that ordinary tracking can measure" |
| yes | yes | no | "a stable trait that tracks the measured body, but not separable from how the defender moves" |
| yes | no | – | "a stable movement-derived trait, not shown to reflect the body" |
| no | – | – | "not shown to be a stable trait at this sample" |

The bridge has ~39 players: its interval will be wide, and a "no" there may be a sample-size "no".
The report says so beside the number. The headline change itself is the user's decision; Phase 7
only supplies the sentence the evidence licenses.

## 5. What is not tested

Whether W or F relates to *defending quality*: nothing in this data scores a defender's outcome
independently (no xG, Phase 4 null). Team level (test 7) is the only outcome contact, at n = 40.

## 6. Interfaces

`metrics/reliability.py` (split-half, Spearman-Brown, prophecy, bootstrap, random halvings, partial
correlation), `metrics/icc.py` (MixedLM + ANOVA fallback), `scripts/validate.py` (everything →
`docs/phase7_validation.md`, `docs/figures/phase7_{reliability,positions,team}.png`,
`outputs/phase7/`).

## 7. Inputs added for this plan

`surrogate_pred` gains `facing_cos_hat` (the Phase 6b facing models, final fit) so F exists.

## 8. Deviations

### D1 — post-hoc: the player or his position? (9 Oct 2026, after the first run)

The first run put both W and F on the top rung of the ladder. It also showed that position group
explains most of both (Kruskal-Wallis ε² 0.57 for W, 0.65 for F; speed 0.14). A player's position
is the same every week, so a habit that only encodes the *role* would pass tests (a)-(c) without
saying anything about the individual — and the ladder controlled for speed, not for position.
That was a gap in this plan. Added, reported beside the pre-registered results and labelled
post-hoc: (i) the across-match split-half on each match value minus its position group's
exposure-weighted mean; (ii) the bridge partialling out speed **and** position-group dummies. The
pre-registered verdicts are printed as they came out; the headline proposal uses both.

### D2 — bridge sample smaller than planned

§4 expected ~39 bridge players; the ≥ 10 covered-minute rule per match (§2) leaves **22**. No
threshold was changed; the intervals are reported as they are.
