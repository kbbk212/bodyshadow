# Phase 7e analysis plan (pre-registration) — progress conceded over expected

**Written 23 Oct 2026, before any number of this phase was computed.** Definitions, tests,
thresholds and the decision rule are fixed here. Later changes go to section 8, **Deviations**,
with both results reported.

**Why.** The project's core is a metric of **defender performance**. Phases 4–7c found body
measures that are stable habits (Phase 7) or geometric facts (7b). None of them was tied to what an
individual defender concedes. Phase 7c built, as a by-product, the outcome-side quantity: for every
engagement, how far the ball carrier got in the next 5 s **beyond what the situation predicts**. This
phase asks the one question that decides whether a defender performance metric exists in this data:

> *Is a defender's progress conceded over expected (PCOE) a stable property of the defender, across
> matches, once position and the team's match are removed?*

The metric does not use the body. It is the performance test the body measures were meant to feed.

**What was seen before this plan.** Phase 7c's results (`docs/phase7c_results.md`):
- the residual model;
- the per-player-match mean residuals in `outputs/phase7c/h2_rows.parquet` (used there as H2's
  outcome, correlated with the facing habit only);
- the progress distribution by subtype.

The across-match stability of the residual, its spread across players and its relation to position
or team have **not** been computed or looked at.

---

## 1. Definitions

- **Units:** Phase 7c's primary analysis rows: engagements of subtype pressure, pressing,
  counter_press or recovery_press, kept, with every covariate (12,870 over 20 matches).
- **Expected progress:** Phase 7c's H1 model without facing (OLS on the fixed covariate list, match
  fixed effects; `shadow.payoff.residuals`). A unit's residual `e` = progress − expected, in metres.
  Positive means the defender conceded more than the situation predicts (worse).
- **Per `(match, player)`:**
  - `PCOE` = mean `e` over the player's units in that match;
  - weight = number of units;
  - qualifies with ≥ `engage.min_units` = 10 units (Phase 7c's rule).
- **Variants:**
  - **(a) raw**;
  - **(b) position removed:** `PCOE` minus the unit-weighted mean of its position group over
    qualifying player-matches;
  - **(c) position and team-match removed:** `PCOE` minus the mean residual of all units of the
    player's team in that match (the player's own included), then centred on the position group as
    in (b).

  (c) separates the individual from the team's shape in that game. A player stays in one team, so
  without (c) a team effect would look like a player trait.

## 2. Primary test (T1: trait)

- **Method:** Phase 7's across-match split-half (`metrics.reliability.reliability`).
  - Players with ≥ 2 qualifying matches.
  - Matches in chronological order, odd vs even. Each half is the unit-weighted mean; each half
    needs ≥ 10 units.
  - `r_half` = Pearson, `r_full` = Spearman-Brown.
  - 95 % CI by bootstrap over players (2,000).
  - Mean `r_full` over 200 random halvings, and the Spearman-Brown prophecy.
- **T1 passes on a variant** when its `r_full` CI lower bound is above 0.

## 3. Decision ladder

| (b) position removed | (c) + team-match removed | Verdict | What it means |
|---|---|---|---|
| pass | pass | **individual performance candidate** | Propose to the user: PCOE as the project's defender metric. Ask before any README or plan change |
| pass | fail | team-or-player | Stable, but not separable from the team's game; not an individual metric |
| fail | – | **not stable** | No individual defender performance metric from engagements at this data scale. Reported as the answer to the core question |

## 4. Descriptive (reported, never deciding)

- **Player-level spread:** ICC with players nested in teams (`metrics.icc.icc_mixed`) on (a); team
  bootstrap (200).
- **Position groups:** Kruskal-Wallis ε² of (a).
- **Overlap with the body habits:** Spearman, across players (mean over qualifying matches), of (b)
  with the position-removed F, W and S habits (Phase 7 estimator, 7c cache).
- **Team level** (40 team-matches): team PCOE (mean `e` over the team's units) vs shots conceded
  per 90, Spearman with a team bootstrap.
- **Face validity:** the 10 most and least favourable players on (c), with bootstrap CIs over their
  matches. These are shown as a check on spread, not as a ranking.

## 5. Arms (reported, none decides)

| Arm | Change |
|---|---|
| Horizon | outcome `progress_3s_m` and `progress_8s_m`, with residuals re-fitted |
| Binary | outcome `progress_m ≥ 10 m`, linear-probability residuals |
| Subtype `other` | `other` included |
| Lost within 3 s over expected | `lost_3s` as the outcome; sign reversed (higher is better for the defender) |
| Threshold | `min_units` 5 and 20 |

Each arm reports T1 on (b) and (c).

## 6. What is not tested

- Whether PCOE is caused by the defender. It is an outcome over expected, like "goals conceded over
  expected", and shares that metric's limits: team-mates and the expected model's blind spots.
- Engagements that the provider did not record.

## 7. Interfaces

`scripts/pcoe_eval.py` (reads `engagements`, reuses `shadow.payoff`, `metrics.reliability`,
`metrics.icc`, the 7c habit cache) → `docs/phase7e_results.md`, `outputs/phase7e/results.json`.
Config: the `pcoe` mapping inside the `engage` section (`min_units_arms`, `min_half_units`,
`halvings`, `top_n`).

## 8. Deviations

None yet.
