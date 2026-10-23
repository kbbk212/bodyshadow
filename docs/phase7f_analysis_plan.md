# Phase 7f analysis plan (pre-registration) — interceptions over expected

**Written 23 Oct 2026, before any Phase 7f code exists or any number of this phase was computed.**
Definitions, the power procedure, thresholds and the decision rule are fixed here. Later changes go
to section 9, **Deviations**, with both results reported.

**Question.** *Is winning the ball by interception a measurable individual skill? For every opponent
pass a defender could have reached, do some defenders intercept more often than the situation
predicts, consistently across matches, once position and the team's match are removed?*

**What was seen before this plan** (23 Oct, counts only):
- 1,658 open-play `pass_interception` possessions over 20 matches (82.9 per match), 233
  interceptors; per player-match median 3, mean 3.5, max 16.
- `targeted_x/y_reception` is null on 100 % of unsuccessful and offside passes and on 0.1 % of
  successful ones, so it is outcome-conditioned (`00_data_source.md` O13).
- `player_targeted_id` is present on 99.9 % of successful and 98.5 % of unsuccessful passes.
- Phases 7c–7e as reported (7e: progress conceded over expected is not stable).

No margin, expected probability or interception rate per defender has been computed.

**Bar agreed with the user on 23 Oct, before this plan:**
- a **one-sided** test, since the direction is predicted: a good interceptor stays good;
- **"matches needed"** reported beside pass/fail;
- both are fixed here, before any data.

---

## 1. Units

### 1.1 Passes

- **Passes:** every `player_possession` with `end_type == pass` and a known receiver
  (`player_targeted_id`), any outcome except offside. Restarts and `fully_extrapolated` are dropped
  (Phase 4a's `extract_passes`, reused).
- **Release frame:** the frame in `[frame_end − 3, frame_end + 3]` (10 fps tracking) at which the
  tracked ball is nearest the passer's tracked position. This is the last contact; Phase 0 q05
  found the event clock about 2 frames off.
- **Ball speed:** the tracked ball's straight-line displacement over the first 0.3 s after release
  ÷ 0.3 s. Passes with a speed below 3 m/s are dropped and counted (touches, not passes).
- **Intended path:** the segment from the ball at release to the receiver's predicted position.
  - The prediction is the receiver's tracked position at release, extrapolated by their velocity
    (central difference over ±0.2 s) for the ball's travel time.
  - The travel time is path length ÷ ball speed, iterated once.
  - **Never** the provider's reception point (O13).
  - Passes of 5–60 m only (4a bounds).
- **Lofted:** the maximum tracked ball z over the first 60 % of the travel time exceeds
  `passblock.lofted_z_m` (1.0 m). Tracked ball only (O10). Lofted passes are an arm; the primary
  uses ground passes.

### 1.2 Opportunities

- **Defenders:** every outfield player of the defending team, on the pitch and detected at release.
  Positions are normalised to the passing team's attack.
- **Margin** (time-to-reach, the Phase 4a rule extended along the whole path):

  `margin = max over p of [ |p − B| / v_ball − ( reaction_s + max(0, |p − x_def| − reach_m) / v_max ) ]`

  `p` runs over a 0.5 m grid from the release point `B` to the path end. `reaction_s` 0.3 s and
  `v_max` 7 m/s are `passblock`'s declared constants. A positive margin means the defender could get
  to some point of the path before the ball.
- **Reach `reach_m`:** from 3D (step 1.3); the primary is the population value.
- **Opportunity:** a defender with `margin ≥ −1.0 s` on that pass.
- **Intercepted:** the first `player_possession` starting at or after the release (within 5 s) has
  `start_type == pass_interception` and that defender as its player. Keepers are never opportunities.

### 1.3 Reach from 3D (pose matches)

- For every usable defender-frame (Phase 2 rule, 5 Hz `pose_clean`) with the ball within 3 m: the
  maximum horizontal distance from `midHip` to any of the 8 foot joints (ankles, heels, big toes,
  small toes).
- **Player reach** = the 95th percentile over their frames (players with ≥ 20 frames).
- **Population reach** = the median over players. That value is `reach_m`.
- Reported: its spread, and its correlation with `height_est_m` (expected positive).

## 2. Expected interceptions and IOE

- **Expected model:** a logistic regression of `intercepted` on:
  - margin (natural cubic spline, 4 df, quantile knots);
  - pass length and ball speed;
  - the defender's along-path position at their best point;
  - `n_better` (other defenders on that pass with a larger margin);
  - phase of play.

  It is fitted **leave-one-match-out**: a match's expected values come from the other 19. It has no
  player, position or team term, and no match fixed effect (a held-out match has none).
- **IOE** per (match, player) = Σ (intercepted − expected) over the player's opportunities.
  - The analysed value is IOE per 100 opportunities.
  - A player-match qualifies with ≥ `min_opportunities` = 30.
- **Variants** (Phase 7e's definitions, unit weight = opportunities):
  - (a) raw;
  - (b) position removed;
  - (c) team-match mean removed, then position removed.

## 3. Power first (written to the results before T1 is computed)

- **Planted skill:** a player effect `u_p ~ N(0, σ²)` on the log-odds of the fitted expected
  probability. Simulated outcomes are `Bernoulli(sigmoid(logit(expected) + u_p))` on the real
  opportunity structure. Expected stays fixed.
- **Replicates:** 200 per σ in {0, 0.2, 0.4, 0.6}. Each runs T1 (variant b, the rule in §4) with
  500 bootstrap draws.
- **Reported:** power at each σ; the false-positive rate at σ = 0 (expected ≈ 5 %, one-sided);
  the median `r_full`.
- **Gate:** if power < 0.5 at σ = 0.4, T1 is reported as **underpowered**, not as evidence of no
  skill.

## 4. Primary test (T1: trait)

- **Method:** Phase 7e's across-match split-half on IOE per 100 opportunities.
  - Players with ≥ 2 qualifying matches, chronological odd/even halves, each half weighted by
    opportunities.
  - Each half needs ≥ 30 opportunities.
  - `r_full` = Spearman-Brown of the Pearson `r_half`.
- **Interval:** bootstrap over players, 2,000 draws.
- **Rule (one-sided, agreed 23 Oct):** T1 passes on a variant when the **5th percentile** of its
  bootstrap `r_full` is above 0.
- **Also reported:** the two-sided 95 % interval, the mean over 200 random halvings, and **matches
  needed**:
  - the number of matches per player for reliability 0.5 and 0.8, by Spearman-Brown from `r_full`
    and the median matches per player in T1;
  - computed at the point estimate and at the 5th and 95th percentiles;
  - infinite when `r_full ≤ 0`.

## 5. Descriptive (reported, never deciding)

- **Coverage:** the share of the 1,658 interceptions whose interceptor is an opportunity (margin
  ≥ −1 s). A low share means the motion model misses interceptions.
- **Calibration:** expected vs actual interceptions by margin decile, out of match.
- **ICC:** players within teams (`metrics.icc`) on (a).
- **Positions:** Kruskal-Wallis ε² on (a).
- **Overlap:** Spearman, across players, of (b) with the position-removed F, W, S habits (7c
  cache) and with 7e's PCOE (b).
- **Team level:** team IOE per 100 opportunities vs shots conceded per 90 (40 team-matches), with a
  team bootstrap.
- **Face validity:** the 10 highest and lowest on (c), with CIs over their matches. Not a ranking.

## 6. Arms (reported, none decides)

| Arm | Change |
|---|---|
| Reach | 0 m (a point defender), and 0.5 m (`passblock.reach_m`, the old assumption) |
| Reaction | `reaction_s` 0.2 / 0.5 (a pure shift of the margin) |
| Opportunity window | margin ≥ −0.5 s and ≥ −2.0 s |
| Threshold | `min_opportunities` 15 and 60 |
| Lofted passes | included |
| Deflections | a `recovery` possession by the defender within 2 s also counts |
| Expected model | gradient-boosted (`HistGradientBoostingClassifier`, same inputs, LOMO) instead of logistic |
| Short passes | passes ≤ 25 m only (less extrapolation error) |

Each arm reports T1 on (b) and (c) with the same one-sided rule.

## 7. Decision ladder

| (b) position removed | (c) + team-match removed | Outcome |
|---|---|---|
| pass | pass | **Individual performance candidate.** Propose IOE to the user as the project's defender metric, with its "matches needed". Ask before any README or plan change |
| pass | fail | Team-or-player: stable, but not separable from the team's game |
| fail | – | Interceptions over expected are not a measurable individual skill at this data scale (or **underpowered**, per the gate in §3) |

## 8. Interfaces

- **Code:**
  - `src/bodyshadow/shadow/intercept.py`: release, path, margins, labels;
  - `src/bodyshadow/pose/reach.py`: reach samples and effective reach;
  - `scripts/reach_calibration.py` → `outputs/phase7f/reach.json`;
  - `scripts/build_pass_opportunities.py`: table `pass_opportunities`, margins stored for reach
    {population, 0, 0.5} so the arms need no rebuild;
  - `scripts/ioe_eval.py` → `docs/phase7f_results.md`, `outputs/phase7f/results.json`.
- **Config:** an `intercept` mapping in the `engage` section.
- **Reused:** 4a `extract_passes`, 7e `player_matches`, `validate.conceded`, `metrics.icc`.

## 9. Deviations

### D1 — undetected defenders as an extra arm (23 Oct; before any expected value, IOE or T1 was computed)

- **What the build showed:** on the first trial match, 25 of 71 outfield interceptions had no
  opportunity row. A check found the interceptor **undetected at the release frame** in most of
  those cases. Over all 20 matches, 98.6 % of interceptors are detected at the interception frame
  itself. The camera follows the ball, so the defender who will intercept is often just out of
  view when the pass is played.
- **Why it matters:** the pre-registered rule (§1.2: detected at release) removes those
  opportunities and interceptions for a camera reason, not a football one.
- **What changes:** the primary analysis stays exactly as registered (detected defenders only).
  - The table also stores undetected defenders, at the provider's estimated position, with a
    `detected` flag and an `n_better_all` count.
  - **D1 arm:** undetected defenders included (with `n_better_all`), full T1 on (b) and (c) under
    the same one-sided rule. It is reported beside the primary, labelled post hoc, and does not
    change the verdict.
- **What was seen:** only counts of interceptions with and without an opportunity row, and the
  detection share. No expected value, IOE or stability number.

### Implementation clarifications (23 Oct, written with the code, before the first `ioe_eval` run)

- **C1:** the expected model is a logistic regression (scikit-learn, L2 with C = 10⁴, so
  effectively unpenalised) on standardised inputs. The margin spline knots are fitted on each
  training fold.
- **C2:** the power simulation shares one set of player effects across a player's matches. Its
  T1 uses 500 bootstrap draws and no random halvings.
- **C3:** "matches needed" = Spearman-Brown lengthening factor × the median matches per player in
  T1.
- **C4:** the 3D reach is 0.70 m (59 players; p10–p90 0.67–0.74 m; Spearman with estimated height
  0.75). The primary margin uses it.
