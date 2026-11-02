# Phase 7j analysis plan (pre-registration) — what good defending looks like

**Written 2 Nov 2026, before any Phase 7j code exists.** The behaviour list, directions, outcomes, controls, thresholds and the
decision rule are fixed here. Later changes go to section 9, **Deviations**, with both results reported. **No behaviour is added or
redefined after the first result.** Anything added later is labelled exploratory and cannot be "supported".

**Question.** *Pooled over all defenders in 20 matches, which pre-listed behaviours go with less danger, comparing each defender with
themselves?* The result is a table of behaviours; a player score is only a conditional second stage.

**Associations only:** the data is observational and the wording stays "goes with".

**What was seen before this plan:**
- **With outcomes, so not fresh:** facing at the engagement start −0.53 [−0.66, −0.40] m per +0.1 cos, placebo −0.27 (7c, without player
  effects); close-range body positions on the two pose matches (7k); the presser closing the forward lane +1.10 [−0.32, +2.61] m (7d). Facing
  (E8) and the forward lane (E9) are therefore replications only.
- `goal_side`, `dist_carrier_m`, `closing_speed` and `carrier_speed` were covariates in 7c's models, whose coefficients were never reported or
  looked at.
- **Counts, no outcome relation:** 12,870 primary engagements, 251 engagers; 9,894 off-ball runs, 7,146 lasting ≥ 1.5 s; `targeted` 35 % and
  `received` 27 % of runs; every received run was targeted; defenders are a median 6.6 m from the carrier at an engagement's start (pose matches).
- Phase 7e, 7f, 7k, 7l as reported.

**Changes from the plan file, made here before any data:**
- E3 is measured at arrival, not at `f0` (the defender is still about 6.6 m away at `f0`).
- The danger-gain secondary outcome is dropped: it would depend on Phase 7i, which is not built. Shot within 10 s stays.

---

## 1. Family E: at an engagement

**Units:** Phase 7c's primary rows: kept engagements of subtype pressure, pressing, counter_press or recovery_press, at `f0`, the 5 Hz frame
nearest the event's start. All from tracking. Positions are normalised to the carrier's attack; the defending goal's centre is at +x.

| # | Behaviour | Definition | Type | Predicted effect on progress |
|---|---|---|---|---|
| E1 | Goal side | engager closer to the goal centre than the carrier | binary | lower |
| E2 | Blocking line | cos, at the carrier, between carrier→goal and carrier→engager | continuous | lower |
| E3 | Controlled arrival | **at arrival:** the engager's speed 1 s before arrival minus at arrival | continuous | lower |
| E4 | Early press | time from the linked possession's `frame_start` to `f0`, seconds (**longer = later**) | continuous | higher |
| E5 | Cover behind | another outfield teammate closer to the goal than the engager and within 10 m of them | binary | lower |
| E6 | Double team | ≥ 2 outfield defenders within 5 m of the carrier | binary | lower |
| E7 | Showing outside | engager nearer the pitch's centre line than the carrier (\|y\| smaller) | binary | lower |
| E8 | Facing *(replication)* | `facing_cos` | continuous | lower |
| E9 | Forward lane closed *(replication)* | the presser closes the forward lane, 0.30 m dot (7d) | binary | lower |

**Arrival (E3 only):** the first 5 Hz frame from `f0` to the event's end with the engager within 3 m of the carrier. Units that never arrive are
excluded from E3 and counted. E3's outcomes and covariates are all taken at arrival.

**Primary outcome:** `progress_m`, forward change of the tracked ball over 5 s from the unit's frame (7c's `ball_progress`).
**Secondary:** `lost_3s`; shot within 10 s (linear probability; no decision).

**Covariates at the unit's frame:** `dist_carrier_m`, `goal_side`, carrier x spline (4 df), carrier |y| spline (3 df), `carrier_speed`,
`closing_speed`, `n_def_between`, `defender_speed`, phase of play, subtype.
- A behaviour is never its own control: E1 drops `goal_side`. E2 also drops `goal_side`, as the same idea. E3 drops `closing_speed`, since braking changes it.
- No provider outcome or descriptor enters (`assert_no_provider_fields`).

## 2. Family R: tracking a run

**Units:** `off_ball_run` events with `duration` ≥ 1.5 s, frame `f0` = the 5 Hz frame nearest the start, labelled with the runner's team attacking.
**Responsible defender:** the nearest outfield opponent to the runner at `f0`, detected. Never a keeper. Both players must have positions through the
window; dropped units are counted.

| # | Behaviour | Definition, over the first 1.5 s only | Type | Predicted effect on `targeted` |
|---|---|---|---|---|
| R1 | Staying close | defender-runner distance at 1.5 s minus at `f0` (**larger = losing the runner**) | continuous | higher |
| R2 | Goal side kept | defender closer to the goal than the runner at 1.5 s | binary | lower |
| R3 | Early reaction | seconds until the defender's velocity along the runner's direction (start to 1.5 s) first reaches 1 m/s and holds for 0.3 s; censored at 1.5 s (**longer = later**) | continuous | higher |

**Primary outcome:** `targeted` (linear probability). **Secondary:** `received`; shot within 10 s. `dangerous` is descriptive.
**Covariates at `f0`:** run subtype, runner x spline (4 df), runner |y| spline (3 df), defender-runner distance, defender speed, runner speed, phase of play.
- R2 is measured after `f0`, so goal side at `f0` is added as a covariate for R2.
- **Leak check first (O10 rule):** the run fields are cross-tabbed against each other and against run duration, and recorded in
  `00_data_source.md`. They are outcomes only.

## 3. Model

One linear model per behaviour: outcome on the behaviour (per SD if continuous; yes vs no if binary) plus the covariates, **player fixed effects and match
fixed effects**, so each defender is compared with themselves.

- **Estimation:** covariates and fixed effects are partialled out of the outcome and the behaviour once (Frisch-Waugh). The coefficient and its bootstrap
  use the residuals, because a full refit per replicate does not fit in memory at about 300 parameters. A test compares this with full refits.
- **Interval:** possession-cluster bootstrap stratified by match, 2,000 draws. p = 2 × the smaller tail share.
- **Holm** on the primary outcome, within each family: E1–E7 (k = 7), R1–R3 (k = 3). E8 and E9 are outside the count.

## 4. Power first (written to the results before any test)

For each behaviour: `y* = fitted − b·z + residual·s`, with `s` a Rademacher sign per possession, 200 replicates, 1,000 draws. Planted `b` in {0, 0.25, 0.5, 1} m (family E) and {0, 1, 2,
4} percentage points (family R), per SD or yes vs no. Detected: two-sided p < 0.05 / k. **Gate:** power < 0.5 at 0.5 m (E) or 2 points (R) means a behaviour not supported is called **underpowered**.

## 5. Stage 1: a behaviour is **supported** only if all of these hold

1. its direction is the predicted one;
2. its Holm-adjusted p < 0.05;
3. it has the same sign in both pre-fixed halves of the matches (balanced by team; seed 43);
4. **negative-control outcome:** ball progress in the 2 s **before** the unit's frame has a 95 % CI including 0;
5. **placebo**, E3 and E8 only: the same behaviour for the nearest detected teammate ≥ 8 m from the carrier, with that teammate's distance added, has a 95 % CI including 0;
6. **dose-response**, continuous behaviours: mean residual by quintile moves in the estimate's direction in at least 3 of 4 steps.

E8 and E9 are reported as **replications** only.

**Other labels:** *situation effect* (meets 1–3, fails a control; not coaching advice); *opposite direction* (a CI excluding 0 and Holm-significant the wrong way); *underpowered* (the gate); *not shown*.

**Reported for every behaviour:** the same-defender effect, the effect **without** player effects, and each behaviour's within-player SD.

## 6. Stage 2: process score (only if ≥ 2 behaviours are supported)

For each supported behaviour and defender-moment: actual minus the leave-one-match-out expected value of that behaviour given the situation (the covariates above, by linear model).
Per (match, player): the sum over supported behaviours of (mean adherence × that behaviour's effect size, with the effect size fitted **excluding that match**). Then Phase 7f's trait test:
one-sided, 5th percentile of the bootstrap `r_full` above 0, on raw, position removed, and position and team-match removed, with matches needed. Other-match score vs 7e's PCOE and 7f's IOE in the
held-out match is descriptive, since both are known to be noise-dominated.

## 7. Decision ladder

| Stage 1 | Stage 2 trait | Outcome |
|---|---|---|
| 0 supported | – | No behaviour clears the controls. Report the table, including situation effects |
| ≥ 1 supported | not run or fails | **A pooled finding:** "these behaviours go with less danger for the same defender". Not a player score |
| ≥ 2 supported | passes position removed, fails team-match | Adherence is stable, not separable from the team's game |
| ≥ 2 supported | passes both | **Process-score candidate:** propose it to the user. Ask before any README or plan change |

No per-player ranking is published without the last row and the user's decision.

## 8. Arms (reported, none decides)

Without player effects; horizon 3 s / 8 s; subtype `other` included; detected carrier only; E5 5 m / 15 m; E6 3 m / 8 m; R window 1.0 s / 2.5 s (runs at least that long); all runs for R1–R3's outcome with no minimum duration beyond the window; without `defender_speed`; by position group (descriptive).

**Interfaces.** `src/bodyshadow/shadow/behaviours.py`, `scripts/build_behaviours.py` (tables `behaviour_units`, `run_units`), `scripts/behaviour_eval.py` → `docs/phase7j_results.md`, `docs/figures/phase7j_*.png`, `outputs/phase7j/results.json`; config section `behaviour`.

## 9. Deviations

**Implementation clarifications (2 Nov, written with the code, before the first run of `behaviour_eval`).** None changes a behaviour, threshold,
test or the decision rule. `build_behaviours` had already run: unit counts, null counts and the run-field cross-tab were seen, no behaviour against
any outcome.

- **C1 – responsible defender.** The nearest outfield opponent at `f0`; if that player is undetected the run is dropped and counted, not passed to the
  next nearest.
- **C2 – E5 / E6 counts.** Only defenders in `surrogate_features` count (in radius, outfield), detected or not. `cover_dist_m` null means no cover (E5 no).
- **C3 – residual bootstrap.** The nuisance fit is held fixed across replicates (§3); a test compares its spread with full refits. The power simulation flips
  the residualised outcome's signs per possession and adds the planted effect in residual space, so its false-positive rate is reported.
- **C4 – two halves.** Matches are shuffled with the seed, then each goes to the half that has seen its two teams least; ties go to the smaller half.
- **C5 – arms.** 1,000 draws each. Arms that need a column absent from a table are skipped for it: E3 has no horizon, `other` or detected-carrier arm. The plan's
  "all runs" arm duplicates the window arms and is not run separately.
- **C6 – run fields.** Over 9,894 runs: `received` is set only when `targeted`; `dangerous` is set on both sides of `targeted` (29 % of those not targeted, 25 % of
  those targeted) and is descriptive; median run length is about the same for targeted (2.2 s) and not targeted (2.1 s), and 75 % vs 71 % last ≥ 1.5 s
  (`00_data_source.md` O14).
- **C7 – stage 2.** Coded only if stage 1 supports ≥ 2 behaviours; §6 fixes its definition now.
