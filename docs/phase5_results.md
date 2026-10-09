# Phase 5 — shot occlusion: results

Generated from `outputs/phase5/` (`xgppos_per90.parquet`, `sensitivity.{parquet,json}`,
`shots.parquet`) on 9 Oct 2026, with the canonical body standing at the measured pelvis (user
decision, below). Every number is in **modelled-threat-seconds per 90** (xGPpos) or in shares of the
goal (Ω) — never goals. Assumptions: [assumptions.md](assumptions.md). Figures:
[phase5_components.png](figures/phase5_components.png),
[phase5_tornado.png](figures/phase5_tornado.png).

## The stability result, in one paragraph

The xGPpos ranking of the 36 defenders with at least 2 minutes of usable shooting-zone exposure is
**steady under the value function and fragile under the body measurement.** Across 50 joint draws
of the aim prior, location term and keeper, the median Spearman ρ with the default ranking is
0.97 (worst plausible, p5: 0.91) and the median top-10 overlap 9/10, never below 7/10; six
defenders stay top-10 in every draw. But moving every joint by its own provider-stated error
(5 draws) drops ρ to 0.55–0.84 (top-10 overlap 4–7/10); shooting from the ground instead of the
measured ball height drops it to 0.50, facing the canonical body out of the goal to 0.62, and
standing it at the tracked point instead of the pelvis to 0.68. The reason is concentration:
**0.27 % of defender-frames — almost all with the defender within about 2 m of the ball — carry the
ranking.** Without the frames where |ΔV| > 0.01, ρ with the default ranking is 0.33, and for 8 of
the default top 10 the single largest frame is at least 62 % of their season total. So xGPpos as
specified ranks a handful of close-range moments per defender, not a repeatable defender trait, and
on two matches it is not separable from the precision of the pose data.

## Coverage

| | |
|---|---|
| Defenders with a row (outfield, seen by the pose stream) | 58 |
| Ranked (≥ 120 s usable shooting-zone exposure) | 36 |
| Shooting-zone frames (ball ≤ 35 m from goal, in front of the line), 5 Hz | 6,857 |
| Usable defender-frames in them | 54,255 |
| … culled (neither body can block the goal) | 84.6 % |
| … contact (ball inside a body) | 1 |
| Keeper found | 100 % of frames |
| Median covered share (usable ÷ in-radius defensive time), ranked | 0.81 |
| Median usable shooting-zone exposure, ranked defenders | 232 s |

## The values

- **Mostly near zero and slightly negative.** Median xGPpos per 90 among ranked defenders
  −0.004 (range −0.032 to +0.038); 12 of 36 are positive. Measured bodies on average block a
  little *less* aimed-at goal than the upright canonical body facing the ball (median ΔΩ_q per 90
  −0.12 aim-weighted goal-share-seconds). Of non-culled defender-frames, 45 % have ΔV > 0 and
  51 % ΔV < 0.
- **Size vs posture.** The split exists for every row (`xgppos_size_per90`, `_posture_per90`);
  at these magnitudes and this concentration it is descriptive only.
- **The 51 real shots** (`shots.parquet`): all fall on a shooting-zone frame with usable bodies;
  median base 0.10, and the bodies and keeper together remove a median 21 % of it; 1.5 defenders
  on average are in the goal cone at the release. Descriptive only — no model.

## Sensitivity (one at a time; ρ against the default ranking)

| Axis | Setting | ρ | Top-10 overlap | Median rank change |
|---|---|---|---|---|
| Ball height | ground | 0.50 | 6/10 | 3 |
| Joint jitter (provider p90 error) | 5 draws | 0.55 – 0.84 | 4 – 7/10 | 3 – 4 |
| Canonical facing | goal-line normal | 0.62 | 6/10 | 3.5 |
| Canonical anchor | tracked point | 0.68 | 7/10 | 3 |
| Torso shape | dual | 0.82 | 7/10 | 4 |
| Location distance slope | −0.14 / −0.06 | 0.89 / 0.95 | 8 / 9 | 2 / 2 |
| Ground anchoring | none | 0.93 | 9/10 | 2 |
| Capsule radii | ×0.85 / ×1.15 | 0.98 / 0.97 | 9 / 9 | 1 / 1 |
| Aim prior (post weight, spread, low bias) | low / high | 0.98 – 0.99 | 9/10 | 1 |
| Location angle slope | 1.0 / 3.0 | 0.99 / 0.99 | 10 / 9 | 1 / 1 |
| Keeper (peak, reach) | low / high | 0.99 – 1.00 | 9 – 10 | 0 – 0.5 |

## Decisions (user, 9 Oct 2026)

1. **Canonical anchor → measured pelvis.** The tracked point sits a median 8 cm (p90 15 cm) from
   the measured pelvis, and within 2 m of the ball that offset alone moved ΔV. With the pelvis,
   ΔV is about posture. The tracked point is now the sweep alternative (ρ 0.68).
2. **Close-range frames → kept and reported.** No cap or exclusion; the concentration is stated
   (above) and recomputed by `scripts/sensitivity.py` (`close_range_dv` in `configs/value.yaml`).
3. **Keeper term → left as is.** A central keeper 1 m off the line lowers V by only ~12 %; it
   changes levels, not the order of defenders (ρ ≥ 0.99).
4. **Claim → geometry only.** "How much of the goal that body takes away" is claimed as a measured
   geometric quantity; a per-defender shot-blocking ranking is not claimed from two matches. Phase
   6's replication on 20 matches is its test. Recorded under the claim in the high-level plan.
