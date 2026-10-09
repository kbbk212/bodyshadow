# Assumptions behind the shot-occlusion numbers

Every number Phase 5 reports rests on the assumptions below. Each one lives in a config file (the
**key** column) and none is estimated from SkillCorner shots — a trained xG model is a non-goal.
The 5b sensitivity analysis varies the ones marked **axis** and reports how much the defender
ranking moves (`docs/phase5_results.md`).

## The shot-value function

```
V(ball, bodies, keeper) = base(ball) · Σ_i q_i · (1 − h_i) · (1 − s_i)
```

`i` runs over the goal-mouth cells (74 × 25, about 10 cm); `h_i = 1` when any outfield defender's
capsules block the ray from the ball to cell `i`; `q` is the aim prior (sums to 1); `s_i` is the
keeper's coverage; `base` is the location term. Read it as: *how likely a shot from here is to
score if the shooter aims per the prior and anything meeting a blocked ray or the keeper's reach is
stopped.* The geometric quantity reported beside every `V` is the aim-weighted occluded solid angle
`Ω_q = Σ_i q_i h_i`.

| Assumption | Value | Key | Why | Sweep |
|---|---|---|---|---|
| Form of `V` | product above | `value.v_form: logistic_angle` | transparent, monotone in blocking, `V = base` with no bodies and no keeper | — |
| `base` intercept `a` | −1.2 | `value.v_params.a` | with the two below: ≈ 0.27 at the penalty spot, ≈ 0.02 at 30 m central | — |
| `base` angle slope `b_angle` | 2.0 per rad of opening angle | `value.v_params.b_angle` | wider opening, better chance | axis 1.0 / 3.0 |
| `base` distance slope `c_dist` | −0.10 per m | `value.v_params.c_dist` | farther, worse chance | axis −0.14 / −0.06 |
| Shot range | 35 m from the goal centre; 0 behind the goal line | `value.max_shot_distance_m` | beyond it `base` is negligible; those frames are skipped | — |

## Aim prior (where the shooter aims)

`m(y, z)` = post mixture across × low mixture up (truncated normals on the goal rectangle), times
each cell's solid angle: shooters aim in *direction* space, so `q_i ∝ m_i · w_i`. With
`post_weight = low_bias = 0` it is uniform over directions.

| Assumption | Value | Key | Why | Sweep |
|---|---|---|---|---|
| Share of aim at the posts | 0.7 | `geometry.aim_prior.post_weight` | shooters aim away from the keeper, toward the corners | axis 0.5 – 0.9 |
| Post-aim point inside the post | 0.5 m | `geometry.aim_prior.inset_m` | aim is inside the frame, not at the woodwork | — |
| Spread across | 0.9 m | `geometry.aim_prior.sigma_y_m` | placement error of a struck shot | axis 0.6 / 1.2 |
| Share of aim kept low | 0.3 | `geometry.aim_prior.low_bias` | low shots are the coached default | axis 0.0 / 0.6 |
| Low-aim height | 0.3 m | `geometry.aim_prior.z_low_m` | just off the ground | — |
| Spread up | 0.7 m | `geometry.aim_prior.sigma_z_m` | | — |

## Keeper

The keeper is a **point** from tracking, never a pose body (keepers dive; the counterfactual is
about outfield defenders). The reach point `(x, y, reach_height)` is projected onto the goal from
the ball; coverage is a Gaussian around that point whose width is the keeper's reach magnified by
the projection (a keeper off the line covers more of the goal).

| Assumption | Value | Key | Why | Sweep |
|---|---|---|---|---|
| Peak coverage | 0.8 | `value.keeper.s_max` | a shot straight at the keeper is usually, not always, stopped | axis 0.6 / 0.9 |
| Physical reach (1 s.d.) | 1.0 m | `value.keeper.sigma_k0_m` | standing reach before a dive | axis 0.7 / 1.3 |
| Reach height | 1.0 m | `value.keeper.reach_height_m` | the keeper's centre of reach, not the feet | — |
| No keeper found / keeper behind the ball | coverage 0, frame flagged | — | an empty net covers nothing | — |

**Known weakness, to discuss:** with these defaults a central keeper 1 m off the line lowers `V`
from a penalty-spot ball by only ≈ 12 %, because the aim prior puts most of its mass near the
posts and a 1 m reach barely gets there. That makes the keeper term mild. It affects every defender
the same way, so it changes the level of `ΔV` more than the ranking — the sensitivity axes test it.

## Canonical body (the counterfactual)

"Same position, canonical body": the defender's tracked ground position, an upright, arms-down,
feet-apart body, built from the provider's joint names and passed through the same capsule builder
as a measured body.

| Assumption | Value | Key | Why | Sweep |
|---|---|---|---|---|
| Height | 1.80 m (fixed); size-matched = the Phase 2 pose height | `anthropometry.canonical_stance.height_m` | the fixed body matches the fixed disc of point-player models; size-matched splits size from posture | size vs posture split |
| Joint heights | heel 0.02, ankle 0.04, knee 0.28, hip 0.53, shoulder 0.82, neck 0.87, ears and nose 0.93 of height | `…canonical_stance.fractions` | standard adult proportions | — |
| Widths | shoulders 0.40, hips 0.25, stance 0.30 m (scale with height) | `…shoulder_width_m`, `hip_width_m`, `stance_width_m` | | — |
| Arms | elbows 0.30 m, wrists 0.55 m below the shoulder, 0.05 m outboard | `…elbow_drop_m`, `wrist_drop_m`, `arm_outboard_m` | arms hanging by the sides | — |
| Feet | heel 0.05 m behind the ankle, 0.20 m long, toes along the facing | `…heel_behind_ankle_m`, `foot_length_m` | | — |
| Head | nose 0.10 m ahead, ears 0.075 m either side | `…nose_forward_m`, `ear_half_width_m` | gives a head-capsule top at ≈ the body height | — |
| Facing | toward the ball, horizontally | `anthropometry.canonical_stance.facing` | what a point-player model implicitly assumes | axis `ball` / `goal_line_normal` |
| Where it stands | the measured pelvis (`midHip`, horizontal) | `anthropometry.canonical_stance.anchor` | user decision 9 Oct: the tracked point sits a median 8 cm (p90 15 cm) from the pelvis, and within 2 m of the ball that offset alone moves ΔV — the pelvis keeps ΔV about posture | axis `pelvis` / `tracked` |

## Geometry and pose (shared with Phases 2–3)

| Assumption | Value | Key | Why | Sweep |
|---|---|---|---|---|
| Capsule radii | torso 0.14, head 0.10, upper arm 0.045, forearm 0.04, thigh 0.075, shank 0.055, foot 0.045 m; scaled by pose height, clipped to 0.85–1.15 | `anthropometry.segments`, `scale_radii_by_height`, `radius_scale_clip` | round-number adult half-widths, not fitted | axis multiplier 0.85 / 1.15 (`radius_multiplier`) |
| Torso shape | one neck→hip capsule | `anthropometry.torso_mode: single` | | axis `dual` (two hip→shoulder capsules) |
| Ray origin height | the measured ball `z` | `geometry.ball_z_mode: measured` | the ball has `z` in this data | axis `ground` |
| Ball-height fallback | 0.11 m (a ball on the ground) | `geometry.ball_height_fallback_m` | only for undetected balls with no `z` | — |
| Ball inside a body | that defender's geometry is null for the frame, not zero | `geometry.exclude_ball_inside_body: true` | a tackle or a block is not occlusion | — |
| Ground anchoring | rolling 1.0 s window; lowest foot joint at 0.03 m; offsets above 0.30 m make the frame unusable | `pose.ground_anchor`, `ground_window_s`, `ground_joint_height_m`, `ground_max_abs_offset_m` | the provider's ground level drifts up to 10 cm (Phase 0) | axis `none` |
| Joint-error threshold | joints with provider error above 25 cm are dropped | `pose.max_joint_err_cm` | keeps 99 % of joint-bearing player-frames (Phase 0) | axis `joint_jitter: p90` (every joint moved by its own stated error) |

## The counterfactual and per-90 xGPpos

Per shooting-zone frame and usable defender `d`: `ΔV_d = V_cf,d − V_meas`, where `V_cf,d` is the
scene with only `d` replaced by the canonical body. It is a **marginal** contribution given the
teammates (a cell a teammate already blocks is blocked in both scenes). Defenders without usable
pose are in the scene as canonical bodies at their tracked position; the keeper is a point.

```
xGPpos_per90(d) = [ Σ_frames ΔV_d · Δt / usable_defensive_s_d ] · defensive_s_per90_d
```

| Assumption | Value | Key | Why |
|---|---|---|---|
| Frame step `Δt` | 0.2 s | `stream.subsample_hz: 5` | the pose-cleaning rate |
| Exposure | every in-radius defensive frame with usable pose, shooting zone or not, culled or not | `stream.defender_radius_m: 30` | out of the goal cone is exposure that contributes 0 |
| Per-90 scaling | the team's defensive seconds per 90 of the defender's on-pitch minutes | `value.per90_minutes_basis` | a standard 90 minutes of defending |
| Ranking gate | ≥ 120 s of usable shooting-zone exposure | `value.min_rank_exposure_s` | phase00 §6.3 (decided 15 Sep) |
| Contact frames | ΔV null; out of the sum, kept in the exposure | `geometry.exclude_ball_inside_body` | 1 frame in the two matches |
| Units | modelled-threat-seconds per 90 — not goals | — | design decision 4 |
