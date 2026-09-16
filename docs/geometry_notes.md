# Geometry notes

Derivations behind `src/bodyshadow/geometry/`: the ray–capsule kernel and the culls (§1–2, phase
3b), then the goal grid, the solid-angle weights and Ω (§3–5, phase 3c).

Conventions: metres, float32, pitch frame from
[02 §5.4](../implementation_plans/02_conventions_and_data_contracts.md) — the defended goal plane
at `x = +L/2`, `z` up. Numerical tolerances (`EPS_LEN = 1e-8 m²`, `EPS_PAR = 1e-6` relative) are
module constants in `raycast.py`, not config: they are properties of float32 arithmetic, not
modelling choices.

## 1. Ray–capsule intersection

A **capsule** is every point within `r` of the bone segment `a → b`. A **ray** is bounded: it runs
from the ball centre `o` to a goal-cell centre, and stops there. Bounded, because a body behind the
ball or behind the goal line occludes nothing.

    ray   P(s) = o + s·d,   ‖d‖ = 1,   s ∈ [0, L]
    bone  Q(t) = a + t·e,   e = b − a,  t ∈ [0, 1]

The ray hits the capsule **iff**

    min_{s,t} ‖P(s) − Q(t)‖² < r²

so the whole kernel is one constrained least-squares problem, in closed form. The hemispherical
caps are not a special case: clamping `t` to `[0, 1]` makes the closest bone point an endpoint, and
"distance to the endpoint < r" *is* the cap test.

### Setup

With `w = o − a`:

    A = d·d = 1      B = d·e       C = e·e
    D = d·w          E = e·w       Δ = A·C − B² = C − B²  ≥ 0

Unconstrained (line-to-line) minimiser:

    s* = (B·E − C·D) / Δ          t* = (E − B·D) / Δ

### Constrained minimiser

Clamp-and-recompute (Ericson, *Real-Time Collision Detection* §5.1.9):

```
if C < EPS_LEN:                      # zero-length bone -> sphere
    t = 0;  s = clamp(-D, 0, L)
else:
    if Δ > EPS_PAR * C:              # not parallel
        s = clamp((B*E - C*D) / Δ, 0, L)
    else:                            # parallel: every s gives the same line distance; pick 0
        s = 0
    t = (B*s + E) / C
    if t < 0:   t = 0;  s = clamp(-D, 0, L)
    elif t > 1: t = 1;  s = clamp(B - D, 0, L)
dist2 = ‖(o + s·d) − (a + t·e)‖²
hit   = dist2 < r²
```

Why this is exact: the objective is convex in `(s, t)` over the rectangle `[0, L] × [0, 1]`. After
clamping `s`, the `t` above is optimal for that `s`; if it leaves `[0, 1]` it is clamped to the
nearer endpoint and `s` is re-optimised against that fixed point. Both steps are exact
minimisations along a coordinate of a convex quadratic over an interval, and the result satisfies
the KKT conditions of the rectangle-constrained problem.

`test_matches_brute_force` checks this against a 400 × 400 grid search refined with L-BFGS-B, in
float64, on random configurations: the closed form is never worse than the search and never better
than the true minimum.

### Case table

![Ray–capsule cases](figures/phase3b_cases.png)

| Case | Handling | Test |
|---|---|---|
| Ray parallel to the bone (`Δ ≈ 0`) | `s = 0`, then `t` and re-clamp — correct because every `s` gives the same line distance | `test_parallel_ray_offset`, `test_parallel_non_overlapping` |
| Zero-length bone (`C ≈ 0`) | sphere: point-to-ray distance from `a` | `test_zero_length_bone_is_sphere` |
| Ray origin inside the capsule | `dist2 < r²` at `s = 0` → hit. The ball is inside a defender's envelope: a tackle or block. 3c flags the defender-frame `ball_inside_body` and, with `geometry.exclude_ball_inside_body`, drops it from aggregates | `test_origin_inside_capsule_hits` |
| Capsule behind the goal line | `s` clamps to `L`, distance large → miss | `test_capsule_behind_goal_misses` |
| Capsule behind the ball | `s` clamps to `0` → miss unless it contains the ball | `test_capsule_behind_ball_misses` |
| Zero-length ray (`L = 0`) | never happens (the ball is never on the goal plane); raises | `test_zero_length_ray_raises` |

### Vectorisation

`B`, `C`, `D`, `E` come from `einsum`, so the only `(R, N, 3)` temporary is the final difference
vector; `ray_hits_capsules` processes rays in chunks of `geometry.ray_chunk` to bound it. Every
branch above is an `np.where` over the whole `(R, N)` array — no Python loop over rays or capsules.
All coordinates are first translated so the ball is at the origin, which keeps float32 magnitudes
small for capsules 50 m away without promoting to float64.

`ray_hits_pairs` runs the same kernel on an explicit list of `(ray, capsule)` index pairs. That is
the production path: after the culls below, almost every pair has been discarded, and nothing of
size `R × N` is ever allocated.

## 2. Culling

### 2.1 Frame level: the goal cone

`cone_cull` keeps a defender only if their bounding sphere (centre `c`, radius `ρ`) intersects the
pyramid with apex at the ball and the goal rectangle as base: `n̂ᵢ·(c − o) ≥ −ρ` for the four side
planes (each `n̂ᵢ` from `(corner_i − o) × (corner_{i+1} − o)`, oriented inward), plus `c` in front
of the ball and not beyond the goal plane. Everything it drops has Ω = 0 exactly, with no ray test.
The test is conservative — it can keep a sphere that turns out to miss, never the reverse
(`test_cone_cull_is_conservative`).

### 2.2 Capsule level: the projected box

Perspective projection from the ball maps the bone segment to a straight segment on the goal plane,
so the cells a capsule can possibly block lie in a box around the two projected endpoints, widened
by an upper bound on how far the envelope can spread:

    α    = asin(r / dist_min)                  angular radius, at the closest point of the bone
    θ    = max angle between the goal normal and either endpoint direction
    A    = h·(tan(θ + α) − tan θ)              tilt-wise half-extent, h = ball-to-plane distance
    B    = h·tan α / cos θ                     cross-wise half-extent
    rad  = √(A² + B²)

`θ` is the maximum over the bone because the angle to a fixed direction is geodesically convex
along a great-circle arc, so it peaks at an endpoint; `A` and `B` both increase with `θ` and with
`α`, so evaluating them at `(θ_max, α_max)` bounds the whole capsule. A capsule containing the
ball, or reaching behind it, or grazing (`θ + α` near 90°) falls back to the whole grid; one
entirely behind the ball gets an empty range. `test_cell_ranges_cover_hits` asserts on random
scenes that every dense hit lies inside the returned range.

### 2.3 What the culls are worth

Measured on 400 real 5 Hz frames of match 1925299 (cleaned pose, 74 × 25 goal grid, 2,316
defender-frames within the streaming radius):

| Stage | Work left |
|---|---|
| Cone cull (frame level) | **11.5 %** of defenders survive (the plan expected 10–40 %) |
| Capsule cull (projected box) | **4.8 %** of the dense `R × N` pair tests remain |

The remaining pair tests are what 3c's benchmark has to push through at ≥ 5,000
defender-frames/second.

## 3. The goal grid and solid-angle weights

The goal mouth is divided into `nx × nz` equal-area cells (74 × 25 by default, ~10 cm), row-major
`(iz, ix)`, so cell `i` of a ray array is `iz·nx + ix`. One ray runs from the ball to each cell
centre.

**Equal area is not equal weight.** A patch `dA` at distance `r` whose normal makes an angle `θ`
with the line of sight subtends

    dΩ = cos θ · dA / r²      →      w_i = cos θ_i · ΔA / r_i²,  with  cos θ_i = |v_i·n| / r_i

so from a wide ball the far-post cells are both farther (`1/r²`) and more oblique (`cos θ`).
Occlusion is `Ω = Σ_i w_i·hit_i / Σ_i w_i`: the share of the goal's **solid angle** the body
blocks, not the share of its area.

`Σ w_i` converges to the exact solid angle of the rectangle,

    F(u, v) = atan( u·v / (h·√(u² + v² + h²)) ),
    Ω_goal  = F(u₂,v₂) − F(u₁,v₂) − F(u₂,v₁) + F(u₁,v₁)

(`h` the perpendicular distance from the ball to the goal plane, `u`, `v` the rectangle's edges
measured from the foot of that perpendicular). At the default grid the sum is within 0.5 % of the
exact value for every tested ball position, and the error at least halves when the grid doubles —
second-order convergence, as the midpoint rule should give (`test_goal.py`).

## 4. What the weighting is worth

Acceptance criterion 4 asks for the bias to be *quantified*, not just asserted. A 0.62 m sphere is
placed halfway between the ball and the centre of one half of the goal mouth, so it covers roughly
that half; `omega_uniform` (cell fraction) is compared with `omega` (solid-angle weighted), with
the ball 16 m out and increasingly wide:

| ball y (m) | angle from the goal axis | near-post body | far-post body |
|---|---|---|---|
| 0 | 0 deg | -0.4 % | -0.4 % |
| 8 | 27 deg | -11.7 % | +15.9 % |
| 15 | 43 deg | -13.7 % | +21.4 % |
| 22 | 54 deg | -12.9 % | +19.3 % |
| 28 | 60 deg | -11.1 % | +16.0 % |

Read as: unweighted occlusion **overstates** a body covering the far post by up to ~21 % and
**understates** one covering the near post by ~12–14 %. From a central ball the two agree to within
half a percent, as they must. This is design decision 3 of the high-level plan, measured.

## 5. Throughput and what the engine says about real matches

Benchmark (`scripts/bench_occlusion.py`, `outputs/logs/bench.jsonl`), timed without I/O on this
laptop (i7-10xxx class, 74 × 25 grid, `ray_chunk` 4096):

| workload | defender-frames/s | cull rate |
|---|---|---|
| realistic (real `pose_clean` frames) | **6,180** | 90.5 % |
| worst case (every defender inside the cone) | 3,184 | 0 % |

The criterion is ≥ 5,000 on the realistic workload; the worst case is reported because it shows how
much of the speed is the cull rather than the kernel. Getting there needed one non-obvious fix:
`np.cross` on 3-vectors spends most of its time in `moveaxis`/`normalize_axis_tuple`, and was a
quarter of a frame's cost — `geometry/vec.py::cross3` is the same arithmetic without it.

The full stage (`scripts/compute_occlusion.py`, both pose matches, 5 Hz) writes **227,561**
defender-frames at ~1,050/s end to end, I/O and Parquet included (at `stream.defender_radius_m`
= 30 m, raised for phase 4a on 16 Sep; at the original 20 m it was 158,463 frames):

| | |
|---|---|
| culled (block nothing, exactly) | 88.8 % |
| body unusable → Ω null, never 0 | 1.9 % |
| ball inside a defender's body | 0.001 % (3 frames — far below the 2 % that would need a rethink) |
| Ω > 0 among usable frames | 6.9 % |
| median Ω where Ω > 0 | 0.093 (p90 0.229, p99 0.583) |
| median projected width | 0.79 m (p95 1.07 m) |

So a defender within 30 m of the ball blocks part of the goal mouth about one moment in fourteen,
and when they do, a tenth of it is typical.
