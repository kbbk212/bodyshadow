# Pitfalls: traps that fool defender metrics

Each of these happened in this project. The study where it bit and what fixed it are given, so you can check your
own metric for the same trap.

## Data

**Provider fields that only exist after the outcome.** Some labels are set only when a pass succeeds: `high_pass`
is filled on 1,447 of 1,523 completed passes and 0 of 313 failed ones, and `targeted_x/y_reception` is null on
every failed pass. Used as features, they leak the result. *Bit in 4b (fixed and rerun); found before use in 7f.*
**Check:** cross-tabulate every provider field against the outcome before using it, and use provider fields as
outcomes only.

**Players who are not on the pitch.** The body-pose file lists the whole squad on every frame, with substitutes at
made-up positions inside the pitch. They distorted pose coverage and the pass sample, and the headline "+35 cm of
lane over the tuned dot" became +6 cm once they were removed (the tuned dot widened; measured widths did not change). *Found in 7b; Phases 2–7 rerun.* **Check:** keep each player only between their first and last frame in
the tracking file.

**Selection by the camera.** Body pose and reliable positions exist only where the broadcast camera looks, so
measured frames favour play near the ball. *Every 3D study; 7m measures the whole back line on 34 % of frames.*
**Check:** report the share kept and compare kept against dropped moments.

## Measurement

**A metric stuck at a bound.** Reaction latency was capped at 1.5 s; 93 % of player medians sat at the cap, so the
median hardly varied and the planned test was nearly blind. *7g.* **Check:** the kit's C0 warns when values pile up
at a minimum or maximum; prefer a mean or a share.

**A power check that cannot see the bound.** The planned simulation added an effect to the final values, which
never meet the cap, and reported power 1.00; moving only the moments with an onset gave 0.04–0.16. *7g.*
**Check:** simulate the effect where it acts, before any cap or floor.

**Overlapping windows.** Moments 4 s long and passes about 4 s apart meant odd and even moments shared the same
head turns, inflating within-match stability from about +0.78 to +0.95. *7h.* **Check:** split whole matches (as
the kit does), or keep only moments whose windows do not overlap.

**A rule that builds the result in.** A line break is defined against the deepest defender, so a higher or more
staggered line changes the chance of a break by construction. *7m.* **Check:** ask whether the measure enters the
definition of the outcome before reading its coefficient.

**Consistent is not accurate.** The head-direction gates showed the signal is steady and that two methods agree,
but nothing in the data says where the head truly points. *7h.* **Check:** say "consistent" unless there is ground
truth.

## Interpretation

**Position masquerading as skill.** The cover shadow was stable across matches (0.83) until position was removed
(0.32, interval through zero). *7b; also 7, 7i.* **Check:** the kit's variant (b) decides, not (a).

**The situation masquerading as the player.** Facing the carrier went with less progress, but just as much for an
uninvolved placebo defender; eight of ten coached behaviours failed their negative control. *7c, 7j.* **Check:**
give the kit a placebo column.

**A habit masquerading as a reaction.** Reaction time looked personal, but the same measure before the pass was
steadier. *7g.* **Check:** the same metric in a window where the player cannot be reacting.

**Too few matches per player.** With a median of two matches per player, even a real skill is usually missed (see
`scripts/matches_needed.py`). *Every study.* **Check:** read C2 before calling a failure a negative result.

**Looking again after seeing the data.** Several leads appeared only in analyses added after the result (7g's close
range, 7h's split, 7m's arm). Each is reported as post hoc and decides nothing. **Check:** fix the test and its
threshold in a commit before the first run, and label everything after as post hoc.
