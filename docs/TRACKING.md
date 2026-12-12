# Bugs, gaps and things being tracked

What is known to be wrong, known to be missing, or known to be a
placeholder. Kept separate from `SOURCES.md`, which records what was
built and why; this file records what has *not* been settled.

Anything fixed moves to the bottom with the evidence that fixed it, so
the file is also a record of what kind of thing goes wrong here.

---

## Open — correctness

### The shipped route and pacing optimisers charge depth to the whole resistance
**Impact: high for published pacing targets and optimised lines on shallow
water; frozen, so not changed.**

`RouteEvaluator._build_speed_table` solves `F(v, h) v³ = v_ref³` and
`CoursePacing.speed_for_power` multiplies the whole deep resistance by
`F(v, h)`. The simulator's `hull_resistance`, and `shallow.py`'s own docstring,
apply the factor to the wave term only: Day et al. note the viscous terms are
"less likely to be sensitive to water depth". So the optimisers and the
simulator disagree about the same boat on the same water.

Measured on the eight at the power for 5.2 m/s in deep water, same resistance
throughout (m/s; A shipped, B factor on the wave term, C research):

| depth | A: factor × total | B: factor × wave | C: Sretenskii | A → B | B → C |
|---|---|---|---|---|---|
| 1.5 m | 3.752 | 5.103 | 5.149 | +1.351 | +0.046 |
| 2.0 m | 4.193 | 5.006 | 5.141 | +0.813 | +0.135 |
| 2.5 m | 4.538 | 4.981 | 5.115 | +0.444 | +0.134 |
| 3.0 m | 4.762 | 5.106 | 5.108 | +0.344 | +0.001 |
| 4.0 m | 5.006 | 5.178 | 5.175 | +0.172 | −0.003 |
| 5.0 m | 5.111 | 5.192 | 5.191 | +0.080 | −0.001 |

At 3.0 m the shipped pacing model has the eight 0.34 m/s slower than the
simulator's own treatment would; at 2.0 m, 0.81 m/s. `scripts/course_pacing.py`
sets the published targets through it.

*Not changed:* the game and the report are frozen on `shipped`. Research boats
carry a depth-aware wave table, which takes both optimisers past this branch
(shallow-water item). Fixing it for `shipped` would move published targets and
needs a decision.

*On the water, 2026-10-21: the factor-on-total path is rejected, and the HOCR
2026 reviews ran on it.* `card._evaluate` never passed a boat, so every race card,
review and line study priced depth this way. On three HOCR 2026 CoxBox tracks
(1,923 strokes, `research/raceday/shallow_check.py`) it predicts 5-20% speed
losses on the Cambridge-bank stretches and the boats show none: slope
-0.06 +- 0.03 against the model's 1, in every crew and subset. On the crews' own
lines it charged 62, 156 and 150 s of depth where the boat's resistance model
(wave term only) gives 22-36 s; the ~45 s of depth behind the faster crews'
32-33 s "optimum" gaps is this defect. Re-optimised on a research boat (`shallow_gap.py`), the gaps are
+8.2 s (MSM 4+, was 32.5), +6.1 s (GM 8+, was 33.8) and -1.2 s (our four, was 2.9). `card.depth_boat` now hands a
research-stamped boat to the evaluator (Sretenskii, wave term only); shipped and
unstamped boats are unchanged, so the race cards and the site still show the old
numbers until the decision above is taken. The research term itself is not seen
pooled either (-0.11 +- 0.12) but is weakly tested; PHYSICS_PROGRAMME, "Shallow
water on the Charles, tested against HOCR 2026 GPS". **Decided and done:** the race
cards, reviews and site moved to the research depth term on 2026-10-22 (`race_card.PROFILE
= "research"`, site commit "Race cards and reviews: corrected depth model"); the pacing,
line and water-level scripts followed on 2026-10-25 (table in the next item). Open only for
the frozen game and the shipped report.

### The Charles corridor stops at the 1.22 m contour, capped at 60 m — crews row outside it
**Impact: high for HOCR line reviews and optimised lines on the start stretch and
after Eliot; decided 2026-10-21; built 2026-10-27 as an opt-in (below); the review re-runs are pending.**

*Built 2026-10-27:* `charles.cambridge_shore_limit` (the chart's water edge measured laterally, docks out as in
`rowable_channel`, capped at the lidar bank less a 4 m blade reach, never narrower than before) and
`card.CourseModel.build(starboard="shore")`, which also sets the evaluator's aground depth to 0.5 m; `_evaluate`
refuses the shore corridor without a research boat. Start stretch limit 69-91 m (was 60), after Eliot 45-54 m
(was 34-42); unchanged elsewhere within 1-5 m. Tests: `tests/unit/test_raceday_shore.py`. The shipped course and
the race cards keep `"navigable"`. Port side unchanged (buoy positions still not in the repo).

`charles_course` takes `half_width` from `ChannelRaster.half_width_along`: the
distance to the edge of water at least `NAVIGABLE_DEPTH` = 1.22 m deep, clipped at
`cap=60` m, the same on both sides (`port_limit` and `starboard_limit` default to
it). On the start stretch (300-950 m) that is 60 m; the 1.22 m edge is 54-73 m out,
the CRAB chart's water edge 70-91 m, and the lidar bank (USGS 3DEP) 86-135 m. Every
observed crew rows on the Cambridge side at 61-78 m there (our three CoxBox tracks
and all 13 bestline tracks, raw); 17-21% of each crew's strokes are outside the
corridor. The review scripts clamp the lines to `hw - 2` = 58 m, moving them 8-18 m
into deeper water, and the evaluator also counts anything under
`minimum_depth` = 1.2 m as aground (the crews' 10th-percentile depth is 1.07-1.27 m).
After Eliot the corridor is 30-43 m, the chart edge 38-58 m, the lidar bank 49-67 m
(`research/raceday/shallow_shore.py` -> `shallow_shore.json`).

*Decision.* **Yes, on the Cambridge side: the limit should follow the water, not the
4-ft contour.** HOCR Rule 6.2 makes the Cambridge shore the starboard boundary
wherever there are no green buoys; the 1.22 m threshold is a channel-extraction
choice, not a rule, and the crews show the water is used. But:

1. *Which edge.* The chart's water edge is not the bank on the start stretch: the
   survey stops near its 2-ft contour, short of the lidar bank by 15-60 m, and the
   crews row right up to it (bestline's closest within 0-8 m at 450-650 m). Use the
   chart's water edge on the starboard side, measured laterally (not
   `water_clearance`, which is the distance to the nearest edge in any direction),
   capped at the lidar bank less a blade reach of about 4 m, docks removed as in
   `rowable_channel`. Drop the 60 m cap there.
2. *Depth goes to the physics, not the corridor.* Lower `minimum_depth` to the
   shell's draft with fins (about 0.5 m) for the same runs, so shallow water is
   priced by the drag model rather than walled off.
3. *Only with the research depth term.* Under the default evaluator, unclamping the
   lines adds the rejected factor-on-total cost (62-156 s on the crews' own lines),
   which would make the review gaps larger, not truer.
4. *Port side: the orange buoy line (Rules 6.2, 7.2).* Its positions are not in
   the repo. Until they are, keep the port limit as it is; on these two stretches
   no crew goes near it. To collect: the HOCR course map's buoy positions, or GPS
   them from a launch.
5. *Opt-in.* A starboard-limit option on `charles_course` / `hocr_race_course`
   used by the research and review scripts; the shipped course and the race cards
   unchanged until the decision in the item above.

*Rows to re-run once built:* `race_review_opt.py` (ours, the eight), `line_review.py
bridge`, `bestline_vs_model.py`, with a research boat and the crews' lines
unclamped.

### The racing-line search is local (split from a fix of 2026-10-22)
The line optimiser's bridge-point faults were fixed on 2026-10-22 (Fixed, "The line optimiser pinned every
bridge point"). What stays open: the search is local (Powell from the best warm start), and with depth
corrected the cost is nearly flat across the start stretch, so a better line through a different bend is not
excluded. The Radau-collocation line (`coxswain/raceday/line_ocp.py`, Done 2026-10-22) is the candidate
replacement; arch choices are priced separately (`plan.arch_costs`).

### Analyses priced on the factor-on-total depth path (flagged 2026-10-21)
**Impact: high wherever the water is shallow relative to the boat's speed (the
Charles); negligible on Lake Union, Lake Washington, Sammamish, Whatcom.**

The defect is in shared code, not one script: `RouteEvaluator._build_speed_table`
and `CoursePacing.speed_for_power` scale the whole resistance by the shallow
factor unless the boat's wave table knows depth (`at_depth`), which only a boat
with a **research** profile applied has. Passing a *shipped* boat does not help:
its plain Michell table drops through to the same factor path. A research-profile
boat built on the constant wave coefficient (no Michell table) also stays on it.
So any analysis that does not build its boat with `physics.resolve("research")
.apply(boat)` (race day: `race_card.build_boat(..., profile="research")`)
overcharges depth. On the Charles that was 3-6x the boat's own figure (62-156 s on
three HOCR crews' lines against 22-36 s), and GPS rejects it (PHYSICS_PROGRAMME,
2026-10-21).

| analysis | what rests on depth | status |
|---|---|---|
| HOCR reviews: `race_review_2026.py`, `race_review_opt.py`, `line_review.py`, `bestline_vs_model.py`, `line_compare.py` | line gaps, depth seconds per stretch, optimum lines | **switched to the research boat 2026-10-21 and to `plan.optimise_line` with the corrected arch rules 2026-10-22**: gaps our four +15.7 s, MSM 4+ +21.2 s, GM 8+ +17.4 s (PHYSICS_PROGRAMME table); review pages rebuilt; outputs before each step in `data/local/raceday/pre_depthfix/` and `pre_depthfix/plans/` |
| Race cards: `race_card.py`, `wind_table.py`, `raceday_site.py`, `card_*.json`, the site | split distribution by stretch, push stretches (`PUSH_S500`), wind factor's calm denominator | **switched 2026-10-22** (`race_card.PROFILE = "research"`; plans re-optimised with `optimise_line` through the corrected arches; wind and basin-level tables and the four cards rebuilt with the race-morning conditions via `race_card.py --conditions-from`; `lake_equivalents.json` not rebuilt, it converts through `splits.py`). Was: flagged, not changed; published with the review pages, site repo ba94318 (2026-10-22). `line_compare.py` re-run on the fixed optimiser: best line -15.7, -17.7, -17.6 s against our line in the three crews' settings (published product; needs the decision in the item above). The day-factor wind calibration in the reviews reads these wind tables |
| Planning: `plan_*.json`, `bend_reopt.py`, `add_bends_line.py`, `fields_2026.py`, `analysis_2026.py`, `wind_line_check.py` | planned lines, field maps' "where the water costs time", 2026 per-crew depth shares | **code switched 2026-10-25** (`profile=RC.PROFILE`); pre-race outputs not re-run (superseded by the race) |
| `scripts/line_and_pace.py` | "Is it worth steering wide for deeper water?" -- the answer is the depth term | **switched and re-run 2026-10-25**: the answer reverses. The fastest constant offset (-20 m) is *shallower* than the centreline (mean 3.59 vs 3.88 m) and only 3.1 s quicker across a 0-6 s spread: depth does not pick the line. The canned "deeper line wins" text now follows the numbers |
| `scripts/course_pacing.py`, `pacing_strategy.py`, `pacing_literature.py`, `targets.py`, `splits.py`, `my_crew.py`, `lake_equivalents.py`, `traffic.py`, `two_boat.py` | published targets, Charles-to-deep-water split conversions, Sammamish training splits, "push in the shallows" | **switched 2026-10-25** for `course_pacing.py` and everything importing its `build_boat` (`targets.py`, `splits.py`, `pacing_strategy.py`, `two_boat.py`, `passing_race.py`, `export_map.py`): research boat, Sretenskii depth. Still on the old path, each with its own boat: `pacing_literature.py`, `my_crew.py`, `lake_equivalents.py`, `traffic.py` |
| `scripts/racing_line.py`, `wind_scenarios.py`, `water_level.py`, `seating.py`, `two_boats.py`, `course_explorer.py`, `export_map.py`, `animate_race.py`, `render3d.py`, `render_charles.py` | Charles racing line, water-level scenarios, depth layers on maps | **switched 2026-10-25** for `racing_line.py`, `wind_scenarios.py`, `water_level.py` (a research boat passed to the evaluator; water_level smoke-run: 16.9 s across 0.6 m of level); still old: `seating.py`, `two_boats.py`, `course_explorer.py`, `animate_race.py`, `render3d.py`, `render_charles.py`, `export_map.py`'s other evaluators (visuals and older studies; switch when reused) |
| `scripts/make_report.py` (the shipped report) | the report's Charles line and times | frozen on `shipped`; not changed |
| `render_hotl*.py`, `render_lake_union.py`, `render_totl*.py`, Seattle and lake pages | deep water, `Fr_h` well under 0.5 | not affected in practice |
| `scripts/mpc_bench.py`, `mpc_tune.py` | controller timing benchmarks | not results; not affected |

Docs quoting the overstated numbers: RACEDAY.md (banner added; the "push where the
boat is slowest" decision flagged), `data/local/raceday/line_review_bridge.md` and
the Claude Doc "HOCR 2026: three Sammamish lines compared" (the main session is
updating both after the re-run).

### The shipped Michell table is too coarse below 4 m/s
**Impact: low -- race speed is unaffected; warm-up, paddling and low-power
pieces are not.**

`MichellWave.tabulate()` samples 64 speeds from 0.5 to 8 m/s (0.119 m/s apart)
and interpolates linearly. Against the direct integral on the eight's
production grid (641 × 81), worst and mean error by speed band:

| samples | 2–3 m/s | 3–4 m/s | 4–5 m/s | 5–6 m/s | 6–7.5 m/s |
|---|---|---|---|---|---|
| 64 (shipped) | 14.3%, 2.7% | 1.7%, 0.5% | 0.5%, 0.1% | 0.1%, 0.03% | 0.03%, 0.01% |
| 151 | 4.3%, 0.7% | 0.3%, 0.1% | 0.09%, 0.02% | 0.02%, 0.01% | 0.01%, 0.00% |
| 301 | 1.05%, 0.19% | 0.08%, 0.02% | 0.02%, 0.01% | 0.01%, 0.00% | 0.00%, 0.00% |

The eight's Michell humps fall between samples at low speed. Uniform and
trapezoid weights behave the same. `FiniteDepthWaveTable`, which research
boats carry, samples 301 (about 10 s once per hull in place of 2 s);
`shipped` keeps 64.

### Michell's sum reads about 3% high, and the shipped trainer uses it
**Impact: low on speed, and a decision for the shipped default.**

Found checking `coxswain/hydro/michell.py` against a printed curve:
Lazauskas (2009) [LV09] Fig. 7.1, the inviscid wave resistance of the Wigley
hull (L/B 10, L/T 16, `S = 0.1487 L²`), which is also the 1979 Workshop's
value of 0.89 at `Fr = 0.2`. The formula is right: the thesis's eq. 5.17,
with `λ = sec θ`, reduces exactly to the `4ρg²/(πU²)` form the module uses.
The quadrature is not. `resistance()` puts `dx dz` on every grid point,
ends included, so the waterline row, where the depth decay is 1, and the bow
and stern stations count at full weight rather than half. It is first order.

*Measured, 1000 C_W on the Wigley* (figure read by eye, ±0.05):

| Fr | figure | uniform, default 81×41 | uniform, production 641×81 | trapezoid, default 81×41 |
|---|---|---|---|---|
| 0.20 | 0.89 | 0.939 | 0.919 (+3.3%) | 0.865 |
| 0.30 (hump) | 2.14 | 2.352 | 2.215 (+3.5%) | 2.128 |
| 0.345 (hollow) | 1.24 | 1.377 | 1.283 (+3.5%) | 1.229 |
| 0.50 (peak) | 4.52 | 4.880 | 4.646 (+2.8%) | 4.513 |
| 1.00 | 1.82 | 2.034 | 1.903 (+4.5%) | 1.835 |

Trapezoid weights converge by 321×81 to within −0.6% and +0.9% of the figure.

*What it costs the boats.* `Boat` builds every hull's wave table on the
production grid, 641 stations × 81 levels. On the rate-32 eight the shipped sum
overstates wave drag by **3.0–3.4%** between 4.23 and 6.0 m/s. Wave drag is
8–11% of the total there, so at the same power the boat is **0.09–0.13% slow**,
about 0.4 s over 2000 m.

*Done.* `MichellWave(quadrature="trapezoid")`, off by default; `"uniform"`
keeps the shipped sum bit for bit, pinned by a test. Tests pin the trapezoid
sum to Fig. 7.1 at five Froude numbers, and the uniform excess at the peak
(`tests/test_michell_quadrature.py`).

*Decided, 2026-09-13: the research model takes it.* The aim is the research
model's accuracy, and the game is frozen. So `MichellWave` keeps `"uniform"` as
its default, which leaves `shipped` and the Holt comparison exactly where they
were, and the `research` and `learned` profiles use trapezoid weights through
`wave="sretenskii"` (see the shallow-water item).

### No model of a blade squared and immersed before the catch
**Impact: medium.** The model has two clean regimes — a feathered skim
on the recovery, and a normal drive — and names the third explicitly as
out of scope ("a squared blade catching is a crab, a different
regime"). The transition is not represented: a blade that squares while
still in the water must grip, and that involuntary early catch is
approximated by scaling the drive impulse from the *instantaneous* heel
rather than latching the heel at square-up.

Cannot be latched without state, because `breakdown()` is stateless for
RK4. Would need the same `on_step` treatment the crew timing got.

### The crew do not lean to correct the boat
**Impact: medium.** `skeleton(t)` and `segment_state(t)` take only time
— neither has any input for the boat's heel. So the crew never shifts
mass laterally in response to being unset, in the physics or the
picture.

They *do* swing across the boat as part of the stroke (a sweep rower is
wound round toward the handle; measured lateral travel is up to 0.50 m),
and that is consistent between the drawn joints and the modelled mass.
What is missing is the *reflex*: `trunk_lean_authority` counts leaning
as an available balance moment, and `PhaseAuthority` includes it in the
recovery limit, but no actual lateral mass movement happens. The moment
arrives entirely through handle heights at the riggers.

Correcting it means giving the kinematics a lean input driven by the
balance command, which changes the crew mass field and therefore the
trim — not a drawing change.

### Crew timing is wired in the trainer but not in `run()`
**Impact: medium.** `CoupledCrew` advances through `FixedStepLoop.on_step`,
which only the trainer uses. Every analysis script calling
`RowingSimulator.run` still gets fixed phase offsets, so published
figures do not include the resync dynamics.

---

### The blade does not know the boat's speed
**Impact: high — it is the cause of the item below.**
*Status 2026-10-25: fixed in `research` and `learned` by phase 2 (2026-09-12: slip-quadratic blade force, oar angle a
dynamic state; PHYSICS_PROGRAMME, phase 2). Open only for the frozen `shipped` profile, where it waits on a
promotion decision.*

`oar_force(t, timing, side)` and `Boat.oar_forces_at(times, sides)` take
stroke phase and side. There is no velocity argument anywhere in the
force path, so a crew makes the same propulsive force at 2 m/s as at 6.
A real blade's force falls as the hull catches up with it — that is what
slip is — so the model's error grows with distance from wherever it was
calibrated, in both directions.

With the force independent of speed, the steady balance `R(v)·v = η·P`
forces `η = (R(v)/P)·v`, and `R` is set by the force rather than by the
speed, so **η comes out proportional to v**. The catalogue was calibrated
where an eight races, so the line passes through one plausible-looking
point. That is why it was never caught.

Measured by `coxswain.validation` on 2026-09-12. Both boats at rate 28,
four power levels each, as `speed (m/s) / η`. *(An earlier table here,
0.366 rising to 0.766, was taken before `a053540` and is deleted rather
than kept, because a known-wrong table on the page is something somebody
will quote.)*

| scale | eight | four |
|---|---|---|
| 0.25 | 2.81 / 0.239 | 2.39 / 0.197 |
| 0.45 | 3.92 / 0.342 | 3.34 / 0.277 |
| 0.70 | 5.02 / 0.432 | 4.30 / 0.352 |
| 0.95 | 5.93 / 0.517 | 5.07 / 0.420 |

η/v is 0.0849–0.0872 on the eight (spread 2.7%) and 0.0819–0.0830 on the
four (1.3%). Fitting η against v and asking **where the line reaches zero
efficiency** gives 0.090 m/s on the eight and 0.003 on the four — 2.0%
and 0.07% of each boat's mean speed. The line goes through the origin on
both hulls. The defect is unchanged and now scored; the *level* moved,
for the reason in the next item.

It explains the split the report now measures: the quasi-steady
evaluator runs **+7% optimistic against the eight and +35% against the
four**, because the four races at 2.70 m/s in the simulator and 3.63 on
the river.

*Next:* a velocity term in the blade force — force from the blade's
motion relative to the water rather than from stroke phase alone. That
invalidates every calibration built on the present path (Holt
validation, the golden trajectory, the published targets), so it is a
decision rather than a patch. `tests/test_blade_velocity.py` pins the
mechanism and carries a strict xfail for the invariant that should hold,
so the fix announces itself.

### The blade model cannot be wired in as an efficiency alone
**Impact: high — it is what "tier 1" was scheduled to be.**
*Status 2026-10-25: settled — phase 1 failed its gate on this and was merged into phase 2 (PHYSICS_PROGRAMME,
decisions 2026-09-12). Kept as the record of why; nothing to do.*

`Boat.blade_model` scales the transmitted force by the instantaneous slip
efficiency instead of the oar's fixed 0.78. It looks like a cheap first
step toward a real blade. **It has no viable operating point.** On the
eight at rate 28, scale 0.45, where the prescribed model settles at
3.92 m/s:

| duration | started at 3.4 | started at 6.5 |
|---|---|---|
| 70 s | 1.88 m/s | 2.17 m/s |
| 250 s | **0.63 m/s** | **0.64 m/s** |

At 70 s it has not converged — which is why `SOURCES.md` §7's recorded
"5.10 to 4.28 m/s" is a transient, not an equilibrium. Run it out and the
boat collapses to a crawl from either direction. Flattening the oar sweep
does not rescue it: 0.63 m/s at flatness 0.00, 0.66 at 0.30, 1.60 at 0.60.

**The mechanism.** Efficiency is evaluated at the instantaneous hull surge,
which swings 56% peak-to-peak with its minimum near 40% of the drive — the
same place the oar force peaks. Over a settled cycle at a mean 3.904 m/s,
force-weighted blade efficiency is **0.628** evaluated at the mean speed
and **0.494** at the instantaneous one, against the **0.780** it replaces.
At peak oar force the hull is doing 2.76 m/s and the efficiency is 0.40.

So thrust is cut to 63%, the boat slows, the surge dip deepens, efficiency
falls again. That is positive feedback, and it runs away because the
wiring supplies **only the destabilising half of the physics**: a real
blade whose slip rises also makes *less force*, and that restoring term
lives in the force model, not in the efficiency factor.

*Consequence for the plan:* tier 1 is not "the blade model, switched on".
It is the slip-quadratic **force**, which needs the oar angle as a dynamic
state. The two phases are not separable and have been merged. Pinned by
`tests/test_blade_tier1.py`.

### The dynamic oar's blade is a quarter less efficient than a real one
**Impact: high — it is the one scorecard target `research` fails.**

Measured on the run (2026-09-13), force-weighted over the drive at the
integrated oar states and the oarlock's instantaneous water speed:

| boat | watts per rower | speed | measured | band [K07] |
|---|---|---|---|---|
| eight | 360 | 5.51 m/s | **0.586** | 0.754–0.816 |
| four | 360 | 4.78 m/s | **0.590** | 0.754–0.816 |

The shape is right and the level is not. Evaluated on the old prescribed
schedule the level rose with speed (0.49 → 0.81 on the eight), which is η ∝ v
at the blade; measured on the dynamic run it is flat and falls slightly with
power. So the defect is gone, and what is left is a level gap.

**An open tension, and tier 2 sharpened it.** The eight and four reach
published race pace at 380 W per rower *with* these blades. A blade a quarter
less efficient than a real one should not do that, so something else is
generous, 380 W is high, or the comparison is not like-for-like. **With the tier
2 blade the boats overshoot:** the four settles at 5.27 m/s against a published
4.5–5.1. So it is not a quirk of a leaky blade — either the drag is generous or
380 W is high for those paces, which is the published-race-power data item.

It has been seen before, independently. SOURCES §47 put the tier 1 slip blade
on the prescribed sweep, in one degree of freedom with nothing fitted, and
predicted 4.10 m/s against 3.82 measured on the water: 7% high. That was a
different test (a prescribed sweep, not the dynamic oar), so it corroborates
the direction rather than the size, and it does not say whether the drag or
the power is the generous one.

Candidates, in the order they are being checked:

1. ~~**Definition.**~~ **Checked and ruled out** (2026-09-13). The scored
   figure is the instantaneous `1 − |slip|/|blade speed|`, force-weighted;
   Kleshnev's may be energetic — propulsive power over the power put into the
   blade. Both measured on the same settled runs:

   | run | instantaneous | energetic |
   |---|---|---|
   | eight, 360 W, 5.51 m/s | 0.586 | 0.622 |
   | four, 360 W, 4.84 m/s | 0.590 | 0.624 |
   | eight, 80 W, 2.96 m/s | 0.615 | 0.690 |

   The definition is worth about +0.035 at race pace — a sixth of the gap —
   and leaves the level well below 0.754 either way. So the gap is physics,
   and the next candidate is the first one that is.
2. **No lift.** [CR06] Model 1 is a pure normal force. Sliasas & Tullis find
   propulsion lift-dominated in the first half of the drive, exactly where
   this model's blade is least efficient. That is tier 2. **Measured
   (2026-09-13): it closes a little under half the gap.** With lift and drag
   on the angle of attack, on the provisional [CG06a] coefficients, the level
   is 0.663 on the eight and 0.669 on the four at 380 W, against 0.586 and
   0.592 — still below 0.754, so this is part of the cause and not all of it.
3. **The pull shape.** Kleshnev's handle-force curve against drive progress,
   applied here as a function of oar angle.
4. **The reflected inertia**, derived from the ergometer kinematics and
   clamped at both ends where it diverges.

Pinned by `test_research_passes_the_defect_targets_shipped_fails`, which
asserts the fail and the value, so a fix announces itself.

### The research report has no masters eight to simulate
**Impact: medium — half the fleet is missing from one page.**

The offline report runs `--physics research`, and the dynamic oar drives a
boat at a stated handle power per rower. The four has one: its own erg
watts. The masters eight does not. `MASTERS_POWER = 0.658` is a force scale,
and turning a scale into watts means `mean_handle_power` — which dots the
oarlock force with the handle velocity, not a conjugate pair under the ideal
lever, and already an open question. Coaching material gives ranges, not
on-water measurements.

So under research the eight's steering run and settled speed are **left off
the page, and the page says why**. `reference_eight` and `quasi_steady_gap`
refuse a dynamic-oar profile rather than guess. The eight's racing lines are
still priced, because the route evaluator is quasi-steady and never runs the
simulator.

*Next:* a sourced masters-eight handle power — an instrumented masters crew
or a published power meter study — and the eight goes back on the page.
Pinned by `test_the_masters_eight_is_refused_under_the_dynamic_oar`.

### The steering table's caption is transcribed, and wrong on a research page
**Impact: low — a caption, but it contradicts the table beside it.**

`build_report`'s "Steering the real boat" caption quotes numbers as prose:
"six seconds is 29 m for the eight and 16 m for the four", "12.88 m rms",
"holds the line to 0.80 m, better than the eight". They were true of one
shipped run and are not recomputed. On a `--physics research` page there is
no eight in the table at all, and the four's predictive run reads 1.10 m rms,
not 0.80. It is the same failure the rest of the page was rebuilt to avoid:
nothing on it should be transcribed.

*Next:* compute the look-ahead distances and the rms figures from the run's
own rows, or drop the numbers from the caption.

### The full model cannot match on-water drive time and published pace at once
**Impact: high — it undoes a result the programme had called its best.**

On the full 6-DOF hull, at a stated power and the measured front-loaded pull,
the eight's drive fraction at rate 32 is 0.467 at 380 W (published pace, 5.56
m/s) against 0.395 measured on the water. Pulling harder shortens the drive —
0.420 at 500 W, 0.377 at 650 W — but at 650 W the boat is doing 6.78 m/s, far
past the published 5.0–5.6. **No single power gives both.** The four at rate 32
and 380 W is worse, 0.510.

The earlier claim that the unfitted drive fraction "lands on the water" was
measured on the oar balance alone, at a fixed 4.85 m/s under a constant pull.
It is true of that unit and false of the full model, and has been corrected in
PHYSICS_PROGRAMME rather than left standing.

This entry first called it most likely the same physics as the
blade-efficiency gap above. **That now looks wrong.** On the oar balance alone —
eight at rate 28, 4.85 m/s, the torque 380 W needs — a draft tier 2 blade on the
provisional [CG06a] coefficients raises energetic efficiency from 0.624 to 0.735
and leaves the drive fraction exactly where it was, 0.399. More grip closes the
efficiency gap without shortening the drive, so these look like two causes.
[HF09] measured pairs, so the comparison is not like-for-like for an eight or a
four.

**Confirmed on the full hull, with a qualification** (2026-09-13). Tier 2
shortens the drive by about 5% — the eight from 0.400 to 0.379 at rate 28, the
four from 0.510 to 0.486 at rate 32 — but only because the boat is faster; at a
fixed speed it did not move the drive at all. The four is still 0.486 against
0.395 on the water, so most of the gap remains. And tier 2 makes the four too
fast at 380 W (5.27 m/s against a published 4.5–5.1), which is recorded in the
blade-efficiency item above.

*Next:* the drive time needs its own cause — candidates are the pull shape, which is an erg-fitted
curve applied by angle, and the reflected inertia clamped at the catch, which
each added about 0.03 of the stroke on the oar alone.

### Blade added mass is large, and the catch decides what it does
**Impact: medium now, high later — its size is established; its effect on speed is not readable yet.**

Built as a study, `DynamicOarSimulator(blade_added_mass="patton")`, off by
default. A blade accelerating normal to its face drags water with it:
Patton's aspect-ratio-2 plate in unbounded fluid, quoted by [G19],
`m_h = 0.84 (πρ/4) l_a l_b²` — **21.4 kg** on a sweep Big Blade (0.52 × 0.25 m),
**13.1 kg** on a scull (0.43 × 0.215 m). An upper bound: no free surface, no
entrainment growth, a rectangular blade. Because the blade's normal
acceleration contains the hull's own acceleration at the blade, hull and oars
are solved together — the generalised mass matrix augmented with the oar
angles, still symmetric positive definite. Entry and exit take design choice
(ii): added mass on while the blade is in, with no impulse at the switch, and
the momentum that leaves out measured.

*Measured at 380 W* (blade-centre baseline → with added mass):

| boat, rate | speed (m/s) | drive fraction | blade efficiency |
|---|---|---|---|
| eight, 28 | 5.530 → 5.612 | 0.376 → 0.426 | 0.559 → 0.449 |
| eight, 32 | 5.461 → 5.518 | 0.440 → 0.503 | 0.558 → 0.428 |
| coxed four, 32 | 4.829 → 4.879 | 0.481 → 0.550 | 0.566 → 0.462 |
| single, 30 | 4.171 → 4.096 | 0.525 → 0.616 | 0.614 → 0.553 |

**The speeds are not results.** The largest added-mass force is at the catch,
t = 0: +426 N on the eight, against the parked blade's water-driven load at
that instant. And the momentum the no-impulse choice leaves out is large:
**63 N·s per blade at entry** on the eight (≈ 510 N·s across the crew every
stroke) and −25 N·s at exit; 56 and −23 on the four, 21 and −13 on the single.
That is the order of a blade's whole drive impulse, so the sweep boats running
*faster* with a much less efficient blade is most likely the hull not paying
for the water set moving at entry.

*What stands:* the force is hundreds of newtons, comparable to drag; the
heavier oar-plus-water sweeps more slowly, lengthening the drive by 0.05–0.09
of the stroke; and the entry momentum is sized.

*Blocked on the same thing as [CR06]'s release rule:* a physical catch. A real
blade enters with its normal velocity near zero ([CR06] eq. 16), so almost no
water momentum is created at entry; ours enters parked in a moving boat at
`w_n ≈ 3 m/s`. It needs the rower carrying the oar into the drive (phase 4.3),
or `m_h` ramped in with immersion, which needs a vertical oar-angle trace.

*On the sweep catch, 2026-09-14.* The block was the catch, and the sweep catch
removes it: the blade enters at zero normal velocity, so the water it sets
moving at entry is gone by construction. Added mass is now allowed with
`catch="sweep"`; an oar still in the air carries an identity row with the
sweep's own acceleration and no added mass. Measured at equal power (380 W
including entry work, torque rescaled three times, 12 strokes, last 4), sweep
catch without and with Patton added mass:

| boat, rate | speed, sweep → + added mass | drive fraction | blade efficiency | surge swing | momentum left out per blade, entry / exit |
|---|---|---|---|---|---|
| eight, 28 | 5.866 → **5.969** m/s (+1.8%) | 0.344 → 0.347 | 0.712 → **0.754** | 40.6 → 39.2% | -1.1 / -24.5 N·s |
| eight, 32 | 5.871 → **5.977** m/s (+1.8%) | 0.393 → 0.397 | 0.727 → **0.769** | 44.9 → 43.5% | -2.5 / -23.4 N·s |
| coxed four, 32 | 5.153 → **5.258** m/s (+2.0%) | 0.423 → 0.427 | 0.699 → **0.743** | 48.4 → 46.8% | -0.6 / -22.7 N·s |
| single, 30 | 4.379 → **4.425** m/s (+1.1%) | 0.456 → 0.463 | 0.680 → **0.726** | 59.4 → 58.0% | -1.1 / -12.1 N·s |

**Entry momentum left out falls to 2.5 N·s per blade at most**, against 63 on the
parked catch -- the one-step lag between the entry test and the step. **Exit
momentum left out is still 12–24 N·s per blade**: release is at the finish
angle with the blade still driving, so the water set moving there drops out
with no impulse. With the entry artefact gone the speeds are readable within
that bound: added mass makes the boats 1.1–2.0% faster and raises blade
efficiency to 0.726–0.769 -- inside Kleshnev's 0.754–0.816 on eight, 28, eight, 32. Still an upper bound on `m_h` (unbounded fluid, no
entrainment growth) and a study, off by default and not in any profile.

*Still open.* The exit: it needs the oar to turn round after release, which is
the recovery defect blocked on a measured deceleration law.

### Shallow water: three chosen numbers price most of the Charles, and the quasi-steady use is the bigger error
**Impact: high for the Charles — it is the regime the course is rowed in.**

Wave resistance is Michell's integral for **deep** water, multiplied by a
depth factor (`coxswain/hydro/shallow.py`): Schlichting's matched-speed
construction up to depth Froude 0.92, then a **chosen** smooth blend to a
**chosen** cap of 3.0 at `Fr_h = 1`, then a **chosen** relaxation back to 1 by
`Fr_h = 1.6`. None of the three is measured for a shell; the module says so.

*Measured on the surveyed channel* (2016–17 isobaths, 63,637 rowable cells of
36 m²; depth median 3.80 m, quartiles 2.60 and 5.01 m, 5th percentile 1.64 m):

| boat speed | median `Fr_h` | Schlichting (0.5–0.92) | chosen blend to cap (0.92–1.0) | chosen relaxation (1.0–1.6) |
|---|---|---|---|---|
| 4.0 m/s | 0.66 | 81.8% | 4.3% | 4.9% |
| 5.0 m/s | 0.82 | 65.1% | 10.9% | 23.8% |
| 5.5 m/s | 0.90 | 52.9% | 10.3% | 36.7% |
| 6.0 m/s | 0.98 | 37.4% | 14.6% | 45.5% |

So at race speed 35–60% of the rowable water is priced by the three chosen
numbers rather than by any calculation. **A finite-depth Michell integral is
worth doing**: it replaces all three with the hull's offsets and the depth.

*But it is not the largest error there.* Day et al. (2011) [D11], full text read:
an unsteady inviscid thin-ship code for any depth (Doctors, Day & Clelland
2010, J. Ship Res. 54(2)) matched a towing tank on an oscillating Wigley hull
at `Fr_h = 1.0` for low oscillation frequency, `τ = Uω/g ≤ 0.3`, while the
**quasi-steady** approach — steady wave resistance at the instantaneous speed,
which is what this model does — was "extremely poor", dramatically
underestimating the peaks. At `τ > 0.7` measured resistance exceeded even the
unsteady prediction, attributed to unsteady viscous effects (transition
triggered at peak deceleration, confirmed with hot films on a real single).
A boat at 5 m/s rating about 32 has `τ ≈ 1.7`, past both.

*In order of what it removes:* (1) steady finite-depth Michell — removes the
three chosen numbers; (2) unsteady wave resistance with memory — what [D11]
validated at low frequency; (3) unsteady viscous resistance — no validated
model yet, flagged. The ledger records the same.

*Sourcing for (1), 2026-09-13.* Two sources read in full (SOURCES §6).
Lazauskas's thesis [LV09] prints the whole **deep-water** thin-ship chain:
Havelock source, source strength `2U Y_ξ`, hull transform with depth weight
`e^{kζ}`, free-wave spectrum, and `R_W = (π/2)ρU²∫|A|²cos³θ dθ`. That is the
integral `michell.py` already implements in Tuck's form, so it gives an
independent check. Li & Ellingsen (2016) [LE16] prints the **finite-depth**
wave pieces for a pressure source: the dispersion relation, the per-angle
root that replaces `k₀ sec²θ`, the group-velocity denominator, the Heaviside
cut-offs and the critical speed `√(gh)`. **Missing: the finite-depth Havelock
source**, which sets the hull's depth weight and the spectrum's prefactor
once a bed is present. Candidates: Wehausen & Laitone (1960), Srettensky
(1936), Scragg & Nelson (1993). **Not implemented.** That first check is done:
the formula agrees analytically and the shipped quadrature reads about 3%
high ("Michell's sum reads about 3% high", above).

*Sourced and built, 2026-09-13* — supersedes "Missing" above. Wehausen &
Laitone (1960) [WL60] print Sretenskii's (1937) finite-depth thin-ship
integral, eq. (20.69), with an erratum to its coefficient. Built as
`FiniteDepthMichell` (`coxswain/hydro/finite_depth_michell.py`), now the research
profiles' wave model. It passes the three checks: the deep limit reproduces `MichellWave`
to 1.00000; at `Fr_h ≤ 0.5` it is within 0.14% of deep water; and resistance
peaks at `Fr_h` 0.98–0.99 at all four Charles depth quantiles.

*What it says about `shallow.py`:* below `Fr_h ≈ 0.9` Schlichting's
construction agrees to a few percent. **The three chosen numbers overstate
wave drag by up to about 2×:** the cap of 3.0 where the integral gives 1.4–2.3,
and a relaxation still at 2–3 above critical where the integral is already
1.0–1.4. On the eight at 2.60 m and 5.50 m/s that is 82.7 N of wave drag against
39.7 N, about 43 N of a total near 345 N. In 1.64 m of water depth moves the
humps and hollows, which no multiplying factor can represent (SOURCES §6).

*Wired into the research model, 2026-09-13.* `research` and `learned` carry
`wave="sretenskii"`; `shipped` is untouched. The boat gets a depth-aware table
(within 0.64% of the direct integral between its depth rows) and
`hull_resistance` uses it instead of the factor. On the Charles at constant
power, quasi-steady, the eight's time lost to depth over 4,826 m:

| deep-water speed | chosen factor | Sretenskii | research − shipped |
|---|---|---|---|
| 4.5 m/s | +6.8 s | +1.1 s | −7.0 s |
| 5.0 m/s | +14.5 s | +13.7 s | −1.8 s |
| 5.5 m/s | +28.3 s | +13.6 s | −15.5 s |
| 6.0 m/s | +38.1 s | +5.5 s | −33.4 s |

The validation scorecard (deep water, so the trapezoid correction only) moves by
under 1% everywhere, speed per watt +0.10 to +0.13%, and no target changes
status (SOURCES §6).

*The optimisers too, 2026-09-13.* A boat whose wave table knows depth now
takes it everywhere depth enters:

- `RouteEvaluator` solves the boat's own power balance
  `(R_deep(v) + W_h(v) − W_deep(v)) v = R_deep(v_ref) v_ref` for its depth-to-speed
  table, keeping the never-faster-in-shallower-water guard;
- `CoursePacing(wave_table=...)` adds `W_h − W_deep` to the deep resistance
  instead of multiplying it by the factor; the pacing scripts now pass
  `boat.wave_table`, which a shipped boat's plain table leaves without effect;
- the CasADi models (`SixDofModel`, `StrokeResolvedModel`) get a
  `WaveSurface`: the table sampled onto cubic B-splines, one in speed and log
  depth below `Fr_h` 0.8 and one in `R/U²` against `Fr_h` and log depth through
  critical, blended. Worst error against the table 1.00% (0.58 N at `Fr_h`
  1.00 in 1.5 m); a speed-only surface had missed the peak by 17–26%. In deep
  water this replaces the constant wave coefficient with Michell's integral.

*What moved, and why.* Pacing speed for the eight at the power that holds
5.2 m/s in deep water, split into the two changes (m/s):

| depth | A: factor × total | B: factor × wave | C: Sretenskii | A → B | B → C |
|---|---|---|---|---|---|
| 1.5 m | 3.752 | 5.103 | 5.149 | +1.351 | +0.046 |
| 2.0 m | 4.193 | 5.006 | 5.141 | +0.813 | +0.135 |
| 2.5 m | 4.538 | 4.981 | 5.115 | +0.444 | +0.134 |
| 3.0 m | 4.762 | 5.106 | 5.108 | +0.344 | +0.001 |
| 4.0 m | 5.006 | 5.178 | 5.175 | +0.172 | −0.003 |
| 5.0 m | 5.111 | 5.192 | 5.191 | +0.080 | −0.001 |

**Most of it was not the wave model.** The shipped optimisers scale the whole
resistance by the shallow factor, where the simulator scales only the wave term
(A → B); Sretenskii then adds at most 0.16 m/s at these speeds (B → C), and its
large effect is supercritical. See "The shipped route and pacing optimisers
charge depth to the whole resistance".

**Still open.** Steady resistance at the instantaneous speed, which [D11] found is
the larger error near critical. The first research table for a hull takes about
two minutes to build on the production grid (124 s for a 5.2 m/s route table),
cached for the process after that.

### The body-generated hand lacks a sourced chain stretch, and the body its population travel (2026-11-01, updated 11-02)

SOURCES §208–210. The hand-over is fixed (§209: the arms on their own clock; Done). Two defects remain, now isolated:

- **The reach: a stretch, not the girdle's kinematics (§210).** The "1.12 arm lengths" is a force-proportional
  stretch of the chain from the upper-back trunk sensor to the hands, ~11–14 cm at each rower's peak force (spring
  fit 0.7° rms on both athletes; the other athlete's stretch predicts each whole drive to 2.5° / 1.5°). The scapula's
  measured kinematics (Urbanczyk 2021) retract through the drive, so this is load, not posture. Built as an option
  (`arm_draw.chain_stretch`, `handle_rung1.CHAIN_STRETCH`, off: the value is the test athletes'). Still needed:
  - a published compliance for the shoulder complex / upper back under a pull (DATA_REQUESTS §13), or a third
    athlete with force and trunk channels to test the 0.124 m;
  - the kinematic rower's elbow solve to accept the stretch (a `Boat` / `JointDrivenRower` field for the shoulder
    allowance, now the 6 cm module constant, in the kinematics cache signature; the shipped default unchanged), before
    it can be switched on in simulation.
- **The sequencing: the trunk now has a sourced clock (§211, Done); travel tested (§212, Done).** Population travel
  improves the hand (1.9° / 4.3°, finish elbow 101° / 94°) but under-predicts rung 2's IVV by 3.5–4.3 points: these
  athletes' legs travel 8–16 % more than the population's. With her own travel [CR06] lands within 1.1 points. Still
  open: a population **leg clock** measured in time (§214: none is openly published; BioRow's curves are commercial,
  DATA_REQUESTS §14; §213: [K05]'s, timed through the handle speed, helps [BR24]
  +0.7 and hurts [CR06] −1.7 points; an option, not a default), and a per-athlete seat-travel input. The trunk clock
  is the research default since 2026-11-02 (scorecard: every target passes).

Until both land, `handle_rung1.CATCH_POSTURE` stays "as-built" (with `BODY_CLOCKS` and `HAND_TERMS` empty by default).

### The dynamic oar's drive is started by the water, not the rower
*Reading guide (2026-10-25): the defect in the title is resolved for `research` and `learned` (first paragraph).
Everything after it is the running study log of the catch, the pull shape and phase 4.3's rungs (2026-09-13 to
2026-10-25), kept in order as found. Current state: STATUS §3 and PHYSICS_PROGRAMME, "Phase 4.3 progress".*

**Impact: now low — resolved for `research` and `learned`, which catch by the sweep since 2026-09-13; it remains only in the rest catch, which no profile uses.**
The item is kept open for that default and for the stuck-oar finding pinned
in `tests/test_release_rule.py`. The catch's *remaining* miss against measured
slips is a different defect: the body on the oar balance (the Holt singles
item under validation gaps).

Found by wiring [CR06]'s release rule in as a study (`release="slip"`: the
blade carries load only while its normal velocity is driving, so it never
brakes). Every settled run collapsed — the eight to 1.69 m/s, the single to
0.84 — with the drive never finishing.

The cause, traced on one stroke of the eight at 380 W:

- the oar is **reset to rest at the catch**, and the rower's pull shape is
  **exactly zero there** (it reaches 0.41 an eighth of the way through the
  sweep and peaks at 0.995);
- so under the default rule **the drive is started by the water**: the boat
  carries the parked blade, the non-driving slip loads it towards the finish
  at **−829 N with the handle torque at 0.0**, and the rower's torque is
  still only 21 N·m at 0.06 s. The single: −185 N at the catch;
- under [CR06]'s rule that load is gone and nothing moves the oar: it sits at
  56° (eight) or 65° (single) for the whole stroke and the boat coasts.

The same measurement showed the default rule **braking at the finish**:
+75 N on the eight and +109 N on the single as the stroke ends, with 35 and
43 drive samples carrying a braking load.

The switch itself is correct and unit-tested — a released blade loads
neither the hull nor the oar, and a driving blade is loaded exactly as
before — and the stuck oar is pinned as a finding in
`tests/test_release_rule.py`. It is not usable until the oar enters the
drive already moving, as a real oar does and as [CR06]'s prescribed body
guarantees. That needs the rower to carry it through the recovery (phase
4.3); a non-zero pull at the catch would be an unsourced number.

*Addressed as a study, 2026-09-13: `catch="sweep"`.* [CR06] section 2.5 starts
the drive when the blade's normal velocity through the water is zero (their
eq. 16), and their oar follows the body until then. The sweep catch does the
same with the prescribed sweep: the oar is put exactly on it after every step
with its blade out, and is handed to the torque drive on the step eq. 16
holds, carrying the sweep's angle and rate. No number is chosen. The rest
catch stays the default and the stuck-oar finding stays pinned for it.

Two things found before the numbers could be read:

- **The release rule never bites.** With the blade entering already moving, 0
  blade-in samples had non-driving slip on a settled stroke of any boat, so
  `release="slip"` and `"angle"` give identical runs. The finish braking the
  rule was built to remove came from the parked catch.
- **The sweep carries energy the torque never did.** At entry the oar and the
  rower's reflected inertia hold `½ I φ̇²`: 71 J a seat on the eight at rate
  28, 33 W a rower, 8.9% of the handle power (11.1% at rate 32, 8.3% on the
  four, 3.6% on the single). It is the rower's work, as [CR06]'s body supplies
  it, and `run_strokes` now counts it (`StrokeRecord.entry_work`). The first
  comparison left it out, and read the eight at 6.01 m/s: an unequal-power
  number, withdrawn.

*At equal power*, peak torque rescaled until handle power including entry work
is 380 W, 12 strokes, last 4:

| boat, rate | speed, rest → sweep | drive fraction | blade efficiency | surge swing | entry work | entry |
|---|---|---|---|---|---|---|
| eight, 28 | 5.533 → **5.866** m/s (+6.0%) | 0.376 → 0.344 | 0.559 → **0.712** | 46.4 → 40.6% | 31.9 W | 6.0° past catch, −1.29 rad/s |
| eight, 32 | 5.464 → **5.871** (+7.4%) | 0.440 → 0.393 | 0.558 → **0.727** | 51.4 → 44.9% | 38.8 W | 4.9°, −1.27 rad/s |
| coxed four, 32 | 4.831 → **5.152** (+6.6%) | 0.480 → 0.423 | 0.566 → **0.699** | 54.5 → 48.4% | 30.2 W | 3.6°, −1.10 rad/s |
| single, 30 | 4.172 → **4.379** (+5.0%) | 0.525 → 0.456 | 0.614 → **0.680** | 64.7 → 59.4% | 13.5 W | 2.1°, −0.91 rad/s |

The parked blade's braking at the catch was costing 5–7% of boat speed and
most of the blade-efficiency shortfall: the level target (0.754–0.816,
Kleshnev) still fails, but 0.56 has become 0.70–0.73. Surge swing falls and
stays in its band.

*The validation scorecard on it, 2026-09-13.* The scorecard's own operating
points (80–360 W, 16 strokes), its `Settled` records and drag pricing, and its
own `measure()`; only the settle differs: `catch="sweep"`, and peak torque
rescaled three times per point so handle power including entry work is the
stated wattage. Research profile, tier 1, rate 28, rest → sweep:

| target | eight | coxed four | status |
|---|---|---|---|
| blade-efficiency zero crossing (× mean speed) | 1.22 → **12.26** | 1.29 → **14.58** | pass |
| spread of η/v | 0.356 → 0.523 | 0.362 → 0.534 | pass |
| speed per watt (m/s per 100 W) | 0.18846 → 0.20018 (+6.2%) | 0.32912 → 0.34506 (+4.8%) | pass |
| surge swing, fastest point | 47.2 → 41.3% | 50.3 → 44.9% | pass (30–60) |
| blade efficiency level, fastest point | 0.559 → **0.714** | 0.566 → **0.681** | fail (0.754–0.816) |

No target changes status. The signature of the blade defect this programme
opened on -- efficiency proportional to speed, a line through the origin -- is
gone: the fitted line now reaches zero at twelve times the mean speed. Blade
efficiency falls gently with power instead, on the eight from **0.770 at 80 W,
inside Kleshnev's band**, to 0.714 at 360 W, where the level target is scored.

*Power matching, 2026-09-13.* `PhysicsProfile.catch` names a profile's catch,
`"rest"` for every profile. `DynamicOarSimulator.torque_for_power` turns a
wattage into peak torque for either rule:

- **rest catch:** the closed form `peak_torque_for_power`, exactly; the pull is
  a function of angle over a fixed arc, so its work does not depend on the run;
- **sweep catch:** matched on a straight settle -- start from the closed form,
  12 strokes, rescale by `watts / measured handle power` three times -- and
  cached per boat configuration (name, timing, mass, power scales, rig
  geometry, stamp, wave model, depth, watts, blade law), because a trajectory
  fit builds many simulators on one boat. On the single at 300 W the matched
  torque settles within 1.5% of the stated watts, and it is below the closed
  form: the rower pays for the energy carried in.

`simulator_for` and the scorecard's `settle_dynamic` both take the profile's
catch and this torque, so a sweep-catch profile builds its crews at matched
power (`tests/test_torque_for_power.py`). With every profile on `"rest"`,
nothing that runs a profile has changed.

*Switched, 2026-09-13: `research` and `learned` catch by the sweep.* Every
research crew is now built at matched power. Scorecard, research profile, rate
28, the scorecard's own settles (rest → sweep):

| target | tier 1 eight | tier 1 four | tier 2 eight | tier 2 four |
|---|---|---|---|---|
| zero crossing (× mean speed) | 1.22 → 9.51 | 1.29 → 15.75 | 2.10 → 6.12 | 2.35 → 6.66 |
| speed per watt | 0.18846 → 0.20008 | 0.32912 → 0.34510 | 0.20160 → 0.21055 | 0.35175 → 0.36354 |
| surge swing | 47.2 → 41.3% | 50.3 → 44.9% | 42.8 → 38.9% | 46.4 → 42.3% |
| blade efficiency level | 0.559 → **0.714** fail | 0.566 → **0.681** fail | 0.630 → **0.826** fail (above) | 0.639 → **0.795 pass** |

The first pass of the blade-efficiency level target on any boat: tier 2 on the
four, inside Kleshnev's 0.754–0.816. Tier 2 on the eight overshoots the band,
tier 1 still falls short on both, and tier 2 rests on provisional coefficients.

*What moved with it.* The report's research four at its own roster watts
(131.2 W a rower) settles at 3.638 m/s against 3.448 under the rest catch
(+5.5%), swing 52.4 → 47.4%. **At the stated 380 W the eight and the four now
run faster than their published race-pace bands** -- eight 5.87 m/s at rate 32
(band 5.0–5.6), four 5.15 (band 4.5–5.1) -- where the single, 4.38, stays in its
4.1–4.7. That is the recorded tension sharpened, not a new defect: 380 W a rower
is a stated operating point with no source, and a more efficient blade needs
less of it for the same pace. It stays open until race power per boat class is
sourced. Tests that pinned the rest-catch torque or blade-efficiency level were
re-pinned with dated notes, not loosened.

*Race power, sourced in part, 2026-09-14.* Kleshnev's measured power–rate
regressions [K00] put elite men sweep at **about 358 W at the handle at rate
32** -- total power 418 W, less the 16.8% that goes through the footstretcher,
which `handle_watts` does not count. So 380 W is close to elite men's sweep
power, not club power, and the club race-pace bands the eight and four now
exceed were the mismatch. BioRow's modelled targets [BR26], scaled to 380 W by
the cube-root law, give the eight 5.87 m/s if their power is handle power and
6.19 if it is total, against the research model's 5.87; a coxless four 5.49
against the model's coxed four at 5.15; a single 4.51 against 4.38. Their rates
(38–40) and masses are not the model's (30–32), so this is a range check, not a
match, and neither source is a measured race. Holt et al.'s measured races
[H20] are the like-for-like check for singles and pairs.

*A measured target, found 2026-09-13, and the model misses it.* [H20]
Table 1 gives catch and finish slip, the gate angle rowed while gate force is
below 196 N at the catch and 98 N at the finish (Coker 2010; SOURCES). Values:
M1x 7.7 / 14.1°, W1x 9.7 / 18.1°, M2- 3.7 / 8.5°, W2- 5.6 / 8.5°. The model's
gate force was taken per oarlock as handle force (|τ| / inboard) plus blade
force, over a settled stroke at Holt's conditions (`holt_slips.py`). The
research profile, pairs on the double:

| class | catch slip, normal / axis force (Holt) | finish slip, normal / axis (Holt) | arc (Holt) | peak gate force, normal |
|---|---|---|---|---|
| M1x | **17.0 / 22.1°** (7.7°) | **20.3 / 21.3°** (14.1°) | 110° (105.4°) | 458 N |
| W1x | **22.5 / 27.9°** (9.7°) | **24.7 / 25.6°** (18.1°) | 110° (106.0°) | 319 N |
| M2- | **17.5 / 22.0°** (3.7°) | **20.2 / 21.3°** (8.5°) | 110° (82.0°) | 468 N |
| W2- | **23.1 / 28.5°** (5.6°) | **25.2 / 25.2°** (8.5°) | 110° (80.4°) | 318 N |

Which force the thresholds apply to is unsettled: normal to the shaft
(likely, via Kleshnev's convention) or along the boat's axis (Holt's power
description). Under either, **the model's catch slip is 2–4× Holt's on every
class and its finish slip 1.4–3×**, as a share of the arc too. Force builds
too slowly after the catch and fades too early before the finish. The blade
enters 1.4–2.1° past the catch, so the slip is not the entry angle. It is how
slowly load comes on after entry. Two candidates, not yet separated:

- The fitted pull shape u^1.4852 (1 − u)^2.2278. It is zero at both ends
  and was fitted to two Kleshnev points in the middle of the drive, not to
  its ends.
- The blade entering at zero normal velocity, and so at zero load, by
  [CR06]'s rule.

The pairs row a sculling arc (110° against 82°), so their slips are not like
for like. The singles are.

*Separated on the singles (`holt_slips_split.py`): it is the pull shape.*
Force normal to the shaft, per scull:

| | handle force first > 196 N | blade force alone | pull shape at Holt's catch slip | shape reaches half peak | peak handle / blade / sum |
|---|---|---|---|---|---|
| M1x | 20.9° past the catch | never (peak 154 N) | **0.20** of peak at 7.7° | 16.3° | 305 / 154 / 458 N |
| W1x | 32.7° | never (peak 106 N) | **0.27** of peak at 9.7° | 16.3° | 214 / 106 / 319 N |

The blade carries about a third of the pin load throughout, as the lever
requires, so it cannot pass the threshold alone and does not delay the sum.
The pull shape u^1.4852 (1 − u)^2.2278 is what is slow: at Holt's measured
catch slip it gives a fifth to a quarter of peak pull. The peak gate force
(458 N against Holt's 497) and the peak position (40% of the drive against
Holt's −20.1° peak-force angle, 39.8% of the arc) both agree. **The fit is
right in the middle and wrong at both ends**, which is where its two Kleshnev
points gave it nothing.

*Can the two exponents simply be refit to Holt? No* (no simulation; the
shape evaluated on Holt's own arcs). The slip thresholds were taken as a
share of Holt's peak gate force: per gate for singles, and pairs' forces
halved on the reading that they are summed over the two rowers, which is
flagged.

| class | current shape's slips on Holt's arc (Holt) | refit: peak position + catch slip pinned | finish slip that refit predicts (Holt) |
|---|---|---|---|
| M1x | 12.7 / 18.9° (7.7 / 14.1°) | a = 0.894, b = 1.357 | 11.3° (14.1°) |
| W1x | 16.5 / 22.2° (9.7 / 18.1°) | a = 1.030, b = 2.248 | 27.1° (18.1°) |
| M2- | 10.1 / 14.9° (3.7 / 8.5°) | a = 0.588, b = 0.818 | 3.7° (8.5°) |
| W2- | 13.4 / 17.5° (5.6 / 8.5°) | a = 0.573, b = 0.988 | 8.4° (8.5°) |

1. **The current shape is too slow at both ends on every class, even on
   Holt's own arcs.** This is independent of the simulator.
2. **A two-exponent refit is not consistent.** Pinning the peak and the
   catch leaves the finish off by 0.1–9°, and the exponents fall below 1, an
   infinitely steep catch.

§68 already names what the family lacks: **curve width**, the degree of
freedom Warmenhoven et al.'s review ties to elite mean-to-peak ratios. It
also records that skilled pairs **balance by timing asymmetry**, stroke
peaking earlier and bow loading the finish. A single shared shape cannot do
that, which fits the steered sweep pair's leftover 5–6° sideslip above.

*The time-domain descriptors agree* (`holt_force_curve.py`; singles at
Holt's conditions; gate force per scull, normal to the shaft; drive from the
catch to the oar's finish):

| | M1x model (Holt) | W1x model (Holt) |
|---|---|---|
| catch to peak force | **0.54 s** (0.43) | **0.62 s** (0.39) |
| rate of force development, catch to peak | 842 N/s (960) | 516 N/s (760) |
| peak / mean force | **2.29** (1.90) | **2.23** (1.87) |
| catch to minimum boat speed | 0.24 s (0.14) | 0.26 s (0.12) |
| mean / peak gate force | 199 / 458 N (261 / 497) | 144 / 319 N (199 / 371) |
| drive duration | 0.96 s | 1.07 s |

At equal power the model pulls **24–28% less mean force over a longer
drive**. The drive is 0.555 and 0.585 of the stroke, where Holt report no drive
time and TRACKING's drive-fraction check already fails. Its curve is **too
peaked** (peak/mean 2.2–2.3 against 1.9) and **reaches its peak too late**.
Holt's peak/mean ratio is exactly the curve-width measure §68 says this shape
family cannot vary. Widening the Beta curve is the same two-exponent refit
above, and that failed, so the family is the limit. It needs end slopes set
independently of its peak and width, and a measured curve to fit them.

The pull shape and the drive's length are coupled: a pull that comes on
sooner would also shorten the drive. So the drive-fraction item and this one
should be refit together, not one after the other.

*A measured curve was already in hand: [CR06] Fig. 3* (SOURCES). Its
handle force perpendicular to the oar, against the measured oar angle, is a
women's single's full drive with both ends, at rate 30.9. Each shape family
was fitted to it by least squares, then evaluated on Holt's arcs at Holt's
thresholds, a second and independent dataset:

| shape | rms error to [CR06] | peak u | slips on Holt's arcs, catch / finish: M1x · W1x · M2- · W2- |
|---|---|---|---|
| `DRIVE_SHAPE` (1.4852, 2.2278) | 0.082 | 0.400 | 12.7/18.9 · 16.5/22.2 · 10.1/14.9 · 13.4/17.5 |
| Beta refit (1.122, 1.635) | **0.045** | 0.407 | **10.1/13.8 · 14.0/16.9 · 8.1/10.9 · 11.5/13.5** |
| Beta ending at u = e | 0.045 (e = 0.995) | 0.408 | same as the Beta refit |
| u^a (1 − u^c)^b, four parameters | 0.041 | 0.423 | 9.5/14.8 · 13.9/17.8 · 7.6/11.7 · 11.5/14.1 |
| Holt, measured | — | 0.31–0.42 | 7.7/14.1 · 9.7/18.1 · 3.7/8.5 · 5.6/8.5 |

The measured [CR06] curve itself, on a 105° arc, gives 8.4 / 12.6° at the
M1x thresholds, within 1.5° of Holt. It gives 14.2 / 15.2° at the W1x
thresholds, a slower catch than Holt's women by 4.5°. That is athlete
scatter between two measurements, and both sit well inside the model's miss.

- **The refit moves every class 2–6° toward Holt** and halves the error to
  the measured curve.
- **The richer families add nothing** that justifies extra parameters. The
  Beta family was not the limit; its fit to two mid-drive points was.
- **The pairs' remaining catch miss** (8.1 against 3.7°) is on a sweep arc
  the scull curve does not describe.

This supersedes "the family is the limit" above.

*Built as a study and measured (`holt_cr06_shape.py`).* `OarForceProfile(shape="cr06")`
takes `CR06_DRIVE_SHAPE = (1.1218, 1.6350)`; the `"kleshnev"` default is
unchanged bit for bit, and an unknown shape name is refused. Research profile
at Holt's conditions, torque matched at equal power under each shape (a
first run was invalid; see Fixed):

| class | speed error | catch slip (Holt) | finish slip (Holt) | peak / mean (Holt) | catch to peak (Holt) | blade eff. |
|---|---|---|---|---|---|---|
| M1x | −8.5 → −8.2% | 17.0 → 16.2° (7.7) | **20.3 → 16.2°** (14.1) | **2.29 → 2.03** (1.90) | 0.54 → 0.55 s (0.43) | 0.710 → 0.714 |
| W1x | −11.5 → −11.3% | 22.5 → 22.9° (9.7) | **24.7 → 21.0°** (18.1) | **2.23 → 1.97** (1.87) | 0.62 → 0.62 s (0.39) | 0.721 → 0.725 |
| M2- | +0.0 → +0.3% | 17.5 → 16.3° (3.7) | **20.2 → 16.1°** (8.5) | **2.31 → 2.05** (1.88) | 0.49 → 0.48 s (0.36) | 0.740 → 0.745 |
| W2- | −0.4 → −0.3% | 23.1 → 23.8° (5.6) | **25.2 → 20.5°** (8.5) | **2.23 → 1.98** (1.89) | 0.55 → 0.55 s (0.36) | 0.751 → 0.755 |

- **The finish and the curve's width are fixed or much closer.** Finish slip
  is down 3.7–4.7°, and peak/mean is now within 0.1–0.2 of Holt.
- **Speed and swing barely move** (≤ 0.3 points, ≤ 2% swing), so the shape
  was not what made the singles slow.
- **The catch slip and the time to peak force do not move** (±1°, ±0.01 s).
  That contradicts the shape-only evaluation, which predicted a 2–3° catch
  gain. So at the catch it is **not only the shape**. The dynamics absorb the
  faster rise.
  - Early in the drive the gate force is almost all handle force.
  - The blade builds load from zero slip (∝ slip²).
  - The oar's balance carries the body's reflected inertia, about 93 kg·m²
    at the catch.

  Both hold blade load far below the quasi-static lever share, where
  handle + blade = handle × (1 + r_h / ℓ). *Next diagnosis:* the torque split
  over the first 20° of the drive, into I θ̈, blade moment and handle.

The `"cr06"` shape stays a **study**: it improves two of Holt's descriptors
and harms none, but it rests on one athlete and leaves the catch
unexplained, so no profile adopts it yet.

*The catch, decomposed (`holt_catch_balance.py`, M1x at 334 W).* The seat
balance was split over the first 30° of the settled drive. Residual under
9 N·m throughout.

| past the catch | n·τ | blade moment | I_seat·θ̈ | ½ I′ θ̇² | I_seat | oar rate |
|---|---|---|---|---|---|---|
| 2.8° | −25.8 N·m | 1.4 | −68.1 | 34.9 | 62.5 kg·m² | 50 °/s |
| 7.7° | −107.6 | 29.8 | −104.6 | 26.8 | 56.9 | 57 °/s |
| 12.8° | −203.0 | 80.3 | −173.2 | 50.5 | 51.6 | 69 °/s |
| 20.3° | −336.6 | 192.3 | −241.2 | 98.7 | 41.9 | 93 °/s |
| 30.6° | −471.9 | 404.1 | −192.3 | 123.5 | 30.6 | 127 °/s |

Over the first 10° the blade takes only 5–35% of the rower's torque. The
rest accelerates the oar and the body's reflected inertia, 54–62 kg·m²
there. The blade enters at zero slip with the oar sweeping at about 50 °/s,
and its load grows with slip squared. The `"cr06"` shape nearly doubles the
torque at 2.8° (−47.9 N·m), but most of the extra also goes into
acceleration: blade moment 1.7 against 1.4. That is why its catch slip does
not move.

**It also shows the slip measure above was wrong.** It took gate force as
|τ| / inboard + |F_n|, but τ is the rower's muscle torque. The part that
accelerates the body never reaches the handle. The force at the handle is
what the oar's own balance needs, (|ℓ F_n| + I_oar |θ̈|) / r_h. On these
numbers the M1x then passes 196 N only about 22–23° past the catch, not at
17°. **The slip tables above understate the model's catch miss.**

*Corrected (`holt_slips_oarside.py`, `holt_force_curve_oarside.py`), and three
claims above withdrawn.* Gate force per scull is now what the oar carries,
(|ℓ F_n| + I_oar |θ̈|) / r_h + |F_n|. Holt's conditions, equal power, pairs on
the double's sculls (not comparable to Holt's sweep pairs):

| class | catch slip, default / cr06 (Holt) | finish slip, default / cr06 (Holt) | peak gate, default / cr06 (Holt) |
|---|---|---|---|
| M1x | **21.5** / 20.6° (7.7) | **15.4** / 10.5° (14.1) | 477 / 432 N (497) |
| W1x | **26.0** / 26.4° (9.7) | **21.0** / 16.5° (18.1) | 330 / 299 N (371) |
| M2- | 22.0 / 21.3° (3.7) | 14.8 / 8.8° (8.5) | 497 / 451 N (484) |
| W2- | 26.4 / 27.2° (5.6) | 21.1 / 16.6° (8.5) | 333 / 302 N (347) |

| singles, oar-side | catch to peak | rate of force development | peak / mean | mean gate |
|---|---|---|---|---|
| M1x default / cr06 (Holt) | 0.56 / 0.55 s (0.43) | 858 / 786 N/s (960) | 2.47 / 2.19 (1.90) | 194 / 197 N (261) |
| W1x default / cr06 (Holt) | 0.63 / 0.62 s (0.39) | 529 / 483 N/s (760) | 2.34 / 2.08 (1.87) | 141 / 144 N (199) |

- **Withdrawn: "force fades too early before the finish."** With the default
  shape the singles' finish slip is **within 1.3–2.9° of Holt**. The torque
  measure had overstated it, because near the finish the decelerating body
  hands its energy to the oar.
- **Withdrawn: "the cr06 shape fixes the finish."** On the corrected measure
  it overshoots, finishing 1.6–3.6° short of Holt. It brings peak/mean closer
  (2.47 → 2.19 against 1.90) but lowers the peak gate force (477 → 432 N
  against 497). It is a trade-off, not an improvement, and stays an unadopted
  study.
- **Stands, and larger: the catch.** Catch slip is 21.5–26° against Holt's
  7.7–9.7° on the singles, a miss of 13–16°. Neither shape moves it.
- **Not the inertia clamp** (`catch_rate_floor.py`). Moving `RATE_FLOOR` from
  0.25 to 0.60 cuts the catch inertia from 62.0 to 49.5 kg·m² and moves the
  M1x catch slip only from 21.5 to 21.9°.
- **Not the oar's speed.** [CR06]'s measured oar is 10° past the catch at
  0.160 s, averaging about 62 °/s, and 30° past at 0.368 s. The model sweeps
  50–69 °/s over the first 13° and 127 °/s at 30°, comparable.
- **It is load at a given angle and speed.** [CR06] measures 209 N of handle
  force at 7.5°, about 104 N per scull and 156 N at the gate. The model
  carries about 30 N at the gate there. With the boat at about 3.1 m/s and the
  oar at 1.05 rad/s at 60°, the quasi-steady blade's slip is only about
  0.3 m/s, worth a few newtons of C₂ slip².
- **Candidate: blade added mass,** absent from the research profile. Patton's
  estimate is about 13 kg per scull blade, and at the catch's large normal
  acceleration that is hundreds of newtons.

*Measured, and a sign error in the correction above
(`holt_catch_added_mass.py`).* The gate force was taken from the balances,
which need no blade model and include any added-mass force. With signs,
H = I_crew θ̈ + n τ + ½ I′ θ̇² on the hands and blade torque = H + n I_oar θ̈,
and θ̈ from the simulator's own derivative. A first run used `np.gradient`,
which spikes at the sweep-to-torque hand-over; that run was stopped. Singles
at Holt's conditions, default shape, power matched with the same simulator in
the loop:

| | catch slip (Holt) | finish slip (Holt) | gate at 5° / 10° | peak gate (Holt) | speed error | blade eff. |
|---|---|---|---|---|---|---|
| M1x, no added mass | 21.5° (7.7) | **19.3°** (14.1) | 12 / 51 N | 478 N (497) | −8.5% | 0.710 |
| M1x, Patton added mass | 20.6° | 20.0° | 59 / 83 N | 452 N | −7.1% | 0.753 |
| W1x, no added mass | 26.0° (9.7) | **23.8°** (18.1) | 19 / 51 N | 331 N (371) | −11.5% | 0.721 |
| W1x, Patton added mass | 25.6° | 23.9° | 48 / 56 N | 317 N | −10.7% | 0.768 |

[CR06]'s measured athlete: roughly 110 / 190 N per scull at 5° / 10°.

- **Added mass is not the catch.** It lifts the load at 5° about fourfold
  but moves the catch slip by under 1°. At equal power it adds 0.8–1.4
  points of speed and 0.04–0.05 of blade efficiency. That is a real effect,
  but not this one.
- **The oar-side formula above had a sign error.** It added I_oar |θ̈|
  unconditionally. Near the finish the oar decelerates and its inertia
  helps the blade, so the handle carries less. The catch agrees between the
  two methods (21.5, 26.0°); the finish does not.
  - **The singles' finish slip is 19.3 and 23.8°, 5–6° long against Holt.**
    The withdrawal of "force fades too early" above was itself wrong; the
    original finding stands in substance.
  - The `"cr06"` finish and the oar-side force-timing values used the same
    formula. They were re-measured with the signed balance
    (`holt_force_signed.py`, one consistent measure; these rows supersede
    every earlier slip and force-timing table in this item):

    | single | catch / finish slip (Holt) | gate at 5° / 10° | catch to peak (Holt) | RFD (Holt) | peak / mean (Holt) | mean / peak gate (Holt) | drive |
    |---|---|---|---|---|---|---|---|
    | M1x default | 21.5 / 19.3° (7.7 / 14.1) | 12 / 51 N | 0.56 s (0.43) | 860 N/s (960) | 2.54 (1.90) | 188 / 478 N (261 / 497) | 0.96 s |
    | M1x cr06 | 20.6 / **15.2°** | 17 / 67 N | 0.55 s | 787 N/s | **2.26** | 192 / 433 N | 0.95 s |
    | W1x default | 26.0 / 23.7° (9.7 / 18.1) | 19 / 51 N | 0.63 s (0.39) | 530 N/s (760) | 2.42 (1.87) | 137 / 331 N (199 / 371) | 1.07 s |
    | W1x cr06 | 26.4 / **20.1°** | 23 / 64 N | 0.61 s | 488 N/s | **2.14** | 140 / 299 N | 1.06 s |

    **The cr06 claim stands on the correct measure.** It brings the finish
    to within 1.1–2.0° of Holt, 3.6–4.1° shorter than the default, and
    peak/mean closer. It lowers peak gate force by 9–10%, moves speed by
    ≤ 0.3 points, and leaves the catch (13–16° long) and time to peak
    (0.12–0.24 s late) untouched. A trade-off; it stays an unadopted study.
- **The leading explanation is structural.** Every force curve used is
  *measured handle or gate force*: Kleshnev's points, [CR06]'s F_hand and
  Holt's descriptors. The model applies the curve as the rower's **muscle
  torque** τ on a balance that also carries the body's reflected inertia.
  - Early in the drive most of τ accelerates the body, so the handle force
    lags the measured curve: a long catch.
  - Late in the drive the decelerating body hands energy back, so force
    lingers: a long finish.
  - Applied as handle force, the measured [CR06] curve gives 8.4° at Holt's
    M1x thresholds (7.7°), from the shape-only evaluation above.
  - Changing it means changing how the dynamic oar and the body share a
    balance, which is phase 4.3's job. Recorded as the hypothesis to test
    there, not changed here.

*The hypothesis probed (`catch_handle_force_probe.py`): about half the catch,
none of the finish, and a third of the singles' speed gap.*
`OarDynamics.from_boat` takes a scalar inertia as a study override. Set to the
oar's own second moment, it removes the body from the oar balance, so the pull
acts as handle torque, what the measured curves record. The clock crew still
moves the hull, and power is matched with this build in the loop. Signed
balance with exact acceleration, Holt's conditions:

| single | catch / finish slip (Holt) | gate at 5° / 10° | catch to peak (Holt) | peak / mean (Holt) | peak gate (Holt) | speed error | oar rate at 10° |
|---|---|---|---|---|---|---|---|
| M1x, body on oar, default | 21.5 / 19.3° (7.7 / 14.1) | 12 / 51 N | 0.56 s (0.43) | 2.54 (1.90) | 478 N (497) | −8.5% | 62 °/s |
| M1x, oar only, default | **14.7** / 20.0° | 48 / 128 N | 0.49 s | 2.17 | 465 N | **−4.9%** | 76 °/s |
| M1x, oar only, cr06 | **13.3 / 15.9°** | 75 / 155 N | 0.49 s | **1.91** | 420 N | **−4.6%** | 80 °/s |
| W1x, body on oar, default | 26.0 / 23.8° (9.7 / 18.1) | 19 / 51 N | 0.63 s (0.39) | 2.42 (1.87) | 331 N (371) | −11.5% | 55 °/s |
| W1x, oar only, default | **19.9** / 24.5° | 35 / 90 N | 0.56 s | 2.15 | 329 N | **−8.2%** | 64 °/s |
| W1x, oar only, cr06 | **19.8 / 20.6°** | 53 / 110 N | 0.56 s | **1.89** | 296 N | **−7.9%** | 67 °/s |

- **The body on the oar costs 6–8° of catch slip.** It is still 5.6–10°
  long without it, so the rest is the blade's entry.
- **The finish does not depend on it at all** (19.3 → 20.0°). The finish is
  the pull shape's, and cr06 fixes it in either build.
- **With the body off, cr06's peak/mean equals Holt's,** 1.91 against 1.90
  and 1.89 against 1.87.
- **The singles' speed gap closes by 3.3–3.9 points** at Holt's power as
  printed, with no change to hull, blade or water.

**A power-accounting defect behind that.** In the standard build the rower is
charged τ θ̇, which includes the energy put into the body through the oar. At
the finish the model holds the oar dead, and that energy is not returned to
the water. Holt's Peach power is *handle* power, which excludes it. So at "334
W" the standard build delivers less to the handle than Holt's rower did, most
of all in a single, where the body is the largest share of the moving mass.
*Sized (`finish_energy_loss.py`), and one claim withdrawn.* Over the settled
last stroke, the oar-plus-reflected-body kinetic energy on the last driving
step, ½ I_seat θ̇², is what the held finish discards. Research profile,
default shape, Holt's conditions, pairs on the double:

| class | discarded per rower per stroke | as power | share of handle power | I_seat, oar rate at the finish |
|---|---|---|---|---|
| M1x | 45.8 J | 26.5 W | **7.9%** | 17.6 kg·m², 131 °/s |
| W1x | 34.0 J | 18.6 W | **8.3%** | 16.0 kg·m², 118 °/s |
| M2- | 57.8 J | 36.7 W | **9.7%** | 17.5 kg·m², 147 °/s |
| W2- | 41.8 J | 24.5 W | **10.2%** | 16.0 kg·m², 131 °/s |

- **Withdrawn: "the first candidate for the singles-versus-pairs spread that
  lies in the model."** The loss is 8–10% of handle power on every class, and
  slightly larger on the higher-rating pairs. It is a general gap between the
  model's rower power and Holt's handle power, not a singles effect. The
  spread stays parked on the measurement side.
- **It is most of what the probe gained.** An 8% power sink is worth about
  2.7% of speed at the drag law's exponent of about 3, against the probe's
  3.3–3.9 points.
- **Not all of it is a defect.** A real rower also spends work stopping the
  body and oar at the finish. What is a defect is comparing the model's τ θ̇
  power, which includes it, with Holt's handle power, which does not. Phase 4.3's
  chain decides where that energy goes.

Caveats: the probe's seat balance carries one oar's inertia, not two, a small
error. And an oar with no body on it is lighter than a real one. This is a
diagnosis for phase 4.3, not a candidate change.

*Time-resolved measurements from world-class scullers ([LE26]; digitised
2026-09-14).* Legge et al. (2026) publish group-mean curves over the cycle for
13 men (4.91 m/s, 36.7 spm) and 12 women (4.40 m/s, 34.1 spm). The curves are
gate force per gate, stretcher force and boat acceleration. They were digitised
from the raster figures (`legge26/digitise_fig3.py`, `digitise_fig45.py`):
gridline calibration residual ≤ 0.9 px, and repeated panels of the same mean
agree to ≤ 11 N and ≤ 0.1 m/s². Following their Fig. 2, the catch is taken at
minimum boat acceleration: 46.5% of the cycle for the men, 46.0% for the women.

| | men | women |
|---|---|---|
| boat acceleration: minimum / zero after the catch / second peak | −14.2 m/s² / 53.2% / 4.9 m/s² at 79% | −11.0 m/s² / 52.8% / 3.9 m/s² at 78% |
| **gate force at the catch**, both gates summed (Fig. 3 is summed; SOURCES [LE26]) | **203 N** (about 102 per gate) | **154 N** (about 77 per gate) |
| gate force 20% / 10% / 5% of the cycle before the catch | −40 / 47 / 131 N | −24 / 32 / 105 N |
| time from the catch to 196 N | 0 s | 0.044 s |
| catch to peak gate force | 0.379 s (1194 N) | 0.406 s (916 N) |
| drive, catch to gate force back at zero | 0.486 of the cycle, 0.794 s | 0.490, 0.862 s |
| peak / mean gate force over that drive | 1.61 | 1.68 |
| **stretcher force at the catch** | **426 N** | **335 N** |
| stretcher leads gate force to 300 N by | 0.110 s | 0.113 s |
| stretcher and gate forces converge | by about 52% of the cycle | by about 54% |

- **The gate is loaded before the drive.** Gate force rises from about −40 N a
  fifth of a cycle before the catch to 150–200 N *at* the turning point. So the
  model's gate force, zero until the blade enters, cannot be compared with a
  196 N threshold without that pre-load. By [H20]'s rule these scullers' catch
  slip is 0 to a few degrees. Part of the model's catch "miss" is what the
  instrument counts. What the pre-load is (the blade touching the water before
  the turning point, the hands already loading the handle, the oar's own
  deceleration) is not separable from these curves. The oar's inertia alone is
  worth about 30–40 N per scull.
- **The body is driven through the feet into the catch.** At the catch the
  stretcher carries 184–229 N more than the gate, and the difference closes by
  mid-drive. That excess is what accelerates the rower's body, and it does not
  pass through the handle. It is direct support for the phase 4.3 hypothesis
  that the dynamic oar wrongly charges the body's acceleration to the handle
  torque.
- **The measured drive is 0.49 of the cycle.** At similar rates the model's is
  0.555–0.585 (TRACKING's drive-fraction item), and its catch to peak is
  0.56–0.63 s against 0.38–0.41 measured.
- *Model at [LE26]'s speeds* (`legge26/model_vs_legge.py`,
  `compare_shapes.py`). No power is published, so torque was matched to the
  measured speed. Research profile, the rower's mass and stature set to each
  cohort's, 20 °C water from [ITTC11]. Per-gate force comes from the signed
  balances; [LE26]'s summed curve is halved. One time base from the catch:

  | | power needed | peak per gate | at the catch | catch to peak | shape rms | min boat accel. | accel. zero after catch | accel. rms |
  |---|---|---|---|---|---|---|---|---|
  | men, [LE26] | ([K00] 489 W) | 597 N | 101 N | 0.379 s | — | −14.2 m/s² | 0.069 of cycle | — |
  | men, model default | 523 W | 715 N | 0 | 0.481 s | 0.366 | ~~−11.2~~ **−9.9** | **0.143** | 3.0 m/s² |
  | men, model cr06 | 519 W | 641 N | 0 | 0.476 s | 0.335 | ~~−11.2~~ −9.9 | 0.142 | 3.0 m/s² |
  | women, [LE26] | ([K00] 302 W) | 458 N | 77 N | 0.406 s | — | −11.0 | 0.069 | — |
  | women, model default | 363 W | 522 N | 0 | 0.524 s | 0.345 | ~~−9.0~~ **−7.8** | **0.141** | 2.4 m/s² |
  | women, model cr06 | 360 W | 468 N | 0 | 0.519 s | 0.317 | ~~−9.0~~ −7.8 | 0.139 | 2.3 m/s² |

  *Corrected 2026-09-14* (`model_vs_legge_airmask.py`, same build, true
  per-sample blade air mask). The struck values were evaluated with the
  blade forced into the water through the sweep catch's pre-entry phase. The
  same computation on the original CSV reproduces them (−11.2 / −9.0,
  0.143 / 0.141, rms 2.95 / 2.33). On the corrected CSV only the minimum
  moves: the zero after the catch is unchanged and rms is 2.97 / 2.35 m/s².
  Force, power, peak and timing are identical.

  - **The slow load-on shows up in the hull itself.** The measured boat is
    back to accelerating 0.069 of the cycle after the catch, with a sharp
    first peak of about 4 m/s² at 0.09. The model's stays decelerating twice
    as long, to 0.14, has no first peak, and its catch dip is ~~20%~~ **29–30%**
    shallower (corrected for the air-mask artefact; the late return and the
    missing first peak are unchanged).
  - **The force comes on late and runs long.** The measured force reaches
    about 450 N (men) per gate by 0.10 of the cycle. The model's is near zero
    until the blade enters at about 0.04, is about 200 N at 0.13, and peaks
    0.10–0.12 s late and 7–20% high. It is still pulling near the finish,
    where the measured boat's acceleration has fallen to zero. Normalised
    shape error over the drive is 0.32–0.37 of peak, most of it timing. The
    cr06 shape trims the peak and the error slightly, but it does not move
    the start.
  - **Three independent measures now agree on the same defect:** [H20]'s
    slips, [LE26]'s force curve, and [LE26]'s boat acceleration. Together with
    the stretcher lead, it points at phase 4.3.
  - **Recovery.** The model's recovery acceleration also differs: a dip at
    −0.33 of the cycle and a peak at −0.20, against [LE26]'s single broad peak
    at −0.26. That is the prescribed, ergometer-derived crew timing, TRACKING's
    kinematics defect.
  - **Power.** At these speeds the model needs 519–523 W (men) and 360–363 W
    (women), against [K00]'s handle power at the same rates of 489 and 302 W:
    7% and 20% more.
  - Small steps at the catch and the finish in the model's curves are the
    oar's reset and held finish, not digitisation.

  *The two candidate fixes against the same curves (`legge26/probe_vs_legge.py`).*
  Three builds at [LE26]'s speeds, torque matched to speed:
  - **standard**, the research model as it is;
  - **oar only**, the body's reflected inertia off the oar balance, so the
    pull acts as handle force and the clock crew carries the body on the hull;
  - **oar + mass**, oar only plus Patton blade added mass.

  | | accel. zero after catch | first peak | gate force at 0.05 / 0.10 cycle | catch to peak | shape rms | power |
  |---|---|---|---|---|---|---|
  | men, [LE26] | 0.069 | 4.14 m/s² | 208 / 416 N | 0.379 s | — | — |
  | men, standard | 0.143 | 0.76 | 5 / 35 N | 0.481 s | 0.366 | 523 W |
  | men, oar only | 0.137 | 1.59 | 22 / **145 N** | 0.443 s | **0.208** | 436 W |
  | men, oar + mass | 0.138 | 1.32 | 29 / 115 N | 0.494 s | 0.280 | 455 W |
  | women, [LE26] | 0.069 | 3.49 | 157 / 315 N | 0.406 s | — | — |
  | women, standard | 0.141 | 0.79 | 6 / 37 N | 0.524 s | 0.345 | 363 W |
  | women, oar only | 0.135 | 1.38 | 17 / **109 N** | 0.482 s | **0.222** | 335 W |
  | women, oar + mass | 0.137 | 1.14 | 23 / 86 N | 0.544 s | 0.299 | 320 W |

  *Checked 2026-09-14 against the air-mask artefact* (`probe_vs_legge_airmask.py`,
  2.7 kg oar as recorded). Every number in this table is unchanged. Only the
  catch minimum, not tabulated here, moves: standard and oar only
  −11.5 → −9.9 m/s² (men) and −9.3 → −7.8 (women); oar + mass
  −10.0 → −9.9 and −7.9 → −7.8.

  - **Taking the body off the oar fixes much of the force curve.** Shape
    error falls about 40%, the force at 0.10 of the cycle quadruples, and the
    peak comes 0.04 s earlier. The power needed for the same speed falls
    8–17%, which is the body energy the standard build charges and discards.
  - **Added mass makes the force curve worse**, later and flatter.
  - **Neither moves the boat's acceleration.** It still returns above zero at
    0.135–0.138 of the cycle against a measured 0.069, with a first peak a
    third to two fifths of the measured one. So the hull's slow catch is *not*
    mainly the oar balance. Near the catch the hull feels the crew's own
    reversal most, and that is prescribed from ergometer kinematics
    (TRACKING's kinematics defect). The mismatched recovery shape points the
    same way.

  *Checked, and it is the crew (`legge26/catch_accel_split.py`).* The
  model's surge acceleration around the catch was split into contributions from
  the simulator's own `ForceBreakdown`. Each force along the velocity was divided
  by the effective surge mass, so the parts sum to the total. Standard build,
  men (women the same pattern), m/s²:

  | fraction of cycle from catch | crew reaction | blade | drag | model | [LE26] |
  |---|---|---|---|---|---|
  | −0.10 | −4.5 | 0.0 | −1.0 | −5.5 | −4.3 |
  | −0.05 | −8.3 | 0.0 | −0.8 | −9.1 | −8.2 |
  | 0.00 | −9.2 | 0.0 | −0.7 | −9.8 | **−14.2** |
  | 0.05 | −8.8 | 0.0 | −0.5 | −9.3 | −6.0 |
  | 0.07 | −7.7 | 0.02 | −0.4 | −8.1 | **+0.4** |
  | 0.10 | −4.9 | 0.09 | −0.4 | −5.2 | **+4.0** |
  | 0.20 | +3.7 | 1.3 | −0.3 | +4.7 | +2.4 |

  - **The approach to the catch is right.** To 0.05 of the cycle before it,
    the crew term tracks the measured deceleration within about 1 m/s².
  - **The reversal is wrong.** Measured, the boat dips to −14.2 m/s² at the
    catch and swings to +4.0 within 0.10 of the cycle, about 0.16 s. The
    model's crew term holds a broad −9 m/s² plateau through the catch, is
    still −4.9 at 0.10, and crosses zero only at 0.14 (women 0.141).
  - **The blade is negligible there.** It is under 0.5 m/s² until 0.14 of the
    cycle, so no blade or handle-force change can make the measured swing: the
    crew term is ten times larger.
  - **The measured catch is sharper, not later.** Model and measurement both
    have their minimum at the catch; the ergometer-fitted body reverses too
    gently. So the hull's catch is the kinematics defect ("The drive is
    18–28% too long, and the cause is the ergometer"), not the oar. It sets a
    second target for phase 4.3, the body's reversal, alongside the handle-force
    split.
  - The split is undefined for an instant where the total acceleration
    crosses zero (men, 0.14), because the effective mass blows up; nothing
    else is affected.

  *The body itself, against a measured on-water body (`cr06/traces_fig3_body.py`,
  `model_body_vs_cr06.py`).* [CR06] Fig. 3 carries measured leg displacement
  (seat relative to foot) and back displacement (shoulder relative to hip) for
  their women's single, T = 1.94 s. Both were read exactly from the figure's
  vector paths (grid residual ≤ 4 × 10⁻⁴ s, 2 × 10⁻⁴ m). The model's chain,
  catalogue single at the same period, gives hip − ankle and shoulder − hip,
  aligned at the leg minimum (the catch):

  | | [CR06], measured | model |
  |---|---|---|
  | leg acceleration at the catch | **12.0–15.4 m/s²**, over a 30× range of spline smoothing; down to about 4 by 0.05 of the cycle | **6.9 m/s²**, analytic; flat through 0.05, 5.9 at 0.08 |
  | leg velocity, 0 to half its drive peak | 0.075–0.078 s | 0.102 s |
  | leg displacement at 0.05 / 0.10 / 0.15 of the cycle (no smoothing) | 0.039 / 0.122 / 0.229 m | 0.033 / 0.128 / 0.262 m |
  | back: 25% / 50% / 75% of its drive range reached at | 0.39 / 0.585 / 0.662 s | **0.287 / 0.459** / 0.637 s |
  | back range over the drive | 0.398 m | **0.516 m** |

  - **The legs reverse 1.7–2.2× more sharply than the model's.** The measured
    body has a short acceleration spike at the catch; the model has a broad,
    gentle plateau. That is the same pattern as the hull: a measured
    −14.2 m/s² dip against the model's −9 m/s² plateau. The leg travel itself
    agrees to millimetres; it is the shape of the reversal that is wrong.
  - **The trunk opens too early and too far.** It is 0.10–0.13 s early at 25%
    and 50% of its swing and travels 30% further. The measured rower swings
    the back in the late drive; the ergometer-fitted chain swings it through
    mid-drive. That is a sequencing defect in the prescribed kinematics, and it
    shapes the model's mid-to-late drive surge too.
  - This is one athlete, a women's single, but consistent in size and
    sharpness with [LE26]'s hull dips for 25 world-class scullers. With the
    split above, it closes the chain from hull to body: the model hull's slow
    catch is the prescribed body's gentle leg reversal.

  *Can the existing sequencing warps retime it? The trunk, yes; the catch, no
  (`cr06/sequencing_grid.py`).* `SegmentSequencing` (shank, thigh, trunk) is the
  existing within-phase warp. It is `SYNCHRONOUS` (zero) everywhere, and SOURCES
  §30's calibrated value was never adopted. The rower was rebuilt with legs
  (shank = thigh) from 0 to 0.25 and trunk from 0 to −0.25, kinematics only,
  and scored against [CR06]'s measured body:

  | legs | trunk | leg accel. at catch | 0 → half leg velocity | back 50% | leg shape rms | back shape rms |
  |---|---|---|---|---|---|---|
  | [CR06] | | 14.1 m/s² | 0.077 s | 0.585 s | — | — |
  | 0 | 0 (default) | 6.9 | 0.103 s | 0.460 s | 0.053 | 0.138 |
  | 0 | −0.15 | 6.9 | 0.103 s | **0.583 s** | 0.053 | **0.068** |
  | 0.05 | −0.15 | 6.4 | 0.092 s | 0.587 s | 0.094 | 0.070 |
  | 0.10 | −0.15 | 5.7 | 0.089 s | 0.593 s | 0.135 | 0.075 |
  | 0.15 | −0.15 | 5.0 | 0.087 s | 0.597 s | 0.180 | 0.078 |

  - **A trunk lag of −0.15 fixes the trunk's timing.** Its 50% point lands at
    0.583 s against 0.585 s, and the back shape error halves, 0.138 → 0.068.
  - **A leg lead makes the catch gentler, not sharper.** Leg acceleration at
    the catch falls from 6.9 to 4.7 m/s² as the warp grows, and the leg shape
    worsens. The warp moves leg motion earlier in the drive without
    sharpening the reversal itself.
  - **18 of 36 combinations are unreachable.** Every leg lead without enough
    trunk lag leaves the hands short of the handle in the early drive
    (stroke phase 0.13–0.17).
  - **The gentle leg reversal is structural, not a timing setting.** The body
    is Caplan & Gardner's four common keyframes fitted with a few Fourier
    harmonics. A smooth low-harmonic fit through four instants cannot make a
    14 m/s² spike that is gone by 0.05 of the cycle. It can be retimed, not
    sharpened.
  - So phase 4.3's hull target belongs to the body's representation: a
    measured on-water joint trajectory, or a body driven by joint torques
    whose catch reversal comes out of the stretcher and blade loads. No warp
    of the present kinematics reaches it.
  - *Hull test of the trunk retiming at [LE26]'s speeds* (legs 0, trunk
    −0.15; `legge26/retimed_body_vs_legge.py`):

    | | accel. zero after catch | first peak | accel. rms | gate shape rms | power |
    |---|---|---|---|---|---|
    | men, [LE26] | 0.069 | 4.14 m/s² | — | — | — |
    | men, standard | 0.143 | 0.76 | ~~3.01~~ 3.04 | 0.366 | 523 W |
    | men, trunk retimed | 0.146 | 0.37 | ~~2.87~~ **2.91** | 0.344 | 534 W |
    | men, oar only | 0.137 | 1.59 | ~~3.00~~ 3.03 | 0.208 | 436 W |
    | men, retimed + oar only | 0.139 | 1.13 | ~~2.91~~ 2.94 | **0.203** | 432 W |
    | women, [LE26] | 0.069 | 3.49 | — | — | — |
    | women, standard | 0.141 | 0.79 | ~~2.38~~ 2.40 | 0.345 | 363 W |
    | women, trunk retimed | 0.144 | 0.46 | ~~2.22~~ **2.24** | 0.326 | 367 W |
    | women, oar only | 0.135 | 1.38 | ~~2.33~~ 2.35 | 0.222 | 335 W |
    | women, retimed + oar only | 0.137 | 0.98 | ~~2.18~~ **2.20** | **0.218** | 330 W |

    *Corrected 2026-09-14* (`retimed_body_vs_legge_airmask.py 0 -0.15`, 2.7 kg
    oar as recorded, true blade air mask). Only accel. rms moves (struck
    values were evaluated with the blade forced into the water before
    entry). The catch minima become −9.9 / −10.3 m/s² men and −7.8 / −8.2
    women, standard / retimed.

    - **Trunk timing trims the hull error ~~5–7%~~ 4–7% and moves no landmark.** The
      catch zero stays at 0.14–0.15 of the cycle, and the first peak shrinks.
    - **It trades one mismatch for another.** It flattens the recovery hump
      the synchronous body had in the wrong place. But it adds a late-drive
      surge of about 5 m/s² near 0.45 of the cycle, where the measured boat is
      near zero: the trunk now swings into the finish in one go.
    - **The two fixes are complementary.** Body off the oar fixes the force
      curve; trunk retiming trims the hull. Together they give the best of
      both columns, and the catch is still twice as slow as measured.
    - This confirms the grid: the timing warps reach the trunk, and nothing
      but a changed body representation reaches the catch. Not adopted: a
      trunk warp calibrated to one athlete is a fitted number, and it moves
      the error rather than removing it.

  *The decisive test: the body driven on a MEASURED leg time-law
  (`legge26/warped_body_vs_legge.py`).*
  - **Method.** The model's own body (geometry and masses kept) was driven
    along a phase map T(t). T was chosen so its leg displacement follows
    [CR06]'s measured on-water leg curve as a fraction of the cycle:
    x = x(T), v = v(T) T′, a = a(T) T′² + v(T) T″. The simulator's
    `crew_field` was replaced on the instance, which reaches both the mass
    matrix and the force breakdown. The body is off the oar balance, the
    torque is matched to [LE26]'s speed, and the variants are with and without
    the trunk lag.
  - **A first run is void for magnitudes, and its timing is withdrawn.** It
    warped raw digitised points with a lightly smoothed map (λ 2 × 10⁻⁷).
    T″ turned every wiggle into ±15–25 m/s² of hull acceleration and a
    −32 m/s² catch spike. Its "zero after the catch at 0.070–0.072" (against
    [LE26]'s 0.069) was noise crossing zero, not the catch. Its outputs are
    kept as `*_noisy_lam2e-7.*`.
  - **The clean run's smoothing was chosen by kinematics alone**, before any
    hull result: λ = 10⁻⁴ gives warped leg acceleration at the catch 19.4
    and 15.5 m/s², against [CR06]'s 14.1 scaled to [LE26]'s periods, 19.9 and
    17.1. Roughness falls 30-fold.

  | | accel. zero after catch | first peak | catch dip | accel. rms | gate shape rms |
  |---|---|---|---|---|---|
  | men, [LE26] | 0.069 | +4.14 | −14.2 | — | — |
  | men, oar only (smooth body) | 0.137 | +1.59 | ~~−11.5~~ −9.9 | ~~3.00~~ 3.03 | 0.208 |
  | men, leg-warped | **0.165** | **−1.35** | ~~−19.1~~ **−17.8** | ~~3.18~~ 3.17 | 0.202 |
  | men, leg-warped + trunk | 0.168 | −1.40 | ~~−19.3~~ −18.6 | ~~3.63~~ 3.62 | 0.200 |
  | women, [LE26] | 0.069 | +3.49 | −11.0 | — | — |
  | women, oar only | 0.135 | +1.38 | ~~−9.3~~ −7.8 | ~~2.33~~ 2.35 | 0.222 |
  | women, leg-warped | **0.162** | **−0.90** | ~~−14.7~~ **−14.1** | ~~2.65~~ 2.64 | 0.217 |
  | women, leg-warped + trunk | 0.165 | −0.97 | −14.8 | 2.99 | 0.213 |

  *Corrected 2026-09-14* (`warped_body_vs_legge_airmask.py`, 2.7 kg oar as
  recorded, true blade air mask). Struck values were evaluated with the blade
  forced into the water before entry. The zero after the catch, the first
  peak and the gate shape are unchanged.

  - **The measured leg reversal fixes the dip's sharpness and overshoots its
    depth.** The broad smooth-body plateau (now −9.9 / −7.8 m/s² at its
    lowest) becomes a narrow spike at the catch, like [LE26]'s, but
    ~~34%~~ **25–28%** too deep.
  - **It does not fix the return; it delays it.** After the dip the boat
    stalls near −3 m/s² from 0.05 to about 0.12 of the cycle, crosses zero at
    0.162–0.168 (the smooth body: 0.14) and never has a positive first peak.
    The measured boat is at +4 m/s² by 0.09.
  - **The return needs blade propulsion.** Once the legs have reversed, the
    body accelerating toward the bow pushes the hull back. The hull turns
    positive only when blade force exceeds that. [LE26]'s gate force per side
    is about 208 N at 0.05 and 416 N at 0.10 of the cycle; the model's, with
    the body off the oar, is 22 and 145 N.
  - **Correction to the decomposition above.** Its bullet "no blade or
    handle-force change can make the measured swing" compared the crew term
    with the *model's* too-weak blade. The measured swing needs **both**: the
    sharp body reversal makes the dip, and a fast blade load makes the return
    and the first peak.
  - **One athlete's recovery does not transfer.** [CR06]'s recovery,
    compressed to [LE26]'s period, puts a +8 to +11 m/s² surge near −0.3 of the
    cycle and a finish spike near 0.5 that [LE26] does not have. So the rms
    error is worse even where the catch dip is right.
  - *Next test:* the warped body together with a handle force following
    [LE26]'s measured time curve from the catch. The two measured inputs
    together should reproduce the dip, the return and the first peak if
    nothing else is missing.

  *Both measured inputs (`legge26/measured_inputs_vs_legge.py`).* The handle
  torque was imposed as a function of time, following [LE26]'s per-gate force
  curve from the catch. Handle force = gate / (1 + r_h/ℓ), clipped at zero,
  scaled to reach [LE26]'s speed. It was run with the smooth body and with the
  body on [CR06]'s measured leg time-law, oar-only balance in both:

  | | accel. zero after catch | first peak | catch dip | accel. rms | gate shape rms | force scale |
  |---|---|---|---|---|---|---|
  | men, [LE26] | 0.069 | +4.14 | −14.2 | — | — | — |
  | men, measured force | **0.131** | **+2.18** | ~~−11.5~~ −9.9 | ~~2.85~~ **2.87** | ~~0.070~~ **0.063** | 0.87 |
  | men, measured force + body | 0.160 | −0.81 | ~~−19.1~~ −17.9 | ~~3.13~~ 3.18 | ~~0.094~~ 0.061 | 0.86 |
  | women, [LE26] | 0.069 | +3.49 | −11.0 | — | — | — |
  | women, measured force | **0.129** | **+1.97** | ~~−9.3~~ −7.8 | ~~2.22~~ **2.24** | **0.059** | 0.92 |
  | women, measured force + body | 0.155 | −0.34 | ~~−14.8~~ −14.2 | ~~2.48~~ 2.47 | 0.057 | 0.91 |

  *Corrected 2026-09-14* (`measured_inputs_vs_legge_airmask27.py`, the 2.7 kg
  oar these rows used, at T/160 with the true blade air mask). The struck
  values came from one run at the default step (T/80), evaluated with the
  blade forced into the water before entry.
  - **Catch minimum:** moves by the air mask alone.
  - **Gate shape error:** moves with the step, since gate force comes from
    in-water samples.
  - **Unchanged:** zero after the catch, first peak and speed-matched power
    (within 1%).

  - **The measured force time-law is the best build so far.** First peak
    +2.0–2.2 m/s² (against 1.4–1.6 for oar only) and acceleration rms
    2.2–2.9. It reaches [LE26]'s speed with 87–92% of their force.
  - **Part of the return is lost at the blade's entry.** The sweep catch holds
    the blade out until about 0.04 of the cycle, where the force steps in,
    whereas [LE26]'s gates carry about 100 N at the catch itself.
  - **Adding the measured leg time-law makes it worse.** The sharp reversal
    pushes the hull back harder after the catch than the measured blade load
    offsets. The dip is ~~34%~~ **26–29%** too deep, and there is no positive
    first peak.
  - **If the two inputs were consistent, the hull could not miss**: blade,
    drag and crew momentum are all this model has. The candidate: the model
    body's moving mass is too great. Its legs agree with [CR06] to
    millimetres, but its trunk travels 30% further (0.516 against 0.398 m;
    ratio 0.77), about the size of the ~~34%~~ 26–29% overshoot.
  - **Tested and rejected** (`measured_inputs_vs_legge.py 0.77`). The head,
    upper and mid trunk and arms had their velocity and acceleration relative
    to the lower trunk scaled by 0.77, with the legs untouched:

    | | accel. zero after catch | first peak | catch dip | accel. rms |
    |---|---|---|---|---|
    | men, force + body | 0.160 → **0.157** | −0.81 → −0.57 | −17.9 → **−17.6** | 3.18 → 2.78 |
    | men, force only | 0.131 → 0.129 | +2.18 → +2.43 | −9.9 → −9.7 | 2.87 → 2.78 |
    | women, force + body | 0.155 → 0.152 | −0.34 → −0.15 | −14.2 → −13.9 | 2.47 → 2.15 |
    | women, force only | 0.129 → 0.127 | +1.97 → +2.17 | −7.8 → −7.6 | 2.24 → 2.16 |

    *Corrected 2026-09-14* (`measured_inputs_vs_legge_airmask27.py` with and
    without `0.77`: 2.7 kg oar, T/160, true blade air mask). The first
    version, −19.1 → −18.8 and 3.13 → 2.74 men, was at the default step with
    the blade forced into the water before entry. The conclusions below
    hold as written: the dip moves 0.3 m/s², and rms falls 12–13%. Any
    number quoted below from the first version is superseded by this
    table.

    - **The dip and the return barely move.** The catch reversal is carried
      by the legs, hips and lower trunk, not the upper body. The rms error
      falls 12–13%, mostly from a smaller recovery surge: real but secondary.
    - **The likelier cause is mixing athletes.** The body law is one women's
      single at 30.9 spm ([CR06]), and the force and hull are 25 elite
      scullers at 34–37 ([LE26]). Scaling one athlete's leg reversal by
      (1.94/P)² to a faster rate is an assumption, and the probable source of
      the over-deep dip.
  - *Next: a self-consistent test.* [CR06] Fig. 3 carries one athlete's body,
    handle force and boat velocity from the same stroke. Driving the model
    with her body and force time-laws at her own rate, and scoring the
    predicted boat *velocity* against her measured one, removes both the
    cross-athlete assumption and differentiation noise.
  - **Result: the model predicts her boat** (`cr06/self_consistent_cr06.py`).
    Setup:
    - **Rig:** [CR06] Table 1 (75 kg rower, 19.7 kg boat, 1.2 kg scull,
      s 0.83, ℓ 1.805 m) with her measured arc (60.49 / −44.35°).
    - **Rate:** T = 1.94 s. The model's own drive-fraction law gives 0.462
      against her 0.461, so it is left alone.
    - **Handle torque:** her measured `F_hand(t)` × s. Fig. 3's force is
      both hands summed (SOURCES, [CR06]: power 260 against 251 W of drag,
      and the elite-women magnitude from [LE26]), so each oar takes half.
    - **Stature:** 1.787 m. [CR06] gives none, but at that stature the
      model's leg travel is 0.582 m against her measured 0.581.
    - **Nothing fitted:** force scale 1, oar-only balance, half the default
      step.

    | build | mean speed | error | v min / max | velocity rms | power |
    |---|---|---|---|---|---|
    | [CR06] measured | 4.191 | — | 3.06 / 5.13 | — | 260 W implied |
    | summed, smooth body | 4.087 | −2.5% | 2.59 / 4.87 | 0.203 | 275 W |
    | **summed, her measured leg** | **4.101** | **−2.2%** | 2.79 / 5.21 | **0.143** | 277 W |
    | per oar, her measured leg | 5.674 | +35.4% | 4.13 / 6.72 | 0.307 | 530 W |

    - **Speed:** predicted to 2.2% from her force and body alone. This
      validates the hull, blade and oar dynamics together at one operating
      point. The summed reading was chosen on the power and magnitude checks
      before this run finished; per oar, the model refuses it independently
      (+35%).
    - **Oar angle is predicted too.** It is a dynamic state, driven by the
      imposed torque against blade slip. It follows her measured angle
      within a few degrees through the drive and reaches the finish at
      0.455 of the cycle, against her release at 0.461. Per oar, the drive
      is over by 0.36.
    - **Her leg time-law is worth 30% of the velocity-trace error** (0.203 to
      0.143 m/s), mostly on the catch dip and the recovery peak.
    - **The catch dip is still too deep**, 2.79 against 3.06 m/s, with every
      input from one athlete, one stroke, at her own rate. So
      mixing athletes was not the main cause of the [LE26] overshoot. What is
      left: the trunk (model back travel 0.513 against her 0.398 m, and not
      on her time-law), the catalog hull shape, and the catch transition.
    - Two small ripples in mid-recovery (0.50, 0.63) come from the leg warp,
      not from the data.
    - **Settled, and the dip's timing is right.** The last eight strokes agree
      to 1 mm/s (4.1015 to 4.1005). The minimum falls at 0.147 of the cycle
      against her 0.143. Only its depth is wrong.
    - **Her back travel, one-athlete version** (`self_consistent_back_cr06.py`;
      upper body relative to the lower trunk ×0.776 = 0.398 / 0.513 m):
      4.103 m/s (−2.1%). The recovery peak comes to 5.10 against her 5.13,
      and the velocity rms falls a further 20%, 0.143 to **0.115 m/s**. The
      catch minimum moves 2.79 to 2.82 against 3.06. So as with [LE26], the
      trunk's excess travel shapes the recovery, not the catch.
    - *Next:* the body on her clock. The leg warp put her leg minimum at the
      model's time (0.993 of the cycle), not hers (0.004), so the body
      reversed about 21 ms before the force. And the trunk is not on her
      back time-law: it comes forward 32 ms late and opens 62 ms early
      (`alignment_cr06.py`).
    - **Leg on her clock** (`self_consistent_body_cr06.py`): 4.105 m/s
      (−2.1%), velocity rms 0.143 → **0.118 m/s**. The alignment alone is
      worth 17%. The minimum is still 2.81 m/s, now at 0.155.
    - **Ruled out: hull added mass.** Strip-theory surge added mass on this
      hull is 0.64 kg, which is [CR06]'s own 0.0065 of displacement.
    - **Partly: blade entry.** Under the sweep catch the blade enters at
      0.084 s (58.2°, 0.044 of the cycle). Her force before that, 5.5 of
      282 N·s over the drive (2%), is never applied, and it falls exactly
      where the dip forms. Over about 97 kg of boat, rower and oars that is
      worth roughly 0.06 m/s, about a fifth of the dip's excess
      (`catch_entry_cr06.py`). **Bounded:** the rest catch, which loads her
      force from t = 0, lifts the minimum from 2.81 to 2.87 m/s (the
      0.06 estimated) and the speed to 4.154 (−0.9%). But it ends the drive
      at 0.430 of the cycle against her release at 0.461, so it is a bound,
      not a fix (`rest_catch_bound_cr06.py`).
    - **The trunk's timing is the largest remaining lever.** With the leg on
      her clock and the upper body following her measured back
      displacement in time (the model's travel kept): 4.111 m/s (−1.9%),
      catch minimum **2.92 at 0.143** (hers 3.06 at 0.143), recovery peak
      5.15 against 5.13. Velocity rms **halves**, 0.118 → **0.074 m/s**,
      and is 0.203 → 0.074 from the smooth body. Measured from the first
      measured-leg build (minimum 2.79, 0.27 m/s too deep), her clock and her
      trunk timing remove 0.13 (0.02 and 0.11). Blade entry is worth about
      0.06 more; about 0.08 is left.
    - **Her whole measured body: the hull follows her boat.** Leg on her
      clock, trunk on her back time-law *and* her back travel (×0.776):
      4.109 m/s (−1.9%), minimum 2.93 at 0.143, recovery peak 5.09 against
      5.13, velocity rms **0.035 m/s**.

      | body | velocity rms | catch minimum |
      |---|---|---|
      | smooth catalog body | 0.203 | 2.59 |
      | + her leg time-law | 0.143 | 2.79 |
      | + on her clock | 0.118 | 2.81 |
      | + her trunk timing | 0.074 | 2.92 |
      | + her trunk travel | **0.035** | 2.93 |
      | [CR06] measured | — | 3.06 |

      - **The recovery is solved.** Five-sixths of the velocity-trace error
        was the body, and the three measured body features remove it: leg
        time-law, trunk timing, trunk travel. Travel shapes the recovery
        peak, and timing shapes the catch.
      - **What remains is the catch: 0.13 m/s too deep, 0.05–0.20 of the
        cycle, with the right timing.** The blade entry bound covers about
        0.06 of it. The rest is where 4.3's stretcher-driven catch and early
        blade load must act.
      - **For 4.3, the catalog body is a representation problem, not a data
        problem.** Driven on one athlete's measured leg and back, the model
        reproduces her hull through the stroke. Its hull, blade and oar
        dynamics are not the gap.
  - **Every rower is built from de Leva's MALE table** (found 2026-09-14).
    `RowerAnthropometry(sex="male")` is the default, and nothing in `coxswain/`
    passes a sex: not `catalog`, not `viz/menu.py:449` (the game's lineups),
    not the roster path. That includes the Women's Veteran 60+ four the
    project is built around, the women's squad boats, the [LE26] women and
    [CR06]'s woman. The roster knows its squad is "women" (it uses that for
    assumed stature), but `Rower`/`Lineup` carry no sex.
    - **Measured on [CR06]'s woman** (`cr06/female_segments_cr06.py`,
      T/320). With the female table, stature re-anchored to her leg
      travel is 1.758 m (was 1.787). Back travel is 0.516 m, ratio 0.771
      (was 0.775). Each thigh is 11.1 kg, and the thigh's centre of mass
      sits nearer the hip.
    - **Smooth body:** 4.088 m/s against 4.087, velocity rms 0.198
      against 0.203, catch minimum 2.60 against 2.59. The kinematics
      barely move, because stature is anchored to the measured leg
      travel.
    - **Whole measured body:** 4.112 m/s (−1.9%) against 4.109. Catch
      minimum 2.94 at 0.145 against 2.93, recovery peak 5.05 against 5.09,
      velocity rms **0.032** against 0.035 m/s. Settled to 0.1 mm/s.
    - **So the one-athlete conclusions stand, slightly better on the right
      table.** The catch dip is unchanged, so the male table is not part of
      the remaining catch gap. It matters for anything that reads segment
      masses directly, which is what step 4.3's joint torques will do, so
      her runs use the female table from here on.
  - **Step 4.3, first rung: the stretcher force** (2026-09-14). The body's
    momentum balance along the boat, with the seat frictionless:
    stretcher force = rower mass × absolute centre-of-mass acceleration +
    handle pull along the axis.
    - **From her data through [CR06]'s own body model**
      (`cr06/stretcher_from_her_data_cr06.py`; [CR06] eq. 1, and eq. 5 with
      r = 0.4, i.e. all 75 kg at the seat plus 0.4 × back; smoothing weight
      3×10⁻⁶ to 3×10⁻⁵). *Correction 2026-09-14: first recorded as "no
      model". Eq. 5 is a model, and it overstates the acceleration of her
      centre of mass (below).*
      - **Catch landmark:** [LE26]'s landmark, minimum boat acceleration, is
        −8.2 to −8.8 m/s² at +0.009 to +0.021 s after her maximum oar angle.
      - **At the landmark:** stretcher **408–448 N**, summed gate force
        34–36 N. Her absolute acceleration is +5.2 to +5.7 m/s² (boat −8.8,
        legs +12.0, back 0.4 × 4.5).
      - **Lead:** the stretcher reaches 300 N 0.02 s *before* the landmark,
        the gate force at 0.21 s after it, a lead of **0.23 s**.
      - **Peaks:** stretcher 675–726 N against gate 792 N, a ratio of
        0.85–0.92.
    - **That is [LE26]'s structure.** Their world-class women have 335 N
      stretcher against 154 N gate at the catch, stretcher leading (men:
      0.11 s), and a peak ratio of 0.94. One athlete agrees with a
      different cohort on all three, so the target is real, not a quirk of
      either dataset.
    - **The model fails it.** On her validated stroke
      (`cr06/stretcher_from_balance_cr06.py`: female table, whole measured
      body, T/320):
      - **Catch (t = 0):** stretcher **33 N** against 34 N gate, ratio 0.98.
      - **Timing:** the stretcher reaches 300 N 0.017 s *after* the gate.
      - **Peak:** ratio 0.89, which does agree.

      The model's rower has almost no absolute acceleration at the catch,
      where hers has +5 m/s². The hull velocity trace still matches hers to
      0.032 m/s rms.
    - **Split, part 1: the body model** (`cr06/catch_relative_acc_cr06.py`,
      body field only).
      - **Relative acceleration:** at the landmark, the 12-segment body's
        centre of mass accelerates at **12.40 m/s²** relative to the hull,
        against 14.20 from eq. 5 on her data. It lies below eq. 5 at every
        instant from −0.10 to +0.10 s.
      - **Contributions:** legs 4.03, trunk and head 7.36, arms 1.00.
      - **Not timing:** the model's lower trunk tracks her leg acceleration
        to within 0.5 m/s².
      - **Cause:** mass distribution. The shanks, part of each thigh and the
        arms do not move with the seat, which eq. 5's point mass assumes.
    - **That worth:** about 135 N of the gap. The segmental body is the more
      faithful centre of mass, so her stretcher at the catch is better
      estimated as 75 × (−8.55 + 12.40) + 24 ≈ **310 N**. That is still
      ~9× the gate force, and close to [LE26]'s *directly measured* 335 N
      for world-class women. **The target stands.**
    - **Part 2: the model's 33 N was an evaluation artefact** (2026-09-14).
      The script took hull acceleration from `sim.derivative` after setting
      `sim._in_air` all-False. That puts the blade in the water through the
      sweep catch's pre-entry phase (0–0.042 of the cycle, 53 samples),
      adding braking the simulation never applied. The books caught it:
      ∫M a dt = −3.96 N·s over a stroke whose velocity returns to its start.

      | hull acceleration | minimum | books over the stroke | stretcher at the catch |
      |---|---|---|---|
      | blade forced into the water (wrong) | −12.49 at 0.000 | −3.964 N·s | 33 N |
      | true per-sample air mask | −10.46 at 0.002 | 0.003 N·s | **190 N** |
      | gradient of the simulated velocity | −10.46 at 0.002 | 0.000 N·s | 190 N |

      - The two correct methods agree to 0.05 m/s² everywhere. The forced
        one is off by up to 2.07 m/s² at the catch.
      - **Corrected result:** the model's stretcher at the catch is **190 N**,
        against her ~310 N (segmental body) and [LE26]'s measured 335 N.
        Gate force is 34 N, so the stretcher leads. The ~120 N shortfall is
        the model's hull braking 1.9 m/s² harder than hers (−10.46 against
        −8.55 m/s²): the same fact as the 0.13 m/s-too-deep dip. It is
        external force, not body representation, since her 310 N already
        uses the segmental body.
  - **Step 4.3, second rung: the hip moment, top-down from the handle**
    (2026-09-14, `cr06/hip_moment_cr06.py`, `hip_moment_terms_cr06.py`).
    - **Why only the hip.** In the model's plane the seat's vertical load and
      the stretcher's vertical force share one equation. Knee and ankle
      moments are indeterminate until a foot-force direction for her is
      sourced ([BU13] ch. 8 has only men sweeping on an ergometer). The free
      body above the hip — trunk, head, arms — needs no foot data.
    - **A rigid body on her time-laws**, replacing the travel-scaled field,
      which was not a rigid chain:
      - **Hip:** from her leg channel.
      - **Trunk angle:** from her back channel, then remapped rigidly to her
        back travel: x = L cos a, x′ = x_c + K(x − x_c), a′ = arccos(x′/L),
        with L = 0.570 m and K = 0.771.
      - **Trunk masses** at fixed fractions along the link.
      - **Arms** as point masses carried by the shoulder.
    - **Checks, all passed before the moment was read:**
      1. **Kinematics round trip:** with both channels on the leg warp and
         K = 1, the field reproduces the model's own to 2×10⁻¹⁶ m,
         9×10⁻¹⁶ m/s and 7×10⁻¹⁵ m/s².
      2. **Her hull still follows:** 4.115 m/s (−1.8%), velocity rms
         **0.030 m/s**, slightly better than the non-rigid body's 0.032.
         Without the travel scaling it is 0.063.
      3. **Books close:** linear momentum −0.001 N·s over the stroke. About
         the moving hip, the analytic moment equals dH/dt + v_hip × P to
         0.4 N·m against a 93 N·m scale (rms 0.02). The stretcher at the
         catch is 186 N, matching rung 1's corrected 190 N.
    - **Result, extension moment of both hips** (per kg of 75 kg; per side
      is half):

      | instant | K = 0.771 (her travel) | K = 1 | [BU13] hip, ergometer | [BU13] L5/S1 |
      |---|---|---|---|---|
      | catch (min hull accel., 0.002) | 206 N·m, **2.74** N·m/kg | 2.95 | 2.93–4.43 | 7.82–11.87 |
      | maximum handle force (0.262) | 258 N·m, **3.45** | 3.54 | 5.36–5.52 | 11.92–12.17 |
      | peak in the drive (0.243) | 267 N·m, **3.56** | 3.67 | 5.80–5.93 | 12.99–13.67 |

      Flexion minimum −0.80 N·m/kg at 0.573, in the recovery.
    - **What it is made of** (terms sum exactly to the totals):

      | instant | handle | gravity | inertia (points + spin) |
      |---|---|---|---|
      | catch, trunk 127° | +6 N·m (23 N × 0.240 m) | +108 N·m | +89 + 2.7 N·m |
      | maximum handle force, trunk 110° | +125 N·m (549 N × 0.228 m) | +70 N·m | +61 + 2.5 N·m |

      - **The catch** is carried by the upper body's weight and the
        reversal of its motion, not by the handle.
      - **At maximum handle force** the handle is about half the moment.
        Its lever is only the hand's height above the hip, 0.23 m.
    - **Against [BU13]: pattern agrees, magnitude does not, and theirs cannot
      be the target.**
      - **Pattern:** catch below maximum handle force, and peak just before
        it.
      - **Side:** [BU13]'s tabulated hip is almost certainly one side. The
        right hip is doubled only as the pelvis input (§7.2.3.1, Fig. 7.2).
        So per side the model is about 3× lower: 1.72 against 5.4 N·m/kg at
        maximum handle force.
      - **The magnitude is out of reach.** 5.4 N·m/kg per side is ~405 N·m.
        At ~10 N/kg of handle force (their Fig. 7.7 range; ch. 8's men
        10.6), the handle gives ~86 N·m per side with this lever. The other
        ~320 N·m per side would have to come from gravity and inertia.
        This 44 kg upper body supplies ~130 N·m for *both* hips from
        weight at any trunk angle. Their L5/S1 values imply a 1.2–1.4 m
        effective lever on the handle force.
      - Bottom-up inverse dynamics accumulates error from foot centre of
        pressure, seat-force placement and finite differences. Their own
        text quotes 6–232% on peak moments, from gait.
      - **Use of [BU13] for 4.3:** pattern and order of magnitude only.
    - **Status of 4.3's rungs.**
      - **Stretcher force:** target sourced (~310 N at the catch from her
        data on a segmental body; [LE26] measures 335 N). The model gives
        190 N, short because its hull brakes 1.9 m/s² harder at the catch.
      - **Hip moment:** internally validated, statics-bounded, no
        quantitative external target yet.
      - **Knee and ankle:** blocked on a sourced foot-force direction.
        *Searched 2026-09-14* (SOURCES, "Foot-force direction on the
        water"). Sinclair et al. (2009) and Baca et al. (2007) measured
        on-water stretcher force in 3-D or in components, but for men only,
        and published no vertical values. [BU13] ch. 8 is men sweeping on an
        ergometer. Still blocked; a data request is the route.
      - **Next rung, determinate without foot data:** a forward-dynamic hip.
        Drive the trunk with the rung-2 hip torque, legs still prescribed.
        It must reproduce her trunk motion and hull to integration precision
        before any perturbation is read.
  - **Step 4.3, third rung: the trunk driven forward by the hip torque**
    (2026-09-14, `cr06/forward_hip_cr06.py`).
    - **Method.** The trunk angle becomes a state. Everything else stays as
      in rung 2: hip motion, hull acceleration, handle force, and the arms'
      offset from the shoulder. The moment balance is linear in the trunk's
      angular acceleration, which is solved exactly from two evaluations.
      Effective inertia: −8.8 to −8.9 kg·m² over the stroke, and the probe
      recovers the prescribed acceleration exactly. One-way coupling: the
      hull does not feel the forward trunk yet.
    - **A script bug, caught before any result.** The saved series carried
      a sample at phase 1.0, the same instant as phase 0. The periodic
      spline's wrap point landed 2×10⁻¹⁵ s from it, and the spline swung to
      10⁹–10¹² just past the seam. The first run blew up on it. That sample
      is now dropped, with an assertion on knot spacing.
    - **Round trip, passed:**

      | run | max trunk-angle error over the stroke |
      |---|---|
      | reconstructed moment against the saved rung-2 moment | 0.00 N·m apart |
      | A: reference torque, RK4 1000 and 2000 steps | **0.0028°** at both |
      | B: the saved rung-2 torque | **0.0147°** |

      A's error does not change with the step, so it is not integration.
      It sits at the end of the cycle, consistent with the smoothed warp
      being very slightly non-periodic at its seam.
    - **Open loop, unstable.** Run A started 0.1° off ends **72° off** after
      one stroke, a growth of 720×. That is an average e-folding time of
      about ln(720) / 1.94 s ≈ **0.29 s**: an inverted pendulum, 44 kg of
      upper body leaning over the hip on an effective inertia of 8.8 kg·m².
    - **So 4.3's torque-driven trunk needs feedback, and this sets the
      requirement.** Any stroke-tracking controller must correct an error
      that e-folds in about 0.3 s. The plan's quoted proprioceptive and
      vestibular delays, 30–100 ms, are shorter than that, but they are not
      yet sourced. *Next rung:* the same trunk with a tracking controller
      around the rung-2 torque as feedforward. Checks: the feedback torque
      it needs stays small against the feedforward, and it survives a
      sourced sensory delay.
  - **Step 4.3, fourth rung: a delayed feedback controller on the trunk**
    (2026-09-14, `cr06/tracking_hip_cr06.py`).
    - **Setup.** Hip torque = the rung-2 feedforward + a delayed PD on the
      trunk-angle error, M_fb = s(−Kp e(t−δ) − Kd ė(t−δ)).
      - *Slope:* s is the balance's own d(moment)/dα, −8.67 to −9.15
        kg·m² over the stroke.
      - *Gains, from the plant, not tuned:* Kp = ω_n² + 1/τ² with
        τ = 0.29 s (rung 3), and Kd = 2ζω_n with ζ = 0.7.
      - *Delays swept* over the sourced windows (SOURCES, "Sensory and
        reflex delays"): 0, 45, 75, 100 and 117 ms.
      - *Disturbances:* (1) a 0.1° starting offset; (2) the saved rung-2
        torque plus a 10 N·m bias, a chosen size.
    - **Sanity checks, passed.**
      - At ω_n = 20 rad/s with no delay, the offset decays to 0.00000°
        using 6.4 N·m of feedback.
      - With no feedback it grows to 72.1°, as in rung 3.
    - **Results** (max / end tracking error; peak feedback torque and its
      share of the 267 N·m feedforward):

      | ω_n | delay | 0.1° offset | torque + 10 N·m bias | held |
      |---|---|---|---|---|
      | 5 rad/s | 0–75 ms | 0.10 / 0.000°, 0.6 N·m | 3.8–3.9 / 3.3–3.5°, 22–23 N·m (8–9%) | yes |
      | 5 rad/s | 100 ms | 0.10 / 0.002° | 4.0 / 3.2°, 25 N·m (9.5%) | yes |
      | 5 rad/s | 117 ms | 0.10 / 0.013° | 4.6 / 3.0°, 30 N·m (11%) | yes |
      | 10 rad/s | 0–45 ms | 0.10 / 0.000°, 1.7 N·m | 0.7 / 0.7°, 13–19 N·m (5–7%) | yes |
      | 10 rad/s | 75 ms | 0.13 / 0.13° (not decaying) | 1.5 / 1.5°, 40 N·m (15%) | at the edge |
      | 10 rad/s | 100 ms | 8.0 / 6.3°, 235 N·m | 56 / 41°, 1640 N·m | **no** |
      | 10 rad/s | 117 ms | 60°, 1010 N·m | 91°, diverged | **no** |

    - **What it settles.**
      - **A feedback loop delayed as much as sourced trunk-muscle responses
        (90–117 ms) can hold her trunk, but only slowly.** At 5 rad/s it
        holds at every delay, and correcting a 0.1° offset costs 0.6 N·m.
        A constant 10 N·m bias, though, leaves a 3–4.6° steady error.
      - **Faster feedback buys accuracy but not delay tolerance.** At
        10 rad/s the bias error falls to 0.7° up to 45 ms of delay. It
        reaches the edge at 75 ms and fails at 100 ms: the classic limit
        near bandwidth × delay ≈ 1. Anticipation's ~17 ms [MS16] does not
        move it off the edge.
      - **So feedforward must carry the stroke.** At human latencies,
        feedback can make only slow corrections to the torque-driven trunk.
        For 4.3's stroke-tracking controller and tier 3's learned rower,
        the torque pattern itself has to be learned or prescribed almost
        exactly. The plan's per-channel delay design is now a measured
        constraint, not an assumption.
    - **Caveats.**
      - *One-way coupling:* the hull does not yet feel the controlled trunk.
      - *Controller form:* ζ is fixed at 0.7 and the controller is linear
        PD, so a richer one (integral action, prediction) could shift the
        bias error. The bias size is chosen.
      - *Latencies:* for trunk muscles in general, not rowers, and the
        upper-limb reflex windows only order the short delays.
  - **Step 4.3, fifth rung: the controlled trunk inside the simulation,
    two-way coupled** (2026-09-14, `cr06/coupled_trunk_cr06.py`).
    - **Method.** Trunk angle and rate are appended to the simulator's
      state. A study subclass overrides three methods: `derivative`,
      `augmented_initial_state`, and `_catch`, which otherwise zeroes
      everything after the oar angles at each catch.
      - *The loop:* the hull feels the trunk through the crew field, and the
        trunk feels the hull through its moment balance. Both are affine in
        the trunk's angular acceleration.
      - *Per stage:* each RK4 stage evaluates the simulator's own derivative
        at α = 0 and 1 and solves the hip-moment equation exactly.
      - *Torque:* the rung-2 feedforward plus undelayed PD at 5 rad/s,
        gains from the plant.
      - *Run:* her rig and force, 12 strokes at T/320.
    - **Two script slips, fixed before any result.** The loaded study
      scripts read their own command line, so the case name was parsed as
      rung 2's travel scale. Earlier, the rung-3 periodic seam (above).
    - **Results** (last stroke):

      | case | speed | velocity rms vs her | catch min | trunk error max / end | feedback torque |
      |---|---|---|---|---|---|
      | undisturbed | 4.1173 m/s | 0.0297 m/s | 2.98 | 0.0017 / −0.0010° | 0.0 N·m |
      | 0.1° start offset | 4.1173 | 0.0297 | 2.98 | 0.0017 / −0.0010° (decayed) | 0.0 N·m |
      | 10 N·m bias | 4.1183 | 0.0299 | 2.99 | **3.71 / −3.43°** | 22.2 N·m (8.3%) |
      | rung 2, prescribed trunk | 4.115 | 0.030 | 2.98 | — | — |
      | rung 4, one-way, bias, no delay | — | — | — | 3.79 / 3.46° | 22.5 N·m |

    - **Validated.** Undisturbed, the coupled system reproduces rung 2's
      hull to 2 mm/s, and her trunk motion to 0.002° with no feedback
      torque. The trunk equation, its feedforward and the coupling agree.
    - **[Reinstated 2026-10-26, SOURCES §182, after a withdrawal on 2026-10-25 (§179) that was wrong: the
      rebuild reproduces this record when the gains are designed on the coupled plant, as "gains from the
      plant" here meant (bias 3.46° end error against 3.43°). With gains from the one-way plant the same
      bias costs 8.96°: the hull's recoil lowers the trunk's effective inertia to ~6.3 kg·m².]**
      **Coupling changes almost nothing without delay.** Under the bias,
      trunk error and feedback torque match the one-way rung 4 within 0.1°
      and 0.3 N·m. A trunk held 3.4° off its path moves the hull by only
      1 mm/s. ~~So for this stroke, rung 4's delay findings carry over to
      the coupled system.~~ **Withdrawn — see below: with a 117 ms delay
      the coupled system diverges.**
    - **With delay, it does not carry over** (`coupled_trunk_delayed_cr06.py
      bias 0.117`). Same 5 rad/s PD, fed the trunk error 117 ms old. Over
      12 strokes the trunk error reaches **45.6°** (−31.4° at the end), with
      485 N·m of feedback (182% of the feedforward). Hull velocity rms
      against her data rises to 0.64 m/s, and stroke speeds swing from
      4.07 to 4.21 m/s. Rung 4, one-way over one stroke, had 4.59° / 30.4 N·m.
    - **Linear check** (`delayed_pd_linear.py`). The trunk's measured unstable
      mode, e″ = λ²e − Kp e(t−δ) − Kd ė(t−δ) with λ = 1/0.29 s, integrated
      for 40 s:
      - **5 rad/s:** stable at every delay swept. Growth −3.5 /s at 0 ms,
        −1.75 at 100 ms, −0.70 at 117 ms. **Boundary ≈ 132 ms.**
      - **10 rad/s:** stable to 45 ms (−6.8 /s); **unstable at 75 ms**
        (+0.45 /s); diverges within 3.5 s at 100–117 ms. **Boundary ≈ 72 ms.**
      - **Consequences:**
        - *Rung 4 correction:* its "10 rad/s at 75 ms: at the edge" is in
          fact slowly unstable. A one-stroke horizon hid growth of +0.45 /s.
        - *5 rad/s at 117 ms is linearly stable one-way*, but with only
          ~15 ms of margin.
        - *So the coupled divergence is not the one-way loop's.* Either
          the two-way coupling eats that margin, or the delayed coupled
          script is wrong.
    - **[Reinstated 2026-10-26, SOURCES §182: with gains designed on the coupled plant the rebuild
      diverges at 117 ms and holds at 45-100 ms, and the delay equation puts this design's boundary at
      114 ms. The 2026-10-25 withdrawal (§179) had used one-way gains, whose boundary is 144 ms.]**
      **Discriminated: not the script; the limit is between 100 and 117 ms.**
      The coupled delayed script (5 rad/s, 10 N·m bias, 12 strokes):

      | delay | coupled: max / end error, feedback | one-way rung 4 (one stroke) | velocity rms vs her |
      |---|---|---|---|
      | 45 ms | 3.80 / 3.35°, 23.0 N·m | 3.87 / 3.38°, 23.0 N·m | 0.0303 m/s |
      | 75 ms | 3.88 / 3.21°, 23.7 N·m | 3.91 / 3.28°, 23.3 N·m | 0.0312 |
      | 100 ms | 4.17 / 2.89°, 27.9 N·m | 4.01 / 3.18°, 25.2 N·m | 0.0331 |
      | 117 ms | **45.6 / −31.4°, 485 N·m (diverged)** | 4.59 / 2.99°, 30.4 N·m | 0.64 |

      - **The delay buffer is right.** 45 ms holds and matches the one-way
        loop.
      - **The long-run boundary of the real system is between 100 and
        117 ms**, below the constant-coefficient linear estimate of ~132 ms.
        Two things the linear model leaves out could take that margin: the
        two-way coupling, and a plant whose slope and unstable rate vary
        through the stroke (slope −8.67 to −9.15 kg·m²). These runs do not
        separate them. The margin shows before the edge: feedback torque and
        velocity rms rise with delay, so 100 ms may itself be marginal over
        longer runs.
      - **Against the sourced trunk latencies** (unanticipated 103–117 ms,
        ~17 ms shorter anticipated [MS16]), the gentlest useful loop sits on
        its stability edge. It holds at anticipated latencies and fails at
        the slow end of unanticipated ones. **So rung 4's conclusion
        strengthens:** at human latencies feedback can be only a slow trim
        on a feedforward stroke, and even a slow trim needs anticipation to
        be safely stable. For 4.3's controller and tier 3 that makes the
        feedforward torque pattern the thing that must be right, and
        prediction (anticipating the stroke's own disturbances) a
        requirement rather than a refinement.
    - **Prediction, checked on the linear trunk mode** (2026-09-14,
      `smith_predictor_linear.py`, `state_predictor_linear.py`; e″ = λ²e + u,
      λ = 1/0.29 s, PD gains as above, 40 s runs, boundary by bisection):

      | controller | 5 rad/s: 117 ms / 200 ms / boundary | 10 rad/s: 117 ms / 200 ms / boundary |
      |---|---|---|
      | plain delayed PD | −0.70 /s / diverges / **132 ms** | diverges / diverges / **71 ms** |
      | plain Smith predictor, exact model | diverges within ~3 s at every delay 100–200 ms | — |
      | state predictor, exact model | −3.50 / −3.51 /s / **> 600 ms** | −7.02 / −7.02 /s / > 600 ms |
      | state predictor, model λ −20% | −3.70 / −1.82 /s / 343 ms | −7.64 / −6.12 /s / 472 ms |
      | state predictor, model λ +20% | −3.25 / −2.54 /s / 415 ms | −6.34 / −4.57 /s / 471 ms |

      (Negative rates are the decay of the trunk error.)
      - **The plain Smith predictor fails even with an exact model.** That
        is the textbook result for an unstable plant: its free-running
        internal model drifts on the unstable mode.
      - **The finite-horizon state predictor works.** x̂ = A^L x(t−δ) +
        Σ A^(L−1−i) B u over the delay window, with exact ZOH matrices. With
        an exact model it returns the *undelayed* decay rates at 117 and
        200 ms. With the model's λ 20% wrong either way it still holds to
        343–472 ms.
      - **Trap caught on the way.** The window sum was first updated
        recursively, through the unstable model. Its round-off grew like
        e^(λt) and made the exact-model predictor "diverge" at +3.3 /s in
        40 s runs. It is now summed directly from precomputed powers; the
        debug trace shows prediction error ≤ 8×10⁻⁹ once the window fills.
      - **So the conclusion sharpens.** Human latencies stop limiting the
        trunk controller once it has even a rough internal model of the
        trunk, run forward over the delay with its own recent commands.
        That is what the plan's tier-3 policy, given its own action history
        across a delay-aware context window, is meant to supply. Without
        such a model, the gentlest useful feedback sits on its stability
        edge at sourced trunk latencies.
      - *Caveat and next rung:* this is the linear, constant-coefficient
        mode. The next rung is the same predictor inside the nonlinear
        coupled simulation at 117 ms, the case that diverged, with a local
        linear model (slope and λ) as the internal model.
    - **The predictor in the nonlinear coupled simulation**
      (`coupled_trunk_predictor_cr06.py bias 0.117`). The local linear
      model (λ = 1/0.29 s) runs forward over the window. The controller's
      own commands sit on a 1 ms grid, held between samples and summed
      directly.

      | 117 ms, 10 N·m bias | max / end trunk error | feedback torque | velocity rms vs her | speeds |
      |---|---|---|---|---|
      | plain delayed PD | 45.6 / −31.4° (diverged) | 485 N·m | 0.64 m/s | swinging 4.07–4.21 |
      | **state predictor** | **12.3 / −11.1° (stable)** | 78 N·m (29%) | 0.040 m/s | settling, 4.1252 → 4.1218 |
      | undelayed PD | 3.71 / −3.43° | 22.2 N·m | 0.030 m/s | settled |

      - **Stability restored:** prediction stops the divergence on the real
        stroke.
      - **Accuracy not restored:** the steady offset is 3.2× the undelayed
        loop's, using 3.5× the feedback torque.
    - **Mechanism, confirmed linearly** (`predictor_bias_linear.py`): the
      same bias as a constant 1.13 rad/s² on the plant, absent from the
      model.

      | controller | steady trunk error |
      |---|---|
      | plain PD, no delay | 2.59° (analytic −d/(Kp − λ²) = 2.59°) |
      | predictor, 117 ms, bias unmodelled | **5.43°** |
      | predictor, 117 ms, with a disturbance estimate | **2.59°** |

      - An unmodelled constant load makes the predictor misread the
        delayed state's drift, so it settles at a larger offset. A
        disturbance estimate removes that: here, a slow observer on the
        mismatch between the delayed measured and modelled acceleration.
      - The coupled run's larger ratio (3.2× against 2.1×) fits the real
        trunk's instability rate and moment slope varying through the
        stroke, which the constant model does not follow. The runs do not
        prove that part.
      - **What 4.3 takes from this:**
        1. Feedforward carries the stroke.
        2. Without an internal model, feedback at human latencies sits on
           its stability edge.
        3. An internal model run forward over the delay restores
           stability.
        4. To keep accuracy that model must also *estimate unseen loads*,
           not only replay its own commands.

        For tier 3, the learned rower's context must be able to infer
        disturbances, not only compensate for delay.
      - ~~*Not yet run:* the predictor with a disturbance estimate inside
        the coupled simulation.~~ Run below.
    - **Predictor + disturbance estimate in the coupled simulation**
      (`coupled_trunk_predictor_obs_cr06.py bias 0.117`).
      - *Observer:* slow, K_OBS = 2 /s. It compares the delayed measured
        trunk acceleration (5 ms difference of the logged rate) with the
        model's λ²e(t−δ) + u(t−δ) + d̂.
      - *Prediction:* d̂ is added to the commands the model is driven with
        over the window.

      | 117 ms, 10 N·m bias, last stroke | max / end trunk error | feedback torque | velocity rms vs her | speeds |
      |---|---|---|---|---|
      | plain delayed PD | 45.6 / −31.4° (diverged) | 485 N·m | 0.64 m/s | swinging |
      | predictor only | 12.3 / −11.1° | 78 N·m | 0.040 | settling |
      | **predictor + disturbance estimate** | **4.44 / −3.61°** | **27.6 N·m (10%)** | **0.0314** | settling, 4.1216 → 4.1184 |
      | undelayed PD (reference) | 3.71 / −3.43° | 22.2 N·m | 0.030 | settled |

      - **Accuracy restored at the slow end of sourced trunk latencies.** The
        steady offset is within 0.2° of the undelayed loop's, for 24% more
        feedback torque. The hull's velocity trace stays at her boat's.
      - **The estimate settles at d̂ = −1.49 rad/s²**, against the bias's
        1.13 in magnitude. The sign is right for the model's convention,
        where a positive torque bias is a negative acceleration.
      - The extra 32% is model mismatch the estimate also absorbs: the trunk's
        instability rate and moment slope vary through the stroke, and the
        internal model is constant. So d̂ estimates everything the model does
        not know, not the bias alone. That is the property wanted.
    - **The trunk-controller thread of 4.3, as validated rung by rung**
      (her stroke, female table, two-way coupled):
      1. **Feedforward** carries the stroke. The rung-2 torque alone
         reproduces her trunk and hull.
      2. **Plain feedback** at sourced human latencies sits on its stability
         edge. The long-run boundary is 100–117 ms against 103–117 ms
         latencies.
      3. **Prediction over the delay** restores stability, but leaves a
         3.2× offset under an unseen load.
      4. **Disturbance estimation** restores accuracy to within 0.2° of an
         undelayed loop.

      For tier 3: the learned rower's context must both predict over its
      own latency and infer unseen loads. The plan's action-history window
      gives it the means; the acceptance tests should include a constant
      unmodelled load at a sourced delay.
    - *Open:* the legs. Knee and ankle are blocked on a foot-force
      direction; the data request is drafted (DATA_REQUESTS §11). Also a
      stroke-varying internal model, which should shrink d̂ toward the bias
      itself.
    - **Caveat.** The speed is still easing by ~0.7 mm/s per stroke at
      stroke 12: the run starts at the mean speed, and its first stroke
      overshoots to 4.40 m/s. The rung-2 comparison holds to 2 mm/s
      regardless.
    - *Next:* confirm one delayed case inside the coupled loop (5 rad/s,
      117 ms, bias). Then the legs, which stay blocked at the knee and
      ankle until a foot-force direction is sourced.
    - **The same artefact reaches five earlier [LE26] scripts.**
      `model_vs_legge`, `probe_vs_legge`, `retimed_body_vs_legge`,
      `warped_body_vs_legge` and `measured_inputs_vs_legge` built their hull
      acceleration the same way.
      - **Void until rerun:** every catch-window acceleration they recorded,
        above and in PHYSICS_PROGRAMME §4.3 — catch dip depths, the zero
        crossing after the catch, first peaks, rms.
      - **Being rerun** as `*_airmask.py` copies with the true mask. The
        originals and their outputs are kept.
      - **Unaffected:** `catch_accel_split.py`, which already set the true
        mask per sample (its "crew reaction dominates the catch" split
        stands). Also the Holt slip and gate-force scripts and the
        energy-book and step checks, which evaluate in-water samples only.
        And every [CR06] velocity comparison, which reads integrated states.
    - The shipped game is frozen, so any correction is research-side, and it
      needs a sex carried from the lineup or roster.
  - **Found while building it: the scull weighs as much as a sweep oar.**
    `SCULLING_OAR` (coxswain/boats/rig.py) sets no mass, so it inherits the
    `Oar` default of 2.7 kg, which is documented as a *composite sweep oar*
    (SOURCES, roll authority). [CR06] Table 1 measured 1.2 kg for a scull.
    About the lock that is 2.71 against 1.24 kg m² (uniform rod; [CR06]'s
    own I_G + m d² gives 1.233). Every scull run so far, including the
    [LE26] catch comparisons with the oar-only balance, carried twice the
    oar inertia. It matters most where the rower's torque is balanced
    against oar inertia alone.
    - **Fixed in the research profile (2026-09-14).** `PhysicsProfile.scull_mass`,
      1.2 kg on `research` and `learned`, `None` on `shipped`. `apply()` sets
      it on sculling rigs only, mass alone, geometry untouched
      (`tests/test_research_scull_mass.py`). The shipped game keeps 2.7 kg
      for its recovery roll authority. On the full research balance, where
      the reflected crew inertia sits on the oar, a 1.2 kg scull runs at the
      default step: 3.868 against 3.850 m/s at equal torque (+0.5%). The
      finer step below is needed only by the oar-only probe.
    - **Correction (2026-09-14): half the step is NOT enough for the
      oar-only probe, and mean speed was the wrong convergence test.**
      Rerunning [LE26]'s men with the 1.2 kg scull at T/160 reported 13% less
      power (423 against 484 W) at the same torque law, scale and speed. The
      gap is all in the water: entry work, torque in the air and torque past
      the finish are the same for both oars. The oar's energy books show why
      (`legge26/scull_mass_energy_books*.py`; per oar, over the in-water
      drive):

      | cohort, oar | ∫ I φ̈ φ̇ | ΔKE | φ̈ range, rad/s² | handle work |
      |---|---|---|---|---|
      | men, 2.7 kg | 6.6 J | 6.4 J | −66 to +8 | 394 J |
      | men, 1.2 kg | **370 J** | 2.6 J | **−459** to +9 | 346 J |
      | women, 2.7 kg | 5.3 J | 5.1 J | −50 to +6 | 300 J |
      | women, 1.2 kg | **−18 J** | 2.2 J | −113 to **+58** | 303 J |

      - **The light oar's books do not close at T/160**, badly under the
        men's load and mildly under the women's. Its oar mode is not
        resolved, so the men's power drop is integration error, not physics.
      - **The mean speed hid it.** It converged in the [CR06] check
        (0.6 mm/s), but speed averages over the drive.
      - **The committed research change stands.** On the full research
        balance (reflected crew inertia on the oar), a 1.2 kg scull at
        T/80, T/160 and T/320 gives:
        - speed: 3.8682, 3.8688 and 3.8691 m/s;
        - power: 267.91, 267.91 and 267.90 W;
        - φ̈ in the water: a smooth −5.5 to +4.1 rad/s² with one sign
          change at every step.

        It is resolved at the default step (`cr06/full_balance_step_check.py`).
        The problem is confined to the oar-only probe, where a 1.2 kg·m² oar
        faces the blade slip alone.
      - **The probe converges at T/320.** Men, 1.2 kg:
        - at T/320, books 2.9 J against ΔKE 2.8 J and handle work 397.2 J;
        - at T/640, books 2.8 J against 2.8 J and handle work 397.1 J;
        - the −147 rad/s² entry transient is real and resolved.

        The 2.7 kg control at T/640 does 394.7 J, against 394.3 J at T/160,
        with books 6.4 against 6.4 J. So the heavy oar was already resolved
        at T/160, and every earlier 2.7 kg result stands. At equal resolution
        the lighter scull does 0.6% *more* handle work (397.1 J), not 13%
        less. The [LE26] comparison is being rerun at T/320.
      - **[CR06] one-athlete test, T/160** (summed force, smooth body): books
        3.2 J against ΔKE 1.8 J, with φ̈ only to −79 rad/s² at her lower
        load. Speed 4.0866 and power 275.2 W match the recorded run.
        **Confirmed at T/640:** books 1.8 J against 1.8 J, speed 4.0887 m/s
        (+0.05%), power 275.5 W (+0.1%), finish at 0.455. Her lower load
        leaves T/160 within 0.1%, so the one-athlete results stand as
        recorded (`cr06/cr06_energy_books_step.py`).
      - The [LE26] rows with the 1.2 kg scull at T/160 are void. **Rerun at
        T/320** (`measured_inputs_vs_legge.py`, `_scull1.2` outputs):

        | build | 2.7 kg, T/160 | 1.2 kg, T/320 |
        |---|---|---|
        | men, measured force | 481 W · zero 0.131 · min −9.9 · rms 2.87 · shape 0.063 | 479 W · 0.131 · −9.9 · 2.87 · 0.062 |
        | men, force + body | 477 W · 0.160 · −17.9 · 3.18 · 0.061 | 475 W · 0.160 · −17.9 · 3.19 · 0.060 |
        | women, measured force | 341 W · 0.129 · −7.8 · 2.24 · 0.059 | 340 W · 0.129 · −7.8 · 2.24 · 0.058 |
        | women, force + body | 339 W · 0.155 · −14.2 · 2.47 · 0.057 | 339 W · 0.155 · −14.2 · 2.48 · 0.057 |

        *Air-mask and step correction, 2026-09-14.* Both columns are now
        resolved runs with the true blade air mask.
        - **1.2 kg column:** `measured_inputs_vs_legge_airmask.py`.
        - **2.7 kg column:** `measured_inputs_vs_legge_airmask27.py`. The
          column first shown here was the original run: default step (T/80,
          not T/160 as labelled) with the blade forced into the water before
          entry. Its values were min −11.5 / −19.1 / −9.3 / −14.8, rms
          2.85 / 3.13 / 2.22 / 2.48 and shape 0.070 / 0.094 / 0.058 / 0.058.

        - **The oar's mass changes nothing measurable here.** Catch minimum,
          return to positive acceleration, rms and gate shape all agree
          within 0.01, and power within 1%. Every [LE26] catch conclusion
          above stands.
        - **Power stays within 1%**, confirming the 13% drop as integration
          error.
        - ~~**The gate force notices.** The men's gate-force shape error falls
          11% with measured force and 36% with the measured body
          (0.094 → 0.060).~~ **Withdrawn.** The fall came from comparing a
          default-step 2.7 kg run with a finer-step 1.2 kg one. At resolved
          steps the shape errors are 0.063 against 0.062 and 0.061 against
          0.060.
    - **Consequence for the probes.** Every study that builds its single
      through `research.apply` and then puts the oar-only balance on it
      (the [LE26] measured-force and measured-body scripts, the catch
      probe) now gets the 1.2 kg scull. Rerun at the default step it will
      diverge; pass `dt = estimate_step(T) / 2`. Their recorded results
      carried the 2.7 kg oar. Rerunning the [LE26] catch comparison with the
      measured scull is open.
    - **Cache key fixed with it.** `_match_key` recorded oar geometry but not
      mass, and `total_mass` leaves the oars out. A 1.2 kg boat would have
      been handed a 2.7 kg boat's matched torque
      (`test_a_different_oar_mass_is_a_different_cache_entry`).
    - *History.* The shipped game uses this oar for recovery roll
      authority, so a correction belongs in the research profile. And at the
      default fixed step (T/80, capped at 0.5/80 s) a 1.2 kg oar under the
      oar-only balance diverges in the first stroke. A catalog-geometry oar
      at 1.2 kg fails the same way, and the [CR06] geometry at 2.7 kg runs,
      so mass alone is the cause. **It is the step, not the physics:** at
      half the default step it runs, and halving again changes the mean
      speed by 0.6 mm/s (4.3214 against 4.3219 m/s over four strokes). A
      lighter oar raises the blade-slip mode's rate beyond what RK4 at T/80
      resolves. A research-profile oar-mass correction therefore has to bring
      its own step.
  - *Diagnostic trap, recorded so it is not repeated.* Chaining
    `run_strokes(1, surge_speed=v)` with v the previous stroke's *mean*
    speed ratchets the boat up: each restart sets the catch speed to the
    mean, above the true catch speed, re-injecting momentum every stroke
    (4.19 → 5.58 m/s in ten). Continuous multi-stroke runs don't have this
    problem.
  - The men's oar-only run shows two notches in gate force and acceleration,
    at 0.24 and 0.37 of the cycle, most likely the light oar chattering near
    release. Its shape error is somewhat pessimistic for that.

*Still open.* The entry angle, 2–6° past the catch, has no measured target
(the digitised [CR06] Fig. 3 carries release markers only). Refused with the
following crew and with blade added mass, both of which were waiting on
exactly this. The recovery still holds the oar at the finish. The first settle
on a new boat configuration costs about 36 strokes.

### The following crew hands the hull momentum it never had
**Impact: high — it voids every number phase 4.1's crew mode produces.**

`DynamicOarSimulator(crew="follows")` slaves the body to the oar angle
(PHYSICS_PROGRAMME, phase 4.1). The hull feels the crew only through Σm·a, so
Σm·a integrated over a stroke must equal the change in the crew's momentum.
Measured on the last of six strokes at 380 W:

| boat | crew | ∫Σm·aₓ dt | Δ(Σm·vₓ) | worst single step |
|---|---|---|---|---|
| eight | clock | +0.00 N·s | 0.00 | 0.005 |
| eight | follows | **+361** | +108 | **−241 at the finish**, −34 at the catch |
| single | clock | −0.00 | 0.00 | 0.001 |
| single | follows | **+36** | +14 | **−26 at the finish** |

Three places the acceleration is not the derivative of the velocity:

1. **The finish.** The dynamic oar reaches the finish angle still sweeping
   and is held there; a body slaved to it stops with it, from a velocity the
   acceleration never took away. This is the bulk.
2. **The catch.** The retimed recovery arrives at the prescribed catch pose
   still moving (the erg-fitted body is not at rest there); the drive starts
   from rest with the oar.
3. **The rate floor.** Near both ends the velocity scale is capped so it does
   not diverge; there the pose and the velocity part company.

The settled run it produced (eight 5.06 m/s against the clock crew's 5.62;
drive fraction 0.424 against 0.400) is that defect. It is not a result.

**The finish is a defect of `research` too, not only of this study.**
Measured on settled strokes at 380 W, the dynamic oar reaches the finish
angle still sweeping at 74% of its peak rate on the eight and 69% on the
single with the clock crew (87% and 80% following), and is held there. The
kinetic energy dropped is **4.7% of the stroke's handle work** with the clock
crew, 3.0–3.1% following. A real oar-angle trace turns round at the finish;
ours stops dead at nearly full speed, because the pull shape is clipped at
zero and nothing but the blade slows the handle. The clock crew does not hand
the hull false momentum for it, but the energy is gone, which bears on every
speed-per-watt number `research` reports. Needs a source for the handle's
deceleration into the finish before it is changed.

*Fix options, in the order I'd try them:* (a) end the dynamic drive with the
oar at rest — a rower decelerates the handle into the finish, and the torque
shape does not; that removes the finish jump at its cause, and it is a pull
shape change, so it moves `research` too and must be scored; (b) where a jump
remains, apply its momentum to the hull as an impulse, which conserves the
system's momentum and books the lost energy honestly; (c) replace the capped
floor with the sweep of phase 4.2, whose ends are not singular.
`tests/test_crew_follows.py` holds the eight to 0.5 N·s as a strict xfail, so
the fix announces itself.

**Update — fix (b) built; the item is closed as a finding** (2026-09-13).
The finish and catch jumps are handed to the hull as impulses through the
system mass matrix (conservation unit-tested to 1e-9). What remains,
measured with RK4's own weights rather than a trapezoid on the samples (which
overstated it at +182): **+148 N·s a stroke on the eight, +13.5 on the
single**, inside the rate floor at both ends. Putting the true clock rate into
the acceleration was tried and overflowed — 7×10¹⁴ at the catch. The strict
xfail now accepts only an `AssertionError`: the first attempt diverged and a
bare xfail counted the crash as the expected failure.

Conclusion: a body slaved kinematically to the oar cannot keep its hands on
the handle *and* conserve momentum, because the erg-fitted body is still
moving where the sweep rate is zero. That needs a constraint force — phase
4.3 — and is not fixable inside 4.1.

**Update — a measured deceleration, and a sourced release rule** (2026-09-13).
Reading [CR06] in full changed both halves of this item:

1. *The release rule.* [CR06] takes the blade out when its normal velocity
   returns to zero — the blade force is exactly zero there — and never stops
   the oar: it keeps moving with the hands. Ours takes the blade out at a fixed
   `finish_angle` and holds the oar dead. And because the tier 1 blade force
   is `−sign(slip) C₂ slip²` while the blade is in, ours can *brake* in the
   late drive — the "re-anchor" on the blade-path figure — which [CR06]'s
   rule excludes by construction.
2. *A measured deceleration.* [CR06] Fig. 3 is vector, and its measured oar
   angle was extracted exactly (SOURCES.md, [CR06]). At the release time the
   measured oar is still sweeping at 80 °/s, 53% of its 150 °/s peak, and
   turns round 5.3° and 0.119 s later: a mean deceleration of 11.7 rad/s².
   Ours arrives at 69% of peak on the single and stops in one step. So the
   defect is the dead stop, not the speed at release. One athlete, and the
   release time is the model's — a target to check against, not a constant
   to fit.

What would use it, not yet done: the release rule is a candidate for the
dynamic oar on its own (it needs no new number); the recovery needs something
to decelerate the oar, which is the rower, so it belongs with 4.3.

**Fix (a) is blocked on data, and the `research` finish defect stays open.**
Searched for a source on the handle's deceleration into the finish: [FE17]
and [N-FISA] (SOURCES.md) confirm a measured oar turns round at the finish —
angular velocity zero there by definition — but neither gives a deceleration
law, and [FE17]'s 117 °/s peak was at 17–18 spm with no power reported, so it
is context and not a target. Needs a measured oar-angle trace, already on the
Blocked list.

**Update — the turn-round is reproduced from her own handle force** (2026-09-14,
`cr06/recovery_oar_from_her_force.py`, `finish_sweep_vs_her.py`,
`finish_dynamic_oar.py`). [CR06] Fig. 3 is that measured trace, and it
carries her handle force through release.
1. **Newton's law on the blade-out oar, fed only her data, turns it round
   as she does.**
   - *Equation:* I_lock θ̈ = −(F⊥ s + m_O d a_hull cos θ), with F⊥ half her
     summed handle force, s = 0.83 m, and a_hull from her velocity trace.
   - *Oar:* [CR06]'s 1.2 kg scull, I_lock = 1.233 kg·m².
   - *Start:* her release state (0.894 s, −39.10°, −80.3 °/s).
   - *Result:* the oar turns round at **0.999 s, −44.03°**, against her
     measured **1.025 s, −44.34°**. Angle rms is 0.67° over the first
     0.3 s. The hull term is worth 0.05°.
   - *With the catalog's 2.7 kg oar* it turns at 1.300 s and −53.8°, so the
     finish also confirms the research profile's 1.2 kg scull.
   - *Not closed beyond the turn:* integrated to the catch, the oar reaches
     4–10° against her 60°. Her recorded recovery handle force is too
     small to swing it back. The likeliest cause is the measurement: shaft
     strain gauges calibrated for static handle loads may not read the
     recovery's inertial loads. That part is the hands' and arms' in 4.3
     either way.
2. **The prescribed sweep cannot take the oar at release.** It turns round
   at 0.897 s, the model's drive end. At her release instant it is already
   at rest (−44.35°, 2 °/s) while she still sweeps at 80 °/s. Its recovery
   is 9.4° rms from hers, so a handover would only move the dead stop.
3. **What the dynamic oar does now, on her rig** (her force, whole measured
   body, T/320).
   - *At the finish:* it reaches the finish angle (−44.35°, her turning
     angle) at **0.870 s, still sweeping at 114 °/s** (71% of its 160 °/s
     peak), and is frozen.
   - *Energy:* 4.9 J a stroke across both oars, ~2.5 W, 0.9% of 277 W.
   - *Against her:* she is at −39.1° and 80 °/s at 0.894 s, and turns at
     1.025 s.
   - *So two defects are tangled.* The finish angle is her *turning*
     angle, and the oar arrives there early and fast. Unfrozen, it would
     overshoot her turn-round by ~9° (114 °/s stopping at her ~13 rad/s²).
- **The fix path, now sourced for one athlete:**
  1. Release by [CR06]'s rule: blade out when its normal velocity returns
     to zero. It exists as `release="slip"`.
  2. After release, keep the oar dynamic with the blade out, under the
     rower's handle torque, including the negative recovery force now
     clipped to zero.
  3. Leave the recovery past the turn-round to 4.3's hands.
  - *To validate before any code change:* on her stroke, the oar must turn
    round near 1.025 s and −44.3°, with no energy dropped at a hold.

**Building the fix as a study: two attempts that did not engage, and why**
(2026-09-14, `cr06/finish_fix_cr06.py`). The study subclasses the dynamic oar
on her stroke (female table, whole measured body, T/320, 8 strokes). It
releases the blade when its normal velocity returns to zero once the drive is
under way, keeps the oar dynamic with the blade out after release, and holds
it at turn-round. No committed code is touched.
1. **Attempt 1: the fixed finish angle intercepts the release.** No release
   fired in the drive. The oar reached the finish angle (−44.35°, her turning
   angle) at 0.870 s, still sweeping at 114 °/s, with its blade still
   *driving* (normal velocity negative). The existing code froze it there
   before [CR06]'s condition could be met. The "releases" that did log came at
   1.52–1.55 s in the recovery, an artefact of the frozen oar's stored rate
   against the hull.
2. **Attempt 2: finish angle out of reach, torque clipped at zero until
   release.** The dynamic oars' finish angle was set to −80° with
   `dataclasses.replace`; the boat's prescribed sweep, pre-entry path and hand
   tracks were untouched.
   - *Result:* **no release and no turn-round in 8 strokes.** The oar swept on
     past her turning angle with the blade in, up to 21.3° from her (12.2° rms
     over 0.80–1.10 s). Hull 4.145 m/s, velocity rms 0.0320 m/s.
   - *Why:* once her pull ends near 0.87 s, the only load on the torque-driven
     oar is blade drag, ∝ slip². The slip then decays toward zero like 1/t
     but never crosses it, so the release condition is approached and never
     met. [CR06]'s own model does not meet this, because its oar is slaved to
     the moving hands, which carry it through zero slip.
   - *So the push matters:* her measured handle force goes negative near the
     finish (−40 N at her release marker). That push is what can drive the
     slip through zero, and release the blade there before it brakes the
     boat.
3. **Attempt 3: her measured handle force unclipped throughout — the fix
   engages** (`finish_fix_cr06_unclipped.py`). Same slip release, blade-out
   phase and hold.

   | last stroke | release | turn-round | rate at the hold |
   |---|---|---|---|
   | model, attempt 3 | 0.909 s, −48.7°, −91.5 °/s | **1.023–1.025 s**, −54.0° | **0.0–0.8 °/s** |
   | her measured | 0.894 s, −39.1°, −80 °/s | **1.025 s**, −44.34° | 0 |
   | unfixed model | frozen at 0.870 s, −44.35° | none | 114 °/s |

   - **Both events fire on every stroke** (8 releases, 8 turn-rounds).
     - At 8 strokes: hull 4.138 m/s (−1.3%), velocity rms 0.0318 m/s.
     - That was not settled. At 16 strokes, where the last three agree to
       0.3 mm/s: **4.1175 m/s (−1.8%)**, rms 0.0322 m/s, power 281.4 W. The
       angles moved by under 0.3°.
     - Either way the hull is essentially unchanged.
   - **The finish dynamics match hers.** Release is 0.015 s after hers and
     turn-round lands on her 1.025 s. The oar travels 5.3° from release to
     turn-round against her 5.2°, and stops at essentially zero rate: no
     energy dropped at the hold, where the unfixed model dropped 4.9 J a
     stroke. Her push on the handle is what carries the slip through zero.
   - **The angles sit 9.7° past hers at turn-round, and most of that is
     built in the drive.** Model minus her, rerun with a readout
     (`finish_fix_cr06_attempt3b.out`):

     | stroke time | 0.30 s | 0.50 s | 0.70 s | 0.80 s | 0.85 s | 0.894 s (her release) | 0.95 s | 1.025 s (turn) |
     |---|---|---|---|---|---|---|---|---|
     | model − her | −0.2° | −3.1° | −5.9° | −6.8° | −7.3° | −8.1° | −9.4° | −9.7° |

     - The lead grows from mid-drive, and 8.1° of it is there when she
       releases. The fix's phase adds 1.6° more: the model releases 0.015 s
       later and at 91.5 °/s against her 80 °/s.
     - The oar angle rms against her over 0.80–1.10 s is 9.0°, which is this
       offset. The mid-to-late drive lead is its own open item.
   - *Power* reads 282.6 W against 277 W, and the two are not like for like.
     `handle_power` adds |τ·ω| at every blade-in sample short of the finish
     angle. With the finish put out of reach, it now counts the push against
     the oar between release and turn-round, which the unfixed run skipped,
     and her unclipped negative force.
- **Status of the finish defect.**
  - *The mechanism is validated on one athlete:* slip release, a dynamic
    blade-out oar under the rower's handle force including its push, and a
    hold at turn-round. It removes the dead stop and the energy it discarded,
    and times release and turn-round to her within 0.015 s.
  - *Promotion into `dynamic_oar` is blocked.* It needs a negative handle
    torque near the finish, and the research pull shape (a Beta profile) is
    clipped at zero. The push is one athlete's measurement, so a sourced
    recovery-push law for the pull shape comes first.
  - *2026-09-26, second athlete, and it does not transfer (SOURCES §158).* On [BR24] the
    slip release fires every stroke but the blade-out oar never turns round: his push is
    −1.4% of peak (hers −9%) and his recovery handle force is +8–15 N. The turn-round is not
    in the handle-force channel; it belongs with 4.3's hands. Promotion stays blocked, now
    for that reason rather than for want of a second push.
  - *Separately open:* the late-drive angle lead, and the recovery past
    turn-round (4.3's hands).

**The drive-angle lead: her own traces imply [CR06]'s fitted blade
coefficient, not the nominal one the model uses** (2026-09-14,
`cr06/implied_c2_from_her_data.py`, no simulator).
- *Why look at C₂.* The model's oar leads hers from mid-drive (above). A blade
  that slips more sweeps further for the same boat travel. The model uses
  [CR06]'s *computed* scull value, C₂ = ½ρC₀A₀ = 58.7 N·s²/m². [CR06] p. 208
  says the value that best fits these data is "about 2.4 times the nominal",
  and with it their oar-angle error halves.
- *The check, her data only.* It reads the model's own seat balance
  backwards, per oar with the blade in:

  $$F_n = \frac{I_{lock}\,\ddot\theta + \tfrac12 F_{hand}\, s + m\, d\, a_{hull}\cos\theta}{\ell}, \qquad \text{slip} = \ell\dot\theta + v\cos\theta, \qquad C_2 = \frac{F_n}{\text{slip}^2}$$

  The rig is [CR06] Table 1: s 0.83 m, ℓ 1.805 m, I_lock 1.233 kg·m², oar
  1.2 kg with its centre 0.595 m outboard. The traces are periodic Fourier
  fits to 49–51 points.

  | smoothing | velocity ×0.98 | ×1.00 | ×1.02 |
  |---|---|---|---|
  | 8 harmonics | 145 (2.47×) | 168 (2.87×) | 194 (3.30×) |
  | 10 | 143 (2.44×) | 168 (2.87×) | 192 (3.27×) |
  | 12 | 138 (2.34×) | 163 (2.77×) | 186 (3.17×) |
  | 15 | 139 (2.37×) | 167 (2.85×) | 200 (3.41×) |

  Each cell is the median implied C₂ over 0.15–0.73…0.79 s (the window's end
  moves with the settings), where slip < −0.4 m/s
  and F_n > 20 N.
- **Result: 2.3–3.4× nominal under every smoothing and a ±2% velocity
  scale, never near 1×.**
  - At mid-drive, 0.40 and 0.50 s, the value is 146 and 143, which is
    [CR06]'s 2.4× (140.9).
  - Her slip there is −0.88 and −0.94 m/s. The nominal blade needs −1.38 and
    −1.47 m/s to carry the same force.
- *Limits.*
  - Slip is the difference of two ~4.5 m/s terms, which is why a 2% velocity
    scale moves the answer ±15%.
  - The value is unsteady where slip nears zero: 317 at 0.20 s, 1118 at
    0.80 s.
  - One athlete, and a quasi-steady blade. [CR06] attribute the excess over
    Hoerner's plate to transient added mass (Wang 2005), which C₂ lumps
    together.
- **Her stroke with C₂ × 2.4, in the simulator** (the finish-fix study,
  `finish_fix_cr06_unclipped.py`, env `C2_SCALE`).
  - *Control passes.* The ×1.0 run reproduces attempt 3b line for line, so
    the edit changes nothing but the blade.
  - *Settled at 16 strokes* (`finish_fix_cr06_c2x{1.0,2.4}_n16.out`; the
    last three strokes agree to 0.3–0.4 mm/s). The 8-stroke runs had not
    settled, falling 14–17 mm/s a stroke, but their angles were within
    0.4° of these.

    | her stroke, her force | C₂ × 1.0 (58.7) | **C₂ × 2.4 (140.9)** | [CR06] measured |
    |---|---|---|---|
    | oar angle − hers at 0.30 / 0.50 / 0.70 s | −0.2 / −2.9 / −5.7° | +2.7 / +3.9 / +4.3° | — |
    | at 0.85 / 0.894 / 1.025 s | −7.1 / −7.9 / −9.6° | +2.8 / +1.6 / −2.0° | — |
    | oar angle rms, 0.80–1.10 s (max) | 8.87° (11.27) | **2.26° (3.90)** | their own fit: < 2.1° |
    | release: time, angle, rate | 0.909 s, −48.5°, −92 °/s | 0.905 s, **−38.7°**, −108 °/s | marker 0.894 s, −39.1°, −80 °/s |
    | turn-round: time, angle | **1.025 s**, −53.9° | 1.072 s, **−46.5°** | 1.013–1.025 s, −44.3° |
    | mean deceleration, release to turn | 791 °/s² | **646 °/s²** | 672 °/s² |
    | hull speed | 4.1175 m/s (−1.8%) | 4.0901 m/s (−2.4%) | 4.191 |
    | velocity rms vs her | 0.0322 m/s | 0.0331 m/s | — |
    | power from her force | 281.4 W | **250.0 W** | 260 W implied, 251 W of hull drag |

  - **Result: [CR06]'s fitted C₂ removes the drive-angle lead.**
    - The angle error falls fourfold, to about their own fitted residual.
    - The same handle force now does 250 W against 281 W. Her force times
      her handle speed gives 260 W, and the paper's hull drag over her
      velocity takes 251 W. With the nominal blade, her force was spending
      about 30 W on extra slip.
    - The hull loses 0.7% of speed, from −1.8% to −2.4%. So the blade is
      not what props up the speed prediction.
    - Three independent reads now agree: the fitted value in the paper, her
      traces alone (2.3–3.4×, 2.4× at mid-drive), and her angle trace in
      the simulator.
  - **What it leaves.**
    - *The early drive now lags her by 2.7–4.3° from 0.30 s.* With the
      nominal blade it was 0.2° at 0.30 s. A stiffer blade slows the oar
      from the catch, so the catch is now where the remaining angle error
      comes from.
    - *The turn-round is 47 ms late and 2.2° deep.* The deceleration after
      release, 646 °/s² against her 672, is right. So is the release angle,
      −38.7° against −39.1°. The oar simply leaves the water faster.
    - *The release rate is not a like comparison.* [CR06]'s release marker
      is their model's, not measured (SOURCES). At zero slip the rate is set
      by kinematics, θ̇ = −v cosθ/ℓ, which is about 110 °/s at her release
      angle and speed. Her own kinematic slip crosses zero near 0.82 s at
      the reference smoothing, before the marker, where she is still
      sweeping faster. The turn-round timing is the measured comparison,
      and it is 47 ms late.
    - *The nominal blade's exact turn-round timing was partly luck:* it got
      there 9.6° deep, releasing late at a deep angle.
  - **Candidate, not adopted.** The fitted value would be a research-only
    `PhysicsProfile` blade option. It stays out of the shipped game, whose
    `BladeModel.sculling` stays at 58.7.
    - *Against adopting it now:* it is one athlete's fit, and it lumps
      transient added mass into a steady coefficient ([CR06] cite Wang
      2005).
    - *No double count today.* `DynamicOarSimulator(blade_added_mass=...)`
      defaults to `"none"`, and `PhysicsProfile` never sets it; these runs
      had none. The Patton model is a study, and it refuses anything but
      `release="angle"`, so it cannot run with the slip release. Adopting
      the fitted C₂ would rule out also switching on the added mass later,
      and that should be written next to the option.
    - *Next:* check C₂ × 2.4 against Holt's singles catch and finish slips
      before any profile change. It is one athlete against a population.
- **Against Holt's singles: no target gets worse by more than 0.05 s, the
  speed gap closes by 3.0–3.5 points, and blade efficiency lands in
  Kleshnev's band** (2026-09-14, `phase4/holt_singles_c2_probe.py`).
  - *Setup:* the recorded catch probe's oar-only singles (body off the oar,
    Holt's conditions at 26 °C, power matched on handle power, 16 strokes)
    with the blade's c2 scaled on every simulator built.
  - *First launch diverged in the ×1.0 control too,* before any C₂ result.
    With the research profile's 1.2 kg scull (9917c7d), the oar-only balance
    diverges at the default step, as recorded above, and the probe predated
    it. The probe now takes `OAR_MASS` and `DT_DIV`.
  - *Control passes:* 2.7 kg, default step, ×1.0 reproduces all four
    recorded probe rows digit for digit, gate forces included.
  - *The measured scull on its own (1.2 kg, step/4, ×1.0), against 2.7 kg:*
    catch slip −0.6 to −0.8°, finish ±0.3°, speed +0.2 to +0.4 points, blade
    efficiency −0.003.

    | single, 1.2 kg, step/4 | catch / finish slip (Holt) | catch to peak (Holt) | peak / mean (Holt) | peak gate (Holt) | speed error | oar rate at 10° | blade eff. (Kleshnev 0.754–0.816) |
    |---|---|---|---|---|---|---|---|
    | M1x default, C₂ × 1.0 | 14.0 / 20.1° (7.7 / 14.1) | 0.49 s (0.43) | 2.17 (1.90) | 471 N (497) | −4.7% | 77 °/s | 0.687 |
    | M1x default, **× 2.4** | 14.0 / 20.1° | 0.52 s | 2.13 | 471 N | **−1.2%** | 70 °/s | **0.781** |
    | M1x cr06, × 1.0 | 12.7 / 15.8° | 0.48 s | 1.91 | 424 N | −4.4% | 80 °/s | 0.692 |
    | M1x cr06, **× 2.4** | 12.6 / 15.7° | 0.52 s | 1.88 | 424 N | **−1.0%** | 72 °/s | **0.785** |
    | W1x default, × 1.0 | 19.3 / 24.2° (9.7 / 18.1) | 0.56 s (0.39) | 2.15 (1.87) | 332 N (371) | −7.9% | 64 °/s | 0.698 |
    | W1x default, **× 2.4** | 19.2 / 24.3° | 0.60 s | 2.11 | 332 N | **−4.8%** | 58 °/s | **0.790** |
    | W1x cr06, × 1.0 | 19.0 / 20.3° | 0.55 s | 1.89 | 299 N | −7.5% | 67 °/s | 0.702 |
    | W1x cr06, **× 2.4** | 19.0 / 20.3° | 0.60 s | **1.87** | 299 N | **−4.5%** | 60 °/s | **0.793** |

  - **Blade efficiency: 0.69–0.70 → 0.78–0.79, inside Kleshnev's
    0.785 ± 0.031 on all four rows.**
    - Kleshnev is a population measurement, independent of [CR06]. So a
      coefficient fitted to one athlete's angle trace also brings a second,
      unrelated target into its band.
    - This is the singles, oar-only probe. The scorecard's pinned fail is on
      the sweep eight and four, which a scull C₂ does not touch.
  - **Speed at Holt's power: +3.5, +3.4, +3.1 and +3.0 points.** M1x ends at
    −1.0 to −1.2%, W1x at −4.5 to −4.8%. At equal power a blade that slips
    less converts more of it.
    - This does not contradict her stroke, where the hull slowed 0.6
      points. That run was at equal *force*, and the same force then did
      31 W less work.
  - **Slips and peak force unchanged** (≤ 0.1°, same peak N). Catch and
    finish slip are thresholds on gate force, and the pull shape and body
    set them, not the blade. The 5–10° catch miss is still 4.3's.
  - **One thing worse: force peaks 0.03–0.05 s later** (0.52 against Holt's
    0.43; 0.60 against 0.39). The stiffer blade slows the oar, by 9% at 10°
    past the catch, and lengthens the drive by 0.04–0.05 s. The catch to peak
    was already 0.06–0.17 s late. Peak/mean falls 0.02–0.04: toward Holt on
    three rows, and just past Holt's on M1x cr06 (1.91 → 1.88 against 1.90).
  - **Scope.** [CR06]'s 2.4× was fitted on singles only. The sweep C₂ (84.5)
    has no fitted value, so nothing here says the sweep blade should change,
    and the eight's and four's race-pace tension is untouched.
- **Decision recorded: adopt the fitted scull C₂ in the research profile.**
  - *It is sourced:* [CR06] p. 208 for these singles.
  - *It is confirmed three ways:* her traces alone; her oar angle, fourfold
    better; Holt's singles, with speed +3 points and blade efficiency into
    Kleshnev's band.
  - *It costs:* force peaks 0.03–0.05 s later.
  - *Not frozen:* the shipped game keeps 58.7.
  - *Next:* a `PhysicsProfile` field for the scull blade coefficient, set
    only on `research`/`learned`, with tests and the fast suite. It must
    record that the fitted value lumps transient added mass and stays
    exclusive of `blade_added_mass="patton"`.

**Adopted: `PhysicsProfile.scull_c2`** (2026-09-18, `tests/test_research_scull_c2.py`).
- *The field.* `scull_c2: Optional[float]`, N·s²/m², `None` on `shipped` and
  **140.88** (2.4 × 58.7) on `research` and `learned`. Refused when
  non-positive, and refused at `blade_tier=0`, which has no blade to set it on.
- *How it reaches the blade.* `apply` stamps `boat.scull_c2` on sculling rigs
  only; `OarDynamics.from_boat` replaces the blade's `c2` when the boat carries
  it. `BladeModel.sculling()`'s own default stays 58.7, so the shipped game and
  every un-profiled caller are untouched. An explicit `from_boat(blade=...)`
  still wins, so studies keep their override.
- *Sweep is untouched* (84.5): [CR06] fitted the 2.4× on singles only, and
  `apply` never stamps a sweep rig.
- *Exclusivity enforced, not just documented.* `DynamicOarSimulator` raises if
  `blade_added_mass != "none"` on a boat carrying a fitted `scull_c2`: the fit
  already contains the transient added mass, so running both counts the same
  water twice.
- *One existing test changed on purpose.*
  `test_blade_coefficient_follows_the_rig` pinned the research scull blade at
  58.7. Its intent — the coefficient follows the rig — is kept: it now asserts
  sweep 84.5, scull 140.88, and that the two still differ.
- **The adopted code path reproduces the study that justified it.** The Holt
  probe reached its ×2.4 numbers by multiplying `c2` inside a `ScaledSim`
  subclass. Re-run with no scaling at all, so the value comes from the profile
  instead, it prints c2 = 140.9 and returns the same rows:

  | single | catch / finish slip | speed error | blade eff. |
  |---|---|---|---|
  | M1x default | 14.0 / 20.1° | −1.2% | 0.781 |
  | M1x cr06 shape | 12.6 / 15.7° | −1.0% | 0.785 |
  | W1x default | 19.2 / 24.3° | −4.8% | 0.790 |
  | W1x cr06 shape | 19.0 / 20.3° | −4.5% | 0.793 |

  Identical to the hand-scaled run to the printed precision, by a different
  mechanism, which is what makes it a check rather than a restatement.
- *Suite:* 2025 passed, 17 xfailed, nothing else touched.

**Which blade law does her stroke demand? Tier 2 tested against measured
blade loads, and it fails** (2026-09-18, `cr06/blade_law_vs_her.py`).
- *Why ask.* Adopting the fitted C₂ removed the drive-angle lead and left a
  2.7–4.3° **lag** from 0.30 s: the residual moved to the catch, which is
  exactly where [CR06] say their own fit is worst. Tier 2 predicts a
  catch-specific correction, because the angle of attack there is small
  (the blade is at ~60° and the flow runs along the shaft) and 90° at
  mid-drive, where it reduces to Model 1.
- *The target.* Her oar's moment balance gives the normal blade load
  independently of any blade law:
  F_n = (I_lock θ̈ + ½F_hand·s + m d a_hull cos θ)/ℓ. Each candidate law is
  then evaluated on her own kinematics and scored against it.

  | law | rms | bias | catch → 0.35 s | 0.35 → 0.85 s |
  |---|---|---|---|---|
  | tier 1, computed C₂ 58.7 | 55.2 N | −50.5 | 39.9 | 63.1 |
  | **tier 1, fitted C₂ 140.88** | **25.1 N** | −6.0 | 32.2 | **19.4** |
  | tier 2, lift and drag as shipped | 82.3 N | +45.8 | **124.0** | 36.5 |

- **Tier 2 fails, and in the opposite direction to the hypothesis.** At
  0.10 s it predicts 246 N against her 31 N. The cause is structural: at a
  small angle of attack the *axial* flow (2.6 m/s) dwarfs the slip (0.8 m/s),
  so the dynamic pressure ½ρA(w_n² + w_a²) is large and the lift term turns it
  into a large normal load. The shipped constants make the blade behave like a
  hydrofoil through the catch.
- **It is the lift term, not the structure.** Halving A_l gives rms 38.9 N;
  her drive would choose **A_l = 0.25 and A_d = 4.11** against the shipped
  1.25 and 2.07 — a fifth of the lift and twice the drag.
- **And the second parameter barely earns its place.** That best-fit
  lift/drag pair reaches 21.5 N against the one-parameter slip law's 25.1 N.
- **An independent route to the adopted C₂.** Least squares of a pure slip law
  on her blade load gives **C₂ = 140.3**, against [CR06]'s fitted 140.88
  (0.4%) and their computed 58.7. Adopted today from their fit; recovered here
  from her trace.
  - *Not independent physics.* F_n is dominated by the handle term — it
    correlates 0.996 with her measured handle force — so this is the same
    data reached by a different route, not a second measurement of the water.
- *What it leaves.* The early-drive lag is **not** angle of attack. The
  candidates still standing are the entry transient (immersion and added mass
  developing over the first strokes of the drive) and the body-on-the-oar
  balance at the catch, which 4.3 owns.

**What the fitted C₂ actually is: three tests and a literature check**
(2026-09-18, `cr06/added_mass_vs_her.py`, `wake_growth_vs_her.py`,
`lever_sensitivity.py`).

1. **It is not a constant added mass, and [CR06]'s own explanation fails on
   their own athlete.** They attribute the 2.4× to transient added mass
   (citing Wang 2005). Fitting C₂ and an added mass jointly to her blade load
   gives **m_a = −1.50 ± 0.15 kg** against Patton's 13.1 for her blade — the
   wrong sign and 94 standard errors away — while C₂ stays at 140.3, moving 1%
   of the way toward the computed 58.7. The two basis terms are orthogonal
   (r = 0.005), so the fit can see them separately, and the conclusion holds
   from 8 to 15 harmonics. Forcing m_a to Patton's value leaves C₂ at 140.3
   and raises the rms from 23.7 to 83.4 N.
2. **But the mechanism survives, as a growing wake rather than a constant
   mass.** [G19] measured an accelerating AR-2 plate: a constant added mass is
   *inadequate* because the entrained mass grows with travel, and the transient
   lasts **7–8 plate heights**. Her blade travels **0.54 m through the water in
   the whole drive — 2.5 blade widths — so the drive never leaves the
   transient.** And her effective coefficient does grow: fitting force to slip²
   without ever dividing, **C₂ = 120 over the first half of the travel and 160
   over the second**, a 34% rise, with the second half fitting better (rms 17.3
   against 26.0 N). The trend strengthens under stricter slip filters
   (r = 0.45 → 0.93 as the cut rises), which is the opposite of the
   small-denominator artefact that would otherwise be suspected.
3. **The level is not a clean fluid coefficient, because it is entangled with
   the lever arm.** C₂ = 140.88 implies C_D = 2C₂/(ρA₀) = **3.12**, against
   [G19]'s measured 1.10 at the surface, 1.30 deep and 1.60 at 20 mm. But ℓ
   enters twice — dividing the moment and setting the slip — and mid-drive the
   slip is a small difference between ℓθ̇ ≈ 4.3 and v cos θ ≈ 4.5:

   | ℓ | C₂ | implied C_D | rms |
   |---|---|---|---|
   | 1.700 | 256 | 5.68 | 38.6 N |
   | **1.805** (adopted) | **140** | **3.11** | 25.1 N |
   | 1.900 | 88 | 1.94 | 18.3 N |
   | 2.020 (her outboard) | 53 | 1.17 | 14.2 N |

   *But the lever arm cannot be moved far enough to rescue it.* Her blade spans
   1.590–2.020 m from the pin; its geometric centre is 1.805 and, if the slip
   were purely rotational, the centre of pressure would sit at 1.822. The
   defensible range is 1.805–1.822, where C_D stays 2.9–3.1 — still about twice
   [G19]'s measured maximum.
   - *An unexplained flag, recorded rather than resolved:* the rms keeps
     falling monotonically as ℓ grows past any physical value. The balance is
     absorbing a systematic error that a longer lever partly compensates.
     Candidates: blade immersion (less wetted area than the nominal 0.0903 m²),
     shaft bend putting the blade behind the measured shaft angle, or an
     oarlock water-relative velocity that is not the hull's surge.

**What this means for the value adopted this morning.** It stands on what it
does, not on what it is: it predicts her boat speed, quarters her oar-angle
error, and moves Holt's singles the right way. It should **not** be quoted as a
measured blade drag coefficient — at her geometry it implies a C_D about twice
anything measured, and it is acutely sensitive to a lever arm the data cannot
pin down. The docstring now says so.

**The primary arrives, and the level stops being anomalous** (2026-09-18;
Caplan & Gardner 2007 supplied by the project owner, now [CG07] in SOURCES).
- **The constants this project uses are verified.** Their measured flat-plate
  C_Dmax is ≈ 2 at α = 90° and C_Lmax falls at α = 40–45°. Atkinson's rendering
  evaluates to A_d at 90° and A_l at 45°, so his 2.07 and 1.25 *are* their
  peaks. The amplitudes were never the problem.
- **So the tier-2 failure is re-diagnosed, and more precisely.** What breaks at
  a catch is the *interpolation* between those measured peaks: α is ~12° there,
  far from either, and `sin 2α` at small α is Atkinson's curve rather than
  their measurement. Add that [CG07] is quasi-static with the blade's top edge
  flush with the surface, and the model is being asked for a load in a
  configuration nobody measured.
- **And the C_D = 3.12 that looked wrong is now roughly where it should be.**
  [CG07] ignores non-steady vortex development by construction; [G19] measured
  what that omission is worth — peaks of 3.6 N against 2.6–2.8 N predicted,
  +30–40% — and showed the transient outlasts a whole rowing drive. A
  quasi-static ≈ 2.0 carrying that enhancement is ≈ 2.6–2.8, against the fitted
  3.12. An on-water effective coefficient *should* sit above every flume
  number, and it does, by about the measured amount.
- *What is still unexplained:* the monotone rms improvement toward an
  unphysical lever arm. Reconciling the level does not touch it.

**The unexplained flag, chased down: it is partly the shaft bending**
(2026-09-18, `cr06/shaft_bend_vs_her.py`).
- *Why suspect it.* The residual is phased, not a constant bias: with
  ℓ = 1.805 the law over-predicts early (94 N against her 31 at 0.10 s) and
  under-predicts late (5 N against 40 at 0.80 s). A shaft that bends under load
  does exactly that — the blade trails the pin while the load builds, so the
  true slip is smaller than computed early and larger late, since
  θ̇_blade = θ̇ + δ̇.
- *Modelled* as δ = c·(F_hand/2), with the target left alone: it is measured at
  the handle, so bending changes where the blade is, not what the rower pulled.
- *Constrained by measurement, not fitted freely.* Laschowski, Nolte,
  Adamovsky & Alexander (2015) loaded sculling oars to **201 N at the blade**
  and measured a deflection angle at the blade end of **at most 1.18 ± 0.01°**.
  A free fit here wants 1.43° at a blade load of only 127 N — about **1.9×
  softer than real oars are** — so the free fit is absorbing more than a shaft
  can give.

  | | C₂ | C_D | rms |
  |---|---|---|---|
  | rigid shaft | 140.4 | 3.11 | 25.5 N |
  | **bend at the measured stiffness** | **142.6** | 3.16 | **20.2 N** |
  | bend fitted freely (too soft) | 140.9 | 3.12 | 18.3 N |

- **Verdict: real, correctly phased, worth about a fifth of the residual, and
  not the explanation for the 2.4×** — it moves C₂ by 1.5%. At the measured
  stiffness the peak lag is 0.75°, 2.4 cm at the blade.
- *It also only flattens the lever-arm drift rather than removing it* (rms
  across ℓ = 1.805 → 2.02 falls 25.5 → 14.5 rigid, 18.3 → 16.1 with bend), so
  something smaller is still there. Immersion — less wetted area than the
  nominal 0.0903 m² — is the remaining candidate, and it needs data this
  dataset does not have.

**Model status before advancing: the adopted C₂ is robust.** It is the one
number the next stage rests on, and it does not move under any plausible
elaboration of the model:

| model extension | fitted C₂ |
|---|---|
| none (pure slip law) | 140.3 |
| + constant blade added mass | 140.3 |
| + shaft bend at measured stiffness | 142.6 |
| + shaft bend fitted freely | 140.9 |
| lift and drag instead of slip² | rejected: rms 82 N against 25 N |

Only the assumed centre of pressure moves it, and the blade's geometry pins
that to 1.805–1.822 m. The residual that remains is ~20 N rms against peak
blade loads of 127 N, about 16%, with its phase now understood.

*End-to-end gate passed* (`cr06/her_via_profile.out`). Her stroke re-run with
no manual scaling, so the coefficient comes from the profile rather than a
study subclass, reproduces the study digit for digit: oar-angle rms 2.26°
against her over 0.80–1.10 s, hull 4.0901 m/s (−2.4%), velocity rms 0.0331 m/s,
250.0 W, turn-round 1.072 s at −46.5°. Together with the Holt singles check and
the 2025-test suite, the adopted path is the studied path.

**So 4.1's blade is closed for now, and the live defect is 4.3's.** The model's
oar no longer leads hers; it lags by 2.7–4.3° from 0.30 s, and the catch is
where that sits. Angle of attack is ruled out, added mass is ruled out, shaft
bend is measured and too small to carry it. What is left is the body on the
oar at the catch — which is phase 4.3, and which is partly blocked on the
foot-force data in DATA_REQUESTS §11.

### The drive is 18–28% too long, and the cause is the ergometer
**Impact: high — drive duration sets the time base of the whole stroke.**

`StrokeTiming.drive_fraction` was changed to `0.63067 − 5.20991/rate`,
fitted to Telfer et al. (2023) — who measured **ergometer** rowers —
because [F09]'s quadratic gave a catch fraction of 0.300 against Telfer's
0.394 at 22 spm.

That traded away an out-of-sample validation. [HF09] Table 1 measured
eight elite coxless **pairs on the water**:

| rate | measured drive | model | error | [F09]'s formula |
|---|---|---|---|---|
| 20.6 | 862 ms | 1100 ms | **+27.6%** | 829 ms (−3.8%) |
| 24.2 | 810 ms | 1030 ms | **+27.1%** | 798 ms (−1.4%) |
| 27.7 | 779 ms | 959 ms | **+23.1%** | 772 ms (−0.9%) |
| 31.5 | 752 ms | 886 ms | **+17.9%** | 748 ms (−0.6%) |

On the water the drive is 29.6–39.5% of the cycle; the ergometer fit says
37.8–46.5%. The gap is about **0.08 of the cycle at every rate**, and it
has an obvious cause: on the water a crew has to let the boat run, and on
a stationary ergometer there is no boat to run. Both datasets are right
about their own conditions — and this model is of a boat.

This is defect two of the physics programme, showing up in the single most
directly measurable quantity in the stroke, and it was sitting in a
regression test nobody had run green since 26 August.

*Not fixed here.* Putting it right moves the time base of every calibration
in the project, so it belongs in the `research` profile behind the
scorecard. `tests/regression/test_paper_validation.py` carries the [HF09]
comparison as a strict xfail, so the fix announces itself.


*2026-09-26, a third data point that cuts the other way (SOURCES §158):* [BR24]'s elite
single at 32.4 spm keeps force above 10% of peak for 0.926 s (0.50 of the cycle). The
research model's nominal drive is 0.47, its pull is above 10% for only 0.688 s, and driven by
his force its oar reaches the finish at 0.79 s. For this single the model's effective drive
is too **short**. [HF09]'s pairs are not a general on-water drive time; do not move every
boat to them.

### Handle power moved 53% and nobody noticed
**Impact: high — handle power is what CP and W′ are measured against.**

`a053540` made the blade load perpendicular to the shaft. Its message
says `f_x` is unchanged so "nothing about speed or power moves". That is
true of thrust and of boat speed. **It is false of handle power.**

The handle sweeps about the pin, so its velocity is perpendicular to the
shaft, and `mean_handle_power` dots the *whole* force vector with it.
With the old `+side` sign the force sat at an angle to the handle
velocity and the dot product carried a `cos(2φ)` factor; with the
corrected sign the force is parallel to the handle velocity and the
factor is 1. Measured directly on the eight at rate 28:

| sign | mean handle power |
|---|---|
| old, `+side` | 411.1 W |
| corrected, `−side` | 629.6 W |

**+53%.** Every η in this file moved by the same factor, `mean_handle_
power`'s own docstring ("about 470 W per rower at scale 1.0") is stale,
and so is any pacing or W′ calibration that was fitted against the old
number — including v0.13's per-rower reserve.

The new value is the physically right one: a rower pulling perpendicular
to the oar does full work on it, and the old `cos(2φ)` was an artefact of
the sign bug. So this is a correction, not a regression. But it was
invisible for the same reason everything else here is: **nothing measured
it.** The validation scorecard caught it on its first run, which is what
the scorecard is for.

#### What it does to every published speed

`mean_handle_power` is the unit that converts watts into `power_scales`.
Both the trainer (`fpv.py`: `base_scale = nominal_power / reference_power`)
and the report (`hocr_four`: `power_scales = target / unit`) divide by it,
so a 53% rise in the unit is a **35% cut in the force scale** for the same
stated wattage. On this project's own four, at its measured 131.2 W per
rower:

| | handle power at scale 1.0 | power scale for 131.2 W |
|---|---|---|
| before `a053540` | 486.4 W | 0.2698 |
| after | 744.9 W | 0.1761 |

So the boat is driven **35% softer** for the same crew watts, and every
speed computed before `a053540` is stale — including the report's 2.70 m/s
for the four and the "+7% / +35% optimistic" split, none of which have been
rebuilt since. **The report needs a full re-run before any of its numbers
are quoted again.** The released trainer is *not* affected: v0.13 was cut
at `6836a47`, before this commit.

*Separate, and answered 2026-09-27:* `mean_handle_power` dots the **oarlock**
force with the **handle** velocity. Under [F09]'s ideal lever those are
not a conjugate pair — `F_h = −(L − r_h)/L · F_o` — so the product carries
a gearing factor: it reads ~1.46× a measured handle power on [BR24]'s rig
(SOURCES §158). `mean_handle_power(boat, definition="handle")` now gives the
true handle power (Done, "Handle power by its real definition"); the default
`"oarlock"` stays for the frozen trainer, so switching a consumer is a
promotion decision (STATUS §3.5).

### Still open: should an eight have a combined fin-and-rudder?
**Impact: low, but it is an unexamined modelling change.**

`0b35995` replaced the eight's separate skeg with one `_fin_with_rudder`,
so `catalog.eight()` now has a single controllable surface where the four
still has `[skeg, rudder]`. Physically a shell's rudder *is* a flap on the
fin, so the combined surface is defensible — but the change was made
inside a large commit, it silently disabled 14 tests (see Fixed), and
nothing records why the eight and the four should differ. Not settled.

### The two speed models disagree by a factor of 2.3 in efficiency
**Impact: high — it decides every published target.**
**Cause found:** see the item above — the blade force carries no
velocity term, so the implied efficiency is proportional to speed.

`CoursePacing` (which produces the targets in `scripts/targets.py`)
solves `R(v)v = 0.80 x gate power x rowers`: a flat blade efficiency of
0.80. The 6-DOF simulator, driven through `power_scales`, implies an
efficiency that RISES with power and is far lower:

| gate W/rower | simulator speed | implied efficiency |
|---|---|---|
| 131 | 2.71 m/s | 0.34 |
| 188 | 3.29 m/s | 0.40 |
| 250 | 3.89 m/s | 0.49 |
| 486 | 5.60 m/s | 0.70 |

Some rise is real — a slower boat slips its blades more — but 0.34 is
implausibly low, and the two halves cannot both be right. On the same
crew they predict 23:49 and 29:43 for the same course.

The field says `CoursePacing` is closer: the slowest crew in six years
of results is 25:33, and the simulator would need 188 W a rower just to
row that, which is a strong 60+ erg. But this is inference, not
measurement.

**Localised to the oar-to-hull conversion.** Over one cycle at scale
1.0, the mean forward force the oars put into the hull is 248.7 N, and
the crew's handle power is 1945 W. At the speed the simulator settles
at, that is a propulsive-to-handle ratio of **0.346** -- and 0.346 is
exactly `blade_efficiency x inboard/outboard` (0.78 x 0.445).

The FORCE relation looks right: for the boat-and-crew system the
external propulsive force is the blade's reaction, `F_handle x
inboard/outboard`. What does not reconcile is the POWER. For the
efficiency to reach 0.78 the boat would have to move about 2.25 times
the handle speed; the geometry here gives nearer 1.2-1.6, and the
shortfall is the whole gap.

So the open question is narrow and worth stating exactly: whether the
handle kinematics (and therefore `mean_handle_power`) are consistent
with the force path, not whether the hull or the gearing is wrong.

**Why no existing test caught it.** The Holt validation SCALES oar force
until the delivered power matches a target, so it never exercises the
handle-power-to-force relation at all -- it is calibrated around
whatever that relation happens to be. The 6-DOF path is validated for
force to speed and unvalidated for watts to force, and the trainer uses
the second.

**Partly settled, and it goes against the simulator.** Sammamish rowed
this category in 2024 and finished 12th of 20 in 22:07.9. Asked what
that took:

* `CoursePacing` says **164 W a rower** -- a 5 km erg of 21:27.9, which
  is an ordinary masters women's score and lands mid-field exactly where
  the crew finished;
* the 6-DOF path says **223 W** -- a 5 km of 19:22.6, which for a 60+
  woman is close to national level, for a crew that came 12th of 20.
  That is not believable.

So the flat 0.80 is closer to reality than the simulator's power chain,
and the published targets stand. What is still open is WHY the 6-DOF
path is so lossy -- whether the fault is in `power_scales`, in the
blade model, or in the unsteady losses.

### The balance controller has nothing to do
Found while making the crew's port arms port (the kinematics signature
omitted the side; see Fixed).  With that bias gone, the 6-DOF eight is
**roll-stable at race pace on its own**: from an 8 deg initial roll it
returns to 0.04 deg within 6 s with no balance controller at all, and
every authority — full, oars-only, constant, none — gives the same swing
(0.047 deg matched, 1.331 deg at a 60 ms split).

The terms at 2 deg of heel, 4.6 m/s, eight: buoyancy −36.7 N m, gravity
+75.7 (net +39, destabilising, as `roll_divergence_time`'s surrogate
says) — and **appendage −209.4 N m**, at zero sideslip and zero roll
rate.  A fin restoring roll five times harder than the hull destabilises
it is either a real heel–sideforce coupling or a frame slip in how the
appendage moment is taken about the hull origin; nobody has checked
which.  Until that is settled, "the boat has to be sat" is a surrogate
claim the simulation contradicts, and the two balance tests that assumed
it are expected failures pointing here.

### The crew cannot hold a steady heel through the recovery
The phase-limited balance authority (SOURCES §15, `PhaseAuthority`:
1525 N m on the drive, 93 N m on the recovery) loses an eight to a steady
heeling moment just beyond the recovery figure, where the flat 4000 N m
`max_moment` holds it to hundredths of a degree.  Measured with the
harness in `tests/unit/test_trim.py`: eight at rate 32, 4.6 m/s, 16
strokes, a steady **102 N m** heel (1.1 × the recovery authority, an 80 kg
rower 13 cm off the centreline).  Swing is the mean of the last three
strokes; "over" is a swing past 180°.

| authority | no trim | learned trim | novice | practised |
|---|---|---|---|---|
| flat `max_moment` | 0.069° | 0.020° | 0.058° | 0.025° |
| `PhaseAuthority` | over by stroke 4 | over by stroke 6 | 13.7° | over by stroke 6 |

At 30 N m the phase window never binds and the two authorities give
bit-identical swings (0.033°, 0.013° with trim).  With no balance
controller at all the boat goes over even at 30 N m (290° in the first
stroke), so the self-righting in the item above is for a disturbed but
unloaded boat, not for one carrying a steady heel.

**History.**  §64 diagnosed this on 2026-09-01 from swing growing over
strokes (1.43 → 1.90°).  The load behind that growth was the port rowers'
starboard arms (see Fixed): at `da0a0b9~1` the harness gives 1.39 → 1.99°
without trim and 2.37° with it; at `da0a0b9`, 0.038° and 0.015°.  With the
bias gone both tests XPASSed on a 0.03° swing from 2026-09-08 (the
"2 xpassed" in that commit's full run, and in the full run of 2026-09-13)
while exercising nothing.  They now apply the heel explicitly and are
strict xfails with `raises=AssertionError`.  The harness asserts that the
boat stays under a 45° swing before comparing, because post-capsize
numbers missed passing the trim threshold by only 6% (145° against 137°).  A flat-authority companion,
`test_the_same_heel_is_held_with_a_flat_authority`, must pass, so a strict
xfail cannot be failing for a reason other than the one it names.

**Not settled:** whether a real crew holds a 100 N m heel through the
recovery (a crew visibly sits out a lean), and so whether 93 N m is too
little authority or the missing mechanism is elsewhere, such as more than
2° of trunk lean.  Neither the learning gain nor the test thresholds
should be tuned to hide it.

## Open — numbers nobody has measured

These are placeholders. Each is labelled in the code as such; this is
the index of them.

| what | value | where | basis |
|---|---|---|---|
| novice power scatter | 0.110 | `crew/variability.py` | extrapolated along the elite→junior slope |
| novice timing scatter | 0.075 | `crew/variability.py` | same |
| square-up fraction | 0.25 of recovery | `crew/blade_contact.py` | "roughly where a crew squares"; put in a constant so it can be moved |
| balance falloff with inexperience | 60→150 N, 0.7→2.0° | `sim/control.py` | judgement; only the *ideal* end is calibrated |
| bias as a fraction of scatter | 0.45 | `crew/variability.py` | judgement |
| blade clearance on the recovery | 0.08 m | `crew/blade_contact.py` | typical, not measured |
| roster rower stature | 1.63 m W, 1.75 m M | `crew/roster.py` | NHANES population mean; the squad sheet logs weight and erg scores but never a height |

The roster stature is the one placeholder that is flagged in the
product as well as here: every rower built from `data/squad_roster.csv`
carries `stature_estimated=True` and the rig editor prints the height
with a leading `~`. Their *power* is measured; their *body geometry* is
a guess, and stature drives every link length in the kinematics, so it
moves the crew's centre-of-mass travel and with it the hull's speed
fluctuation. The two should never be quoted with the same confidence.

Also: `CP = 302.7 W` and `W' = 11.4 kJ` are literature means, not this
crew. They set the *shape* of every pacing answer and should be
measured before any number is quoted to an athlete.

---

## Open — validation gaps

### `RouteEvaluator.elapsed` is not a race time on the Charles (2026-10-09)

For a masters four on the legal arch line, `elapsed` is 53 265 s against an `elapsed_clean` of 1 299 s,
and 173 850 s on the race card's optimised plan line. The feasibility penalty `excess_turn` multiplies
it: the steering model (`ReducedModel`, an eight) reads `peak_yaw_rate` 3.1-8.4 deg/s from the line's
curvature at the evaluator's ~5 m sample spacing, and drains W' (`w_prime_low` 0). Most of that
curvature is the chart: the extracted centreline has 150-200 m S-wiggles (e.g. 725-950 m past the
start) that a constant-offset line follows. Measured as the GPS measures a real boat (heading over 30 m),
the same lines peak at 2.4-3.0 deg/s; the squad's boats peaked at 2.7 deg/s at Tail of the Lake.
**Affected:** anything that ranks or reports Charles lines by `.elapsed`. The race card uses its own
integration (`coxswain/raceday/card.py` `_sections`) and `flow.py` was switched to it after reading
the penalty as a 30 s flow effect. **Fix to consider:** smooth the centreline (or measure yaw over a
boat-length scale) before the feasibility check; do not change the shipped defaults.

### The simulator has not been checked against a measured turning cost (2026-10-08)

The squad's own Tail of the Lake 2026 GPS gives the speed a hard rudder costs: dv/v = k omega^2, k =
0.0071 +- 0.0009 (masters 4+) and 0.0099 +- 0.0009 (masters 8+), omega in deg/s
(`research/raceday/rudder_totl.py`). The race card applies it directly as a product correction
(`coxswain/raceday/card.py`, `RUDDER_K`). The physics has not met it. `ReducedModel` charges almost
nothing in the Charles bends, and the 6DOF hull with fins and rudder has never been driven through a
measured turn. **First comparison (2026-10-09), `ReducedModel` against the measurement:** same shape
(both go with the turn rate squared), but the model is **8-9x too small**: at 2 deg/s it charges 0.37%
(four, 3.5 m/s) and 0.44% (eight, 4.1 m/s) against 2.8% and 4.0% measured; its pressure split does not
engage below ~3 deg/s (rudder authority covers it). Candidates for the missing physics, to be sourced,
not fitted: the hull's drift (sideslip) and the induced drag it brings, the rudder's own induced drag
at angle, fin drag in a turn, and the thrust a crew loses to pressure-split and set-up in a turn.
Consequence: any optimised line built on `ReducedModel` alone (earlier line studies) treated bends as
nearly free; the race card uses the measured cost and is not affected. **Next:** run the research-profile simulator through the measured heading-rate
profiles and compare the loss per stroke. Disagreement points at missing physics: rudder drag, fin
side force, pressure-split thrust loss. It is not a coefficient to fit. Data table and practice tests
to collect: PHYSICS_PROGRAMME, "Calibration and validation data from the squad's own boats".

### Michell is still 7–9% slow on singles
Against Holt it is excellent on doubles (+0.6%, +0.5%) and still low on
singles (−6.7%, −9.1%). Better than the constant coefficient on all four,
but the singles gap is real and unexplained.

*The research profile, 2026-09-14* (dynamic oar, tier 1 blade, [CR06]'s catch,
Sretenskii wave drag), at Holt's measured power and rate with the torque
matched: M1x **4.159 against 4.609 m/s (−9.8%)**, W1x **3.647 against 4.182
(−12.8%)**, and the doubles standing in for pairs −1.3% and −2.6%. The singles
gap persists under the research physics and is wider than the shipped model's.
Holt's power is gate power, used as `handle_watts` directly. The first
candidate is sculling-specific: [CR06]'s scull `C₂` = 58.7 is their computed
nominal value, and their own best fit to data was 2.4× that.

*Diagnosed 2026-09-13: this is not a hull or blade defect.* Scratch scripts and
outputs are in the session's `phase4/`. Nothing below changes the model.

| candidate | test | result |
|---|---|---|
| Blade `C₂` too low | `C₂` × 2.4, [CR06]'s own singles fit | M1x −6.0%, W1x −9.7%. Blade efficiency rises 0.71 → 0.79; swing barely moves. Closes 3–4 points, not 10–13. |
| Hull priced too dear | R(v)·v / P at Holt's measured speed, no simulation | Needs 0.97 (M1x) and 1.06 (W1x) of the measured power. The doubles need 0.78. A steady boat can only reach η_blade·η_velocity ≈ 0.63–0.76. |
| Catalogue single too big | Rebuilt at [L9701]'s Empacher (7.925 × 0.274 × 0.101) and King 1X (8.077 × 0.273 × 0.114) | Wetted area only 1% smaller. M1x −8.3% / −8.7%, W1x −11.2% / −11.6%. Closes 1–1.6 points. |
| Our drag differs from real-hull predictions | [L9701]'s own C_t curves, read at Holt's Fnv | Empacher at 4.609 m/s is **69.6 N**; the model gives 67.0 (Empacher dimensions) and 70.5 (catalogue hull). King 2X at Holt's M2- speed gives 124.3 N against the model double's 119.7. The model agrees with Lazauskas within 1–4%. |

So Lazauskas's real-hull prediction says the same as the model: an M1x at
4.609 m/s needs **96% of Holt's 334 W** at the mean speed, before any blade or
surge loss. For the pairs it is 81–85%. The singles gap follows **Holt's
sculling power figure**, and three things in [H20] and around it bear on it:

- **Definition.** Peach power uses the gate force *along the boat's long axis*.
  That is the normal force × cos θ. The model's handle power is the full moment
  × ω. Over Holt's own measured arcs and peak-force angles, the power-weighted
  cos θ is **0.89–0.92 for singles (arc 105°) against 0.94–0.95 for pairs
  (82°)**.
- **Cross-check.** At Holt's own rates, [K00]'s regressions give handle power
  that Holt's scullers reach only **0.73 (M1x) and 0.77 (W1x)** of. The
  sweepers reach **0.89 and 0.98**. The cohorts differ, but the sculling-only
  shortfall matches the definition.
- **Conditions.** The water was **26 °C** ([ITTC11]: ν 0.873 × 10⁻⁶ against
  the catalogue's 1.139 × 10⁻⁶ at 15 °C). The wind was 1.4 m/s
  cross-tail. Both favour every class.

[HLBS18] adds that any moment × ω power is ≥ 10% below true mechanical power.
The model's prescribed body shares that omission, so no factor is applied for
it.

*Measured under Holt's conditions* (`holt_conditions.py`): research profile,
catalogue hulls, torque matched, water at 26 °C from [ITTC11]. The long-axis
share is estimated from Holt's own angles.

| class | 15 °C, Holt P | 26 °C, Holt P | 26 °C, Holt P / share | share | swing (Holt) |
|---|---|---|---|---|---|
| M1x | −9.8% | −8.5% | **−4.9%** (367 W) | 0.910 | 67% (49%) |
| W1x | −12.8% | −11.5% | **−7.7%** (250 W) | 0.894 | 70% (51%) |
| M2- (double hull) | −1.3% | +0.0% | **+2.3%** (404 W) | 0.941 | 62% (55%) |
| W2- (double hull) | −2.6% | −0.4% | **+1.9%** (256 W) | 0.939 | 65% (53%) |

Warm water is worth 1.3–2.2 points on every class. The power definition is
worth 3.6–3.8 points on the singles and 2.2–2.3 on the pairs. Together they
take the singles from −10/−13% to −5/−8%, and the pairs from −1/−3% to +2%.
**A singles-versus-pairs spread of about 7–10 points remains.** Its
candidates:

- The pairs row a double's sculling rig, not a sweep pair. *Measured
  (`holt_pairs_sweep.py`):* the same double hull rebuilt with a two-seat sweep
  rig, using the catalogue's `SWEEP_OAR`, `SWEEP_ARC` and the four's 0.83 m
  span, with no rudder:

  | class | 26 °C, Holt P | 26 °C, Holt P / share | double stand-in | swing (Holt) | blade eff. |
  |---|---|---|---|---|---|
  | M2- | **−3.4%** | **−1.3%** | +0.0% / +2.3% | 66% (55%) | 0.699 |
  | W2- | **−4.3%** | **−2.1%** | −0.4% / +1.9% | 69% (53%) | 0.710 |

  **Withdrawn the same day: these pair rows are not a propulsion result.**
  `pair_yaw_check.py` found the rudderless M2- pair, driven with no helm,
  **turning 5.4° per stroke**. Its mean sideslip was 6.6°, and it was heading
  78.6° off after 16 strokes. So part of its deficit is cross-flow drag from
  going round in a circle. A real pair holds its line by the two rowers pulling
  unevenly. The comparison needs the pair balanced straight, for example by
  trimming stroke against bow power until the mean yaw rate is zero, before it
  can say whether the stand-in flattered the pairs. Until then the spread is
  **not** known to be smaller than 7–10 points.

  *Steered by pressure (`holt_pairs_steered.py`).* The Coxswain's own pressure
  split was driven by a PD loop on heading (gains 2.0 per rad and 1.0 per
  rad/s, a control choice), with torque matched to power with that coxswain in
  the loop. The pair stopped circling but **did not run clean**: over the last
  stroke it still turned 2.7–3.5°, with a mean sideslip of 5.1–5.9°, and it
  needed a mean |split| of 0.35–0.38, about 118% against 82% pressure.

  | class | 26 °C, Holt P | 26 °C, Holt P / share | yaw per stroke | mean sideslip |
  |---|---|---|---|---|
  | M2- | −1.8% | +0.5% | −3.0° | 5.3° |
  | W2- | −2.1% | +0.1% | −3.5° | 5.9° |

  With sideslip left in, these rows **bound** the pairs rather than measure
  them. The pairs lie between the steered sweep pair (−2.1 to −1.8% as
  printed) and the double stand-in, which ran exactly straight (−0.4 to
  +0.0%). **The rig is worth at most about 2 points.** The spread from the
  singles stays **6.4–9.4 points** as printed. Running a pair clean needs its
  real means of balance, which the rig does not have: rigging asymmetry such
  as oarlock span, oar length or inboard per side, and hull shape. These rows
  are not pursued further; the spread's other two candidates are next.

- The swing, too large everywhere and most on the singles. *Priced
  (`holt_swing_cost.py`):* the model's last-stroke speed trace was rescaled
  about its mean to Holt's measured peak-to-peak and priced with the hull's own
  resistance curve. The speed cost follows from the local exponent of
  R(v)·v, measured at 2.84–3.02.

  | class | swing, model (Holt) | η_velocity, model / at Holt's swing | power wasted | speed cost |
  |---|---|---|---|---|
  | M1x | 69% (49%) | 1.128 / 1.065 | +5.9% | **−2.0%** |
  | W1x | 72% (51%) | 1.171 / 1.094 | +7.1% | **−2.2%** |
  | M2- | 63% (55%) | 1.104 / 1.076 | +2.6% | **−0.9%** |
  | W2- | 66% (53%) | 1.132 / 1.089 | +3.9% | **−1.3%** |

  The excess swing costs the singles about **1 point more** than the pairs, a
  small part of the spread. It is also partly circular: the singles are
  slow, and the relative swing grows as speed falls. The shape is the
  model's, so a Holt waveform could differ.

**The spread, accounted for so far** (Holt's power as printed, 26 °C): the
rig ≤ 2 points and the swing about 1 point, leaving **at least 4–7 points
unexplained**. What remains lies in the power figure, not the boat. Holt's
long-axis definition would account for 3.6–3.8 points on the singles against
2.2–2.3 on the pairs, and the scullers read 0.73–0.77 of [K00] against
0.89–0.98 for the sweepers. Neither can be settled without Peach's own
definition or a sculling Peach-versus-oar-shaft comparison. **The singles
item is parked here as a measurement question, not a model defect.** No
research-profile number changes.
- Holt's scullers and sweepers are different cohorts; see the [K00] ratios
  above.
- The swing is too large everywhere, and most on the singles, where the crew
  is the largest share of moving mass.

Holt's stated Peach definition is taken at its word. Peach's own
documentation has not been obtained, and it would settle whether the force
really is resolved along the boat axis. **Two measurements disagree on the
sign** (SOURCES, "What Peach power actually is"). [H21], the same group on a
mechanical rig, found Peach 8–17% *low*. [BR25], on the water in an eight,
found Peach 6–11% *high* against an oar-shaft sensor, and blames the oar's
axial force at non-perpendicular angles. Both tested sweep oars only. So the
cos θ column is what Holt's words imply, not an established correction.

### Surge swing is 10–31% too large
Model against Holt: ratios 1.31, 1.31, 1.10, 1.18. `scripts/unsteady.py`
squares this quantity, so the error is four times worse there.

*The research profile, 2026-09-14:* ratios 1.43, 1.43, 1.16, 1.28 (swing 70, 73,
64, 68% against Holt's 49, 51, 55, 53%) -- larger than the shipped model's on
all four. Largest on the singles, where the crew is the largest share of the
moving mass.

*2026-09-26:* the research leg-placement correction (SOURCES §157, Fixed) adds
0.9-1.05 points to the research swing and ~1 cm to crew CoM travel, which widens
this gap. The model's travel for [BR24]'s athlete is now 0.799 m against his
0.71-0.74 m. The excess is not in where the leg masses sit; the joint-angle
excursions are the next suspect.

*2026-09-26, [BR24] like for like (SOURCES §158):* at his 432 W and on his arc the research
model rows 4.652 m/s against his 4.641 and swings 61.0% against 49.1%. The twelve points
decompose: the crew's timing ~4 (his seat plateaus near 1 m/s, legs before trunk; the
model's CoM peaks at +1.64 m/s relative to the hull against his +1.04), his force shape 1,
averaging under 1, and ~6–7 at the catch, where the model's blade delivers almost nothing
for 0.2 s (8 N·s by 0.3 s against his 26) even with his force and his body. Neither catch
rule reproduces his early loading. CoM travel is not the lever: his trunk sweep cut it 4 cm
and IVV by one point. Next: the catch (blade squared and immersed; [G19]).

*2026-09-27 (SOURCES §159):* the literature's leads, tested. Hull drag is right (his
recovery alone: 73–79 N at 4.64 m/s; model 75.4). The tier 2 lift+drag law fixes the dip
at [CG07] amplitudes but is 4.5% too efficient; scaled to his speed, IVV is 56.4% again.
Patton added mass is worth under a point; the dynamic oar applies no immersion factor.
The model's blade still loads late under every law (1/45/122 N at 0.1/0.2/0.3 s against
his 55/111/174). Remaining suspects: the oar balance's share of his handle torque at the
catch (reflected crew inertia) and the sweep entry. Not a blade coefficient.

*2026-09-27, the crew share split (SOURCES §160):* driving his model with the [CR06] athlete's
on-water timing recovers about 2 of the 4 crew-timing points; the rest is his own legs-first
style. What the two on-water scullers share against the ergometer body is a longer drive
(0.53–0.54 vs 0.47) and a later body swing on the recovery. That is what an on-water driver
should encode.

*2026-09-27, the catch located (SOURCES §161):* not the entry rate (his measured air phase
moves IVV under a point) but the oar balance. With the reflected crew inertia taken off the
oar, his force loads the blade early and the catch dip matches his (3.44 vs 3.46 m/s at
0.10 vs 0.11 s), though the boat then runs 3.9% fast. The split of the rower's effort between
body and handle — phase 4.3's hands-on-handle constraint — is the fix.

*2026-09-27, sprint 1 groundwork (SOURCES §162):* blade depth from his vertical oar angle
moves IVV ≤0.2 points; the timing the two on-water scullers share moves it <1 point (so §160's
transferable 2 points are the drive curves' shape). With his oar angle, blade depth and body
all prescribed, no blade law reaches his speed (slip 4.37, tier 2 4.46 m/s against 4.64). At
his own kinematics the slip law gives 37 of his 105 N·s of drive impulse per oar, and no
constant C2 at any centre of pressure gives more than 78% of it, or his catch, or his finish.
The catch deficit is the blade law after all — a blade that loads with little normal slip —
and the oar balance of §161 is how the force-driven model compensates (its oar turns faster
than his). Next: an unsteady blade load (sprint #5) tested against `blade_law_check.py`.
*Later the same day (§162, #5 first tests, corrected):* the robust result needs no fit —
driven by his *measured* blade force, the model's hull and his body swing 50.8% against his
49.1%, so hull and body are right and the gap is the blade's force time course. The fits to
him (added mass negative, lift 0.40–0.76, a tip centre of pressure) are single-athlete
diagnostics and enter nothing (SPRINT rules 5–6). Next: a blade from sourced physics only
([CG07] + [LB19] added mass + strip integration + immersion), validated on both athletes.

*2026-09-27, the sourced blade (§163):* 15 configurations of sourced or derived blade physics
(flume or full-size coefficients, Patton or [LB19] added mass, strip integration), none
fitted, settled at each athlete's measured power: all within ±3% of the two athletes' mean
speed, and IVV 57.6–61% against ~49% in every one. Added mass moves IVV the right way by
1–1.5 points. The blade is not where the IVV gap is; the crew's force time course is (#1).

*2026-09-29, sources reproduced (§165):* [CR06]'s Model 1 on her measured stroke gives 3.80 m/s
against their printed 3.83; tier 2 reproduces [CG07]'s measured Big Blade (rms 0.07 / 0.10);
Coppel's Table 3.7, Grift's printed numbers and Patton's 1.3 kg all reproduce. The full-size
correction had been misread (0.65 instead of 0.735, and lift is reduced most at small angles):
now per angle, and the Coppel rows rerun. Deep depth on a surface-carrying set, and strips on
the fitted C2, are now refused by the code.

*2026-09-29, phase 4.3 rung 1 (§167):* with the hands held on the handle (`crew="handle"`) and
the model's own prescribed body, IVV is 48.7% on [BR24]'s arc (his 49.1%) and 46.1% on [CR06]'s
(her 49.4%) with the ergometer timing, 55.1% and 51.1% with [K05]'s on-water timing. Nothing is
imposed; at equal power (cube law) speed is within ±2%. The handle force peaks too early and too
sharply against the [LE26] / [H20] populations: the hands' time law is the remaining item.

### The hands' drive law is sourced (2026-09-30), but the force it gives peaks early
[K05] Fig. 1 digitised; `PopulationDriveSweep` reproduces [BR24]'s measured oar angle to 1–6°
through the drive (SOURCES §170). With hands on the handle and the tier 2 blade: IVV 54.3% / 50.1%
against 49.1% / 49.4%, power 301 / 237 W against 432 / 261 W. *Corrected (§171):* the "too peaky"
force was the law's linear interpolation (acceleration spikes on the oar); smoothed within the
digitisation's ±0.03 m/s, peak/mean is 1.94 / 1.71, inside the populations' 1.6–1.9, and entry/peak
0.23 / 0.17 against [LE26]'s 0.17. *Open:* the force peaks early (catch to peak 0.11 / 0.28 s
against 0.38–0.43) — an early-drive overload at small attack angles; the body's leg/trunk travel
option (§169) is still a study, not wired into a profile.

### Constant blade added mass spikes the handle at entry (2026-09-30)
Blade added mass now runs with the hands on the handle (§171; consistency tests in
`tests/unit/test_handle_mode.py`). Patton / [LB19] move IVV 2–4 points toward the athletes, but
held constant from the instant of entry they put 550–1200 N on the handle there (entry/peak 1.00
against [LE26]'s 0.17). The spike is the hands' blade acceleration (ℓφ̈ 16–24 m/s²), stable
across the drive law's smoothing, not a smoothing artefact (§172). Grift's eq. 2.15 would not
remove it (the potential mass acts at once; entrainment is on top); at the surface his added-mass
response is weaker, and in his realistic stroke the force just after the catch is small. *Next:*
an added mass scaled by the blade's immersion, with a surface-reduced coefficient — needs a
population immersion history. Study options; nothing defaults.

### The population's kinematics close its boat motion; the athletes still swing too much (2026-10-02)
With [K05]'s leg travel (0.51 m; the model's legs travel 17% too far) the population test gives
[K05]'s catch dip within 0.3 m/s², acceleration to 1.2 m/s² rms and a velocity swing inside the
individual range (SOURCES §175). On the two athletes, with [K05]'s timing and their own measured
travels, speed at equal power holds within 3% but IVV stays 6–10 points high (swing 12–20% over).
*Next:* where the athletes' extra swing comes from; the late-drive unloading.

### Population test of the blade and hull from [K05] (2026-10-02)
[K05] Fig. 1's force, recovery branches and boat acceleration digitised and checked against its
table; with the population's hands **and body** the slip law reproduces the population's force
shape (rms 0.164 of peak) and its catch dip (−9.3 against −7.9 m/s², individuals −11 to −14),
SOURCES §174. Tier 2 fails it (front-loaded). The drive law now has physical turning points
(`turning_progress`, default). *Open:* (1) the blade unloads early in the late drive (0.34 of peak
at 70% vs 0.54; zero by 90% vs 0.24) — rig gearing, [K05]'s rig unpublished; (2) the athlete
rung-1 runs (§170–173) used the pinned law — rerun; (3) the [K05] body is a research script,
not yet a simulator option.

### Blade immersion at the catch is built and validated (2026-10-02); catch slip short and [BR24]'s late drive open
BioRow's norms (first wetting when the blade turns driving, ~65 ms; buried after another 4° of
oar travel) built as `EntryImmersion` (SOURCES §173). Predicts BioRow's 6° catch-to-buried
(5.3–5.9°) and the 65 ms entry (44–56 ms) unimposed, force width in band on [CR06]. Population
force curves bound the entrained water at entry below ~0.1 of Patton. *Open:* (1) [H20]'s catch
slip stays short (2.8–5.3° vs 7.7–9.7°) — the force rises too fast once buried, tier 2's
small-angle overload; (2) [BR24]'s finish slip 42–46° vs 14–18° — the force collapses after
mid-drive on his arc ([CR06] passes); (3) the database *mean* burial, asked of Kleshnev (q. 7).

### Catch-to-peak is ill-conditioned on a plateau (2026-09-30)
Rung 1's force has a broad plateau, so its argmax moves 0.14 → 0.28 → 0.14 s on [CR06] as the
drive law's smoothing goes 0.02 → 0.03 → 0.05 m/s (§172). Replace it with a plateau-robust
descriptor (time to 90% of peak, or the force centroid) before comparing with [LE26] / [H20].

### The body and the oar disagree kinematically (2026-09-30)
Hands on the sweep's handle, arms solved from the keyframed shoulders: bent at the catch
(71–86% of arm length) and stretched past their length early in the eight's drive (103–106%),
SOURCES §169a. The chosen raised-cosine sweep outruns the body; the catch posture sits too far
aft for the rig's catch angle. *Next (rung 2a):* the oar angle from the body — straight arms
until the arm draw, a catch posture that reaches the catch angle with straight arms — in place
of the chosen sweep.

### The shipped fin law is not Whicker & Fehlner's (2026-09-29) — research switched; two things left
[WF58] eq. [1] (read from the report) with the hull as a reflection plane gives the eight's fin
up to ~1.55× the shipped lift (SOURCES §168). *Study done (§169):* the research profile runs
eq. [1] (C_Dc 0.80, reflection 2.0, Ω the quarter-chord sweep). The "fitted `munk_factor =
0.35`" was stale (0.50 since the photographed fin), and refitting it on the research eight
at every reflection 1–2 returns **0.49–0.50**. Full helm gives 3.0 deg/s whatever the fin law,
because the rudder is a flap on the fin and control and damping scale together. Steady radius
is 157–167 m at 25° and 97–99 m at 45°, and C stays positive everywhere. The shipped game stays
on the legacy law.
*Still open:* (a) the response ratio 25°/5° is **3.8 (reflection 1) to 4.8 (reflection 2)**
against the coxswain's "roughly 3"; (b) the reflection factor is a named choice (2 = [WF58]'s
definition). Both need a measured rudder-step heading trace or turning circle from a coxed eight.
The fin sits outside [WF58]'s tested planforms (taper 0.017 vs 0.45; Ω 24° vs −8 to +11°).

### The eight is validated only by inference
Holt measured singles and pairs. The boat this project cares about most
has no measured counterpart in the comparison.

---

## Open — presentation

### Headless `--frames` is slow
About 50 s for 122 frames, because it now draws every step so that
catch-driven effects (puddles, splash) can appear at all. Fine for
screenshots; painful for long sequences. CI is unaffected — it passes no
`--frames`.

### Windows CI cannot render
The runner is a headless service session with no usable OpenGL, so the
render check warns instead of failing there and the payload is verified
by file presence. The Windows artefact is built and run locally before
release.

---

## Performance — measured, on this desktop

A rower reported the trainer "unusably sluggish" on an old gaming
laptop.  Profiled headless, 180 frames of an eight on Head of the Lake
at Standard, with nothing else running.  The numbers are this machine's;
the ratios are what matter.

| what | before | after | how |
|---|---|---|---|
| physics per frame | 31–34 ms, every tier | **2.9–3.6 ms** at 50–60 Hz (p50); 4.7 ms at High's 100 Hz | crew kinematics and oar force tabulated once per stroke (`Boat.tabulate_crew`, trainer only); 60 Hz is the same boat to 0.2 mm |
| `seattle._inside` at start | 14.2 s | 0.96 s | matplotlib's C crossing test with a bounding-box pre-filter; identical answers |
| world build at start | 33–37 s | 10–16 s | walls emitted per building in numpy; GC off for the build |
| crew tables at start | — | 0.3–1.1 s | one chain solve per sample; shared by kinematics signature; warmed after the timing scatter |

Per tier, 150 headless frames of an eight on Head of the Lake, medians
after ten warm-up frames, **on this machine's Intel UHD Graphics** — an
integrated part, which is the case the rower reported. `--bench` prints
these; the per-pass GPU timers are what found the water.

| tier | before | after | water pass | world pass |
|---|---|---|---|---|
| Ultra minimal | — (new) | **17.1 ms, 59 fps** | 5.3 ms | 3.8 ms |
| Minimal | 41.1 ms, 24 fps | **16.5 ms, 61 fps** | 3.4 ms (was 7.9) | 3.8 ms |
| Standard | 62.3 ms, 16 fps | **24.2 ms, 41 fps** | 8.5 ms | 5.8 ms |
| High | 56.0 ms, 18 fps | ~27 ms | 8.8 ms | 6.5 ms |

Two things the numbers overturned:

* **Render scale hurt.** Drawing at 0.75 into an off-screen buffer and
  stretching cost 44.7 ms against 27.8 at full size on this GPU: the
  extra pass and copy outweigh the pixels saved on a part whose
  bottleneck is not fill. Every tier is at 1.0; `--render-scale` stays
  as a lever for a GPU where the balance differs.
* **"Flat" water was flat geometry with full per-pixel work.** Inside
  `exact_within` every fragment summed eight waves, sixteen puddles, two
  textures and the wake three times over for a gradient, nearest the
  eye where pixels are densest. The low tiers now take their normal
  from the vertex-baked slope (`water_flat`) and no exact band at all.

Peak working set, 120 headless frames, the interpreter itself:
**648 MB Ultra, 671 Minimal, 868 Standard, 887 High**, against
700–1,040 MB before the CPU mesh copies were dropped after upload.

Found on the way, and fixed: the kinematics signature omitted the side
of the boat, so a matched crew shared the stroke seat's chain and every
port rower wore starboard arms (0.15 m out on eight arm masses).  A
yaw bias, steering the boat.  The golden trajectory was re-recorded for
it — the second re-record, with the reason and the numbers in
`tests/test_stepwise.py`.

What the physics is NOT moved to: the GPU.  It is a small stiff 6-DOF
system on tiny arrays; a GPU's launch latency loses to the CPU JIT that
already runs the hull sweep.  There is no tensor workload here for a TPU.

---

## Done — running on the machine you have

### The offline physics programme — phase 0

Scaffolding for fixing the blade and the rower offline while the shipped
trainer stays frozen. **No physics changed.** See the plan of 2026-09-12.

| what | where | pinned by |
|---|---|---|
| physics resolved by **name**, not constructed implicitly; `shipped` is frozen, `research` and `learned` are the offline programme | `coxswain/physics.py` | `tests/test_physics_profiles.py` |
| `resolve()` and `resolve(None)` both give `shipped`, so forgetting a profile cannot promote research physics into the game | `physics.resolve` | same |
| the blade coefficient follows the rig — [CR06] fit `C2` at 84.5 sweep / 58.7 sculling — and the outboard comes from the boat, not the paper's 2.28 m | `PhysicsProfile.blade_model` | same |
| the trainer's physics pinned in **one place**: every menu route to a boat goes through `build_boat`, which applies `shipped` | `viz/menu.py` | same |
| a **source scan** failing if anything the trainer can execute names a non-frozen profile — a behaviour test cannot cover a path no test exercises, which is how v0.12 shipped its crash | `tests/test_physics_profiles.py` | itself, plus a planted-offence test so the guard can fail |
| one validation battery, every profile scored on it; targets carry provenance, and one that cannot be run is reported `pending` **with its reason** rather than dropped | `coxswain/validation/` | `tests/test_validation_scorecard.py` |
| targets above a profile's blade tier are `n/a`, never `pass` — Kleshnev's 78.5% against a tier-0 model checks the lumped constant against itself | `validation/scorecard.py` | same |
| the η-against-v defect **scored**: the fitted line reaches zero efficiency at 2.0% (eight) and 0.07% (four) of mean speed — through the origin on both hulls — with η/v flat to 2.7% and 1.3% | `validation/targets.py` | same, and `tests/test_blade_velocity.py`'s strict xfail |
| surge swing quoted at the fastest operating point, because it runs 77.4% at 2.81 m/s down to 37.6% at 5.93 and a figure at an unstated speed is not a target | `validation/scorecard.py` | same |
| the efficiency measurement has **one** definition, shared by the scorecard and the test that found the defect | `validation.scorecard.efficiency_at` | `tests/test_blade_velocity.py` imports it |

### The offline physics programme — phase 1, gate failed

Tier 1 was scheduled as "switch the blade model on". It has no viable
operating point, so phase 1 is closed and merged into phase 2.

| what | where | pinned by |
|---|---|---|
| the efficiency-only wiring measured to convergence, not to 70 s: the boat collapses 3.92 → 0.63 m/s from either direction | `validation/scorecard.py` | `tests/test_blade_tier1.py` |
| the sweep shape ruled out as the cause — flatness 0.00 / 0.30 / 0.60 all collapse | — | same |
| the mechanism identified: efficiency at the instantaneous surge, whose minimum coincides with peak oar force; 0.628 at the mean speed against 0.494 at the instantaneous | — | same |
| `SOURCES.md` §7's "5.10 to 4.28 m/s" corrected — it was an unconverged transient | `docs/SOURCES.md` | same |

### The offline physics programme — phase 2, the unit

The oar angle as a state, built and tested standalone before anything is
wired into the simulator.

| what | where | pinned by |
|---|---|---|
| `I·φ̈ = τ_handle(t) + l·F_n(φ, φ̇, v)`, integrated from the catch to the finish angle | `coxswain/crew/oardynamics.py` | `tests/test_oar_dynamics.py` |
| the inertia is a **required argument with no default** — the oar's own is twenty times too small and the rest is the rower's body, so a default would become a fitted parameter nobody remembered fitting | same | same |
| a prescribed angle delivers **+0.2 N·s at 4.85 m/s and −171 at 6.0** under the same force model; the dynamic angle gives +163 and +127 | same | same |
| thrust now **falls** with boat speed — the restoring term the efficiency-only wiring lacked | same | same |
| drive duration becomes an output: 0.970 / 0.720 / 0.634 s at 2.8 / 4.85 / 6.0 m/s for one pull | same | same |
| the integrator checked against a closed form (no water, constant torque → `φ = φ₀ − ½(τ/I)t²`) and for step convergence | same | same |
| the inertia **derived, not fitted**: `Σᵢ mᵢ\|∂xᵢ/∂φ\|²` from de Leva masses and the joint chain, both already in the model | `reflected_inertia` | same |
| it is not a constant — 93 kg·m² early in the drive to 13 at the finish — so the balance carries `½(dI/dφ)φ̇²`, which is a first-order term here and not a refinement | `InertiaProfile`, `OarDynamics.acceleration` | same |
| an unfitted drive-fraction prediction **on the oar alone** (fixed 4.85 m/s, constant pull): 0.319–0.406 across 183–808 W against 0.296–0.395 measured by [HF09]. **Corrected 2026-09-13: it does not hold on the full model** — see the open item on drive time and pace | same | same |

### The offline physics programme — phase 2, the gate

| what | where | pinned by |
|---|---|---|
| the oar balance coupled to hull surge — the smallest model that can answer the gate | `coxswain/sim/oarloop.py` | `tests/test_oarloop.py` |
| **gate passed**: the η-against-v line reaches zero at **8.9x mean speed** against the baseline's 0.020, and η is flat at 0.57–0.60 instead of rising 0.24 → 0.52 | same | same |
| published race pace reached at **380 W per rower**: eight 5.33 m/s (band 5.0–5.6), four 4.76 (band 4.5–5.1); re-measured after the blade-centre correction, 5.21 and 4.66 — where the prescribed model needed 720 W and 795 W and overshot anyway | same | same |
| boat-class ordering falls out at equal power: eight > four > double > single, imposed nowhere | same | same |
| the rower's pull takes the measured front-loaded curve, parameterised by oar **angle** because the drive duration is now an output | `torque_shape` | same |
| a seam in the shipped simulator: the oar block moved verbatim into `RowingSimulator._oar_loads`, and **bit-identical** across the move | `simulator.py` | `tests/test_stepwise.py`, `tests/test_kernels.py`, `tests/unit/test_state_cache.py` — 17 passed |
| the dynamic oar on the **full 6-DOF hull**: one angle per seat, blade load applied at the blade with no gearing factor, slip against the water-relative oarlock velocity so a turning boat's two sides differ | `coxswain/sim/dynamic_oar.py` | `tests/test_dynamic_oar.py` |
| handle power is **closed-form**: work per drive is `peak × ∫shape dφ` whatever the speed, so the torque for a stated wattage needs no search; the integrated measurement agrees to 1% | `DynamicOarSimulator.peak_torque_for_power` | same |
| the test that pins the efficiency-only collapse now builds that wiring **directly**, not through `research` — it is evidence of a failed approach and must not change meaning when the profile is repointed; the direct construction is proven identical to the profile's | `tests/test_blade_tier1.py` | same |
| `research` **repointed at the dynamic oar**: profiles carry an `oar` driver (prescribed / efficiency / dynamic), a contradiction between tier and oar is rejected, and `apply` leaves `blade_model` off for a dynamic oar so the efficiency wiring cannot be laid on top | `coxswain/physics.py` | `tests/test_physics_profiles.py` |
| UNSTABLE retired for **PARTIAL**, which names what is still unfinished: prescribed crew, synchronised crews only, report not ported. The tripwire still requires a warning on every unfrozen profile | same | same |
| **the prescribed oar block refuses a dynamic-oar boat** -- one check that covers the scorecard, the report and anything else, firing only when the prescribed force is about to be applied, so reading a trim state is still allowed | `RowingSimulator._oar_loads` | same |
| the scorecard **settles dynamic-oar boats at stated watts**, routed by the profile stamp, with drag priced by one shared helper; the questionable `mean_handle_power` conversion is kept out of the new physics | `coxswain/validation/scorecard.py` | `tests/test_validation_scorecard.py` |
| the full hull's residual rise in η is **decomposed, not smoothed over**. The guessed cause — the swing starving the blade — was measured and is backwards. Half is power lost to the swing through nonlinear drag (16% at 3 m/s, 6% at 5.5); half is the blade slipping more on a slower boat, which is real physics. The drag half rides on the prescribed crew motion, i.e. defect two | `DynamicRun.drag_power_ratio` | `tests/test_dynamic_oar.py` |
| the report **refuses a dynamic-oar profile at argument parsing**, before any expensive stage runs, rather than at the prescribed oar block's first derivative | `scripts/make_report.py` | `tests/test_dynamic_oar_consumers.py` |
| **`research` scored end to end on the baseline's own harness**: η zero crossing 1.462 (eight) and 1.592 (four) against a floor of 0.15, η/v spread 0.380 and 0.389 against 0.08 — both defect targets that `shipped` fails (0.020, 0.027), passed on both boats | `scorecard.run("research")` | `tests/test_dynamic_oar_consumers.py` |

**Open, found by that run:** the blade-efficiency *level* target
(Kleshnev, 0.754–0.816) scores **n/a** on `research`. It is read from
`boat.blade_model` and the prescribed sweep, and a dynamic-oar boat carries
neither by design. It needs measuring from the dynamic run itself —
force-weighted slip efficiency over the drive.

**Found by checking the level and not just the shape**, which is the point
of carrying both: the rig's **gearing was being applied to the blade force**
as well as the handle force, charging one lever twice — a factor of 3.2,
putting η at 0.18, which no blade has. And a **sculler was charged for one
oar and credited with two**, flattering the single by a factor of two.

**What phase 0 found on the way:** four defects nothing was catching —
handle power moved 53% at `a053540`; the suite had 26 failures reported as
none; the optimiser and simulator disagreed about the rudder; and the drive
is 18–28% too long because it was refitted to ergometer data. All four are
open items above, and the last two were found only because a phase was
spent on measurement before any physics was touched.

### The offline physics programme — phase 4.1, built; closed on a finding

| what | where | pinned by |
|---|---|---|
| the baseline, measured before building: the clock crew's hands up to 0.19 m off the dynamic handle on the eight, 0.74 m on the single — too far for any arm solve | probe, recorded in PHYSICS_PROGRAMME | — |
| the body follows the oar through the drive: stroke time from the angle, pose from the stroke table, velocity and acceleration by the chain rule; hands on the handle to under 2 mm on both boats | `coxswain/crew/follow.py` | `tests/test_crew_follows.py` |
| the oar's inertia built from the velocities the hull is given — one kinetic energy, to 1e-9; power books close to 2% outside the rate floor | same | same |
| recovery retimed from the dynamic finish to the next catch, starting from the finish pose and arriving at the catch pose | same | same |
| `crew="follows"` on the dynamic oar, a study: one elapsed-drive state per seat, the oar computed before the hull, the clock crew's arithmetic and order untouched | `coxswain/sim/dynamic_oar.py` | same, plus the dynamic-oar suites (62 fast, 8 slow) |
| the momentum books: the clock crew closes to 0.005 N·s a stroke; the following crew does not — open item above | same | same (the latter strict xfail) |
| the following crew's velocity jumps at the finish and catch handed to the hull as impulses that conserve the momentum of hull plus crew; the finish detected on the step it happens | `DynamicOarSimulator._hand_jump_to_hull`, `_integrate_stroke` | `tests/test_crew_follows.py` |
| the finish searched for a source: a measured oar turns round there, no deceleration law published in what was found | [FE17], [N-FISA] in SOURCES.md | — |

### The offline physics programme — phase 4.3, groundwork

| what | where | pinned by |
|---|---|---|
| segment principal moments of inertia from de Leva (1996) Table 4 radii of gyration, `I = m (r l)^2` per axis; lumped forearm+hand and shank+foot by the parallel-axis theorem (offset added to the sagittal and transverse moments, not the longitudinal) | `coxswain/crew/anthropometry.py` | `tests/unit/test_segment_inertia.py` |
| the radii transcription verified against the columns already in the code: 20 rows, 0 mismatches | [dL96] in SOURCES.md | same |
| Rongère, Khalil & Kobus (2011) read in full: inverse dynamics with prescribed joints and loops closed by projection, no arms, oars driven independently — and its authors conclude a hybrid inverse/direct approach is needed. PHYSICS_PROGRAMME had credited the torque drive to them; corrected | [RK11] in SOURCES.md | — |

### The research wave model — Michell checked, Sretenskii in, the optimisers on it

| what | where | pinned by |
|---|---|---|
| Michell's integral checked against Lazauskas (2009) Fig. 7.1 on the Wigley hull: the formula agrees analytically; the uniform-weight sum reads 2.8–4.5% high on the production grid; trapezoid weights match within the figure's reading error. `quadrature="uniform"` stays the default for the frozen game (724bb35) | `coxswain/hydro/michell.py` | `tests/test_michell_quadrature.py` |
| Sretenskii's finite-depth thin-ship integral, Wehausen & Laitone (1960) eq. 20.69 with its erratum; deep limit 1.00000, `Fr_h ≤ 0.5` within 0.14% of deep water, peak at `Fr_h` 0.98–0.99 (137bf36) | `coxswain/hydro/finite_depth_michell.py` | `tests/test_finite_depth_michell.py` |
| a depth-aware wave table, within 0.64% of the direct integral between its rows; `PhysicsProfile.wave = "sretenskii"` for `research` and `learned`, applied in `hull_resistance` in place of the chosen shallow factor; shipped keeps the exact old product (137bf36) | `FiniteDepthWaveTable`, `coxswain/physics.py`, `coxswain/hydro/resistance.py` | `tests/test_research_wave_profile.py` |
| on the Charles at constant power the research eight loses 7–33 s less to depth than under the chosen factor at deep-water speeds 4.5–6.0 m/s; the scorecard moves under 1% | measurement, recorded in SOURCES §6 | — |
| the route and pacing optimisers and the CasADi trajectory models take a research boat's depth-aware wave drag; the research deep table samples 301 speeds (8c5abc1, 712a660, b489a8c) | `coxswain/river/route.py`, `coxswain/crew/pacing.py`, `coxswain/river/hydro_casadi.py` | `tests/test_research_optimisers.py`, `tests/test_research_casadi_wave.py` |
| race power sourced in part: Kleshnev's measured power–rate regressions and the 16.8% handle-power gap; 380 W is about elite men's sweep handle power at rate 32 (c769fb7) | [K00], [BR26] in SOURCES.md | — |

### The offline physics programme — phase 4.3a, the catch

| what | where | pinned by |
|---|---|---|
| [CR06]'s entry rule on the dynamic oar: the oar follows the prescribed sweep, blade out, until the blade's normal velocity is zero (their eq. 16), then torque-driven with the sweep's angle and rate; the kinetic energy carried in is counted as rower work; the release rule never bites under it (edb3fd4) | `DynamicOarSimulator(catch="sweep")` | `tests/test_sweep_catch.py` |
| at equal power the parked catch was costing 5–7% of boat speed: eight at rate 28 5.53 → 5.87 m/s, blade efficiency 0.56 → 0.71 | measurement, recorded in the catch item | same |
| the scorecard on it keeps every target's status; the efficiency-proportional-to-speed signature is gone (1a1e9a6) | `coxswain/validation/scorecard.py` | — |
| power matching under either catch: profiles name their catch, and `torque_for_power` matches a sweep-catch crew on a cached settle (c78d38f) | `DynamicOarSimulator.torque_for_power`, `simulator_for`, `settle_dynamic` | `tests/test_torque_for_power.py` |
| `research` and `learned` catch by the sweep: tier 1 blade efficiency 0.714 eight, 0.681 four; tier 2 0.826 eight, **0.795 four, the first pass of the level target** (b923d62) | `coxswain/physics.py` | `tests/test_dynamic_oar_consumers.py`, `tests/test_dynamic_oar_run.py` |
| blade added mass on the sweep catch: an oar in the air follows the sweep with no added mass; entry momentum left out 2.5 N·s per blade at most, against 63 parked; exit 12–24 N·s remains | `DynamicOarSimulator._coupled_system` | `tests/test_blade_added_mass.py`, `tests/test_sweep_catch.py` |

### [LO00] against her stroke — the first same-population check on the stretcher (2026-09-18)

A library sweep for phase 4.3's foot-force blocker turned up
Loschner & Smith (2000) in [WA18]'s reference list; the project owner supplied
it the same day. **Three international female single scullers** — [CR06]'s own
population — with propulsive pin force, **each foot measured separately**, the
oar angle of every peak, and boat velocity. Six checks, none of them fitted:
the stretcher and pin curves come from `stretcher_from_balance_cr06.py`, built
from her measured handle force and hull acceleration plus the segment-mass books.

| check | model, her stroke | [LO00] measured | verdict |
|---|---|---|---|
| peak stretcher force | 715 N | 653–763 N (mean 704) | **passes, 1.02×** |
| boat velocity min/max/mean | 3.06 / 5.13 / 4.19 m/s | subject A 3.06 / 4.80 / 4.01 | **passes** |
| velocity swing / mean | 49% | 43, 46, 51% | **passes** |
| foot and pin peak together | same instant | means −20.0° and −20.2°, 0.2° apart | **passes** |
| oar angle of peak force | −13.1° | −14 to −29°, mean −20.1° | at the late edge of the band, 7° from their mean |
| peak pin force, both gates | 790–800 N | 984–1103 N (mean 1028) | **0.77–0.78** — resolved the next day as [LO00]'s column, not the model's; see below |

*The low pin force is not the oar's inertia.* `gate_inertia_check.py` recomputed
it keeping `I_lock·θ̈` — the term the validated blade balance uses and the
diagnostic's massless lever drops — and got **790 N either way**. The term
cancels at the peak and only bites near the catch (blade load 17 → 5 N at
t = 0.05 s). The gap is in her handle force itself: 553 N peak across both
hands, where [LO00]'s subject A implies about 719 N.

*And it exposes a conflict between the two measurement sets.* Stretcher-to-pin
at peak is **0.68** in [LO00] (0.66–0.70 across three athletes) and **0.94** in
[LE26]. Those cannot both describe the same quantity. Her stroke gives **0.91**
— matching [LO00]'s stretcher *magnitude* and [LE26]'s *ratio*. Pushing her
handle force up until the pin reached [LO00]'s 1028 N would put her stretcher at
about 876 N, matching [LE26]'s 864 and breaking the [LO00] agreement that
currently holds. **Left unresolved; no number from either has changed the model.**

*What it does not do:* answer DATA_REQUESTS §11. [LO00]'s forces are propulsive
only and it defers the vertical and transverse components to a 1999 abstract on
three-dimensional **pin** forces. §11 stays open, now aimed at that abstract
(§11d), and phase 4.3's knee and ankle stay blocked on it.

*Also settled by the same sweep:* the Peach PowerLine — the standard elite
instrument, and [LE26]'s — records gate and stretcher force **along the boat's
longitudinal axis only**, so no PowerLine-equipped squad can answer §11 however
good its data. Recorded in SOURCES and as "What not to ask for" in DATA_REQUESTS.

### Resolved (2026-09-19): the pin gap is [LO00]'s column, and the stretcher is validated three ways

The open question above was whether the 22% pin shortfall was the model or the
source. It is the source, and the test that shows it is cheap: scale her handle
force uniformly until the model *settles at each dataset's own measured boat
speed*, then read the stretcher and gate force there. **This is fair rather than
circular because the hull drag was never fitted to [CR06]** — it is Michell's
integral checked against Lazauskas's printed Wigley curve, Sretenskii's
finite-depth integral and ITTC'57 friction — so it can mediate between one column
of a paper and another. `force_vs_speed_check.py`, from five settled runs:

| source | v measured | v model | stretcher, model vs measured | gate, model vs measured |
|---|---|---|---|---|
| [LO00] A | 4.01 | 4.0139 | 668 vs 696 — **−4.0%** | 749 vs 998 — −24.9% |
| [LO00] C | 3.84 | 3.8583 | 619 vs 653 — **−5.2%** | 693 vs 984 — −29.6% |
| [LO00] B | 3.71 | 3.7458 | 583 vs 763 — −23.6% | 654 vs 1103 — −40.7% |
| [LE26] women | 4.40 | 4.3948 | 796 vs 864 — **−7.9%** | 893 vs 916 — **−2.5%** |

**The stretcher force is validated at three independent points** — [LO00] A and C
and [LE26] — where the model runs a consistent **4–8% low**. That is the real
residual, and it is small. It replaces yesterday's "structure passes, ~120 N
short", which was a catch-time reading; at the peak the model is within 8%
everywhere it can be checked.

**The gate force agrees with [LE26] to 2.5% and cannot be reconciled with [LO00]
at any subject.** Two things point at [LO00]'s pin column rather than at us:

1. *It does not track its own boat speed.* The model's forces fall as the boat
   slows, as they must. [LO00]'s pin column is flat-to-rising — its **slowest**
   boat carries its **highest** pin force. The paper says so itself: "Subject B
   applied the highest propulsive forces on the pin and the stretcher but the boat
   velocity was the slowest." B is also the one subject whose *stretcher* the model
   misses (−23.6% against −4 and −5 for A and C), so B is anomalous in both
   columns by the model's reckoning and by the authors'.
2. *Rate does not rescue it.* Fig. 1's panel captions give each subject a rate the
   table omits — B 28, A 30, C 31 spm. B's lower rate raises per-stroke force at
   equal power, but by about 7%, not 40%.

**Caveat, to be repeated wherever this is quoted:** every run keeps her stroke
shape and her rate (1.94 s, 30.9 spm). [LO00]'s 28–31 spm makes that comparison
effectively rate-matched, which is why it is the clean one. [LE26]'s women rowed
at 34.1 spm, where the same power is spread over a shorter stroke; matching the
rate too would move the model's gate from 2.5% low to roughly 10% low. **So the
2.5% is a rate-matched figure, not a clean pass**, and the honest statement is
that the gate sits within about 2–10% of [LE26] and 25–41% from [LO00].

*What this does not change:* [LO00]'s structural results stand — foot and pin peak
together, and the boat-velocity swing agrees. §11 stays open. And nothing in the
model was altered to reach any of this; the only new code is a default-1.0
`F_SCALE` env knob on two scratchpad scripts, so the recorded runs are unchanged.

### The catch lag taken apart (2026-09-19): not the blade, mostly the entry

The live defect on her stroke is the model's oar running behind hers through the
drive — +2.66 / +3.89 / +4.26° at 0.30 / 0.50 / 0.70 s. Her measured handle force
drives it, so the candidates were the blade load, the oar's inertia, or the hull.
`catch_lag_blade_cr06.py` settles it. Oar inertia was already at its floor (the
oar-only profile on a 1.2 kg oar; the rower's arms would only raise it).

**It is not the blade law.** Compared at the same instant through the drive, the
model's blade load and the load her oar balance implies agree to **0.1%** on the
mean (88 N against 88 N) and within a few newtons pointwise — 92/87, 115/113,
127/127, 68/70. What differs underneath is the hull: 3.400 m/s against her
3.513 through the drive, 3.2% slow, which makes the slip 6.6% more negative,
because `w = ℓθ̇ + v cos θ`.

**And the hull is only about a third of it.** Integrating the oar *alone* on her
clock from her catch, under her measured handle force and the same tier-1 law,
changing only the hull velocity it sees:

| | 0.10 s | 0.50 s | 0.70 s | rms, 0.05–0.85 s |
|---|---|---|---|---|
| full simulation, lag vs her | +1.72° | +3.89° | +4.26° | — |
| isolated oar, **model** hull | −0.25° | +1.05° | +1.35° | 0.88° |
| isolated oar, **her** hull | −0.39° | −0.42° | −0.93° | **0.74°** |

The bottom row is a result in its own right: **the oar equation with the tier-1
law at C₂ = 140.88 and the oar-only inertia, given her handle force and her hull,
reproduces her oar angle to 0.74° rms across the drive.** Blade law, C₂ and oar
inertia are jointly exonerated, by the same machinery that reproduced her
turn-round to 0.67° rms.

So at 0.70 s the lag splits roughly: **1.35° the hull deficit**, and **2.89°
generated inside the full simulation** — of which **1.72° is already there at
0.10 s**, before the hull deficit has had time to accumulate. That early part is
the catch entry, which is 4.3a's own subject, and it sits with the known 13–16°
of catch slip against [H20]'s 7.7–9.7°.

*Correction to an earlier reading in this file:* the catch dip and the oar lag are
**not** the same defect. The dip contributes, but it is the smaller share, and
removing it entirely would leave roughly two thirds of the lag standing. The
entry is where the work is.

*Caveat:* the isolated oar is given her catch state at t = 0.02 s, so by
construction it carries no entry error — that is what makes the comparison
localise the entry, and also why its two rows cannot be read as a full accounting
of the simulation. Nothing was changed in the model; the script only reads it.

### Phase 4.3a: the entry is a RATE defect, and it is worth 3.2° and 1.1 points of speed (2026-09-19)

Following the decomposition above, `entry_arc_vs_her.py` located the entry defect
and `entry_from_her_cr06.py` measured what it is worth. The mechanism is in
`DynamicOarSimulator._integrate_sweep_catch`: while the blade is in the air the oar
is forced onto the prescribed sweep `boat.oar_sweep` after every step, and handed to
the torque drive only when the blade's normal velocity reaches zero ([CR06] eq. 16).

**It is not the catch angle.** Hers is +60.42° and the arc starts at +60.49°.
**It is the rate.** The arc accelerates too gently and runs about 24 °/s slow
through the whole air phase — at 0.04 s hers is −44.6 °/s against the arc's −25.7,
at 0.08 s −75.2 against −50.9. That one defect does three things:

* the blade **enters 29 ms late** — eq. 16 fires at 0.0521 s on her measured trace
  and 0.0815 s on the arc, an air phase 56% longer than hers, because the slower
  rate delays the slip reaching zero;
* the torque drive **inherits an angle 1.44° behind** hers;
* and **inherits a rate 24 °/s slower**, which it must then make up under load.

**What it is worth.** Replacing *only* `_sweep_pose` with her measured angle and
rate — her handle force, the tier-1 blade at C₂ = 140.88, the body field and the
hull all untouched, eq. 16 still the entry rule:

| | entry | 0.30° | 0.50° | 0.70° | speed |
|---|---|---|---|---|---|
| prescribed arc, as built | 0.0828 s | +2.63 | +3.84 | +4.24 | 4.0918 (−2.37%) |
| her measured hand path | **0.0516 s** | +0.50 | +1.02 | **+1.03** | **4.1375 (−1.28%)** |

The drive lag collapses by **76%** and the speed deficit nearly halves. The entry
fires within **0.5 ms** of her own eq.-16 entry, which confirms [CR06]'s rule was
right all along and only the rate fed into it was wrong. And the residual +1.03°
sits where the isolated-oar test predicted the hull deficit would leave it
(+1.35°), so the three pieces close: **entry ≈ 3.2°, hull ≈ 1.0°, blade law 0.**

*This is a study, not a fix, and it cannot ship.* Feeding the model her measured
hand path is not predictive; it sets the budget a genuine body-driven catch has to
buy back. The real fix is the rower's body driving the oar through the entry —
phase 4.3's subject — and would go through `PhysicsProfile` for research and
learned only, never touching the frozen shipped game.

*It also joins up with what was already on record.* "The ergometer-fitted body
reverses too gently" and the legs reversing at 6.9 m/s² against a measured 12–15
are this same defect seen at the body; this is it seen at the oar. The standing
conclusion that the four-keyframe ergometer body cannot make a measured catch
spike is now quantified at the oar: 24 °/s, 29 ms, 3.2°, 1.1 points of boat speed.

### 4.3a: can the body drive the entry? Not naively — it overshoots (2026-09-19)

Having established that a correct entry is worth 3.2° and 1.1 points of speed, the
principled fix is that the hands are on the handle, so the body should set the oar
angle through the air phase. `entry_from_body_cr06.py` asks whether it can.

**An architectural obstacle first.** `Boat._hand_targets` derives the hands *from*
the oar sweep — "a rower holds the oar, so the hands are not free" — and
`kinematics.py` then constrains the arms to it: "the hand track IS the handle". So
in the coupled model the hands follow the oar and cannot drive it. A first probe
that read `rower.joint_positions` was therefore circular, and said so: it recovered
the arc's own rate to 4% (36.7 against 38.2 °/s), which is a check on the method,
not an answer.

**Rebuilt with `hand_targets=None`**, so the hand comes from the stroke dataset's
own arm and body angles, over the air phase 0.02–0.10 s:

| | mean rate | vs her |
|---|---|---|
| prescribed arc | 38.2 °/s | **0.65×** |
| her measured oar | 59.0 °/s | — |
| free-arm body's own hand path | 101.8 °/s | **1.73×** |

**So coupling the oar to the body is not the fix.** It would trade a 35% deficit
for a 73% excess. The body model and the oar arc disagree about hand speed at the
catch by a factor of 2.7, and because the architecture slaves the hands to the oar,
the body's own preference is silently discarded — which is *why* the arc's gentle
catch survives into the simulation unchallenged. Her measurement sits between them.

*Provisional, and marked so.* The free-arm rower is a configuration the model never
runs, and its dataset arm angles were fitted with the hand constraint present, so
the 1.73× may be part artefact. **The arc's 0.65× is the solid half** — it comes
straight from her measured trace and is what the two studies above rest on.

*Where that leaves the fix.* Not the arc alone: correcting its catch rate to hers
would be fitting to one athlete and would not generalise, which the "no unsourced
number" rule forbids. Not the body as it stands either. The remaining route is the
one the programme already names — a torque-driven body whose own dynamics produce
the catch, with the hands on the handle as a constraint rather than a slaving — and
that is the rest of 4.3, not a patch to the entry.

### 4.3a: a predictive entry fix that works in the drive and exposes the finish (2026-09-19)

The entry defect had been read as the ergometer body reversing too gently. **It is
not.** `entry_body_speeds_cr06.py`, from measurement alone:

| over the air phase 0.02–0.10 s | speed | |
|---|---|---|
| her hip | 0.487 m/s | **1.07× the hand her oar needs** |
| her shoulder | 0.982 m/s | 2.16× — not what moves the hand |
| the hand her oar needs | 0.455 m/s | — |
| **the model's hip** | 0.510 m/s | **1.05× hers — already right** |

**Her hand speed is her hip speed, not her shoulder's** — at the catch the arms are
straight and the hands ride the seat. And the model's seat is already moving at the
right speed. The defect is that the prescribed arc drags the hands at 0.284 m/s,
**0.58× the model's own hip**, and `hand_targets` makes the arms absorb the
mismatch instead of the oar. The body was fine; the coupling discarded it.

**The candidate fix**, in `entry_hip_driven_cr06.py` and behind `HIP_ENTRY=1` on the
gate: during the air phase put the handle where the seat has carried it. With the
hand at radius `r_h` from the pin, `d(hand_x) = −r_h cos θ dθ`, so

> `sin θ(t) = sin θ_catch − Δx_hip(t) / r_h`,  `θ̇ = −v_hip / (r_h cos θ)`

`Δx_hip` comes from the model's own leg chain — which is independent of the oar,
since only the elbow and hand are slaved by `hand_targets`. **No free parameters and
nothing read from her oar**, so unlike the measured-path study this one could ship.

**On the full gate, against the recorded run:**

| | speed | vel rms | power | drive lag 0.30/0.50/0.70 | finish rms 0.80–1.10 |
|---|---|---|---|---|---|
| recorded | 4.0901 (−2.4%) | 0.0331 | 250.0 W | +2.66 / +3.89 / +4.26° | **2.26°** |
| `HIP_ENTRY=1` | **4.1457 (−1.1%)** | **0.0317** | 257.6 W | **−0.03 / +0.34 / +0.25°** | **3.93°** |

**The drive is fixed and the finish is worse**, and the signs say why. The recorded
run crossed from *behind* her in the drive (+1.60° at 0.894 s) to *ahead* at the
turn (−1.95°). With the entry corrected it is already ahead at 0.894 s (−1.97°) and
reaches −4.99° by 1.025 s. Release −42.20° against her −39.1° (was −38.68°, nearly
exact); turn-round −49.38° against her −44.34°, error 2.15° → 5.04°.

**So the finish overshoot was always there and the drive lag was masking it.** The
recorded gate's respectable 2.26° finish rms was in part two errors cancelling —
worth knowing, because it means that number was never as good as it looked.

*Not promoted, and not promotable yet.* It is a clear net gain on speed and on the
whole drive, but it trades a finish that was accidentally right for one that is
honestly wrong. Promotion needs the finish handled, and that is the standing blocked
item — a **sourced recovery-push law** for the pull shape past the release. It would
also need testing on the eight and the four, and would go through `PhysicsProfile`
for research and learned only. `HIP_ENTRY` defaults to 0, so every recorded run is
unchanged.

### The recovery-push law: the premise was wrong, and the finish is a rate defect (2026-09-19)

Promotion of the finish fix has stood blocked on "a sourced recovery-push law for
the research pull shape". Going after it changed the question.

**1. There is no published negative-force law to find.** A regex sweep of the whole
local library for a negative gate/handle/pin force, or force "becoming negative",
returns **zero hits in every paper**. A second sweep for the physical alternative —
blade immersion, blade depth, vertical oar angle, washing out — returns almost
nothing either, and **no paper in the library reports a vertical oar angle at all**.
So neither route is sourceable from what is on hand.

**2. [CR06] does not need one, because it enforces the transition.** "We end the
drive when the force on the blade is exactly zero which … corresponds to
`v_O·ê_h = 0` in both oar models." And the paper flags the consequence itself:
"the deviations between the predicted and measured angle are greatest near the catch
and release [which] indicate that perhaps our enforcement of the instantaneous
transition from drive to recovery … is imperfect." **The primary source names the
very defect this programme has been chasing at both ends of the stroke.**

**3. The push is real and now measured, from her digitised trace:**

| | |
|---|---|
| peak handle force | 553 N at 0.508 s |
| push minimum | **−49.9 N at 0.965 s, −9.0% of peak** |
| force crosses zero | **0.8895 s** (10-harmonic fit; 0.8905 raw) |
| her release | **0.894 s** |
| push impulse | −8.9 N·s against a drive impulse of +291 N·s, **3.1%** |

The zero-crossing and the release agree to about 4 ms — a tenth of one sample
spacing of the digitised figure, so **indistinguishable at its resolution**. And the
research Beta shape, `u^a (1−u)^b`, reaches exactly zero at the end of
`drive_duration`. So for her the two candidate release triggers — "the torque
reaches zero" and "the drive ends" — are the same instant.

**4. But the finish defect is not the missing push.** The `HIP_ENTRY` gate run
already used her force **unclipped**, so the −9% tail was present, and the finish
still overshot by 5°. The release rates say why:

| | release rate |
|---|---|
| her measured | **−80 °/s** |
| baseline model | −107.9 °/s |
| with `HIP_ENTRY` | −103.8 °/s |

**The model's oar arrives at the release about 30% too fast**, in both runs, and a
3%-of-impulse push cannot absorb that. A bigger push tail would be fitting a number
to hide a rate error.

*So the finish is a rate defect, exactly as the catch was.* What decelerates a real
handle at the finish is the hands arriving at the body — the arms draw in and the
handle stops — and the model represents none of that, because `hand_targets` slaves
the hands to the oar instead of letting them constrain it. **The oar is
under-constrained by the body at both ends of the stroke, and the entry fix and the
finish fix are the same fix seen twice.**

*Status.* The blocker as worded — "a sourced recovery-push law" — should be retired:
it asks for a number that does not exist in the literature and that would not fix
the defect if it did. What replaces it is the hands-on-handle constraint, which is
the architectural change already named at the end of 4.3a. No number was adopted and
nothing in the model changed.

### WITHDRAWN, same day — see the entry below. Correction (2026-09-19): the entry fix's justification is refuted; the rule is empirical, not derived

Going at the hands-on-handle constraint properly tested the reason I had given for
the entry fix, and the reason does not hold. `arm_reach_cr06.py` measures
shoulder-to-handle distance against arm length across the cycle, on her boat:

| | d / arm length | oar angle |
|---|---|---|
| catch, t = 0 | **0.644** | +60.5° |
| **straightest** | 0.933 | **+22.5°, mid-drive** |
| most drawn | 0.503 | −44.3°, the finish |

**The arms are not straight at the catch.** They sit at 64% of full extension and are
straightest in mid-drive. So:

1. **The stated justification for the entry fix was wrong.** The commit and the 4.3a
   entry above say "at the catch the arms are straight and the hands ride the seat".
   The model's own geometry says otherwise. What survives is the *measurement* — her
   hand speed is 1.07× her hip speed over the air phase — but that is now an observed
   coincidence in one athlete, not a consequence of a principle. **The rule is closer
   to fitted than claimed, and must not be promoted on the old reasoning.** Its
   numbers (lag 4.24° → 0.25°, speed −2.4% → −1.1%) are unaffected; only its status is.
2. **A reach limit cannot be the finish constraint either.** The arms never approach
   full extension, so nothing runs out to stop the oar. The hypothesis that the oar
   is bounded at both ends by arm reach is dead.

**And it exposes why a kinematic hands-drive-oar rule is hard in general.** The hand
sits between shoulder and handle, so its position needs the *arm angles*. The model
solves those by IK **from the oar**, which is circular; the only independent source
is the stroke dataset's own arm angles, and those imply **1.73×** her oar rate. So:

* arms from the oar → circular, cannot drive it;
* arms from the ergometer dataset → 73% too fast;
* arms from her measured hip → works, but is the empirical relation above, on one
  athlete, with no mechanism behind it.

*This is a genuine wall, not a missing afternoon's work.* Driving the oar from the
body kinematically needs an arm model the project does not have. The route that does
not need one is the **torque-driven arm** — give the arms their own dynamics so the
hand position is an outcome rather than an input — which is tier 3 and the rest of
4.3, exactly where the programme already said this leads.

*Nothing was adopted and nothing in the model changed.* `HIP_ENTRY` stays at 0 and
is now recorded as empirical.

### The catch reach is a rig bug: `station_x + 0.30` (2026-09-19)

**This withdraws the correction above, which was wrong in two ways.** The project
owner pushed back that the arms are straight at the catch, which is correct
technique, and checking it properly found a defect in the model rather than in the
claim.

**Error 1 — I reported the model's own cap as a measurement.** The "arms are
straightest mid-drive at d/L = 0.933" figure is `_arm_reach_margin`, which the elbow
solve holds at **0.9326** by design to stay off the straight-arm singularity
(`kinematics.py`, "the elbow solve keeps a usable margin"). It is a hard limit, not
an observation, so it says nothing about where the arms are straightest. Withdrawn.

**Error 2 — I used the model's geometry to refute a claim about real rowing.** The
catch bend is real *in the model* (verified: shoulder `(−0.482, −0.200, 0.525)`,
hand `(−0.772, −0.391, 0.320)`, separation 0.403 m of a 0.626 m arm, port paired
with port, and the elbow chain confirms 0.279 + 0.347 = 0.626 with a genuine bend).
But real rowers *do* take the catch with straight arms, so this is the model failing
to represent the catch — it cannot adjudicate the premise. **The entry fix's
straight-arm justification is not refuted; it is untestable in the current model.**

**The cause, and it is a shipped constant.** `build_sculling_rig` and
`build_sweep_rig` both place the pin at

> `position = np.array([station_x + 0.30, side * span, oarlock_height])`

and `RowerStation(x_ankle=seat.station_x)` puts the feet at the same station, so
**the pin is always 0.30 m bow-ward of the feet**. At her 60.5° catch with a 0.83 m
inboard the handle swings `r_h sin θ = 0.722 m` aft of the pin, so the hands land
**0.422 m behind the feet** — which no sculler does. Straight arms would need 0.591 m
of horizontal reach against the 0.347 m available, a **0.244 m shortfall**, and the
oar cannot close it: the handle would need `sin θ = 1.16`. For the hands to arrive
near the feet the pin wants to be about **0.72 m** bow-ward of them, not 0.30.

The constant carries **no comment, no test and no mention anywhere in the docs** —
an undocumented magic number in the geometry, which is exactly what the programme's
sourcing rule exists to prevent, and it is in the sweep builder too.

**Reframed 2026-09-19, on the project owner's correction: the stretcher moves.** It
is adjustable fore-aft in any real shell, and setting it is exactly how a rower
places their catch. So `station_x + 0.30` is not "the pin in the wrong place" — it is
**a rigging variable hard-coded to a single value**, and that value produces a catch
posture that cannot occur. The fix is therefore *derivable rather than fitted*: put
the stretcher where the catch closes, which is what a rower does when rigging the
boat. No free parameter — the catch angle, the inboard and the arm length determine it.

**Which element is wrong is not yet settled, and should not be asserted.** What is
solid is that the set is mutually inconsistent at the catch:
* the arms sit 36% bent where real technique has them straight;
* the shoulder (−0.482) is 0.13 m stern-ward of the ankle (−0.35), a very large lean;
* **the finish, by contrast, looks right** — the handle arrives at +0.53, between the
  hip (+0.451) and the shoulder (+0.612), which is where a finish should land.
So the defect is at the catch end, and the candidates are the stretcher position, the
body's lean at the catch, and the catch angle. Moving the stretcher **bow-ward**
(feet nearer the pin) is what increases the shoulder-to-handle separation; moving the
pin bow-ward makes it worse, which is the opposite of what I first assumed.

*Consequences, not yet acted on.*
* **`HIP_ENTRY` is reinstated to its earlier status** — a rule whose justification is
  plausible and whose numbers stand (lag 4.24° → 0.25°, speed −2.4% → −1.1%). It is
  still only validated on one athlete.
* **The hands-on-handle programme is blocked on this, not on arm dynamics.** Any
  constraint tying the oar to the hands is being fed a catch posture that cannot
  occur, so the earlier conclusion that it "needs a torque-driven arm" was premature.
* **Fixing it changes shipped geometry.** The pin position moves the crew kinematics
  and the oar's moment arm, so it would change the frozen game. That is the project
  owner's call, and nothing has been altered.

### PARTLY SUPERSEDED, same day — see the next entry. The rig question is [CR06] eq. 8, and our 3-D arm breaks their degeneracy (2026-09-19)

Chasing the catch geometry landed on [CR06]'s own hand-on-handle constraint, §2.6
eq. 8:

> `d_L/F − s sin θ = x_B/F + x_S/B + x_H/S`

left side the **handle** relative to the foot stretcher, right side the **hand**.
Three things follow.

**1. `d_L/F` — oarlock fore-aft position relative to the stretcher — is an explicit
rigging input.** "Oar rotation is known once the rower's coordination and the oarlock
fore-aft positioning are specified." That is exactly the quantity
`build_sculling_rig` hard-codes as `station_x + 0.30`, and the project owner is right
that it is an adjustable setting rather than fixed geometry.

**2. [CR06] cannot supply its value.** Appendix A.7: `d_L/F` and `x_H/S(0)` "cannot
be chosen independently … therefore we fix `x_H/S(0)` and allow `d_L/F` to be free".
It is **fitted per trial and degenerate with the initial hand-to-shoulder distance**,
so only their sum is identifiable. There is no measured number to take.

**3. Our model breaks that degeneracy, and [CR06]'s cannot.** They state they are
"only considering the movement of the arm in the fore-aft direction … neglecting the
projected arm shortening due to the arms not being parallel to the boat", so their
`x_H/S` is unconstrained — nothing checks the arm can reach. **Ours is a 3-D arm of
finite length**, so `x_H/S` is determined by the anthropometry, and `d_L/F` follows
from eq. 8. Evaluated at her catch:

> `d_L/F = s sin θ + x_B/F + x_S/B + x_H/S = 0.722 + 0.220 − 0.352 − 0.512 = **0.078 m**`

against the hard-coded **0.300 m**. The 0.222 m gap is the same number the stretcher
sweep produced independently, which is a consistency check on both.

**But the catch and finish still do not both close.** Setting `d_L/F = 0.078` leaves
the finish **0.142 m short of the hip**, and the underlying sum is rig-independent:

| | |
|---|---|
| the oar offers | `r_h (sin θ_catch − sin θ_finish)` = **1.303 m** of handle travel in x |
| the body wants | shoulder 0.978 + arms (0.512 straight at the catch − 0.045 drawn) = **1.445 m** |
| difference | **0.142 m** (0.222 m using the rower's native trunk rather than her 0.398) |

So **the body's stroke is longer than the oar's sweep**, whatever the stretcher does,
and the model has been absorbing it by bending the arms 36% at the catch. The
remaining suspects are the ones not pinned by her measurements: the **arm length**
from the anthropometry at the fitted stature, and the **span of 0.80 m**, which was
chosen in `her_boat` and is not from [CR06] — the lateral offset costs 0.079 m of
fore-aft reach on its own.

*Also corrected:* `s = 0.83 m` is right but is **not the geometric inboard**. Table 1
defines it as `s* − 0.06 m` for sculls, "assuming that the rower applies a force at
the oar handle 6 cm from the end", so the actual inboard is ≈ 0.89 m — consistent
with the usual 0.88 — while 0.83 is the force/hand radius the model correctly uses.

*Status: derivable, not fitted.* `d_L/F` now has a route that needs no new data, and
the residual is a well-posed 0.14 m to chase rather than a mystery. Nothing changed
in the model; fixing `d_L/F` moves shipped geometry and is the owner's call.

### The bent catch is the trunk over-travel, not a rig bug (2026-09-19)

Solving [CR06] eq. 8 for `d_L/F` properly — letting the travel balance fix the arms
instead of assuming a straight catch — closes the question and retracts most of what
the last two entries claimed.

**Eq. 8 must give one `d_L/F`, and it gives two.**

| evaluated at | `d_L/F` |
|---|---|
| the catch, with **her** measured leg and back travel | **0.184 m** |
| the finish, with the **model's** body | **0.300 m** — the coded value |

The 0.116 m between them has a single cause:

| | leg | trunk | total |
|---|---|---|---|
| the model's body | 0.581 | **0.515** | 1.096 m |
| her measurement | 0.581 | **0.398** | 0.979 m |
| | | | **0.117 m apart** |

**The model's trunk travels 29% further than hers** — which is already on the record
from the [LE26] work as "the model's trunk … travels 30% further". The scratchpad
applies her `K = 0.771` to the body *field* that feeds the momentum books, but
`joint_positions` — and so the hand tracks, and so the entire oar coupling — still
runs the unscaled trunk.

**So the bent catch is a symptom, not a cause.** The over-travelling trunk consumes
0.117 m of hand travel the arms would otherwise supply, so the arms start the catch
less extended: `x_H/S(catch)` comes out −0.289 m, 56% of the available fore-aft
reach, instead of the −0.406 m and 79% that her body implies.

**Retractions.**
* *"`station_x + 0.30` is an undocumented magic number producing an impossible
  catch."* Overstated. It is **consistent with the model's own body** — eq. 8 at the
  finish returns exactly 0.300. It is still undocumented and still a rigging variable
  frozen at one value, but it is not itself the defect.
* *"No single stretcher position closes both ends."* **Wrong**, and wrong because I
  held the catch arm at full extension and then found the finish would not fit. Eq. 8
  does not work that way: the travel balance determines how far the arms draw in, and
  the stretcher follows. With her trunk the geometry **does** close, arms at 79% at
  the catch.
* *"The body's stroke is longer than the oar's sweep."* Only under the straight-arm
  assumption. The arms must draw in by `1.303 − 0.979 = 0.324 m`, and the 0.512 m of
  fore-aft reach available covers it comfortably.

**What stands.** `d_L/F` is a genuine rigging input, [CR06] cannot supply it (fitted,
and degenerate with `x_H/S(0)` — Appendix A.7), and our 3-D arm breaks that degeneracy
where their fore-aft-only formulation cannot. **Once the trunk travel is corrected,
`d_L/F` must move from 0.300 to 0.184 m**, derived rather than fitted.

*So the catch geometry is downstream of a defect already on the list with independent
measurement behind it.* Fixing the trunk travel should fix the catch arm posture as a
consequence — a real test of that connection, and it needs no new data.

### The trunk prediction fails, and the failure localises it better (2026-09-19)

`dec6d9d` predicted that scaling the trunk to her measured 0.398 m travel would fix
the catch posture, with `d_L/F` following to 0.184 m. `trunk_fix_geometry_cr06.py`
tests it by working [CR06] eq. 8 forward — `x_H/S(t) = d_L/F − s sin θ − x_B/F −
x_S/B` — so the arm posture is determined at every instant for each candidate rig.

**It fails, and so does every other `d_L/F`.** Reach demanded, as a fraction of what
the arm can give:

| t / T_drive | native trunk, `d_L/F` 0.300 | her trunk, 0.300 | her trunk, 0.184 |
|---|---|---|---|
| 0.00 (catch) | 56.6% | 72.2% | 94.9% |
| 0.20 | 76.8% | 89.2% | 111.4% |
| **0.41** | **100.0%** | **107.6%** | **132.2%** |
| 0.70 | 41.2% | 39.5% | 65.0% |
| 1.00 (finish) | 16.5% | 9.1% | 32.4% |

**The model's arm runs backwards through the early drive** — 57% extended at the
catch, rising to **full stretch at 41% of the drive**. Real technique is the
opposite: straight at the catch, held straight through the legs and back, bending
only for the arm draw.

**And that 100.0% is the solver's own cap, not a coincidence.** It equals
`_arm_reach_margin` × arm length (0.9326 × 0.626 = 0.584 m), and it falls at
t = 0.369 s, which `arm_reach_cr06.py` independently found as the point of maximum
extension. **The elbow solve is already clamped in mid-drive**, so the geometry has
no slack anywhere, and any change that lengthens the reach demand overruns it.

**So `d_L/F` cannot be the fix.** Moving it to 0.158 m puts the catch at full stretch
— correct — but demands **138%** of reach at mid-drive, which no arm can do. The
catch and the mid-drive pull in opposite directions and the arm is already at its
limit between them.

*What this rules out, and what it leaves.* Ruled out: the stretcher position alone,
and trunk travel alone. What remains are the inputs her measurements do not pin and
that all bear on mid-drive reach —

* the **catch lean** (the model's shoulder sits 0.35 m stern-ward of the hip at the
  catch, 0.27 m with her trunk scaled);
* the **arm length** from the anthropometry at the stature fitted to her leg travel;
* the **oarlock height** (0.32 m, chosen in `her_boat`): the shoulder sits ~0.30 m
  above the handle at mid-drive and that vertical drop costs 0.08 m of fore-aft
  reach right where the budget is tightest;
* the **span** (0.80 m, also chosen rather than taken from [CR06]).

*The honest summary is that the one-athlete rig has four unpinned geometric inputs
and no slack, so the catch posture cannot be attributed to any one of them yet.*
Nothing changed in the model.

### v0.13 — asked for, and done

| what | where | pinned by |
|---|---|---|
| the rig you pick is the rig that rows: `main` reads the lineup off the setup menu, and the plan's shell wins | `main`, `fpv.py` | `tests/test_rig_reaches_the_water.py` — every four and eight rig built and compared, and the real menu walked key by key into the editor and back to Start |
| age, skill and experience per rower in the editor; blank defers to the crew slider (skill and experience store -1, not 0, which would mean novice) | `Rower`, `FIELDS`, `rigview.py` | `tests/test_rower_fields.py` |
| CP from each rower's own erg, `CP = P − W′/t`; W′ scaled by age, not power; the trainer's reserve is the crew's (HOCR four 125.6 W, W′ 7.75 kJ) instead of the literature 302.7 W | `coxswain/crew/ageing.py`, `boat_from_lineup` | `tests/test_ageing.py` |
| per-seat skill scales that seat's deviation, not its value; per-seat experience averages into the crew's balance | `seat_scale_for_skill`, `variability.py`, `fpv.py` | `tests/test_rower_fields.py` |
| full screen: flag, remembered setting, menu row, F11, falls back to a window if refused | `display_flags`, `set_display_mode`, `fpv.py` | `tests/test_rower_fields.py` |

### v0.12 — asked for, and done

| what | where | pinned by |
|---|---|---|
| Q and Quit ask first; only Yes ends the session | `confirm_quit_menu`, `fpv.py` | `tests/test_quit_minimap.py` |
| minimap in the corner, north up, under the HUD's change key (position to 2 m, heading to 5°); off in settings or `--no-minimap` | `draw_minimap`, `fpv.py` | same; Minimal benched at 9.1 ms with it on |
| ~~the rig editor's lineup **races**~~ — **not true as shipped**: `boat_from_lineup` was right and never called with a lineup, because `main` never read it off the setup menu. Fixed in v0.13 (see Fixed) | `boat_from_lineup`, `menu.py` | `tests/test_presets.py`, and now `tests/test_rig_reaches_the_water.py` |
| saved presets in `presets.json`; Save as preset row; built-ins cycle first | `presets.py`, `rigview.py`, `fpv.py` | same |
| A club coxswain's Pink Ribbon rig built in; editor opens on a named default | `rigview.py` | `tests/test_rigview.py` |
| bonus run behind the word "boost": 77 coins / 8 boosts on HOTL, +0.30 on the call for 8 s, score and best kept | `bonus.py`, `fpv.py` | `tests/test_bonus.py` |


### Measured, v0.11 round (Intel UHD, 1180x680, hazy, eight; `--bench 150 --bench-passes`)

| change | evidence | effect |
|---|---|---|
| packed vertices, 20 B | pixel-identical to reference (max 2/255 at Standard) | world pass 4.7→4.2 ms Minimal, 6.3→4.5 Standard |
| sky drawn last (plain-water tiers) | same | sky pass 0.2→0.1 |
| water grid 80/120/240 below High | linear in vertex count: 5.7/3.5/2.2/1.5 ms at 240/160/120/80; 120 vs 240 indistinguishable by eye | water 7.3→2.2 Minimal; Standard 8.2→6.3 same session |
| tile culling, 350 m | pixel-identical at equal water density (max 5/255); 365/560 tiles | world 4.2→3.0 Minimal, 4.5→2.8 Standard |
| oar loop vectorised | oar-table, stepwise, six-DOF tests on both paths | derivative → 0.77 ms |
| world build across cores — **reverted** | Standard: 14.7 s serial, 14.8 s on four workers, and a different world (1,277,564 tri in 13 parts vs 1,291,399 in 10) | none; Windows spawn + reload per worker ≈ the slice of work |

Two findings that changed what was done: at a **quarter of the pixels
neither the water nor the world pass moved**, so both are vertex-bound
on this GPU and fill-rate levers (render scale) cannot help; and this
iGPU's clock **drifts ~25% between sessions** (Minimal water read 5.7
and 7.3 ms on identical code an hour apart), so every A/B here was
taken within one session.


### Measured, this round (Intel UHD, 1180x680, hazy, eight; `--bench 150`, no timers)

| tier | physics | draw+GPU | frame p50 | fps | v0.9 frame |
|---|---|---|---|---|---|
| Ultra minimal | 1.7 ms (Heun, 50 Hz) | 7.9 | **9.7** | 104 | 16.6 |
| Minimal | 2.9 (Heun, 60) | 14.3 | **17.2** | 58 | 18.7 |
| Standard | 3.8 (Heun, 60) | 18.0 | **21.9** | 46 | 25.9 |
| High | 6.8 (RK4, 100) | 22.4 | **29.3** | 34 | 42.8 |

Per pass (`--bench-passes`): water 3.9 / 7.3 / 7.6 / 11.3 ms, world 3.0 /
4.3 / 5.8 / 5.6, sky 0.2–0.3, boat 0.1. The water is still the largest
pass at every tier; the next lever is its fragment cost at Minimal and
above, not triangles. The `.exe` is within 0.3 ms of the script.

| what | where | pinned by |
|---|---|---|
| **Four graphics tiers, each cheaper than the last.** `ultra` is the floor: flat water, no SSR/refraction, one shadow tap from a 2048² map, plain distance fog, no skyline, every tree an impostor, 400 m reach at 12 m step, no MSAA, 50 Hz physics. Render scale is a flag, not a tier default — measured, it hurt on an iGPU. Every knob is a `Tier` field; a typed flag always beats the tier. | `coxswain/viz/menu.py` `QUALITY_TIERS`; `scripts/fpv.py` tier block; shader uniforms `shadow_taps`, `fog_simple`, `reflect_steps` | `test_the_tiers_do_not_go_below_fifty_hertz`; per-tier `--bench` |
| **The tier is chosen for you.** `--quality auto` (the default) reads the adapter list before the build and the live GL renderer after the context exists; a dedicated GPU that is not the one drawing is reported with the fix, and `--prefer-dedicated-gpu` writes the per-user Windows preference — only when asked. | `coxswain/viz/hardware.py` | `tests/test_hardware_telemetry.py` |
| **The `.exe` is not slower than the script.** v0.9 frozen build against v0.9 source on the same iGPU, same tier: Minimal 19.3 vs 19.1 ms, Standard 23.4 vs 23.6, physics 2.9 ms in both — numba is live in the frozen build. Re-check after any build-tooling change with `Coxswain.exe --bench 150`. | `tools/build_exe.py`; `--bench` in the exe | measured 2026-09-09 |
| **Timer queries cost 2.3 ms a frame themselves** on an integrated part (11.8 → 9.5 ms at ultra). `--bench` takes its headline WITHOUT them; `--bench-passes` adds the per-pass breakdown, which is the tool that found the water pass and the sky noise. | `PassTimer` in `scripts/fpv.py` | `--bench` vs `--bench --bench-passes` |
| **The loop cannot spiral.** `max_frame` alone allowed fifteen steps in one late frame at 60 Hz; the loop now takes `max_steps` (4) and drops the rest, counting it (`dropped`) into the diagnostics and the report. The boat runs briefly slow; the program does not stop. | `coxswain/sim/realtime.py` | `tests/test_any_machine.py`, `tests/test_stepwise.py` |
| **The HUD is composed and uploaded only when it changes** — its text and the rudder knob's pixel. A full-window RGBA upload plus font rendering every frame was ~3 ms on an iGPU. | `scripts/fpv.py` HUD block | `test_the_hud_is_uploaded_only_when_it_changes` |
| **Low tiers stop paying for sky noise in the water** (`sky_detail`) and use the vertex-baked slope as the water normal (`water_detail`). Sky pass 1.1 → 0.3 ms, water 4.9 → 4.1 at ultra. | shader uniforms `sky_detail`, `water_detail`; `Tier.sky_detail` | `tests/test_any_machine.py` |
| **Heun below High.** Two derivative evaluations a step instead of four; at 60 Hz it is RK4 at 100 Hz to 3 cm over 367 m (0.0002 m/s, same roll). High keeps RK4; the studies and the golden never see Heun. | `coxswain/core/integrators.py`, `Tier.physics_scheme`, `--physics-scheme` | `tests/unit/test_heun.py` |
| **Performance reports come home.** Off until switched on in the menu (remembered); at close, a JSON of numbers and product names — never a name or path, the sender refuses — goes to a URL the program is told (`--report-url`, `COXSWAIN_REPORT_URL`, `report_url.txt` beside the exe), intended for a Google Apps Script that appends to a sheet; with no URL it is written beside the logs to paste. | `coxswain/viz/phonehome.py`, `settings.py`, `packaging/phonehome/` | `tests/test_phonehome.py` |
| **A diagnostics file.** Build, hardware, settings, world timings, ten-second frame summaries with the physics/draw/present split, stalls over 100 ms with context, tracebacks. Local only, in the OS log folder, printed at start-up; `--no-diagnostics` turns it off. | `coxswain/viz/telemetry.py` | `tests/test_hardware_telemetry.py` |
| **`--bench N`** runs N headless frames with `ctx.finish()` and prints the split, so a regression is a number. | `scripts/fpv.py` | — |
| **Startup**: the wall builder emits each building in one numpy block instead of two Python lists per edge; CPU mesh copies are dropped after the GPU upload (140 MB); the cyclic GC is off during the build and the world is frozen after. | `coxswain/viz/worldmesh.py` `building_walls`; `scripts/fpv.py` upload loop | — |
| **The release tag is in the build**, so the diagnostics file names it. | `tools/build_exe.py` → `packaging/VERSION`; `release.yml` | — |

---

## Done

**Read this before touching anything a summary, a hook, or a memory
says is missing.** Everything below is in the code. Each row says
where it lives and what stops it silently going away. If a request
matches a row here, the answer is a pointer to the row, not a second
implementation — a second splash system, a second wind bed, a second
sky-noise term would *break* the constraints the first one was built
to.

### A second coxswain in the call study (2026-10-30)

| what | where | pinned by |
|---|---|---|
| **race_07: a second coxswain and crew** (HOCR 2026, audio-only, stroke-lock sync). Built as a callmodel session, coded blind under the codebook (addendum: familiarity within her race), added to the experiment with `SET=first|race_07|all`. Supported: power calls raise rate; rate/length calls act on their own channel; the steering confound. Weakened: power-call speed at strokes 3–5 (16 → 11 mm/s) and the arousal contrast. New hypothesis: announced pushes respond 5–12 strokes later (her six: +154 mm/s at strokes 8–12). | `research/coxing/build_audio_session.py`, `research/coxing/experiment/run_experiment.py` (`SET`, `OTHER_COX`), `research/coxing/race_story.py`, `research/coxing/announced_pushes.py` | results in data/local/coxing/experiment (results.json, results_set_race_07.json, *_before_race07.*) |
| **What two coxswains make answerable** (SOURCES §197, 2026-10-31). (1) Calling policy, the boat's state before each kind of call: coxswain A calls power after the boat slows (−15 mm/s, p 0.006) and steers on bends; B gives information after gains, praises less on bends, raises arousal ahead of them; her steering calls are rudder announcements, not tied to the turn. (2) Announced pushes start a median 2 strokes after the announcement (first "one/go/now"); from that stroke the gain builds over ~7 strokes. (3) Gearing: rate calls (A) give d ln v/d ln r = −0.13 ± 0.14, so crews hold power, not force; whole-piece blocks give 0.64. B's rate calls are hold-the-rhythm calls (no rate change). | `research/coxing/two_coxswains.py` | data/local/coxing/experiment/two_coxswains.{json,log} |
| **A push's build-up is the boat's inertia** (§197). The simulator (catalogue 4+, steady at each crew's rate, force scaled to its speed, +5% force step) gives τ 6.6–7.6 s (3.5–3.7 strokes); strokes 3–5 hold 59–62% of the plateau, stroke 10 93%. Scaled to A's 16 announced pushes it leaves 8 mm/s rms and no early residual (plateau +58 mm/s). The 3–5 window is a lower bound by ~0.6 for any sustained force change; the paper recommends the step response as the scoring template. Constant-force gearing in the model 0.19–0.21. | `research/coxing/push_response_model.py` (`--compare` refits the saved runs) | data/local/coxing/experiment/push_response_model.{json,log}; paper §"What a second coxswain makes answerable" |

### Audio-only coxswain recordings and the race viewer

| what | where | pinned by |
|---|---|---|
| **Transcribe any recording** (m4a/mp3/wav → 16 kHz WAV → faster-whisper small.en, word times; same settings as the HOCR retranscription). | `research/coxing/transcribe_audio.py` | — |
| **Sync audio to the CoxBox without video.** The windowed-rate method fails on audio (window confidence ~0.14). The working method is a stroke lock: average the 20–150 Hz loudness envelope (the boat's thump) at every CoxBox stroke time. It reports the margin over the next whole-stroke shift and whether the two halves of the race agree. First crew (2026-10-30): +12.26 s, lock 1.00 vs 0.91 one stroke away, halves 12.26/12.24 s, consistent with the start call. | `research/coxing/sync_audio_coxbox.py` (`lock_sync`) | — |
| **Race viewer**: audio + CoxBox tiles and split/rate charts with a playhead + running transcript + an offline map that follows the boat (water from the surveyed reach, HOCR corridor, bridge decks; heading-up option). Private: built into data/local/viewer/<key>/, opened through the `race-viewer` local server. | `tools/race_viewer/index.html`, `research/coxing/build_viewer.py` | — |

### Crew synchronisation: hearing and the coxswain's rhythm

| what | where | pinned by |
|---|---|---|
| **Auditory broadcast channel and coxswain pacer** in the coupled-crew model (SOURCES §194: Grahn, Repp & Penel, string quartets, conducting, joint tapping). Off by default. At equal gain, hearing the stroke holds an eight about 3× tighter than the visual chain (24 vs 78 ms); rhythm calls hold the called rate; pacer adaptivity trades rate for asynchrony. | `coxswain/crew/synchronisation.py`, `research/crew/hearing_and_pacer.py` | `test_coupled_crew.py` (hearing, defaults, metronome/follower, S7 units) |
| **Coxing review: conducting, ensembles, rhythm** — two subsections, call properties *rhythm* and *adaptivity*, *beat perception* moderator, H23–H27; Cuijpers 2015/2017 citation corrected. | `data/local/coxing/review/review.tex` (private) | refs_verified.md fourth pass |

### Rower training plans (outside the simulator)

| what | where | pinned by |
|---|---|---|
| **Squad improvement yardstick.** Every 5k on the team erg sheet since 2013 converted to watts, then paired year on year by training age. Women under 40 in years 2–3: median +3.9 %/y, 90th percentile +8.4 %/y, best +12 %/y. Names stay in `data/local/training/squad_ids_private.json`. | `research/training/squad_progression.py` | — |
| **Supplementary plan generator.** Zones (team FTP convention), projection against the squad record, milestones per test, macrocycle, week-by-week own sessions (Z2 + heavy strength) around the team week, deloads, race-week tapers, and fuelling and health rules with evidence tags. The literature review is in the README. The first athlete's plan document is a private Claude Doc. | `research/training/plan_generator.py`, `research/training/README.md` | `tests/unit/test_training_plan.py` |
| **Concurrent-training placement.** A lift and an aerobic session on the same day: lift first, row at least 6 h later (explosive-strength interference within one session; Schumann 2022, Robineau 2016). The mechanism (AMPK–mTOR, PGC-1α, PGC-1α4) is reviewed in the README. | `plan_generator.py` `build_week`, `EVIDENCE["CONCURRENT"]` | `test_a_shared_day_lifts_first_and_rows_hours_later` |
| **Auto-updating encrypted plan website.** Daily GitHub Action in the public `rowing-plan` repo: downloads the erg sheet, regenerates the plan, publishes it encrypted to Pages. The sheet id, row label and passphrase are repo secrets; no names or body mass in the bundle. | `research/training/site_build.py`, `research/training/site/index.html` | — |
| **Textbook sub-page and private cycle tracker.** `textbook.html` (10 chapters, own numbers filled from the decrypted bundle); `cycle.js` keeps cycle data in the browser only (symptom-day swap, estimated phases, irregular-cycle health notes, luteal heat note; no phase-based reprogramming, per McNulty 2020 / Colenso-Semple 2023). | `research/training/site/` | — |
| **Second-person register and adherence design.** Rules, session text and pages are addressed to the athlete. `log.js` adds evidence-based adherence aids, stored only in the browser: done ticks (Harkin 2016), when/where and if–then plans (Gollwitzer & Sheeran 2006), moving her own sessions (self-determination theory), weekly consistency with no streaks (Etkin 2016), and "You so far" mastery feedback. Textbook chapter 11 explains them to her. | `research/training/site/log.js`, `index.html`, `plan_generator.rules` | `test_training_plan.py` |
| **Entries kept between visits** (2026-11-04). The page's text fields (when and where, if–then plans, cycle length) save on every keystroke, not only when the box loses focus, so a phone tab closed mid-typing keeps them. The first save asks the browser for persistent storage (`navigator.storage.persist`). A warning shows if the browser can't save (private window, blocked site data). The page tells her Safari can clear unvisited sites' data and that a Home Screen shortcut avoids it. Everything still stays in her browser only; checked on a local build with a throwaway passphrase (entries survive a reload). | `research/training/site/common.js`, `log.js`, `cycle.js` | — |
| **Aerobic ceiling estimate.** 5k ↔ VO2max chain (Concept2, Paul's law, Mazza 2023), compared with national-squad reference values; the full-time-athlete question. | `research/training/ceiling.py` | — |

### Scene and audio

| what | where | pinned by |
|---|---|---|
| **Shadows cast by everything, onto everything.** `static` and `shadow_casters` are built in the same loop over every mesh part, so buildings and trees shadow each other and themselves — not just the ground. 4096² map over 3965 m, 1.0 m a texel, baked once because the sun does not cross the sky during a 5 km race. | `scripts/fpv.py` `shadow_casters` | `test_everything_in_the_world_casts_a_shadow` |
| **Shadows received on the surface's own normal.** The world shader passes the fragment normal, because the lookup is pushed a texel along it to clear its own cell. A fixed up-vector would offset every wall as though it were flat ground. | `scripts/fpv.py` `sun_visibility(v_world, n, …)` | `test_the_world_receives_shadows_on_its_own_normals` |
| **Bow disturbance and the hull breaking the water.** `waterline_foam` paints white where the hull meets the surface, tied to the hull frame and to speed, so a stopped boat has none. | `scripts/fpv.py` `waterline_foam` | `test_the_bow_foam_is_tied_to_the_hull_and_the_speed` |
| **Catch splash at blade entry.** A small pooled particle burst, deliberately not dramatic. Off at standard graphics, on at high; `--no-particles` forces it off for A/B. | `scripts/fpv.py` `SplashSystem` | `test_the_splash_pool_exists_and_empties` |
| **Splash off a blade dragging on the recovery.** Every frame, each oar on its own seat clock asks `BladeContact.immersion` at the hull's roll — the same immersion the skim drag uses — and a blade riding below the surface trickles three drops every 80 ms. A clear blade throws nothing; a blade on the drive is left alone. | `scripts/fpv.py` `DRAG_SPLASH_*` | `test_a_dragging_blade_trickles_and_a_catch_bursts`, `test_the_drag_splash_is_gated_on_the_physics_not_on_the_picture` |
| **Ambient world audio** — wind gusting on a slow envelope and brightening with wind speed, water working at the bank, the odd gull. About a fifth of the stroke's level so it never competes with the boat; follows the wind setting live. | `coxswain/viz/ambient.py` | — |
| **Low-frequency variation in the grey sky.** Two octaves of simplex over the exponential gradient, amplitude 0.045, gated on overcast, so a clear day takes almost none and the gradient still dominates. | `scripts/fpv.py` sky shader | `test_the_sky_noise_stays_under_the_gradient` (≤ 0.08) |
| **Diagonal line on the water** — the detailed patch met the far plane at a hard edge. Fixed. | `763e57b` | — |
| **Charles arch bridges: piers under the arches.** Three faults: solid piers drawn at even fractions while the openings followed the measured stations (Western Avenue 17.3 m out); Weeks skipped by a gate on an NBI length a footbridge does not have (13.4 m out, 24 m of arch on dry land); the structure centred on the deck line while the comment said channel (Western 26 m up the Boston bank). Piers now stand at the edges the arches are cut between; every arch bridge is trimmed to the water. | `coxswain/viz/worldmesh.py` `arch_bridge`, `bridge_solids` | `test_every_arch_bridge_has_its_piers_where_navigation_has_them`, `test_no_arch_bridge_stands_on_dry_land_past_its_abutments`, `test_arch_piers_stand_under_the_arch_springings` |
| **Grand Junction trestle** drawn from the surveyed piers, not at thirds. | `truss_bridge` | `test_the_surveyed_piers_are_where_the_survey_puts_them` |

### The crew, as drawn

| what | where | pinned by |
|---|---|---|
| **Per-seat timing in the picture.** Every rower and oar is posed at its own `t − phase·period`, the same offset the physics applies. | `coxswain/viz/worldmesh.py` `oar_pose`, `crew_solids` | `tests/unit/test_viz.py` timing tests |
| **Blade enters and leaves over a window**, not in one frame (was a 190 mm step). | `BLADE_ENTRY`, `BLADE_EXIT`, `_smoothstep` | `test_viz` |
| **Blades square on the drive, feathered on the recovery.** | `oar_pose` | `test_viz` |
| **Bucket rig drawn as a bucket.** S-P-P-S from a starboard stroke: riggers, handles, blades *and* the direction each trunk winds all flip with the side. Measured on the HOCR four. | `coxswain/boats/rig.py`, `crew_solids` | `test_the_plan_puts_riggers_on_the_side_the_rower_rows` |
| **Each rower their own size.** Link lengths from their own de Leva segments (already); girth now ∝ √(mass/stature), so a 70 kg bow is no longer drawn as slight as a 54 kg stroke. Default rower returns exactly 1.0. | `_build_factor` | `test_a_heavier_rower_is_drawn_heavier`, `test_the_drawn_crew_are_not_all_the_same_size` |
| **Riggers on every shell.** Three struts from the gunwale to the pin per oarlock, on the oarlock's own side, read off the hull outline at that station; merged into the hull mesh so they ride with it. There were none before -- the loom pivoted in mid-air. | `coxswain/viz/worldmesh.py` `rigger_solids` | `tests/test_riggers.py` |
| **Body parts where the physics puts them.** Hands on the handle, elbows split the lift, trunk rotation from the kinematics — verified joint by joint. | `crew_solids` | `test_viz` |

### Physics wired into the trainer

| what | where | pinned by |
|---|---|---|
| **Michell wave resistance** in the physics, tabulated once and interpolated. | `coxswain/boats/boat.py` `USE_MICHELL` | Holt calibration tests |
| **Wind as the excess over still air** — no double count. 12.0 % vs the 12.2 % measured. | `coxswain/hydro/wind.py` `excess_loads` | `0111af8` tests |
| **Blade contact**: skim drag, righting moment, lost sweep, early/late catch bounded by `square_up_fraction`. | `coxswain/crew/blade_contact.py` | `0240616` tests |
| **Crew variability** (skill slider), **fatigue reserve** (CP / W′) with coxswain power calls. | `coxswain/crew/variability.py`, `exertion.py` | `dc93060` tests |
| **Balance by experience** (ILC trim, phase authority), handle heights and lean matching. | `coxswain/sim/control.py` `balance_for_experience` | `5dffacb` tests |
| **Coupled crew timing** — the hull and the crew's clocks close the loop. | `coxswain/crew/coupled.py` | `2be526d` tests |
| **Recovery from a perturbation** measured in strokes. | `scripts/recovery.py` | — |

### The boat, the crew, the menu

| what | where | pinned by |
|---|---|---|
| **The HOCR four**, rower by rower, at its own weight and power; report and time predictions. | `scripts/my_crew.py`, `scripts/hocr_crew.py` | — |
| **Rig editor**: top-down plan, riggers on the rowing side, stat boxes linked to each seat, presets, shell and rig change, switch side. | `coxswain/viz/rigview.py`, `fpv.run_setup_menu` | `tests/test_rigview.py` |
| **Text entry** — type a rower in, field by field; bad input refused, not zeroed; a typed height is a measurement. | `rigview.FIELDS`, `parse_field`, `Lineup.commit_edit` | `test_a_rower_can_be_typed_in_from_the_menu` |
| **Anonymous squad roster** — 82 rowers, 305 pieces, names removed, weight to 5 lb, time to the second, order shuffled; the sheet itself never committed. Squad presets built from it. | `scripts/build_squad_roster.py`, `data/squad_roster.csv`, `coxswain/crew/roster.py` | `tests/test_roster.py` (no-identities test) |
| **Calibration against a real result** — 2024 Sammamish W Vet 4+ (12th, 22:07.9). | `97caa8f`, `4fe7e7e` | — |

### Distribution

| what | where |
|---|---|
| **Windows, macOS (arm64) and Linux builds** on a three-platform matrix, ad-hoc codesigned `.app`, glibc-compatible Linux, `gh` upload with retry. v0.7 live on all three. | `.github/workflows/release.yml` |
| Release notes taken from the repository. | `packaging/RELEASE_NOTES.md` |
| **SRA CoxBox Overlay app** (side tool, not the trainer): CoxBox CSV over head-camera race video. Layouts A (top strip, default), B (corners), D (side panel); pick the fields; pairs videos to sessions by time; syncs by stroke rhythm in the picture, checked against called splits (local speech model) with a calibrated camera-clock prior; camera-estimated rate when there is no CoxBox file, after a warning. Fully offline. | `tools/overlay/`, `tests/unit/test_overlay_tool.py` |
| Overlay **title card** (1.1): race name, second line, lineup with seats (auto from the count, or typed), shown N s over the video's first seconds (fade), a held first frame, or a b-roll retimed to fit (both concatenated before the race, race audio delayed); 1280x720 JPEG thumbnail of the card beside each video and on demand; per video, off by default, `--title/--lineup/--broll` in batch; self-tested. Head motion by numpy phase correlation (OpenCV dropped: its loader broke the frozen Mac app); sync zeroes physically impossible shifts from near-black frames. | `tools/overlay/title_card.py`, `coxbox_overlay.render_video(card=)`, `tests/unit/test_overlay_tool.py` |
| **Head of the Lake 2026 race videos** (2026-11-01): both race recordings synced to their CoxBox sessions by the overlay tool, with the CoxBox clock read as daylight time (it kept UTC-7 after the clocks went back that morning) and the camera clock measured 15.54 min fast (the expected ~2.3 s/day drift since 2026-10-04). The eight synced on its own (called splits to 0.5 s); the bow-loaded four, searched widely, locked 47 s off, so the second video is pinned by the first one's same-day clock (+-5 s; called splits to 1.0 s; 15.53 min fast). A CoxBox started late is extended back to the on-time session's start line (36 m, 9.9 s). The edit: everything before 60 s pre-start plays at a whole-number speed that fits under 60 s (silent, marked, title card on top), then real time with the HUD to the end; full-brightness 1280x720 thumbnail with the title only. | `research/overlay/render_hotl2026.py` |
| Overlay app builds for Windows, macOS (arm64), Linux: own tags `overlay-v*`, never marked latest, each build passes `--selftest` before upload. | `.github/workflows/release-overlay.yml`, `packaging/OVERLAY_RELEASE_NOTES.md` |

---

### Coxing research — calls and boat

| what | where | pinned by |
|---|---|---|
| **Calls and boat modelled as one coupled process.** A causal transformer carries both factors of p(C,B); stream dropout gives own-past and both-pasts predictions from one set of weights, so C→B and B→C are measured inside one model and call-only transcripts train the call self-term. A Hawkes-style linear autoregression is fitted on the same folds as the reference. | `research/callmodel/` (`model.py`, `train.py`, `evaluate.py`, `run.py`) | `selftest.py`: both models recover planted coupling (p = 0.032 at the 30-draw floor) and give chance p-values with none |
| **Plug-and-play sessions.** A recording is a folder: `meta.json`, plus any of `words.jsonl`, `boat.csv`, `labels.json`. `ingest.py captions` builds call-only sessions from a folder of .vtt; `ingest.py session` builds a synchronised one from a transcript and a boat log with a clock offset. Nothing else changes to add data. | `research/callmodel/sessions.py`, `ingest.py`, `README.md` | — |
| **First run, 2026-09-25:** 38 sessions (3 synchronised races, 35 transcripts), 11,313 grid steps, 647 with boat data. Self-prediction boat +0.32 / +0.28 nats, calls +0.35 / +0.32 (linear / transformer); coupling negative in both directions for both models, p 0.20–0.67; a second seed agrees. The race-1 catch effect is explained by the boat's own past. | results in `data/local/coxing/` (gitignored) | the working paper's coupled-process section |
| **Short-horizon call responses** (2026-10-06): calls against the 4 strokes before and the boat's own momentum at strokes 1-8, circular-shift null; warm-up builds and paddles as the positive control (+7 spm, +0.86 m/s by stroke 3-4, p 0.001). Four new head-camera pieces coded phrase by phrase for function and valence: effort calls +17 mm/s beyond momentum at strokes 3-5 (n 117, p 0.002; same sign in all four sessions), rate/ratio calls -0.5 spm. Results and labels in `data/local/coxing/` (gitignored). | `research/callmodel/short_horizon.py` | `research/callmodel/test_short_horizon.py` (3) |
| **Review paper drafted** (2026-10-06): "The voice in the loop" — real-time instruction across coxing, race engineering, flight decks and esports; feedback valence and coach style; local projections, MSMs, micro-randomised trials; 11 hypotheses, variables, sample sizes from the pilot (per-call sd 66 mm/s), staged testing plan. ~70 references, each verified (list beside the draft). Precursor to the data-driven coxing paper. | `data/local/coxing/review/` (review.tex, review.pdf, refs_verified.md; gitignored) | — |
| **Review paper rewritten** (2026-10-06): "What makes a call work?": the question is now which calls change boat speed, judged by the boat's response beyond its own momentum, and how to feed that back to the coxswain. Predictive models from control theory (crossover/OCM, PIO, minimal intervention, PCT, POMDP teaching), physiology (W'bal, Banister-type kernel, psychobiological model, anticipatory regulation, encouragement frequency), psychology, education (Sadler, Hattie & Timperley, scaffolding, knowledge tracing) and physiotherapy; racing sims, aviation, other racing sports (gap recorded). Call properties derived from theory, coded blind to the response. Pilot: one call's response is indistinguishable from noise (reliability ~0.02), so calls can only be classed by pooled properties. 16 hypotheses; instructional loop; 5-stage plan. 18 pp. v1 kept as review_v1_valence_draft.tex | `data/local/coxing/review/` (+ analysis/heterogeneity.py) | — |
| **Review paper extended** (2026-10-06): new state-of-the-art section (debriefs, surgical and classroom coaching, real-time CPR feedback, wearables, sonification, LLM coaching, constraints-led and analogy learning, meta-science); military, police and emergency team communication (implicit coordination, pushed information, closed loop, squad call-rate stability, stress degrading the instructor's speech); exercise and cognition (hypofrontality, memory impaired during hard exercise, so race calls should retrieve established cues rather than teach); emotion induction, effects (task-specific; anger raises force) and interpersonal regulation; communication science (Grice, grounding, intelligibility, effortful listening, elaboration likelihood). Tables 1 and 2 add familiarity, form, information push, intelligibility, emotion and coxswain state; H17 to H22; Stage 0 (cue vocabulary, seat-level intelligibility). 25 pp; about 160 verified references | `data/local/coxing/review/` | — |
| **Experimental coxing paper drafted** (2026-10-06): "What the boat answers: a data-driven analysis of coxswain call effectiveness", Stages 1-2 of the review's plan. 2307 phrases in 5 synchronised pieces (race_01, practice_01/02, race_04/05) hand-coded blind under a fixed codebook (CODEBOOK.md); lexical second coder kappa 0.34-0.57. Findings: directive power calls +22 mm/s at strokes 3-5 (p .003; local null p .001), from stroke 1; rate/ratio calls -0.48 spm and +0.20 m DPS but no speed change; length calls +5-6 cm DPS; technique calls no speed change; none of 12 primary contrasts survives Holm; praise after a measured gain is followed by less (-18 mm/s, p .04/.02, opposite to H3, consistent with coasting); single-call reliability 0.035. Debrief table for the coxswain; MRT sizes (170/arm for 20 mm/s). Module `research/callmodel/call_properties.py` + tests | `data/local/coxing/experiment/` (paper.pdf, run_experiment.py, results.json, codes_*.txt; gitignored) | — |
| **7 Oct 2026 practice added to "What the boat answers"**: audio recorder synced by called splits (rec start 08:44:55, 85/118 within 2 s); six 800 m pieces (calling varied: full, splits-only start, data only, minimal) + warm-up as sessions practice_03..08, control_02; drilled cues pre-registered in CODEBOOK addendum; coded blind. Pooled 11 pieces: power +17 mm/s (p .001, positive in 8/10 pieces, null in the 800 m pieces), contingency -17 (p .03), reliability 0.065. Practice: minimal piece fastest, data-only no slower; debriefs repaired ambiguous "down" and slowed speech on request. Paper 9 pp | `research/coxing/build_261007_sessions.py`, `experiment/` | — |
| **Head of the Charles added to "What the boat answers"** (2026-10-21): race_06 (W4+ veteran, 724 strokes) from the head camera; transcript re-run with condition_on_previous_text off (the cached one had no punctuation or pauses); 430 phrases coded blind to the boat (but after the first results) under CODEBOOK (addendum). Optional course terms in the AR forecast (`call_properties.prepare(course=True)`: |turn rate|, cos/sin heading; `build_course.py`), run as COURSE=1 robustness; they cut response noise 10-20% on race courses. 12 pieces, 1379 calls: power +16 mm/s (p .006; local .013), +10 with course (local p .02), positive in 9/11 pieces; part of the raw gain is bend exits. Arousal raised +19 (local Holm .03) but only +12-16 and not Holm-significant with rule-coder arousal (ALT_AROUSAL runs), so reported as candidate. Contingent-praise coasting not repeated (-6, p .52). Reliability ~0. Paper updated, 21 Oct draft | `research/coxing/build_hocr_session.py`, `retranscribe_hocr.py`, `build_course.py`, `experiment/` (results*.json, paper_before_race06.tex) | — |
| **HOCR 2026 line review for another crew** (2026-10-21): `research/raceday/line_review.py <crew>` generalises the race review (track on the course, arches, conditions in that crew's window, wind calibrated to its own event's 2026/2025 field median, pace from its GPS time, its line vs ours vs the optimum through each set of arches, stretch by stretch). First use: a second Sammamish four (event 27, W MSM 4+). Model-course times match official to 0.1-1.1 s. Our line would have been 8.8 s faster for that crew (Cambridge approach to River St, inside after Eliot); model optimum 32 s, almost all from depth near the banks, flagged as an upper bound. Found: course corridor half-width capped at 60 m while the water on the start stretch is 70-85 m wide (both crews row ~68 m out) | `data/local/raceday/line_review*.{py,json,png,md}`; results rows for event 27 | — |
| **Race review page for any crew** (2026-10-21): `REVIEW_CREW=<crew>` (research/raceday/review_crews.py) runs race_review_2026.py, race_review_opt.py (now also times the bestline.row3r.com lines for that crew), race_review_crew_page.py (general template race_review_template_crew.html: event, place, the boat's own race-card targets, day factor, arches, shallow-water caveat) and race_review_site.py (encrypted shell + .enc named per crew). First use: the club's W GM 8+ (event 17), published as its own review page on the site. CoxBox clocks differ by unit (two read Pacific, one Eastern); match the session start to the start list. Lineups from RegattaCentral entries data and erg scores from the club sheet kept in data/local only | `research/raceday/review_crews.py`, `race_review_crew_page.py`, `race_review_template_crew.html`, `results/hocr2026_sammamish_lineups.json`, `data/local/erg/` | — |
| **Blind club line comparison + intended line vs steering** (2026-10-22): five club coxswains' HOCR 2026 lines (two more CoxBox files added: a M GM 4+ and a second W MSM 4+). `research/raceday/line_compare.py` times every line in every crew's setting (research boat); `compare_page.py` + `compare_site.py` publish site/compare.html, encrypted under its own password (compare_passphrase.txt), anonymised by default (random letters each load, no names/events/places/times until 'Show names'; fresh letters when hidden again). `line_smoothness.py` splits each track into intended line and steering by length scale in the boat's own frame: a-trous (starlet) wavelets and diffusion maps (Laplace-Beltrami modes, alpha=1) agree to 1-2 cm; the centreline-offset version was rejected (fast part 0.68-0.97 correlated between crews = centreline kinks; boat frame 0.35). Steering costs 0.4-1.3 s per crew, small next to line differences. Bug found and fixed: `section{display:flex}` overrode the hidden attribute | `research/raceday/line_compare.py`, `line_smoothness.py`, `compare_page.py`, `compare_site.py`, `review_crews.py` | — |
| **Radau-collocation racing line + smooth frame + own-boat steering metrics** (2026-10-22): `coxswain/raceday/line_ocp.py` (SmoothFrame: centreline heading smoothed 60 m and re-integrated, long-scale drift pulled back, <2 m rms from the centreline, curvature noise /3; solve(): Frenet OCP with curvature control, speed field V(s,n) from the full model on parallel lines, measured turning loss k*omega^2 per boat, smoothed water-edge envelope (6 m in), arch windows at mesh nodes, Radau IIA 3 stages on 15 m elements via coxswain.river.collocation, IPOPT; re-timed in the full model). Solves in ~8 s; legal at all bridges for 5 crews; 1.8-3.5 s faster than the point search for 4 crews, within 0.6 s for ours, no kinks. race_review_opt.py uses it as the best line (point search kept as best_points). Display offsets in the smooth frame. line_smoothness.py adds plan and steering metrics in each crew's own boat (plan turning s, L/R, steering s, weave/L, corrections/km, SPARC). Tests tests/unit/test_line_ocp.py | `coxswain/raceday/line_ocp.py`, `research/raceday/race_review_opt.py`, `line_compare.py`, `line_smoothness.py`, `compare_page.py` | — |
| **Wind vs steering on HOCR 2026 lines** (2026-10-22): `research/raceday/wind_perturbation.py` with one-minute ASOS (KBOS/KBED/KOWD, IEM asos1min) per crew window, felt crosswind from ShelteredWind at each stroke, sign test (weave vs crosswind, circular-shift null), perturbation share (lags 0-3), speed-hit event test, 100 m segment regressions; cross-river shelter profiles per stretch (wind_cross_profiles.json). Same gust climate for all crews (gust factor 1.42-1.44); only the slowest crew's weave carries a significant wind signature (~5% of variance, a lower bound: stations 5-25 km away); no segment-level link between felt wind and wobble. Shelter depends on the shore: Boston side sheltered Riverside-Weeks (0.16-0.35 of open wind vs ~0.5), Cambridge side Weeks-big turn, none at the start or after Eliot. Page section added | `research/raceday/wind_perturbation.py`, `results/asos1min_*_20261017.csv`, `compare_page.py` | — |
| **Skill vs externalities, HOCR 2026 club coxswains** (2026-10-22): `research/raceday/skill_separation.py`. Line choice: intended line vs the Radau best, pace fixed, common boat per setting, own conditions and all settings. Steering: 100 m segments regressed on felt crosswind (x(3.8/v)^2), gust, bend, width, bridge within 75 m, traffic (same-event crews within 25 m / passing, reconstructed from start order, a 15.9 s start interval from two GPS starts, and official splits: results/hocr2026_event_crews.json), crew fixed effects, 500 m block bootstrap. Externals explain 43% of wobble (bridges +1.45 deg, bends), crews ~1%; adjusted steering intervals overlap. GPS noise <= 1-3% of the steering band. Line choice differs by ~11 s in own conditions. Crew-fixed externals (boat, speed, unit) handled by physics normalisation. Page section added | `research/raceday/skill_separation.py`, `compare_page.py` | — |
| **Comparison names behind a second password; sliding windows; river map** (2026-10-22): the comparison payload (password in compare_passphrase.txt) now carries opaque crew ids only (random, kept in data/local/raceday/compare_ids.json); names, events, bows, places, times, boats, speeds and race windows go to site/compare-names.enc under a separate password (compare_names_passphrase.txt), opened from 'Show names' (WebCrypto, same PBKDF2/AES-GCM scheme); compare_site.py asserts no names, crew keys or identifying fields in the main payload. `window_robustness.py` (1000 m windows sliding 250 m, Kendall's W, leave-one-500 m-block-out, bad patches) is on the page as a rank heat table; `river_map.py` gives the course geometry for a map that colours each 250 m by a chosen line's mean window rank, dashes its bad patches and lists where to work | `research/raceday/compare_page.py`, `compare_site.py`, `window_robustness.py`, `river_map.py` | compare_site.py leak asserts |
| **Adaptation to conditions: Monte Carlo of nominal runs** (2026-10-22): `research/raceday/adaptation.py`. 4000 synthetic races: weather from a random start 08:00-17:00 (one-minute ASOS, felt on the centreline with bank shelter), traffic from one of the four recorded HOCR fields at a random bow and pace; common random numbers across crews. Response with partial pooling (ridge to pooled slopes, lambda by leave-block-out CV), 500 m block bootstrap. Published measure (ADAPT_MODE=steer): extra squared turn rate of the steering part, in seconds by dv/v = k omega^2 (four's k for all). Result: conditions change steering time by < 0.5 s for every coxswain and CV picks full pooling - no coxswain-specific adaptation in these races. The speed route (ADAPT_MODE=speed, adaptation_speed.json) was set aside: passing is caused by speed, effort rises into the wind; slopes unidentified (+-30 s intervals) | `research/raceday/adaptation.py`, `compare_page.py`; `wind_perturbation.crew_series` now also returns v and rate | — |
| **Coxswains as human operators** (2026-10-22): `research/raceday/coxswain_operator.py`. A: McRuer crossover/precision model (aim point D, gain K, delay by first-order Pade, lead-lag, first-order boat yaw lag, OU lateral drift, remnant), maximum likelihood by a numba Kalman filter on irregular stroke times (exact discretisation via Van Loan), delay profile used as a global search, refit per half. B: ARX kernel. C: optimal-control check - LQR heading gain for the coxswain's own lateral gain; anticipation = actual/optimal heading gain. D: intermittent corrections (logistic threshold, interval). Results: crossover 0.10-0.28 rad/s, phase margin 14-41 deg (weave); anticipation 0.18-0.88 for all (everyone under-weights heading); delay not identified from per-stroke GPS (moves between halves) | `research/raceday/coxswain_operator.py`, `compare_page.py` | — |
| **Lake fog model for Lake Sammamish** (2026-10-22): the page's fog model was trained on Renton airport and missed lake fog (21-22 Oct 2026: airports clear, lake fogged; old model 0-1%). `research/lakes/lake_fog_data.py` + `lake_fog.py`: King County buoy met (RH, air T, wind, solar), water (profile top <= 1.5 m, else 10 m park; `fetch_buoy.py` now takes BUOY_TYPE=Met/Hourly/Profile), KRNT+KBFI ceilings and rain (`fog_history.py` adds sky layers, cloud airports, 925/850 hPa temperatures). Two stages: (A) buoy detector - humidity below the sensor's saturation reading (~98%), wind, water-air T - calibrated in daylight on sun <= 55% of clear sky with no airport ceiling < 5000 ft, AUC 0.98 on 2025-26; rain hours zeroed; applied to every practice hour. (B) forecast model on the detector's soft labels: water-air T, Saunders mixing excess, dew-point depression, wind, cloud, visibility, evening dampness, the airport model's score, hours from sunrise, valley inversion (T925-T2m, T850-T2m). 2025-26 test: 49% better Brier than the airport model, 50% than climatology; 21 Oct hindcast 64-87% from a 2023-24 fit. Page (lakes/index.html) uses lake.json lake_fog_model when present (Whatcom keeps the old one); water from the relay (lake_relay.py now writes water_c/water_t and history/KCSAMM_water.csv), weekly climatology fallback | `research/lakes/lake_fog.py`, `lake_fog_data.py`, `fog_history.py`, `research/lakes/sammamish/fetch_buoy.py`, `lakes/index.html`, site `relay/lake_relay.py` | JS/Python parity checked on 21 Oct |
| **Sixth club crew: M VET 4+ (event 20)** (2026-10-23): CoxBox 011007363 (Pacific clock, session 07:13 = 10:13 ET) added to review_crews.py; event 20 results (RegattaCentral event_id=22, label checked; lane = bow) saved in results/hocr2026_event_crews.json; review page published on the site; the whole comparison chain re-run with six crews (line_compare, line_smoothness, wind_perturbation, skill_separation, window_robustness, adaptation, coxswain_operator, compare_page/site). Findings unchanged: externals ~47% of wobble vs crews ~1%; adaptation fully pooled; every coxswain under-uses heading (anticipation 0.18-0.88) | `research/raceday/review_crews.py`, `results/hocr2026_event_crews.json` | compare_site leak checks include the new key |
| **Repository layout: code committed, data private, no scratchpad** (2026-10-24, user: "stop putting scripts in scratchpad. make the repo make sense"): 156 study scripts moved out of the gitignored `data/local/` into `research/<study>/` (raceday, lakes incl. sammamish/whatcom, coxing incl. analysis/experiment/review, cr06, crew/feeders, bestline, overlay); each reads and writes its old data folder (`HERE`), siblings from `CODE`; working-folder scripts `chdir` to their data folder. Names out of code: club crews in `data/local/raceday/crews.json` via `research/raceday/review_crews.py` (COX, LINE_REVIEW, alias()); machine paths in `data/local/coxing/local_paths.json`. `studies/` -> `research/steering/`; committed root `scratchpad/` untracked and archived with the session scratchpad and 4 older cr06 duplicates under `data/local/archive/` (`moved_2026-10-24/MOVES.json`); `/scratchpad/` ignored. `scripts/validate.py` and `tools/extract_charles_bathymetry.py` no longer read the session scratchpad (validate now says when its DGPS profile is missing: it had been skipping silently). Checks: 198 research files compile; compare_page output byte-identical; lakes and coxing scripts run; unit tests 1492 passed. Kept in place: `data/local/raceday/keepalive_relay.py` (the Windows task runs it by path) | `research/`, `research/README.md`, docs/PROJECT_MANAGEMENT.md "Code and data" | — |
| **Step 4.3: knee and ankle with a sourced women's foot-force direction** (2026-10-24): [BU15] Buckeridge, Bull & McGregor (2015) found after McGregor declined the raw data; accepted manuscript from Imperial's Spiral (data/local/literature/buckeridge2015/), numbers in data/literature/buckeridge2015_foot_force.csv: RF 0.81 +- 0.07 at MHF (36 deg above horizontal), 20 elite women, ergometer. `research/cr06/knee_ankle_cr06.py`: stretcher from her momentum balance (both-handles convention reproduces rung 1's 724 N peak), women's table at 1.758 m, bottom-up through feet and shanks. Support moment (knee extensor + ankle plantarflexor, both legs) is CoP-free: catch 204-206 N.m whatever the direction (shank vertical; 148-275 across smoothing, ~140 at rung 1's 310 N), MHF 32 N.m (-10..75), force along the shank. Knee/ankle split depends on the footplate centre of pressure (e.g. catch at the ball: knee ~143, ankle ~62). SOURCES §177; PHYSICS_PROGRAMME, STATUS, DATA_REQUESTS §11 updated | `research/cr06/knee_ankle_cr06.py`, `data/literature/buckeridge2015_foot_force.csv` | — |
| **Step 4.3: footplate centre of pressure from Vieira et al. (2017)** (2026-10-24): request sent to Vieira (DATA_REQUESTS §11e, on the outreach watch list); meanwhile the PLOS (CC-BY) figures digitised (`research/cr06/extract_vieira2017.py` -> `data/literature/vieira2017_cop.csv`): CoP 196 +- 15 mm from the heel at peak force (group), 206-212 mm from catch to peak force on one rower, ~0.73 of foot length. In `knee_ankle_cr06.py` as the 'measured' case: catch knee extensor 149 N.m [130-166], ankle plantarflexor 56 [45-67]; at MHF ankle 85 [60-112], knee -53 [-123, +15] (both legs). SOURCES §177 | `research/cr06/extract_vieira2017.py`, `research/cr06/knee_ankle_cr06.py` | — |
| **OKID/ERA call-response model** (2026-10-24, user asked whether OKID was used: it was not): `research/callmodel/okid.py`, observer form on 12 coded sessions (3,981 strokes, 1,512 onsets; 6 call-target inputs; speed and rate outputs minus 41-stroke trends), Markov parameters, ERA, leave-one-session-out CV, shifted-call null, block bootstrap; `--charles-only` for HOCR 2026. Calls do not improve held-out prediction; only steering calls show a response (-34 mm/s, the turn not the call); ERA reproduces the responses to 36% (74% for the Charles race alone). docs/coxswain_performance.md 'OKID/ERA' | `research/callmodel/okid.py`, data/local/coxing/okid*.json/png | — |
| **Step 4.3: the hip two ways** (2026-10-24): `knee_ankle_cr06.py` extended through the thighs. Hip extensor from below (sourced direction + measured CoP) 3.41-3.56 N.m/kg at maximum handle force against rung 2's top-down 3.5: the lower-limb chain validates at the high-load instant. At the catch ~0.3 against 2.7, not closable by any plausible direction; open (direction at the catch unmeasured; second derivatives at the reversal). SOURCES §177 | `research/cr06/knee_ankle_cr06.py` | — |
| **Step 4.3 rungs 1-4 rebuilt; reproducibility documentation** (2026-10-24, user: "rebuild what was missing; documentation PhD auditable"): lost rung scripts rebuilt on `research/cr06/her_stroke.py`: `stretcher_cr06.py` (rung 1), `hip_topdown_cr06.py` (rung 2), `trunk_forward_cr06.py` (rungs 3, 4, rung 5's linear check), each printing the recorded values; reproduced except rung 1's gate force/lead (definition not recoverable) and rung 2 at the catch (hull source, explained). Rung 5 itself and the model-side stretcher not yet rebuilt. Found: spline time-laws break the open-loop round trip; Fourier reference fixes it. Docs: `research/cr06/README.md` (inputs, provenance, assumptions, rebuilt-vs-recorded table, commands), `docs/REPRODUCIBILITY.md` (rules, repositories, environments, results register, checklist), `research/environment/` (pip freezes). Private data backed up to the private repo josh-porg/private_cox. SOURCES §178 | `research/cr06/`, `docs/REPRODUCIBILITY.md` | — |
| **Step 4.3 rung 5 rebuilt; the record's controlled cases withdrawn; step rule for the fitted blade** (2026-10-25): `research/cr06/coupled_trunk_cr06.py` (two-way coupled trunk in the simulator; `--one-way`, `--hull-blind` audits). Reproduced: the prescribed hull (4.097 m/s, rms 0.029 vs 4.115, 0.030) and the undisturbed coupled run. Not reproduced: bias 8.96° / 38.9 N·m vs 3.71° / 22.2; no delay to 117 ms diverges (record: 45.6°). Explained by the hull's recoil (effective inertia 9.12 → ~6.3 kg·m², λ² 18 → 26, net stiffness halved, delay boundary ~147 ms), checked by hand, by the static error and by the delay equation; the record's bias case matches `--one-way`. Two TRACKING claims withdrawn (reversed 2026-10-26, §182: the record used gains from the coupled plant). Also: `self_consistent_cr06.py` and `self_consistent_body_cr06.py` overflowed at HEAD under the fitted scull C2; step /2 → /4 (Fixed). `hip_topdown_cr06.upper_body` cached (rung 5 from ~5 h to ~6 min per case). Next: gains designed on the coupled plant. SOURCES §179 | `research/cr06/coupled_trunk_cr06.py`; `data/local/cr06_study/coupled_trunk_cr06*.json`, `logs/` | — |
| **Young (2009) recovery profiles replicated** (2026-10-25, sprint 2 S2.4): `research/young/recovery_profiles.py` runs his four profiles (from his code) and the model's own recovery on the research eight at equal work per stroke, 20-36 spm. Normal and near-constant agree with him (<0.2%); the fast pivot costs 0.9-1.9% (growing with rate), not "a fraction of a percent"; the slow pivot is slower at 28-36 spm despite the least swing (unresolved); the ergometer recovery costs 0.7-1.2%. Thesis downloaded to `data/local/literature/young2009/`. SOURCES §180 | `research/young/recovery_profiles.py`; `data/local/young/recovery_*.json` | — |
| **Step 4.3 rung 5's controller on the coupled plant; the record reproduced** (2026-10-26, sprint 2 S2.1): `research/cr06/coupled_control_cr06.py` measures the coupled plant (|s| 6.39 kg·m², λ² 24.7 /s²; one-way 9.12, 17.1) and runs delayed PD with gains on it, a state predictor and a disturbance observer. It reproduces the 2026-09-14 record (bias end error −3.46° vs −3.43°; divergence at 117 ms; linear boundary 114 ms; predictor 12.3°; predictor + observer 5.5° vs 4.4°), so the record's gains were the coupled plant's and the 2026-10-25 withdrawal (§179) is reversed. The recoil stays the finding: it costs delay margin (144 → 114 ms), into the measured trunk latencies. SOURCES §182 | `research/cr06/coupled_control_cr06.py`; `data/local/cr06_study/coupled_control_*.json` | — |
| **Phase 4.3 rung 2: the hands' time law as an output** (2026-10-26, sprint 2 S2.5): `research/crew/rung2_clock.py` makes rung 1's stroke clock a state solved from a body-and-oar virtual-work balance (exact affine solve per stage), with the recovery retimed by a Hermite curve to keep the period and a handover before the finish's turning point (`HANDOVER` 0.95, chosen). Round trip exact (4.0591 vs 4.0590 m/s, IVV 55.70 vs 55.70%). `research/crew/rung2_population.py`: [K05]'s population muscles, carried by drive progress and scaled to each athlete's power: [CR06] IVV 51.7% vs 49.4% measured (rung 1 55.7%), hands 2x closer to hers; [BR24] IVV 54.7% vs 49.1% (rung 1 60.5%), speed +2.1%, hands worse. SOURCES §181 | `research/crew/rung2_clock.py`, `rung2_population.py`; `data/local/crew/rung2_*.json` | — |
| **Phase 4.3: why rung 2 over-drives [BR24]** (2026-10-27): `research/crew/rung1_force_gap.py`. On his own arc and drive time rung 1 takes 302 W against his 432 W; by fifths the model's handle force matches at the catch, overshoots (1.23), then falls to 0.54 and 0.41 of his; peak at 25% of the drive against 52%. Ruled out: lift-drag coefficients (worse), strip integration (0.27), shaft bend ([LNA15], ~17 ms). Hull out of the loop, his motion through every sourced law: the fourth-fifth torque ratio is 0.08-0.31 for all of them. No quasi-steady blade holds his late-drive load; the missing physics is unsteady blade loading. Next: a sourced unsteady blade, tested open loop, and the same table on [CR06]. SOURCES §183 | `research/crew/rung1_force_gap.py`; `data/local/crew/rung1_force_gap_*.json` | — |
| **HOCR reviews re-run on the shore corridor** (2026-10-27, sprint 3 S3.1): `REVIEW_STARBOARD=shore` for `race_review_2026.py`, `race_review_opt.py`, `line_review.py`, `bestline_vs_model.py`; outputs `*_shore.json` beside the published ones (not published). Found and fixed: `plan.optimise_line` and `lines.arch_point` bounded the search by the symmetric half-width, so the shore water never reached the optimiser (its optimum came out identical); now each side's own limit, no change on symmetric corridors; tests in `tests/unit/test_raceday_shore.py`. Bridge crew: own line 1225 s (depth 28 s), optimum 1190 s (was 1205 s). The race review's four-point optimum loses to our four's own line (-21 s), a known parametrisation limit | `coxswain/raceday/plan.py`, `coxswain/river/lines.py`, `research/raceday/review_crews.py` | `test_raceday_shore.py` |
| **Blade literature review and the models built from it** (2026-10-27, user: "find the data you need via a literature review... thorough and broad and deep... building models from it"; "blade bending is good to model"): docs/BLADE_HYDRODYNAMICS_REVIEW.md (new, indexed). [GTW21] (Grift et al. 2021) and [RLBQV19] (Robert et al. 2019, CC BY) digitised from their vector figures (`research/blade/extract_grift2021.py`, `extract_robert2019.py`; `data/literature/grift2021_*.csv`, `robert2019_*.csv`) and every project law tested on both (`grift2021_quasisteady.py`, `robert2019_quasisteady.py`). Built: Helmbold low-AR lift and a Polhamus-Lamar blade with a face-on cap (`research/blade/helmbold.py`), oar bending as a quasi-static hinge (`oar_bending.py`). Model Compatibility Map republished (v14) with the new sections. SOURCES §184-189 | `research/blade/`, `docs/BLADE_HYDRODYNAMICS_REVIEW.md` | — |
| **Blade review: prior-work check and the fins' law on the blade** (2026-10-27, user: "double check... that we are not redoing work"): the Polhamus/Helmbold slope and Whicker & Fehlner's cross-flow form were already the fins' (`coxswain/hydro/appendages.py`, §169); §188-189 had re-derived them for the blade. `helmbold.helmbold_slope` is pinned equal to `LiftingSurface.lift_curve_slope` (`tests/unit/test_blade_review.py`, 7 tests). The fins' law on the blade, `helmbold.crossflow` with Hoerner's face-on 1.3, is the best law on [RLBQV19] (rms 25 N). Not a novel dynamic model; a possible validation paper, plan in the review §4a (Barré & Kobus 2010 to read first). SOURCES §190 | `research/blade/helmbold.py`, `tests/unit/test_blade_review.py` | `test_blade_review.py` |
| **Blade review, paper steps** (2026-10-27, user: "do the stuff for paper worthy"): a third measured load, the Nantes tank's flat blade from Leroyer et al. JH12 (`research/blade/extract_leroyer_jh12.py`, `leroyer_jh12_quasisteady.py`; the fins' law at the data's floor, F_x rms 6.2 N); the face-on coefficient profiled on all three tank datasets with one Froude definition (`crossflow_profile.py`: 2.3 / 2.2 / 1.3 at Fr 0.49 / 0.87 / 1.00); Grift's three speeds (impulse/kappa^2 -10%); [CR06] held out (`cr06_blade_laws.py`: the predicted face-on value gives her impulse to 1%). Barre & Kobus 2010 request drafted (DATA_REQUESTS §12, not sent). SOURCES §191 | `research/blade/` | `test_blade_review.py` |
| **Fixed: `liftdrag_strips` ignored a blade's own coefficients** (2026-10-27): it resolved tier 2's lift and drag itself, so a blade overriding `coefficients` was silently replaced by tier 2 under strips. Found when the cross-flow law's face-on value had no effect on [CR06]. Plain tier 2 unchanged; §189's [BR24] span rows corrected in §191 | `coxswain/crew/blade_strips.py` | `test_blade_review.py::test_strips_honour_a_blade_that_overrides_its_coefficients` |
| **The cross-flow blade in the core and the simulator** (2026-10-27): `LiftDragBlade.crossflow` / `CrossflowBlade`; `appendages.polhamus_helmbold_slope` shared by fins and blade; `DynamicOarSimulator(blade_coefficients="crossflow@<face-on>")` (research option; deep depth refused). Closed loop on both athletes (`research/blade/crossflow_in_simulator.py`): 7-9% slow at their power, IVV worse; tier 2 best ([CR06] IVV within 0.3 points, efficiency 0.82). Not promoted; the tangential drag and the weaker lift to separate next. SOURCES §192 | `coxswain/crew/liftdrag.py`, `coxswain/sim/dynamic_oar.py` | `test_blade_review.py` |
| **Closed-loop deficit decomposed; oar bending in the simulator; fits audited; structural issues** (2026-10-27): `research/blade/crossflow_decomposition.py`: the drag-like tangential load costs 6-10% of speed (its level, not its sign, is wrong). `coxswain/crew/oar_bending.py` + `DynamicOarSimulator(oar_bending=)` (research option; scull stiffness derived from [LNA15]). `DynamicOarSimulator(liftdrag_blade=)` for study laws, in the cache key. The slip fast path and the efficiency tally now go through `_blade_loads_arm` (identical results, ~33% slower on the slip law). `Oar.tip_outboard`. docs/CALIBRATION_REGISTER.md (the scull C2 re-tagged fitted in the ledger, v78) and docs/STRUCTURAL_ISSUES.md (S1-S6). SOURCES §193 | `coxswain/crew/oar_bending.py`, `coxswain/sim/dynamic_oar.py`, `coxswain/boats/rig.py` | `test_oar_bending.py`, `test_blade_review.py` |
| **The review blade's tangential share on measured paths; the blade path in the boat** (2026-10-30/31, SOURCES §196 corrected by §198). `research/blade/tangential_share.py`: on [GTW21]'s sweep path the review blade's share is 19.6% (measured 15.7%). `research/blade/blade_path_in_boat.py`: centre attack angle and sliding by fifths, measured athletes against their closed-loop runs, one formula. The simulated path is right ([CR06]: share 33% simulated vs 32% measured); scull blades slide at 40–55° through the drive, where the law charges 25–32% against [H10]'s ~15–18% on a sculler. The closed-loop deficit is the law's tangential level on sliding motion, not the path. | `research/blade/tangential_share.py`, `research/blade/blade_path_in_boat.py` | data/local/blade/blade_path_in_boat.{json,log} |
| **[H10]'s on-water parallel force against the review law; the tangential load at [H10]'s level closed loop** (2026-10-31, SOURCES §199–200). Fig. 9 traced, Figs 8/10 read (`data/literature/hofmijster2010_*.csv`). Mid-drive the law's F_t/|F| is ~0.3, [H10]'s ~0.03; [H10]'s sign change leads the square blade (43 vs 62% of the drive), [GTW21]'s lags (0.90 vs 0.71): neither follows the still-water sliding. Closed loop with the tangential load × k read at [H10]'s 14.9% share of blade losses: [CR06] −2.7%, [BR24] −0.3% at their power (k ≈ ¼), nothing fitted to them. Not promoted (phase and IVV open). | `research/blade/h10_parallel_force.py`, `research/blade/tangential_level_sweep.py` | data/local/blade/h10_parallel_force.json, tangential_level_sweep.{json,log} |
| **The tangential load is a construction artefact; rung 2 passes on the sourced blade** (2026-10-31, SOURCES §201–202). [CG07]'s measured points resolve to a fixed axis bias of −0.035 (~2 % of C_N) at every angle: the force on a stalled blade is normal to it. Rung 2 (`rung2_population.py --blade slip|crossflow_normal|crossflow_h10`) on the cross-flow normal blade: S2.5's gate passes on both athletes (IVV +2.1 / +3.3 points, speed −1.2 / +2.6 %), nothing fitted. **Promoted to the research profile 2026-10-31** (user decision; scorecard: every target passes on both boats, blade efficiency 0.793 / 0.765). | `research/blade/cg07_tangential.py`, `research/crew/rung2_population.py` (`--blade`) | data/local/crew/logs/rung2_population_crossflow_*.log, data/local/crew/rung2_population_crossflow_*.json |
| **The research profile's blade: the cross-flow normal law, strips** (2026-10-31). `PhysicsProfile.blade_law / blade_coefficients / blade_strips` and `blade_options(boat)`, the one path `simulator_for`, the scorecard (`blade_law=None` = the profile's) and the report's blade figure all read; `"crossflow-normal@<C_Dc>"` (`CrossflowBlade(tangential=False)`); the fitted scull C2 retired from research and learned (tests reach it through a study profile); the report admits tier 2 under the dynamic oar. Scorecard: blade efficiency 0.793 / 0.765 (slip 0.714 / 0.684), all targets pass. | `coxswain/physics.py`, `coxswain/crew/liftdrag.py`, `coxswain/sim/dynamic_oar.py`, `coxswain/validation/scorecard.py`, `scripts/make_report.py` | `tests/unit/test_research_blade.py`, `test_physics_profiles.py`, `test_research_scull_c2.py`, `test_dynamic_oar_consumers.py` (the efficiency-level tripwire flipped to a pass) |
| **Rung 2's catch: dynamic once the blade is buried** (SOURCES §203). `rung2_clock.TAKEOVER_DEG` = BioRow's 6° catch slip; `rung2_population.py --catch buried`. The entry spike (τ' 1.9–2.3) is gone; [BR24]'s hands 0.016 rms (best), [CR06]'s 5.2° (the drive law's slow catch exposed). | `research/crew/rung2_clock.py`, `research/crew/rung2_population.py` | data/local/crew/logs/rung2_population_crossflow_normal_buried.log |
| **Rung 2 with the trunk in the loop** (SOURCES §204). `research/crew/rung2_trunk.py`: [δ, δ'] states, 2×2 exact solve per stage, rung 5's delayed PD; round trip closes; 10 N·m bias 6.1° / 7.5° (100 ms); posture-only feedforward drifts 16–21° and fails the gate, an internal model holds and reproduces rung 2. | `research/crew/rung2_trunk.py` | data/local/crew/logs/rung2_trunk_*.log, rung2_trunk_*.json |
| **The remaining IVV gap located; the trunk's delays** (SOURCES §205–206). `rung2_population.py --catch entry` (placement muscle-driven, immersion) changes nothing; `--body own` (each athlete's measured leg and back timing, a diagnostic) closes IVV to +1.3 / +0.8 points in rung 2: the gap is body sequencing. `rung2_trunk.py`: segment spin (de Leva); a late-read clock acceleration collapses the stroke at 25 ms; an efference copy is stable but the trunk wanders 29–39° at 100 ms. Next: a multi-clock body. | `research/crew/rung2_population.py` (`--catch entry`, `--body own`), `research/crew/rung2_trunk.py` (`--ff-delay`, `--fb-delay`, `--no-efference`, `--no-spin`) | data/local/crew/logs/rung2_population_crossflow_normal_*.log, rung2_trunk_athletes_*.log |
| **Neuromuscular sensing, control and actuation: literature review** (2026-11-01, SOURCES §207). About 80 sources, each marked with its read level (F/A/K), covering muscle models, the zero-delay intrinsic layer, sensors and delays, reflexes, pattern generators and synergies, efference-copy estimation, and the controllers (optimal feedback, impedance, intermittent, equilibrium-point, active inference), plus costs, segment coordination and simulation practice. Accounts for §206: the τ'' collapse is a neutral delay loop (acceleration gain ≥ 1), and the trunk wander lacks a zero-delay layer and a 40 ms reflex (Moorhouse & Granata 2007). Proposes the multi-clock body's build order with gates (review §12). | `docs/NEUROMUSCULAR_CONTROL_REVIEW.md` | data/local/literature/neuromuscular/ (open papers, text extracted) |
| **Sourced joint muscles and the trunk's lower layers** (2026-11-01, SOURCES §208). `coxswain/crew/joint_muscles.py`: Anderson et al. (2007) hip/knee/ankle torque generators (Table 3 transcribed, row shift checked; hip passive dropped for rowing), Frey-Law et al. (2012) elbow tables, first-order activation (Zajac/Winters, Thelen), Moorhouse & Granata (2007) intrinsic stiffness and 40 ms reflex as ratios to the model's gravity term. Capacity check (`research/crew/muscle_capacity.py`): fails at the catch on both athletes because the catch's knee (138–145°) and trunk angles lie beyond the strength data (DATA_REQUESTS §13); ≤ 0.31 activation inside the tested ranges. | `coxswain/crew/joint_muscles.py`, `research/crew/muscle_capacity.py` | `tests/unit/test_joint_muscles.py`; data/local/crew/muscle_capacity.json |
| **The catch posture fixed: hands coupled to the shoulders while the arms are straight** (2026-11-01, SOURCES §208; §169a's defect). `BodyCoupledDriveSweep` (straight-arm angle from the body's shoulders, the population law once the arms draw, shape-preserving table); `handle_rung1.CATCH_POSTURE = "straight-arms"` places the footboard for a straight-arm catch (+0.23 / +0.22 m) and builds the coupled drive; straight arms through 77–82 % of the drive. `straight_arm_check.py`: on the athletes' own timing the measured grip reaches 1.12 arm lengths mid-drive on both (shoulder girdle, open). | `coxswain/crew/drive_law.py`, `research/crew/handle_rung1.py`, `research/crew/onwater_body.py`, `research/crew/straight_arm_check.py`, `research/biorow/like_for_like.py` and `research/blade/validate_blade.py` (`oar_sweep=`) | `tests/unit/test_body_coupled_sweep.py`; data/local/crew/straight_arm_check.json |
| **The trunk's sourced lower layers in place of the single delayed PD** (2026-11-01, SOURCES §208). `research/crew/rung2_trunk_layers.py`: intrinsic + 40 ms reflex alone 75° / 34° wander (worse than §206's 39 / 29°); with the 100 ms PD on top 17° / 13°. The lower layers halve the wander; holding the posture needs the delay-aware estimator (next). | `research/crew/rung2_trunk_layers.py` | data/local/crew/logs/rung2_trunk_layers_*.log |
| **The arms on their own clock; the hand generated by the body around the whole cycle** (2026-11-01, SOURCES §209; fixes §208's hand-over). `coxswain/crew/arm_draw.py`: Pitto et al. 2024's population elbow (12 scullers on water, digitised) fitted by a held 10.4° and a minimum-jerk draw from 0.465 of the drive (1.3° rms), the return to 0.751 of the recovery; reach by the law of cosines; finish flexion solved from body and rig (check: population 100°). `BodyCoupledDriveSweep` rewritten as C2 tables of the body-generated drive and recovery (`onwater_body.body_drive_table` / `body_recovery_table`); "straight" is the sourced hold, not the 0.95 solver margin (STRUCTURAL_ISSUES S8, S9). Peak drive acceleration 1174 / 1039 °/s² (law 1220 / 1164; was 6300); catch and finish continuous. On the athletes' own timing the finish elbow is 104.6° / 116.3° (in band) and the late drive within 2°; the ~10° mid-drive lead is the girdle. | `coxswain/crew/arm_draw.py`, `drive_law.BodyCoupledDriveSweep`, `research/crew/onwater_body.py`, `arm_draw_check.py`; tests `test_arm_draw.py`, `test_body_coupled_sweep.py` | data/local/crew/arm_draw_check.json |
| **The "1.12 arm lengths" re-diagnosed: a force-proportional stretch of the upper-back-to-hand chain** (2026-11-02, SOURCES §210). Urbanczyk 2021 (thesis, 36 rowers): the scapula retracts through the drive, so not girdle posture. `research/crew/measured_reach.py` rebuilds each athlete's shoulder from their own channels (trunk rotated at its true length, not K-scaled): excess 0.10 / 0.12 m by 0.4 s, all fore-aft; against handle force a spring (0.65–0.75° rms) beats a lag (1.7–2.3°); k 3.8–4.2 / 2.0–2.3 kN/m per arm; stretch at peak force 0.110 / 0.138 m, each predicting the other athlete's whole drive to 2.5° / 1.5° (finish elbow 98° / 101°). Option `arm_draw.chain_stretch`, off (athlete-measured); on the keyframed body it halves the error (13.2 → 6.8°, 9.7 → 4.2°). | `research/crew/measured_reach.py`, `coxswain/crew/arm_draw.py`, `onwater_body.body_drive_table(stretch=)` | data/local/crew/measured_reach.json |
| **The trunk on the population's on-water clock; a modular body** (2026-11-02, SOURCES §211). Pitto 2024's T6 timing matches both athletes' back channels (0.051 / 0.074) better than the keyframes (0.122 / 0.089) or each other (0.102). `coxswain/crew/body_options.py` (`BodyOptions`: segment clocks, reach allowance; `Boat(body=)` → rower → signature only when set), `kinematics._retime_to_course`, `coxswain/crew/hand_chain.py` (named reach terms; allowance from `max_extra`); switches `handle_rung1.BODY_CLOCKS` / `HAND_TERMS`, `rung2_population.py --clocks --hand-terms`. Hand vs measured: clock + stretch 2.1° / 3.3° (law 2.9° / 3.6°). Rung 2, sourced throughout: IVV 50.8 % / 51.5 % (keyframes 53.4 / 52.1, own timing 49.9 / 50.7, measured 49.1 / 49.4). Defaults unchanged (STRUCTURAL_ISSUES S10). | `coxswain/crew/body_options.py`, `hand_chain.py`, `kinematics.py`, `boats/boat.py`; tests `test_body_options.py` | data/local/crew/logs/rung2_population_crossflow_buried_*pitto* |
| **The legs' and trunk's travel from the population** (2026-11-02, SOURCES §212). `body_options.SegmentTravel` (`k05_racing`: [K05] racing legs 0.51, trunk 0.48 m at 1.80 m, stature-scaled), `kinematics._fit_travel` (keyframe excursions scaled; unbuildable probes count as overshoot), `--travel k05_racing | own`. Hand: 1.9° / 4.3° (finish elbow 101° / 94°). Rung 2 IVV with the trunk clock: population travel 45.1 / 45.6 % (too low), own travel 50.5 / 46.5 % (measured 49.4 / 49.1). Off by default; travel is individual. | `coxswain/crew/body_options.py`, `kinematics.py`, `research/crew/handle_rung1.py` | data/local/crew/logs/rung2_population_crossflow_buried_*k05_racing*, *_own.log |
| **The trunk clock is the research default; a population leg clock tested** (2026-11-02, SOURCES §213). `PhysicsProfile.body_clocks` (`research`, `learned`: pitto2024_trunk; shipped none); `apply` rebuilds rowers (`JointDrivenRower.with_body`); `PhysicsProfile.body()` for builders that check reach while building (the held-arm boats failed otherwise). Scorecard re-run: every target passes (eight 6.00 m/s, swing 37.1 %, η 0.806; four 5.25, 39.7 %, 0.777). Leg clock `k05_legs` (seat course from [K05] Fig. 1, carried to the shank through the linkage, `_seat_clock_as_angle`): fits the athletes' seats 0.038 / 0.017 against 0.046 / 0.027, but rung 2 IVV 53.2 / 50.1 % against the trunk-only 51.5 / 50.8 %: an option, not a default. | `coxswain/physics.py`, `crew/body_options.py`, `crew/kinematics.py`; tests `test_body_options.py` | data/local/validation/scorecard_research_2026-11-02_trunkclock.log; data/local/crew/logs/*k05_legs* |
| **Better leg data searched** (2026-11-02, SOURCES §214). No open on-water seat trace against time exists; landmarks found (McBride & Elliott: legs down 28.6 % in sweep pairs; Kleshnev 2007: 294 crews' drive micro-phases; BioRow RBN 2026/03: Style Factor 80–82 %, Catch Factor +6 ms) and scored by `research/crew/leg_landmarks.py`: the athletes span them more widely than the candidates differ, so they cannot separate the keyframes' legs from [K05]'s. Keyframe legs stay the default; BioRow's curves are commercial (DATA_REQUESTS §14). | `research/crew/leg_landmarks.py` | data/local/literature/seat_timecourse/; data/local/crew/leg_landmarks.json |
| **Recovery-only legs, the muscle check on the new body, the trunk's predictor** (2026-11-02, SOURCES §215). `k05_legs_recovery` (SegmentClock.phases): landmarks right (Catch Factor +7 ms), rung 2 IVV worse (54.0 / 51.5 %): option. `muscle_capacity.py`: arm-side bug fixed (STRUCTURAL_ISSUES S11; as-built elbow 0.93 / 0.65, feasible); the straight-arm boats over-drive the blade at rung 1 (365–560 W), so their check waits for a power-matched straight-arm stroke. `rung2_trunk_layers.py --predict`: wander 16.4 → 12.8° ([CR06]), 16.2 → 9.7° ([BR24]); `--observer` adds nothing. | `research/crew/rung2_trunk_layers.py`, `muscle_capacity.py`, `coxswain/crew/body_options.py`, `kinematics.py` | data/local/crew/logs/*trunkclock*, muscle_capacity_* |
| **Muscle check on rung 2's power-matched stroke; oar bending in rung 2** (2026-11-03, SOURCES §216). `muscle_capacity.py --rung2` logs inside a perfect-internal-model trunk run (rung 2 exactly; an open-loop clock replay was tried and dropped). At the athletes' power: hip and knee fail only at the catch angles (data gap §13), the elbow is feasible (0.85 / 0.64) where in the data; the flexor demand peaks at 17–22 % of the drive against Pitto's flexor EMG at 55 % (triceps early): a flexor-only check cannot carry co-contraction. `rung2_population.py --bending`: IVV ±0.4, speed +1.0–1.4 % (closer for [CR06], further for [BR24]); default a user decision. | `research/crew/muscle_capacity.py`, `rung2_population.py` | data/local/crew/logs/muscle_capacity_*rung2*, *bending* |
| **Oar bending: made a research default, withdrawn the same day; the blade efficiency scored as Kleshnev measured it** (2026-11-03, SOURCES §217). `PhysicsProfile.oar_bending` ("sourced": sculls by [L14], sweeps rigid; no profile sets it); `DynamicOarSimulator` reads `boat.oar_bending` (`_resolve_bending`; refused with blade added mass); `OarBending.laschowski2014_scull` from the thesis's measured shafts (the old "1.18°" was a difference between shafts: ~9× too stiff); `bend_solve_failures` counted and warned (S13). Scorecard: `StrokeRecord.blade_efficiency_k07` (eb = (Ph − Pwb)/Ph on the gate track) on each boat type's band (`Target.boat_bands`, Table 2): rigid eight 0.805, four 0.777, pass; sweep bending 0.39 / 0.38 (blade lags 20–38° into the finish); corrected scull in rung 2: IVV 53.4 / 60.7 %, so withdrawn. `rung2_trunk --ff-model learned` (collapses), `--rigid`. | `coxswain/physics.py`, `coxswain/sim/dynamic_oar.py`, `coxswain/crew/oar_bending.py`, `coxswain/validation/`, `research/blade/efficiency_definition.py`, `bending_solve_check.py`, `research/crew/rung2_trunk*.py` | data/local/validation/efficiency_definition_*, bending_solve_check_1x_*; crew/logs/*bending_l14*, *learned* |
| **Bending rework, step 1: the rower–shaft mode and the crew's force–velocity** (2026-11-05, SOURCES §218). The bending shaft rang on the crew's reflected inertia (√(K/I) ≈ 9.8 rad/s, the drive's period): the crew's pull had no force–velocity (STRUCTURAL S14). `coxswain/crew/handle_fv.py` (`HandleForceVelocity`, `PlannedSpeed`), `DynamicOarSimulator(handle_fv=)` in `_match_key`/`torque_for_power`/`scorecard.settle_dynamic`; rung 2 `ClockSim.setup_clock(fv=)`, `rung2_population.py --fv`. Damps the mode; rigid results unchanged (eight 0.799, four 0.769). [CR06]'s handle force with her motion imposed: bending closer (rms 19.7 → 15.1 % of peak, peak 44° → 8.8°, hers 13.2°) but too much late-drive load; IVV 53.8 / 54.4 %, sweep efficiency 0.702 / 0.646: bending stays off. UW foot-stretcher paper's open dataset (Engstrom et al. 2023) downloaded. | `coxswain/crew/handle_fv.py`, `coxswain/sim/dynamic_oar.py`, `coxswain/validation/scorecard.py`, `research/blade/bending_finish_trace.py`, `bending_handle_force.py`, `efficiency_definition.py`, `research/crew/rung2_clock.py`, `rung2_population.py`, `tests/unit/test_handle_fv.py` | data/local/validation/bending_*, efficiency_definition_k07_*fv*; crew/logs/*fv3.5*; literature/telfer2023_data, uw2023_foot_stretcher, laschowski2015_thesis |
| **Bending rework, step 2: sourced F–v, the UW population, and the own-body tests** (2026-11-05/06, SOURCES §218 §6, §219). Sprague 2007 full text (V0 6.16 m/s; `HandleForceVelocity.sprague2007`) only partly damps the mode (correction to §218). `research/crew/telfer2023_population.py`: the UW population's segment sequencing (catch timing reproduced; the research body's legs finish late, [K05]'s match). `bending_handle_force.py --ei-scale/--clocks/--own-body`: on her own body bending wins every force measure (rms 20.2 → 12.5 %, late drive and speed matched); rung 2 own body: she is level with rigid given F–v, his clock rings. Release slip ([K05]) is a force-curve measure, not blade exit. Six paper-copy requests sent (user approved). | `coxswain/crew/handle_fv.py`, `research/blade/bending_handle_force.py`, `research/crew/telfer2023_population.py` | data/local/validation/bending_handle_force_cr06_*; crew/logs/rung2_population_ownbody_*; crew/telfer2023/; literature/sprague2007_fv, tullis2020_isea; outreach/gmail_threads.json |
| **Bending rework, step 3: the crew's hold and a stiffer sweep shaft** (2026-11-06, SOURCES §220; both the user's suggestions). `PlannedSpeedHold` (`DynamicOarSimulator(handle_fv=)`), rung 2 `--hold β --hold-own`: a hold on the rower's own pace leaves rigid runs unchanged and brings scull bending within 0–0.6 points of rigid IVV (β 1–2). `OarBending.concept2_sweep` (scull EI × Concept2's sweep/scull 2.63): the bench sweep law was 1.65× too soft. Sweep boats on Kleshnev's measure: 0.748 / 0.712 damped and stiffened, ~0.05 below rigid. `Settled.blade_efficiency_k07_blade` diagnostic. | `coxswain/crew/handle_fv.py`, `coxswain/crew/oar_bending.py`, `coxswain/validation/scorecard.py`, `research/crew/rung2_clock.py`, `rung2_population.py`, `research/blade/efficiency_definition.py`, `bending_finish_trace.py`, tests | data/local/crew/logs/rung2_population_ownbody_*hold*; validation/efficiency_definition_k07_c2sweep*, *_hold* |
| **Step 4's first closed loop: rung 2 driven by joint muscles on the EMG modules** (2026-11-20, SOURCES §256). `research/crew/rung2_modules.py` (module-driven Q over knee, hip, elbow; placeholders d 0.075 s, A per athlete, B1 clamp). Stable; vs population-driven on the model body: oar progress 0.035 / 0.016 (0.039 / 0.019), speed −0.8 / +1.4 % (+0.4 / +4.1), IVV 51.7 / 56.7 % (52.8 / 53.4). | `research/crew/rung2_modules.py` | data/local/crew/rung2_modules_delay0.075*.json; logs/rung2_modules_s256.log, rung2_population_modelbody_s256.log |
| **Step 4: the clock spike located; antagonists tested; power-matched amplitude** (2026-11-20, SOURCES §257, H37). `rung2_modules.py` saves the clock trace, `--iterate-power`, `--group-scales`, `--antagonists` (trunk flexors HF + triceps). Spike at 95 % of progress, from the module force (population ≤ 1.15); antagonists remove it ([CR06] 1.52 → 1.02) / reduce it ([BR24] 1.77 → 1.63) but IVV +4.8 / +1.6 points: not adopted, level is B4. Power-matched: 261 / 432 W, [BR24] speed +2.8 %, IVV 56.4 %. | `research/crew/rung2_modules.py` | data/local/crew/rung2_modules_delay0.075_pow2*.json; logs/rung2_modules_s257_*.log |
| **Kleshnev's answers processed** (2026-11-22, SOURCES §258). Sensor 0.40 m inboard → H33 refuted; inboard-bend estimate `sensor_bend_capture.inboard_sensor` (×0.84–0.94, H38); [BR24] shafts = [L14] Skinny medium (confirmed); pre-catch force void; C1 data route closed (ladder XFAIL reasons updated); MODELLING_ASSUMPTIONS A1/A2 rows. | `research/blade/sensor_bend_capture.py`, `research/validation/ladder.py` | data/local/outreach/gmail_threads.json |
| **Blade areas from Concept2's photographs** (2026-11-23, SOURCES §259, H39–H40). `research/blade/concept2_blade_area.py` (segment face-on photos, scale by published length, check width 1–4 %): Big Blade 0.068–0.074, Fat2 0.084, Comp 0.064, Smoothie2 PE scull 0.071–0.077 m² (model 0.083). Concept2 request drafted (DATA_REQUESTS #18). PHYSICS_PROGRAMME progress §251–259 and Decisions brought up to date. | `research/blade/concept2_blade_area.py` | data/local/literature/concept2_blades/ |
| **Plan, ledger and compatibility map brought current** (2026-11-23). Plan rev 61–63 (§252–259); ledger: new sections *The flexible oar and the ladder* (bend-row equations, terms table, ladder rungs, sensor formulas), *The muscle-driven body* (Q, modules, results), *Inputs* (answers, blade-area method) — it had been stale since 5 Nov; map: flexible-oar options, muscle-driven rung 2, inputs by athlete, the ladder's configuration card, research-default card corrected. | data/local/artifacts/*.html | the three artifact URLs |
| **Open items reviewed and tested** (2026-11-23, SOURCES §260–263, docs/OPEN_ITEMS_REVIEW.md, H39–H45). Concept2 request sent (#18). `recovery_oar_moment.py` (m x_cg 0.92 kg m → CG 0.67 m); `Oar.centre_of_mass` + cache key (blade area, CG) + tests; `OAR_OVERRIDES`/`--oar`; [BR24] oar correction adopted (ladder 27/0/2, D1 +1.9 %); C1 sensitivity (0.071 m²: 11.6 %, not adopted, H40); B2s with heavier oar 22.3 (no); EMG-assisted calibration `rung2_modules.py --calibrate` (circular on kinematic body); `rung2_trunk_modules.py` CMC trunk (fails gate, target wrong). | `research/biorow/recovery_oar_moment.py`, `coxswain/boats/rig.py`, `coxswain/sim/dynamic_oar.py`, `research/crew/rung2_population.py`, `rung2_modules.py`, `rung2_trunk_modules.py`, `tests/unit/test_oar_centre_of_mass.py` | data/local/validation/ladder_2026-11-23.log, c1_s260_*, population_kinematics_*oar*; data/local/crew/logs/*s26* |
| **Sculling recovery law adopted; trunk strength gap located** (2026-11-23, SOURCES §264–265, H43, H45). `POP_RECOVERY = "sculling"` (ladder 27/0/2, population files re-made, old kept as *_pre_s265); `rung2_trunk_modules.py --own-body` (extensors 1.29–1.32× at 0–150 ms: B1 binds); `write_named` path-limit fallback. | `research/crew/rung2_population.py`, `research/crew/rung2_trunk_modules.py` | data/local/validation/ladder_2026-11-23_s265.log |
| **Trunk on its muscles with the full feedback layers** (2026-11-23, SOURCES §266, H45). `rung2_trunk_modules.py --layers intrinsic reflex ll --predict --observer 2`: wander 37 / 31° (plain PD 64 / 42°; reference feedforward 11 / 9°); gate 5° not met. OPEN_ITEMS_REVIEW status table added. | `research/crew/rung2_trunk_modules.py` | data/local/crew/logs/rung2_trunk_modules_layers*_s266.log |
| **Passive hip moment and the lumped hip angle** (2026-11-23, SOURCES §267, H46–H47). Silder 2007 passive model (`silder_passive_hip_extension`, `--passive`) built; breaks the calibration because the model's "hip" angle is the trunk–thigh angle with the spine lumped (67–180°): an A2 definition mismatch behind B1. Kleshnev follow-up and Nolte request drafted (#2, #19). | `research/crew/rung2_trunk_modules.py` | data/local/crew/logs/*s267.log |
| **Anatomical hip from open data; empirical stiffness tested** (2026-11-23, SOURCES §268–269, H47–H48). Telfer 2023 data cloned (MIT); `research/crew/telfer2023_kinematics.py` → `data/literature/telfer2023_hip_spine_split_rate32.json`; `rung2_trunk_modules --anatomical --passive`: extensors 0.91–0.99× on measured motion, wander 32/22°. Stiffness scan ×1–3 on B2, B2s and athletes: not generalisable. Nolte request sent (#19). | `research/crew/telfer2023_kinematics.py`, `rung2_trunk_modules.py` | data/local/literature/telfer2023_rowing_kinematics/, buckeridge2012/; logs *s268* |
| **Trunk module timing optimised** (2026-11-23, SOURCES §270, H49). `rung2_trunk_modules.py --optimise-timing`: extensors −100/−150 ms, flexors +100/+150 ms from the EMG (r² 0.84/0.79); forward wander 30/44°; gate fails; error localised to the trunk's inverse dynamics. | `research/crew/rung2_trunk_modules.py` | data/local/crew/logs/rung2_trunk_timing_s270.log |
| **Hip moment decomposed; passive lumbar moment** (2026-11-23, SOURCES §271, H50). `research/crew/trunk_hip_moment_terms.py`; `rung2_trunk_modules.py --passive-lumbar --lumbar-catch`: extensors 0.70–0.86, r² 0.73–0.86 at the measured EMG timing (75 ms); forward 34 / 18°. | `research/crew/trunk_hip_moment_terms.py`, `rung2_trunk_modules.py` | data/local/crew/trunk_hip_moment_terms.json; logs *s271* |
| **Trunk fair gate** (2026-11-23, SOURCES §272). `--clock reference`: exact feedforward 0.00°; muscle feedforward 22° (PD 0 ms), 34–56° (100 ms). | `research/crew/rung2_trunk_modules.py` | logs rung2_trunk_fairgate*_s272.log |
| **Hamstrings module** (2026-11-23, SOURCES §273). Vieira ST/BF digitised; `rung2_trunk_modules.py --hamstrings`: r² 0.81–0.85; fair gate 18° (0 ms), 38–48° (100 ms). | `research/crew/vieira2020_emg.py`, `rung2_trunk_modules.py` | data/literature/vieira2020_leg_emg.csv; logs *s273* |
| **Trunk excitation optimisation: gate passed** (2026-11-23, SOURCES §274, H51). `research/crew/trunk_excitation_optimisation.py`: r² 0.995–0.999; fair gate 0.6–2.1° (0 ms), 1.5–4.9° (100 ms); extensor EMG centroid matched, best r at +69–97 ms. | `research/crew/trunk_excitation_optimisation.py` | data/local/crew/trunk_excitation_optimisation.json |
| **Knee and elbow excitation optimisation** (2026-11-23, SOURCES §275, H52). `research/crew/limb_excitation_optimisation.py`: moments r² 0.87–0.99; elbow flexors 185–236 ms early vs EMG, knee early: the limbs' kinematics mistimed. | `research/crew/limb_excitation_optimisation.py` | data/local/crew/limb_excitation_optimisation.json |
| **Limbs on straight arms** (2026-11-23, SOURCES §276). `limb_excitation_optimisation.py` on the straight-arm (+stretch) demands: [CR06] triceps on EMG timing, flexors within 6 points; knee centroids match; catch spike remains (B3). | `research/crew/limb_excitation_optimisation.py` | data/local/crew/limb_excitation_optimisation_*straightarms*.json |
| **Concept2 blade areas** (2026-11-30, SOURCES §279). [BR24] blade 0.0815 m² (Concept2 Smoothie2) adopted, ladder 27/0/2; [CR06] at Concept2 Big Blade 0.0779: C1 14.0 %, all D pass (adoption pending the user). Kleshnev draft updated with Concept2's figures (unsent). | `research/crew/rung2_population.py` | data/local/validation/ladder_2026-11-30.log, c1_s279_*; logs rung2_s279_* |
| **C1 closed** (2026-11-30, SOURCES §280). [CR06] blade 0.0779 (Concept2 Big Blade) adopted by the user; XFAIL C1 removed; ladder 27/0/1; Kleshnev follow-up sent. | `research/crew/rung2_population.py`, `research/validation/ladder.py` | data/local/validation/ladder_2026-11-30_s280.log, c1_handle_force_s280.json |
| **[BR24] blade edge confirmed** (2026-12-05, SOURCES §281). Kleshnev: Smoothie2 Plain Edge -> 0.0822 m² (`OAR_OVERRIDES`); [CR06]'s blade type unrecallable (Big Blade stays assumed). Ladder 27/0/1, [BR24] D1 +2.8 %. King County buoy reply logged (DATA_REQUESTS 20a: PDT all year confirmed). | `research/crew/rung2_population.py` | data/local/validation/ladder_2026-12-05_s281.log |
| **Sourced scapular glide** (2026-12-05, SOURCES §282, H54). `hand_chain.ScapularTerm` from Price 2016 (acromion–T1–acromion angle) + Urbanczyk 2021 (recovery) on ANSUR II breadth, 0.051 m; footboard solved for the protracted catch (`onwater_body.catch_reach`). With the thoracic term: elbow flexor centroid 50 / 52 % (EMG 50; thoracic alone 27 / 35); flexor peak at the finish, triceps late, catch spike larger. Option, not default. | `coxswain/crew/hand_chain.py`, `research/crew/onwater_body.py`, `tests/unit/test_hand_chain_scapular.py` | data/local/crew/limb_excitation_optimisation_muscle_capacity_straightarms_*_rung2_footseat.json; logs muscle_s281_*, limb_s281_* |
| **R1 adopted: the validated rung-2 configuration on the research profile** (2026-12-05, user decision; SOURCES §283; STRUCTURAL_ISSUES S17). `ForwardCrew` (buried takeover, FV 4.53, dynamic L14 shaft, grip 0.14, release_after 0.5, κ 0.1, release slip 16.6, Patton, split, RBN 2023 + sculling recovery, butter6, own legs) as `PROFILES["research"/"learned"].forward_crew`; `PhysicsProfile.forward_options`; `rung2_population.py --research` / `research_configuration()`. Reproduces the ladder number for number (2416 and 4736 numbers, max diff 0); ladder 27 / 0 / 1, every row identical. Second stage open: stroke clock into the package for `simulator_for`. | `coxswain/crew/forward_crew.py`, `coxswain/physics.py`, `research/crew/rung2_population.py`, `tests/unit/test_forward_crew.py` | data/local/validation/ladder_2026-12-05_r1.log; data/local/crew/rung2_r1_*.log; pre-R1 copies `*_pre_r1.json` |
| **Girdle stiffness bracketed and swept** (2026-12-05, SOURCES §283, H55, H54 revised). Short-range stiffness (Cui 2008; Hu, Murray & Perreault 2011) bounds the retractors' yield at 4–11 mm; `hand_chain.GirdleTerm` ("girdle", "girdle@<m>"); sweep 0–30 mm: catch spike −4–7 % in the sourced range (−14–20 % at 30 mm), speed unchanged; elbow flexor timing not identifiable (flips early/finish under co-contraction). Request to Perreault drafted (not sent). | `coxswain/crew/hand_chain.py`, `research/crew/girdle_sweep.py`, `tests/unit/test_hand_chain_scapular.py` | data/local/crew/girdle_sweep.json; logs muscle_s283_*, limb_s283_* |
| **The triceps long head's early EMG is its shoulder role; B1's knee bracketed at its edge** (2026-12-05, SOURCES §284, H56). `research/crew/triceps_long_head.py` (demand timing against individual EMG envelopes, no strength needed); `muscle_capacity.py` now saves the shoulder series. Shoulder-extension demand vs the long head r 0.80 / 0.87 with the EMG ~150 ms ahead; elbow-extension demand r −0.36 / −0.38. Knee: Anderson's cosine is zero at 136.6° (all of the catch's "infeasible" knee); the clamp (0.67 at 103°) bracketed by Kukić 2022 (0.62 at 100°; included angles) and Garnier 2022 (≈ 0.78 at 110°); 110–145° unmeasured. Literature notes in data/local/literature (kukic2022_knee_angle_mvic, garnier2022_knee_hip_angle). | `research/crew/triceps_long_head.py`, `research/crew/muscle_capacity.py` | data/local/crew/triceps_long_head.json; logs muscle_s284_*, triceps_s284_* |
| **Releasing the clocks, stage A: the oar angle as rung 2's second coordinate; the reactive girdle settled** (2026-12-06, SOURCES §285, H55). `ArmClockSim` solves τ″ and φ″ together from three derivative evaluations (no new state); round trip exact on both athletes ([CR06] τ′ 0.996–1.002, φ within 0.022°; [BR24] 0.998–1.000, 0.008°). Short-range yield is force-independent (~11 mm): a reactive girdle cannot absorb the catch spike. Stage B (the elbow coupling the coordinates) designed; its passive extension limit to source. Perreault request sent. | `research/crew/rung2_arm.py` | data/local/crew/rung2_arm_stageA_*.json; logs rung2_arm_stageA_* |
| **The catch spike was the model's own; the generated drive passes the ladder; takeover at the blade's first touch** (2026-12-06, SOURCES §286, H03 revised, H55 closed, H56 weakened, H57, H58, S18). The straight-arm catch spike sat in the 40 ms before rung 2 released the clock (imposed placement) on a muscle check still on the rigid as-built oar (S17): `muscle_capacity.py --research-oar --fv --catch entry --tag`, `merge_athletes.py`; stretcher 2145 / 2503 → 852 / 1181 N. `ForwardCrew.takeover = "entry"` adopted (ladder 27 / 0 / 1 on it; `rung2_population.py --takeover buried` reproduces R1). The body-generated straight-arm drive through rung 2 (`--research --catch-posture straight-arms --hand-terms thoracic scapular`): every D criterion passes with no athlete kinematics (D5 0.034 / 0.014; D4 centre 0.49). One drive window (`drive_window.py`, 56 logged strokes checked; four [CR06] files had read the cycle as the drive): §276's [CR06] arm match withdrawn. | `research/crew/{muscle_capacity,rung2_population,rung2_trunk,drive_window,merge_athletes,limb_excitation_optimisation,triceps_long_head,sequencing_vs_emg,module_feedforward}.py`, `coxswain/crew/forward_crew.py`, `tests/unit/{test_drive_window,test_forward_crew}.py` | data/local/crew/logs/{muscle,limb,triceps,rung2}_s286_*; data/local/validation/ladder_2026-12-06_*.log |
| **R2 adopted: the body-generated stroke is the research forward crew; its catch impulse and recovery ringing traced** (2026-12-06, user: "we accept the new R2 improvements"; SOURCES §287, H58 adopted, H59, H60, S19). `ForwardCrew` gains `catch_posture`, `hand_terms`, `athlete_body = "model"`; R1's configuration kept as the cross-check (`ForwardCrew.own_body()`, `rung2_population.py --research --crew own-body`). Gate: the profile reproduces both number for number (`research/validation/same_numbers.py`, maximum difference 0). Ladder 27 / 0 / 1 (`run_ladder.sh`, `ladder_2026-12-06_r2.log`): D1 −0.5 / +3.0 % (+2.997, at the band's edge), D2 +4.6 / +0.6 pt, D5 0.034 / 0.014, D4 0.48 and 470 N. The catch impulse was the scapular term's straight-line interpolation (`generated_junctions.py`: rate jumps 4–9 deg/s): now one periodic shape-preserving curve (164 / 339 → 8 / −56 N), adopted with R2; `scapular_linear` reproduces §281–286. The recovery's ringing is the trunk clock's corner at the catch in 24 harmonics; `SegmentClock.taper` (`pitto2024_trunk_tapered`) removes it but fails D1 [BR24] by 0.03 %: an option, not the default, the user's call. Tests: `test_forward_crew.py`, `test_hand_chain_scapular.py`, `test_body_options.py`. B2s under R2 (user's question): unchanged as defined (it tests imposed hands); on the model under test the population's force curve is 9.7 pt from the sculling averages against 41.7 rigid (15.1 / 40.3 on the scullers' hand data), `research/validation/population_rung2.py`, H61; redefining the criterion is the user's decision. | `coxswain/crew/forward_crew.py`, `coxswain/crew/hand_chain.py`, `coxswain/crew/body_options.py`, `coxswain/crew/kinematics.py`, `research/crew/rung2_population.py`, `research/crew/generated_junctions.py`, `research/validation/run_ladder.sh`, `research/validation/same_numbers.py`, `research/validation/force_curve_vs_sculling.py`, `research/validation/population_rung2.py` | data/local/crew/rung2_population_r2_2026-12-06{,_half}.json; data/local/validation/ladder_2026-12-06_r2.log, ladder_2026-12-06_whatif_generated_{smoothscap,tapered}.log, population_rung2_generated_*.json |
| **[BR24]'s extra speed is the hull's side; the hull carries its oars** (2026-12-06, SOURCES §288, H62, H63; H60 now passes). `thrust_balance.py`: Kleshnev's blade efficiency and the mean thrust read from each athlete's measured torque, angle and boat speed, against the model's stroke. [BR24]: the model makes 4.5 % less thrust and its hull takes 10.3 % less drag per speed² than his thrust implies (own-body the same); its blade is 3 % *less* efficient than his: not the blade, not the stroke. [CR06]: thrust × 1.003, k × 1.011. The athletes' own k are 3.31 and 4.06 (ratio 1.227; the model's hull between their displacements 1.088): about 13 % of his drag unidentified (water temperature ±4 %, still air +15 %, lever ∓2.8 %, wind and hull unknown); nothing fitted; conditions to ask of the data's author. Sourced piece adopted under the adopt rule: every stated boat mass leaves the oars out, so `PhysicsProfile.oars_on_hull` (research, learned) puts them in `Boat.total_mass` (`Boat.carried_oar_mass`, read from the rig); shipped unchanged. Rung 2, the four population runs, C1 and the scorecard regenerated: **27 criteria, 0 fail, 1 expected fail**; D1 −1.0 / +2.5 % (was −0.5 / +3.0), D2 +3.4 / −0.5 pt, A3 [BR24] 0.10 pt (0.48). The trunk clock's taper now passes (27 / 0 / 1; the user's decision). Own-body cross-check: one failure, [BR24]'s half-step IVV 0.87 pt (open). `--oars off-hull` reproduces §287. Full suite on the §287 state: 2388 passed, 17 xfailed. | `coxswain/boats/boat.py`, `coxswain/physics.py`, `research/validation/thrust_balance.py`, `research/validation/scorecard_log.py`, `research/validation/run_ladder.sh`, `research/crew/rung2_population.py`, `tests/test_research_oars_on_hull.py` | data/local/validation/thrust_balance*.json, ladder_2026-12-06_s288{,_ownbody,_whatif_tapered}.log, ladder_2026-12-06_whatif_oarsonhull.log, scorecard_research_2026-12-06.log, c1_handle_force_s288.json, population_kinematics_*_s288.log; data/local/crew/rung2_population_s288_* |
| **[BR24]'s missing drag is his recording's, not a model term** (2026-12-06, SOURCES §289, H62). `drag_attribution.py`: the model's drag at each athlete's speed taken apart; every term's share is the same for both (viscous 84 / 83 %, wave 13 / 14 %, still air 15 / 14 %), so any model-wide factor that closes his +10.5 % puts [CR06]'s D1 at −5.3 to −6.2 % (fails). Recording causes that close it alone: 0.24 m/s current on GNSS / sensor 4.9 % low, 1.4 m/s head wind, 12 % more wetted area (18 kg boat); 0–5 °C water 4–6 points. Nothing fitted | research/validation/drag_attribution.py; docs | data/local/validation/drag_attribution.json |
| **Tapered trunk clock adopted; B2s on the model under test; [BR24]'s residual within uncertainty** (2026-12-06, the user's decisions; SOURCES §290, H60, H61, H62). Research/learned `body_clocks=("pitto2024_trunk_tapered",)`; `ladder.py` B2s reads `population_rung2.py --pop-drive rbn2023-scull` (flexible < rigid, unchanged rule), XFAIL emptied; inputs regenerated; **ladder 27 / 0 / 0** (D1 −0.9 / +2.5 %, B2s 17.4 vs 43.9). `drag_attribution.py` section C: plausible-condition budget −11.1 / +14.6 % on his k covers +10.5 % (calm-water case +9.5 %); conditions question withdrawn | coxswain/physics.py; research/validation/ladder.py, run_ladder.sh, drag_attribution.py; docs | data/local/validation/ladder_2026-12-06_s290.log, *_s290.*; crew/rung2_population_s290*.json |
| **Stage 3's timing gate on the ladder's own stroke; elbow passive moment sourced in the central range** (2026-12-07, SOURCES §293). Shoulder extension vs posterior deltoid within the 50–100 ms gate (77 / 83 ms); trunk extensors ~100 ms late; knee early; elbow on the prescribed draw. Stage B's design corrected (shoulder torque on φ). Kodek & Munih 2003 downloaded. `trunk_excitation_optimisation.py --demands`. | research/crew/trunk_excitation_optimisation.py; docs | data/local/crew/logs/{limb,trunk,triceps}_s293_ladder.log; literature/kodek_munih_passive_elbow/ |
| **Elbow passive moment past full extension sourced** (2026-12-07, SOURCES §294). DTIC still down; Chen 1986 OSU dissertation (Engin's lab, open via OhioLINK) Table 5.3 typed into `data/literature/chen1986_elbow_hyperextension.csv` (column means check against the printed mean). Mean 7 / 12 / 20 N·m at 10 / 15 / 20°; soft, not a stiff stop; valid 0–20°. | data/literature; docs | literature/chen1986_passive_resistive/ |
| **Lumbar passive at the hip: decision briefing** (2026-12-07, SOURCES §295; nothing changed, held for the user). `research/crew/trunk_series_lumbar.py` on the ladder stroke: lumped vs series ±0.1 hip activation; the credit carries the trunk timing; module mixes erector-spinae EMG with hip strength. | research/crew/trunk_series_lumbar.py; docs | crew/trunk_series_lumbar.json |
| **Docs overhaul, step 1: map, model reference, pilot chapter** (2026-12-07; user: "big picture overhaul ... meta structure"). `docs/README.md` (five layers, reading paths); `docs/model/` (one chapter per subsystem, rewritten not appended; conventions); chapter 4 muscles written with equations, parameter tables, 3 figures, results, open questions, history into SOURCES; `research/docs/model_figures.py` draws every figure. Chapters 0–3, 5, 6, the SOURCES topic index and STATUS rewrite next. | docs/README.md; docs/model/; docs/figures/; research/docs/model_figures.py | — |
| **Docs overhaul, step 2: validation chapter; trunk serial-or-hybrid answered** (2026-12-07; SOURCES §296). `docs/model/05_validation.md` (layers, model under test, rules, all 27 criteria with values, band-use and history figures, untested areas); chapter 4 §4.8.1 (serial skeleton, loaded pelvis, hybrid muscles; the self-consistent form); DATA_REQUESTS #13 duplicate item 4 merged, item 5 (lumbar strength, L5/S1) added. | docs/model/05_validation.md; docs/model/04_muscles.md; research/docs/model_figures.py; docs | — |
| **Docs overhaul, step 3: STATUS rewritten; SOURCES topic index** (2026-12-07). STATUS replaced (last full review 10-25, cells grown by appending; old priorities 3.1–3.3 resolved): at-a-glance, model vs athletes, open problems as a table, waiting on others, decisions with the user. `research/docs/sources_index.py` → `docs/SOURCES_INDEX.md` (291 sections in 12 topics, corrections between sections; fails if a section is unassigned); SOURCES gains a how-to-read note. | docs/STATUS.md; docs/SOURCES_INDEX.md; research/docs/sources_index.py | — |
| **Docs overhaul, step 4: oar and blade chapter** (2026-12-07). `docs/model/02_oar_and_blade.md`: the oar balance with reflected inertia, blade kinematics, the cross-flow normal law (Helmbold slope, C_Dc 2.2, no tangential), wetting and Patton added mass (κ 0.1), release, the dynamic flexible shaft (EI 2099, hinge stiffness, damping), a parameter table with sources and classes, validation and history; figure of the force coefficients and lift slope. | docs/model/02_oar_and_blade.md; research/docs/model_figures.py | — |
| **Docs overhaul, step 5: body and stroke chapter** (2026-12-07). `docs/model/03_body_and_stroke.md`: the rungs, segments and segment clocks with the Lanczos taper (σ_k = sinc(k/(N+1))), the held-arm catch and reach terms, rung 2's virtual-work equation for the clock, the muscles' Q (population, power-scaled, force–velocity), takeover at first touch, handover at the release, parameters with registers, the own-body cross-check; figures of the generated stroke and the trunk-clock taper. | docs/model/03_body_and_stroke.md; research/docs/model_figures.py | — |
| **Docs overhaul, step 6: hull and water chapter** (2026-12-07). `docs/model/01_hull_and_water.md`: Formaggia's equations generalised to 6-DOF (the mass matrix with A = Σm S(r), B = Σm S(r)S(r)); hydrostatics from the mesh; resistance by term (shape 0.01, ITTC-57 with form factor 1.0, Michell and Sretenskii's finite-depth integral, equations as printed); added mass and the Munk moment (κ 0.50, why); radiation damping and Ikeda/Kato roll (summarising DAMPING, which stays as the derivation); air ([K13] split, relative wind, only the excess over still air charged) and the still-air audit restated precisely (the research hull charges no still air: ~10 N of 68 N at 4.5 m/s); Whicker & Fehlner fins; oars on the hull; parameter table, open questions, history into SOURCES. New figure `hull_resistance_breakdown.png` (`model_figures.py --only hull`, `resistance_breakdown()` on the simulator's own `hull_resistance`): at 4.5 m/s viscous 83 %, wave 14 %, shape 2 %; Sretenskii's wave term +41 % at 2 m and +11 % at 3 m just below √(gh). Found: the hull's cross-flow coefficients (0.60 / 0.80) have no traced source (open question; sideslip and heave only). README, model README and SOURCES_INDEX (Steering → ch. 1 §1.8) updated. STATUS §6: fast lane 2240 passed, 185 deselected, 0 failed | Done |
| **Docs overhaul, step 7: overview chapter** (2026-12-07). `docs/model/00_overview.md`: what the model is and is for; the coupled system with a new diagram (`overview_coupled_system.png`, `model_figures.py --only overview`: subsystems, the loads and kinematics passed each step, the chapter for each; the muscle layer shown as a diagnostic that feeds nothing back); the couplings in one pass of the loop; the state vector by block (hull 12, oar angles and rates, shaft bend, the rung-2 clock) and the integrator (RK4, 80 samples on the faster of stroke and heave); frames and signs (the oar angle positive to bow, checked against `OarAngleSweep`); the three profiles side by side; notation used throughout; the parameter classes mapped onto PROVENANCE's D/L/M/F; a reading-order table. Chapter 1's parameter classes corrected (Munk 0.50 is fitted, per CALIBRATION_REGISTER). Model chapters 0–5 now written; 6 planned | Done |
| **Docs overhaul, step 8: water, weather and courses chapter** (2026-12-07). `docs/model/06_water_weather_courses.md`: the three fields (depth, current as a relative velocity, course); the CRAB / MIT survey, the alpha-shape water body and near-bank limits; what depth does and the depth-cost artefact (the factor on the whole resistance, rejected by GPS; cards on the research boat); continuity current U = Q/A with the h^(2/3) lateral shape and its exact normalisation (checked against `ContinuityFlow`); wind at the boat's height (log profile, 0.74 at 0.6 m), Raupach roughness and Elliott's internal layer with the §115 fixes; JONSWAP chop; bridges (sources and classes, the HOCR arch rules as coded, clearance not checked); the racing-line OCP equations (`line_ocp.py`); the stochastic problem's scenario distributions and objective; parameters, open questions, history. New figure `courses_charles_reach.png` (`--only courses`): spine depth (median 3.3 m), the depth Froude number of a single at 4.5 m/s (0.7–1.0 through the racing reach) and an eight at 5.5 m/s (crossing 1), and the continuity current at October median / October max / March median discharge (1–3, 10–30 cm/s). All seven model chapters now written | Done |
| **Docs overhaul, step 9: PHYSICS_PROGRAMME rewritten** (2026-12-07). 1,710 lines that had grown by appending (phase 2–3 logs, the phase 4.3 progress log §167–288, a September blocked table) → 142: why (both founding defects now fixed in research, with where), the split, the phase table with every phase's current state (3 done by the cross-flow law; 4.3 passed, ladder 27/0/0; 4.4 the muscle layer; 4.5 releasing the clocks; R1.2; tier 3 the user's call; P deferred), next in order, a current blocked table, the squad-data rule, the decisions table (23 kept, 7 added for 12-05 to 12-07: R1, R2, taper, oars on hull, [BR24]'s drag closed, the ladder state-change rule, the self-consistent trunk), open questions. The old file is kept verbatim in `docs/archive/PHYSICS_PROGRAMME_2026-09-12_to_2026-12-06.md` (new `docs/archive/`, in the docs map) | Done |
| **Docs overhaul, step 10: VALIDATION_LADDER and DATA_REQUESTS restructured** (2026-12-07). VALIDATION_LADDER: "The model under test" (three stacked "Since…" paragraphs over a November description) rewritten as one current configuration table (stroke, population, muscles' force, trunk clock, catch, finish, recovery, blade, oar, hull, each with since-when), the cross-check, the command and standing inputs, the adopted state; the history's 33 entries put in date order (5 had been appended out of order). DATA_REQUESTS: a how-this-file-is-organised note; the glance table (dated 11-23) rebuilt by state (waiting / answered or closed / sent 09-19 with no reply / not sent) with rows added for #13, #13.3 (Perreault), #14, #15 and #20 (fog); "Why this data" (still on the 56 % IVV problem of September) rewritten as what would move the model now. **Found and fixed:** the Day et al. request was still shown as drafted though sent 2026-12-07 (checked in Gmail's sent folder); it collided with #20 (the fog request, 12-03) and is renumbered #21, with its own section, references updated in STATUS, chapter 1, HYPOTHESIS_REGISTER, MODELLING_ASSUMPTIONS and OPEN_ITEMS_REVIEW (SOURCES §291 and earlier TRACKING rows keep "#20", noted); the paper is in Proc. IMechE **Part M** (Crossref), not Part P as cited | Done |
| **Docs overhaul, step 11: the coxing reference and the neuromuscular review** (2026-12-07). coxswain_performance.md (1,383 lines, a running log since 2026-09-21) rewritten as a structured reference (~330 lines): opening box; §1 the question with the coupled-process equation and the forecast-based response; §2 literature (Nugent, Gabana, Zach & Furman, sample sizes, gaps); §3 where a response can be measured (the speed identity, power against races, every route tested with its verdict, the corpus); §4 findings with status (the first paper's catch effect withdrawn; content nulls; what the boat answers; a push's build-up as the boat's inertia; what makes a coxswain call); §5 methods that held; §6–8 tools, data asks, open questions; §9 history. Two figures (`model_figures.py --only coxing`: power by races, push build-up). The old log archived verbatim in docs/archive/ with one personal name redacted. NEUROMUSCULAR_CONTROL_REVIEW: status box; §11.1 how the predictions fared (§208, §215, §274–276, §293; catch spike §285–286; trunk joint §295–296); §12 as-built table. docs/README rows updated. | Done |
| **Open copies for the missing inputs: Day et al.'s tank, L5/S1, lumbar and shoulder strength** (2026-12-08). SOURCES §297. Day, Campbell, Clelland & Cichowicz 2011 (Proc. IMechE M; open copy downloaded by the user): `research/hull/day2011_tank_audit.py` digitises Fig. 11 (`data/literature/day2011_single_scull_ct.csv`); the research hull's water drag is within 3 % at 3.3–4.0 m/s (viscous matches 1+k 1.012), the thin-ship wave term is high below 3 m/s, so still air is genuinely missing (4–5 % of speed; the user's decision); H64 closed as contained (+3 % is vs steady at the mean speed; sinusoid +1.8 % against a quasi-steady +2.1 %). Bober 2002 digitised (`research/crew/digitise_bober2002.py`: Fig. 2 normalised, Fig. 1 measured means/SDs; printed hip quartic garbled). `muscle_capacity.py`: shoulder flexion angle (`shoulder_flexion`, trunk-fixed anterior), `ShoulderExtension` (Bober x2 arms, weight x height, women 0.63 from Frey-Law, elbow speed shape; assumed), `--beyond-tested bober` (knee-flexed hip fall-off past 74.5°), `HipMoment.about` + `l5s1` (Dumas offset in a pelvis oriented by the anatomical hip) -> `lumbar_ext`; `trunk_series_lumbar.py` reads it against Graves 1990. Ladder stroke: shoulder 2.19 / 1.76, lumbar (net) 1.74 / 1.54, hip 0.95 / 1.33 held and 1.15 / 1.61 Bober, knee 0.16 / 0.26; M_L = M − 13–16 N·m (not §295's 69 / 107). Searched again: knee 110–145° and B5, nothing new. Docs: ch. 1 §1.7/§1.10, ch. 4 §4.2/§4.5/§4.8, DATA_REQUESTS (#21 closed, #13), HYPOTHESIS_REGISTER H64, MODELLING_ASSUMPTIONS, MULTI_CLOCK_BODY_PLAN B1/B3/B5, STATUS, PHYSICS_PROGRAMME, OPEN_ITEMS_REVIEW. |
| **Still air on the ladder; rowers' strength norms; the knee against measured rowing moments** | `PhysicsProfile.still_air` (off everywhere) + `rung2_population.py --still-air`; the oars' air lump charged symmetric for still air (`AeroModel.loads(symmetric=True)`, tests). Ladder what-if 27 / 2 / 0: [CR06] D1 −5.6 %, D5 0.054 fail; [BR24] −2.6 %. Rowers' trunk extension 1.40 × controls (abstract); no rower shoulder norms; A6 class added (its knee comparison, H65, withdrawn in §299) | 2026-12-08 | SOURCES §298 |
| **H65 withdrawn: the knee on a fixed stretcher** | §298's knee comparison used values the record had rejected (§225's geometric bound; Halliday is the [HKY02] group) and read the recovery. `muscle_capacity.py --frame ergometer` (the ladder stroke, hull accelerations removed) gives [HKY02]'s catch extensor and peak-force flexor (+125 / +217, −135 / −164 N·m); on the water the catch force is 0.17–0.22 of the fixed stretcher's | 2026-12-08 | SOURCES §299 |
| **The oars' own air load sized; [K13] traced to Filter's wind tunnel** | `research/aero/oar_air_estimate.py` on [BR24]'s stroke: shaft elements (Kuyt 2016) and the blade's normal force at its centre (Ortiz 2015), Gravenhorst 2015's feathering timing: 2.7 N against the lump's 5.3 N, 83 % in the recovery; [K13] = Kleshnev RBN 2009/12 reporting Filter's static tunnel (single −17.4 / +7.5 % at 5 m/s); H66; a per-oar model planned before still air | 2026-12-08 | SOURCES §300 |
| **Each oar's air load in strips, with BEMT validated on known rotor cases** | `coxswain/hydro/oar_air.py` (`PhysicsProfile.oar_air`, off everywhere): shaft blade elements with Glauert's momentum inflow; the blade a flat plate swinging about the pin in 9 strips, Ortiz et al. above 25°, Torres & Mueller's potential-plus-vortex-lift law and measured C_D0 below (the feathered blade a lifting plate); centre of pressure from the strips (+15 mm mid-recovery, Ro 10.3); Sabatini & Genovese's feather timing, Kleshnev's height. `coxswain/hydro/bemt.py`: `momentum_inflow`, `rotor_hover`; tests to round-off on the closed forms (hover, climb, actuator disc, Glauert's forward flight = elliptic wing, Leishman 3.59/3.61) and within 6 % on Knight & Hefner's rotors (`tests/unit/test_bemt.py`, `test_oar_air.py`). [BR24]: 3.06 N, 0.57 of the lump, 85 % on the recovery. Ladder with still air + strips: 27 / 2 / 0 ([CR06] D1 −5.2 %). Filter's table: 13 % is a class average (H67). Not adopted | 2026-12-09 | SOURCES §301–302 |
| **The air-drag literature: early squaring against Kleshnev's chart; Mueller & Torres; the classes** | `research/aero/squaring_loss_check.py` on [BR24]'s stroke: squaring the whole recovery costs 1.06 % of speed (Kleshnev RBN 2009/12's chart 3.8 %, an eight's, Southampton calculation): the model gives 0.27–0.44 of it, about half explained by the class. Mueller & Torres's report (user-supplied) confirms C_D0 ≈ 0.02 and puts the 25° join 20–25 % above Ortiz et al. Kleshnev's regatta spreads by class argue against H67. Rung 2 with oar air and no still air: identical to §291 | 2026-12-09 | SOURCES §303 |
| **The blade past stall from measured data; the recovery from the blade's height; early squaring on an eight; the oar-in-air verification figure** | `coxswain/hydro/oar_air.py`: past Torres & Mueller's α_m the plate follows their report's measurements through stall (`MUELLER_TORRES_STALL`, digitised to `data/literature/mueller_torres_rect_re1e5.csv`), handed to Ortiz et al. within 10°; Ortiz from 25° kept as the bracket (`stall="ortiz"`, under 4 % on the load). The oar-air studies took the recovery from a handle-force threshold, which ended it 12.5° before the catch: now from each blade's vertical angle (`oar_air_strips.oar_clocks`); [BR24] 2.55 N, 0.47 of the lump. `research/aero/squaring_loss_check.py` on an approximate eight: squaring throughout costs 2.2 %, 0.58 of Kleshnev's chart, 0.4 of his per-10° figure, his ×2 headwind factor reproduced. `docs/figures/oar_air_verification.png` (plate C_N vs both laboratories and the law, BEMT vs measured rotors, squaring vs Kleshnev). Kleshnev email drafted, not sent | 2026-12-09 | SOURCES §304 |
| **The plate past stall settled; every Mueller & Torres marker found by detection (`markertrace`); the digitisation verified on the sources' pixels** | Ortiz et al.'s Fig. 4c re-extracted from the PDF's vector graphics (the low-AR plates do stall; `ortiz2015_fig4c_cn.csv`); Winter (1936) added as the third laboratory (read by eye, validation only: its series are set by line style); Mueller & Torres's Fig. A.41/A.42 re-digitised by template matching and series tracing on the native scan (`research/aero/mueller_torres_markers.py` on the new reusable `markertrace` package, synthetic V&V tests; 141 paired points, AR 0.5-1.25; AR 1.5-2 not separable and dropped); `plate_cn` fades to the Ortiz join above AR 1.25 (complete at 1.66; at AR 2 Ortiz and Winter agree within 12 %); source-pixel overlays in data/local/aero/overlay; [BR24] 2.51 N, eight squared throughout 33.0 N (2.15 %) | 2026-12-11 | SOURCES §305 |
| **Still air from its parts: a single is not 2–3 × the class share; no sourced still air lets [CR06] pass** | `research/aero/rower_body_air.py`: a rower's body between an upright cyclist's measured 0.193 m² (Blocken et al. 2013) and Hoerner's seated man 0.57 m² (via Coppel 2010 eq. 5.3), in-line sheltering 0.73 (Blocken et al.), the hull's share, the oars in strips: a single 8.4–15.4 % of its water drag, an eight 12.7 % (Filter's measured 13 %); H67 not supported; the ladder what-if's 9.3 % lies inside the range, so [CR06] D1 fails at every sourced value (≈ −4.8 % at the lower bound) — the still-air decision is the user's, no input pending | 2026-12-11 | SOURCES §306 |
| **Filter's wind table is halved in practice; the user's new papers filed** | Binnie et al. (2023): Rowing Australia scales Filter's wind corrections to 50 % from its own trialling, a third line against H67 (a single ≈ 16 %, the top of §306's range); Holt et al. (2022) headwind coefficient wanted (paywalled); eight downloaded papers filed and triaged (Formaggia IJNMF copy, Cabrera & Ruina oar efficiency, Jones et al. erg-to-water single model, Baudouin & Hawkins, Mpimis & Gikas, Jensen et al., Jaggi, an eights essay); Formaggia update and Bennema thesis request drafted | 2026-12-11 | SOURCES §307 |
| **Kleshnev's squaring figures traced** | His reply (2026-12-11): RBN 2006/04 rests on Findlay's figures, probably private (Findlay & Turnock 2010, attached, models the athletes' air drag from Hoerner but not the oars'); RBN 2009/12 refers to Filter's lecture, whose .doc copy holds no squaring calculation. Filter's shares cap squaring throughout at 2.0 % speed; the model's eight 2.20 %, the chart 3.8 %. Findlay's EngD thesis still wanted | 2026-12-11 | SOURCES §308 |
| **The trunk as two joints in series (hip and L5/S1)** | Each joint's own moment met by its own muscles on the ladder's stroke (`trunk_two_joint.py`): gluteus maximus at the hip (best r 0.85–0.92) and erector spinae at L5/S1 (0.63–0.84) follow their EMG, both 150–180 ms late, so the lag is not lumping. L5/S1 is met only with rowers' 1.40 × strength and Dolan's passive moment. The abdominals' drive EMG is co-contraction. The seat's lever on the pelvis moves timing ≤ 7 ms. Lumbar flexion ratio from Bernardelli et al. 2017; tuberosities from Brodeur et al. 1995 | 2026-12-11 | SOURCES §309 |
| **The ladder's adopted state recorded; any change reported** (2026-12-07, VALIDATION_LADDER rule 5, S21; user: "make sure if something changes it gets noted correctly"). `ladder_baseline.json` (+ `_ownbody`) by criterion, 27 / 0 / 0; every run prints STATE CHANGED for any difference; `--record-baseline` after the write-up; a new expected failure needs the user's sign-off. Request to Day et al. for the towed single's steady resistance sent (DATA_REQUESTS #20). | research/validation/ladder.py, run_ladder.sh, ladder_baseline*.json; tests/unit/test_ladder_baseline.py; docs | data/local/outreach/gmail_threads.json |
| **Muscle check on the ladder's own stroke, the hip read as §268 defined it** (2026-12-07, SOURCES §292, S17). `muscle_capacity.py --ladder` runs rung2_population on research_configuration(); hip strength on the anatomical angle (one function, `rung2_trunk_modules.anatomical_hip`, shared with the trunk modules) with Silder's passive hip, held beyond the tested angles (B1). [CR06] feasible in every group (hip 0.95); [BR24]'s hip 1.33x his group's mean strength for 19 % of the drive (strength at catch angles, DATA_REQUESTS #13). | research/crew/muscle_capacity.py, rung2_trunk_modules.py; tests/unit/test_hip_angle_one_definition.py; docs | data/local/validation/logs/muscle_ladder_s292_*.log; crew/muscle_capacity_ladder_footseat{,_lumped,_cosine}.json |
| **Rung 2's recovery handed over at the release, located in its step; still-air audit needs one paper** (2026-12-07, SOURCES §291, S20, H64, DATA_REQUESTS #20). The clock ran one step free after the blade was out (flag set after a step, read inside the next): fixed in `rung2_clock` (one path, `_handover_at_release`, also used by `rung2_arm`) and the release interpolated within its step by the blades' normal velocity; `--handover-lag` reproduces §290. Own-body cross-check A3 [BR24] 0.87 → 0.01 pt; **both ladders 27 / 0 / 0**, D1 −0.9 / +2.4 %. Still-air audit: no accessible absolute towing resistance of a single; the Day et al. 2011 Proc. IMechE paper decides it and H64 (unsteady +3 %, basis unknown) | research/crew/rung2_clock.py, rung2_arm.py, rung2_population.py; tests/unit/test_rung2_handover.py; docs | data/local/validation/ladder_2026-12-07_s291{,_ownbody}.log; crew/rung2_population_s291*.json |
| **The leg module found; the whole body loads too early** (2026-11-20, SOURCES §255). `research/crew/vieira2020_emg.py` → `data/literature/vieira2020_leg_emg.csv` (Vieira et al. 2020, CC BY, indoor rower); `excitation.vieira2020_leg_extensors`, `Modules.sources`, `legs=` flag; knee added to `sequencing_vs_emg.py` / `module_feedforward.py`; straight-arm + stretch capacity run. Legs / trunk / arms early by ~105–160 / 125–180 / 260–330 ms. B2 resolved (ergometer flag). | `coxswain/crew/excitation.py`, `research/crew/{vieira2020_emg,sequencing_vs_emg,module_feedforward}.py`, tests | data/literature/vieira2020_leg_emg.csv; data/local/literature/vieira2020_leg_emg/; validation/*_s255.log |
| **Step 4's arm gate** (2026-11-20, SOURCES §254). `research/crew/module_feedforward.py` (needed vs EMG-driven activation, lag and correlation); `sequencing_vs_emg.py` drive end robust to a catch spike; straight-arm capacity run. Arms ~0.22 s early (bent-elbow body); the rigid straight-arm body spikes at the catch (A1). Next: the elbow held by muscle stiffness. | `research/crew/{module_feedforward,sequencing_vs_emg}.py` | data/local/crew/muscle_capacity_rung2_straightarms_s254.json; validation/module_feedforward_s254.log |
| **The multi-clock body resumed: EMG modules, phase oscillator, sequencing measured** (2026-11-19, SOURCES §253). `research/crew/pitto2024_emg.py` → `data/literature/pitto2024_emg.csv` (13 muscles, on water); `coxswain/crew/excitation.py` (`Modules.pitto2024`, `PhaseOscillator`), `tests/unit/test_excitation.py`; `research/crew/sequencing_vs_emg.py`; docs/MULTI_CLOCK_BODY_PLAN.md (blockers B1–B6, placeholders). Today's body: trunk ~150–200 ms and arms ~300–350 ms too early. | `coxswain/crew/excitation.py`, `research/crew/{pitto2024_emg,sequencing_vs_emg}.py`, docs/MULTI_CLOCK_BODY_PLAN.md | data/literature/pitto2024_emg.csv; data/local/crew/muscle_capacity_rung2_s253.json; validation/sequencing_vs_emg_s253.log |
| **Methodology: research default, hypothesis register, assumption classes** (2026-11-19, SOURCES §252). docs/HYPOTHESIS_REGISTER.md, docs/MODELLING_ASSUMPTIONS.md (new). Defaults: `GRIP_DAMPING_DONG2007` 0.14 (`BendDynamics`), `rung2_population.RELEASE_SLIP` 16.6; `bending_handle_force` / `flex_gap_diagnosis` take rung 2's default; `population_kinematics` / `open_loop_shaft --release-slip`. Ladder 27 / 0 / 2. Profile gap (R1) for the user. | `coxswain/crew/oar_bending.py`, `research/crew/rung2_population.py`, `research/blade/{bending_handle_force,flex_gap_diagnosis}.py`, `research/validation/{population_kinematics,open_loop_shaft}.py`, tests | data/local/validation/ladder_2026-11-19*.log |
| **Post-release ringing: a sourced grip** (2026-11-19, SOURCES §250). `research/blade/grip_damping.py` (oar + Dong et al. 2007 4-DOF hand: ζ 0.14–0.28 vs 0.034); `BendDynamics.grip_damping_ratio` / `ratio(wet)`, `DynamicOarSimulator._bend_constants(slot, wet)`; `rung2_population --grip-damping`, `early_drive_candidates --grip-damping`; test. Option only; cosmetic. | `coxswain/crew/oar_bending.py`, `coxswain/sim/dynamic_oar.py`, `research/blade/grip_damping.py`, `tests/unit/test_bend_dynamics.py` | data/local/validation/grip_damping.log; literature/dong2007_hand_arm/ |
| **B2 against both references; Sensors 2023 request sent** (2026-11-19, SOURCES §249). `ladder.py rung_b2s` + `--population-scull`; B2s in `XFAIL` as the user's follow-up item. Ladder 27 / 0 fail / 2 expected fail. DATA_REQUESTS #17 sent; outreach record added. | `research/validation/ladder.py` | data/local/validation/ladder_2026-11-19.log; outreach/gmail_threads.json |
| **The ladder under the sensor hypothesis; a script bug** (2026-11-19, SOURCES §248). `rung2_population --sensor-capture`, `population_kinematics --ei-scale`, `open_loop_shaft --ei-scale` (what-ifs write their own files); what-if ladder at f 0.33: IVV better, two shape criteria fail. `bending_handle_force --ei-scale` now reaches the dynamic shaft (S1 (5)). | `research/crew/rung2_population.py`, `research/validation/{population_kinematics,open_loop_shaft}.py`, `research/blade/bending_handle_force.py` | data/local/validation/ladder_whatif_cap0.33.log; crew/logs/rung2_benddyn_s248_cap0.33*.log |
| **Wetting through the catch checked** (2026-11-19, SOURCES §247). `research/validation/wetting_check.py`: model wets 0.20 at 10 % of the drive vs the population's 0.44 (entry 3 % later), identical from 20 %: a minor early contributor. All §244 candidates now tested. | `research/validation/wetting_check.py` | data/local/validation/wetting_check.log |
| **The sensor hypothesis quantified** (2026-11-19, SOURCES §246). `research/blade/sensor_bend_capture.py`: fraction of the bend captured by a sensor reading the shaft at d from the pin, three EI profiles: f 0.33–0.5 needs d 0.18–0.33 m; a gate sensor 3–10 %. | `research/blade/sensor_bend_capture.py` | data/local/validation/sensor_bend_capture.log |
| **The flexible shaft's slow early loading investigated** (2026-11-19, SOURCES §245). `early_drive_candidates.py` (κ, lift slope, EI, rigid on the population), `catch_angle_check.py` (arc rotated to the catch), `open_loop_shaft.py --ei-scales`; Concept2's published scull deflections; [L14] Table 12. None sourced closes it; double-counted compliance (angle sensor on the shaft) is the leading hypothesis, asked. Grip impedance sources recorded, deferred. Mpimis 2023 Fig. 10 saved; DATA_REQUESTS #17 draft has its recipient. | `research/validation/{early_drive_candidates,catch_angle_check,open_loop_shaft}.py` | data/local/validation/early_drive_candidates*.log/jsonl, catch_angle_check.log, open_loop_stiffness.log; literature/mpimis2023_sensors/ |
| **B2 tested and kept pass/fail** (2026-11-19, SOURCES §244). `research/validation/b2_wellposed.py`: F(mean hands) vs mean of peak-normalised forces over an ensemble of hand motions, both shafts, against the sculling averages: gap 1.0 / 3.9 points vs 9.1 between shafts. §240 item 3 withdrawn (banner). Proposal: B2 on the sculling reference (flexible would fail), awaiting sign-off. | `research/validation/b2_wellposed.py` | data/local/validation/b2_wellposed.log |
| **Reply to the data's author sent; rung 2's timing drift explained** (2026-11-19, SOURCES §243). `research/validation/rung2_timing.py` (rung 2's clock and drive progress against rung 1 and the measured oar, read up to the hand-over). Drift = C1's force-level mismatch through the free clock. Email sent on the user's approval (DATA_REQUESTS #2). | `research/validation/rung2_timing.py` | data/local/validation/rung2_timing_s243.log; outreach/gmail_threads.json |
| **[BR24]'s dip traced to the catch approach; sculling recovery option** (2026-11-19, SOURCES §242). `recovery_momentum.py`: catch-approach impulse vs accelerometer, window-end sensitivity, by segment group, `cr06` / `sculling` switches. `handle_recovery_compare.py` (either athlete). `rbn2023.sculling_recovery`, `drive_sweep(recovery=)`, `handle_rung1.RBN_RECOVERY`, `rung2_population --pop-recovery` (option, not adopted). | `research/validation/{recovery_momentum,handle_recovery_compare,rbn2023}.py`, `research/crew/{handle_rung1,rung2_population}.py` | data/local/validation/recovery_momentum_*_s242.log, handle_recovery_compare_*.log; crew/logs/rung2_benddyn_s242_recsculling*.log |
| **C1 an expected failure; [CR06]'s swing localised** (2026-11-18, SOURCES §241). `ladder.py` `XFAIL` (XFAIL / XPASS reporting; counts in ladder.json); C1 entry with its resolving data. `speed_trace_compare.py` best-lag overlay and residual by phase; `recovery_momentum.py cr06` (her digitised boat speed) and crew centre-of-mass travel. Kleshnev reply draft revised (original 2006 recordings, oar specs). Ladder: 0 fail, 1 expected fail. | `research/validation/{ladder,speed_trace_compare,recovery_momentum}.py` | data/local/validation/ladder_2026-11-18.log, speed_trace_s241.log, recovery_momentum_cr06.log |
| **Code or physics; two own-body input errors; ladder 25 / 26** (2026-11-17, SOURCES §240). `shaft_coupling_check.py` (closed loop vs open loop on the same motion: 1–3 N), `lag_decomposition.py` (hands vs hull swap: hands decide), `open_loop_shaft.kinematic` (refactor), `own_body_ripple.py`, `recovery_momentum.py --fine`; `research/crew/kinematic_filter.py` (6 Hz zero-lag Butterworth), `CHANNEL_SMOOTHING = "butter6"` default; `measured_body.LEG_TRAVEL = "measured"` via `k05_body.scaled_legs` (S16). [BR24] IVV 50.4 % (49.1), speed +2.97 %. C1 fails (18.2 %). B2-as-diagnostic awaiting the user. | `research/validation/{shaft_coupling_check,lag_decomposition,own_body_ripple,recovery_momentum,open_loop_shaft}.py`, `research/crew/{kinematic_filter,k05_body,rung2_population}.py`, `research/biorow/measured_body.py`, `research/cr06/self_consistent_body_cr06.py` | data/local/validation/ladder_2026-11-17.log, shaft_coupling_check_scull.log, lag_decomposition_scull.log, own_body_ripple_br24*.log; crew/logs/rung2_benddyn_s240*.log |
| **The data author's sculling averages; like for like the rigid oar fits** (2026-11-17, SOURCES §239). `research/validation/sculling_averages.py` (spreadsheet → `sculling_averages.csv`; `reference(rate, phase)`); `population_kinematics.py` also scores against it. Confirms the Fig. 2 reading to 1 point. Scullers' hands + sculling force at 32: rigid 12.4 pt rms (peak 39 %), flexible 21.3 (57 %); all-boat hands the reverse. B2 / default unchanged (user's call). §238 item 4 (oar inertia) corrected. Reply to the author drafted, unsent. | `research/validation/{sculling_averages,population_kinematics}.py` | data/local/literature/biorow_sculling_averages/; validation/population_kinematics_*_s239.log |
| **The catch: bend reset bug, Fig. 2 scullers, no-slip bound; ladder 24 / 26** (2026-11-14, SOURCES §238). Bug: `DynamicOarSimulator._catch` zeroed the dynamic shaft's bend at every catch; fixed (STRUCTURAL_ISSUES S15; B2 9.5 points). `extract_rbn2023.py::fig2` → `rbn2023_fig2.csv`; `rbn2023.py` (`fig2`, `scull_cycle`, `scull_sweep`); population option `rbn2023-scull` in `k05_body`, `handle_rung1.boat_for`, `rung2_population` (`--pop-drive`), not adopted. `open_loop_shaft.py --bound` (`predict(shaft="locked", ei_scale=, shift=, inertia_value=)`): [BR24]'s first 10–20 % of the drive exceeds a non-slipping blade on the assumed shaft (73 vs 127 N); [CR06] inside hers. ([BR24]'s in-air handle force was first read as oar inertia 2.1–2.3 kg m²; withdrawn §239.) Fails unchanged: C1 18.1 %, D1 [BR24] +3.1 %. | `coxswain/sim/dynamic_oar.py`, `tests/unit/test_bend_dynamics.py`, `research/validation/{extract_rbn2023,rbn2023,open_loop_shaft,population_kinematics,population_force_shape}.py`, `research/crew/{k05_body,handle_rung1,rung2_population}.py`, `research/blade/bending_handle_force.py` | data/local/validation/ladder_2026-11-14.log, open_loop_bound.log, population_kinematics_medium_*_s238.log; crew/logs/rung2_benddyn_s238*.log |
| **RBN 2023/12 as numbers; population re-sourced; ladder 24 / 26** (2026-11-13, SOURCES §237). The newsletter's Fig. 1 is against drive *time* (§234–236 compared on length: corrected, three claims withdrawn). `research/validation/extract_rbn2023.py` reads the vector figure (11 points per curve; `rbn2023_fig1.csv` in data/local); `rbn2023.py` (reader, `drive_sweep`); `population_kinematics.py` (hands, seat, force by time; slip decomposition); `open_loop_shaft.py` (blade + shaft on measured motion); `force_vs_drive_length.py` and `population_force_shape.py` rewritten on the right axis. `k05_body.body_field(drive="rbn2023")`, `handle_rung1.boat_for(drive_law="rbn2023")`, `rung2_population.population_sim`, `POP_DRIVE` (default rbn2023), `--pop-drive`. Flexible shaft reproduces the population's force curve (10.2 pt rms; rigid 23.2); athletes' rung-1 oar timing 0.014 / 0.009. Ladder rungs B2, C2 added. Fails: C1 18.1 %, D1 [BR24] +3.1 %. | `research/validation/`, `research/crew/{k05_body,handle_rung1,rung2_population}.py`, `research/blade/bending_handle_force.py`, `docs/VALIDATION_LADDER.md` | — |
| **Late force peak traced to the oar** (2026-11-10, SOURCES §236; its drive-length comparison corrected by §237). `research/validation/population_force_shape.py`: the population stroke with hands imposed: rigid peaks at 40 % drive length, medium shaft 52 % (time 56.5 % vs [L14] rowers 34–47 %); extra-soft minus medium +1.9 points vs [L14] Table 12's +0.2. The bent blade's coupling to the water returns too much late; no sourced fix yet. `rung2_population.SHAFT_EI`. | `research/validation/population_force_shape.py`, `research/crew/rung2_population.py` | — |
| **Blade extraction at the finish** (2026-11-10, SOURCES §235). `EntryImmersion(release_slip_deg=)` from BioRow's release slip 16.6° and centre-out at 90 % of drive length; `--release-slip` on rung 2, C1, diagnosis. Force at 90 % 20 → 17 %; tips [BR24]'s D2b by 0.01 (24/25), so an option, not a default. The force peak is late (55 % vs 40 %), not long. Kleshnev reply sent by the user. | `coxswain/crew/blade_immersion.py`, `coxswain/sim/dynamic_oar.py`, `research/crew/rung2_population.py`, `research/blade/{bending_handle_force,flex_gap_diagnosis}.py`, `tests/unit/test_blade_immersion.py` | — |
| **BioRow newsletters read; catch build-up matches the population** (2026-11-10, SOURCES §234). RBN 2017/12 (averaging lowers peaks ~1 %: not the IVV gap) and RBN 2023/12 (population force vs drive length) filed with notes; `research/validation/force_vs_drive_length.py`: flexible shaft matches the population's catch build-up, holds force too late (peak 55 % vs 40 %); the 'slow catch' was [BR24]-specific. Reply to the data author revised (draft). | `research/validation/force_vs_drive_length.py`, `data/local/literature/biorow_newsletters/` | — |
| **Ladder passes 25 / 25 on a sourced D2 band** (2026-11-10, SOURCES §233). User: known limitation, draft data requests, source the band, continue. D2 band = 0.75 × Leão et al. 2025's between-rower relative SD × measured IVV (±6.7 / ±7.5); D2b (SD/mean, the data author's measure) added; D4 on BioRow's force lever (0.06 m from the handle top). At the first ±3 band D2 still fails (known limitation). Drafts: reply to the BioRow data author; request to the Sensors 2023 group. | `research/validation/ladder.py`, `docs/VALIDATION_LADDER.md`, `docs/DATA_REQUESTS.md` | — |
| **Athletes' channels smoothed by GCV** (2026-11-09, SOURCES §232). `measured_body.CHANNEL_SMOOTHING`, `self_consistent_body_cr06.CHANNEL_SMOOTHING`, rung 2 `--channel-smoothing` (default gcv). [BR24] IVV 52.3 % (+3.2), [CR06] 53.9 %; D2 still fails. `research/validation/recovery_momentum.py`: the catch-approach push is the posture geometry (thighs, arms), not noise or the warp. | `research/biorow/measured_body.py`, `research/cr06/self_consistent_body_cr06.py`, `research/crew/rung2_population.py`, `research/validation/recovery_momentum.py` | — |
| **Tank-profiled lift slope tested: rejected** (2026-11-09, SOURCES §231). `research/blade/lift_slope_profile.py` (common k 1.2–1.4); `LiftDragBlade.crossflow(lift_scale=)` (default 1), `--lift-scale` on rung 2, C1 and B1. At 1.3: B1 fails, D2 −0.2/−0.4 pt. Finding: with the force matched, IVV is still +3.5–4 — the hull and body, not the blade. | `coxswain/crew/liftdrag.py`, `research/blade/lift_slope_profile.py`, `research/crew/rung2_population.py`, `research/blade/{bench_dynamic_shaft,bending_handle_force}.py`, `tests/unit/test_blade_review.py` | — |
| **Rotating-plate asymmetry tank-tested: rejected** (2026-11-09, SOURCES §230). `research/blade/asymmetric_angle_law.py`: [KK03]'s rising/falling factor on the symmetric cross-flow law against [GTW21], [RLBQV19], [LJH12]; improves one, worsens two. Not adopted; D2 stays failing. `data/literature/kobayashi2003_fig10_caseA.csv`. | `research/blade/asymmetric_angle_law.py`, `data/literature/kobayashi2003_fig10_caseA.csv` | — |
| **Catch study begun** (2026-11-09, SOURCES §229). Kobayashi & Kinoshita 2003 (rotating plate, unsteady normal force by reduced frequency; free J-STAGE PDF) and Sane & Dickinson 2002 obtained with notes; Fig. 10 (surface case) digitised by eye (`kobayashi2003_unsteady_oar/fig10_caseA.csv`); our law vs theirs shows D2's residual shape. Next: tank-first test of an asymmetric angle law. | `data/local/literature/kobayashi2003_unsteady_oar/`, `data/local/literature/sane2002_rotation/` | — |
| **Validation ladder; blade water small; two more bugs** (2026-11-09, SOURCES §228). `docs/VALIDATION_LADDER.md` (bands set before the run) and `research/validation/ladder.py`: 21 of 23 pass for the flexible shaft; **D2 (IVV) fails, +4.4 / +4.1 points** — the catch's build-up. `research/blade/bench_dynamic_shaft.py`: [RLBQV19]'s bend rejects the full added mass (κ 0.1 passes; Patton 3× the bend error); rung 2 `--surface-factor`. Bugs: the athletes' own body carried the profile's trunk clock (bisected to §213; `BodyOptions.measured`, `boat_for(own_joints=)`); a bent blade's wetting read on the blade not the gate (`_blade_loads_arm_rigid(gate=)`). `research/crew/handle_force_shape.py` (force shape and speed trace in rung 2's output); `research/validation/speed_trace_compare.py`; C1 via `bending_handle_force.py --bend-dynamics --json`. | `coxswain/sim/dynamic_oar.py`, `coxswain/crew/body_options.py`, `coxswain/physics.py`, `research/crew/{rung2_population,handle_rung1,handle_force_shape}.py`, `research/blade/{bench_dynamic_shaft,bending_handle_force,flex_gap_diagnosis}.py`, `research/validation/`, `tests/unit/{test_bend_dynamics,test_measured_joints}.py` | — |
| **Rigid oar's match an artefact; bent-blade bugs fixed** (2026-11-08, SOURCES §227). Rung 2 defaults `--q-map split`, `--release-after 0.5` (names always carry both). `research/blade/flex_gap_diagnosis.py` compares rigid and dynamic shaft against [BR24]'s measured handle force: rigid + added mass spikes at the catch and goes negative mid-drive (the artefact behind its low IVV and power). `DynamicOarSimulator._blade_track`: the release, entry, loads, load direction and added mass all read the bent blade (were the gate's / straight oar's). Dynamic shaft now [CR06] 4.214 m/s, IVV 53.1 %; [BR24] 4.822, 52.5 %, 419 W, force centre 0.49 = measured; converged. | `coxswain/sim/dynamic_oar.py`, `research/crew/rung2_population.py`, `research/blade/flex_gap_diagnosis.py`, `tests/unit/test_bend_dynamics.py`, docs/STRUCTURAL_ISSUES.md S1 (4) | — |
| **Stall fixed; gap measured** (2026-11-08, SOURCES §226). `DynamicOarSimulator(release_after=)` (the stopped-driving release only past a fraction of the arc; rigid runs unchanged, test added); rung 2 `--release-after 0.5`. [BR24] now rows with the dynamic shaft (split: 4.80 m/s, IVV 55.0 %, converged). Best match: rigid + added mass + split hand-over (4.183 / 4.684 m/s, IVV 50.5 / 46.9 % against 49.4 / 49.1). Dynamic shaft 4–6 points high; not the added mass's size (Labbe = Patton). | `coxswain/sim/dynamic_oar.py`, `research/crew/rung2_population.py`, `research/crew/rung2_roundtrip.py`, `tests/unit/test_bend_dynamics.py` | — |
| **Knee fixed; stall narrowed** (2026-11-08, SOURCES §225). `muscle_capacity.py` default foot direction "seat" (vertical from the body's vertical momentum and [BWBM16]'s measured seat load): knee levers 0.115/0.160 m vs Hase 0.094/0.141 for [CR06], knee feasible over 98 % of the drive. Buckeridge 2013 thesis read (Fig. 5.7 axes inconsistent with her own seat load). `rung2_roundtrip.py`: [BR24]'s dynamic-shaft dynamics are consistent (round trip exact); `--q-map split` (own body + population handle) improves [CR06] (rigid+AM 4.183 m/s, IVV 50.5 %) but [BR24] still stalls: the catch's handle force needs a load-responsive muscle (body build). | `research/crew/muscle_capacity.py`, `research/crew/rung2_roundtrip.py`, `research/crew/rung2_clock.py`, `research/crew/rung2_population.py` | — |
| **Bending rework, step 7: vibration analysis and a dynamic shaft** (2026-11-08, SOURCES §224). `research/blade/bending_stability.py` (frozen-time Jacobians incl. hull surge; ATLAS coupling-layer test: stagger contracts, rho 0.04–0.68); `research/blade/oar_modes.py` (beam FE: in-water first mode ~1 Hz overdamped; Breitschädel & Løset 2010 in-air 8.1–8.4 Hz reproduced by [L14] EI to 0.3 %); `BendDynamics` (bend as a dynamic state with blade + added mass, monolithic with the hull; stiff limit converges ~1/K; damping 3.4 % measured). Rung 2: converges with the step; [CR06] 4.20 m/s, IVV 54 %; [BR24] stalls (both steps, both catches). Hase foot-direction option for the knee. | `coxswain/crew/oar_bending.py`, `coxswain/sim/dynamic_oar.py`, `research/blade/oar_modes.py`, `research/blade/bending_stability.py`, `tests/unit/test_bend_dynamics.py` | — |
| **Bending rework, step 6: the ringing traced; joint moments vs Hase 2002** (2026-11-08, SOURCES §223). `research/blade/bending_ring_trace.py`: [BR24]'s bending rung 2 swings at ~0.25 s and grows; does not converge with the step (6.25 / 3.1 / 1.6 ms: 4.23 / 3.91 / 3.97 m/s), so the bending+clock system is unstable at that force; a force swing to zero triggers the release mid-drive. `research/crew/joint_moments_vs_hase.py`: hip lever 0.49 / 0.53 m vs 0.565; knee shape matches, early extensor 1.7×. `rung2_population` output named by every setting (S4). | `research/blade/bending_ring_trace.py`, `research/crew/joint_moments_vs_hase.py`, `research/crew/rung2_population.py` | — |
| **Bending rework, step 5: on-water force–velocity measured** (2026-11-07, SOURCES §222). Nordez et al. 2025 full text: V0 4.53 m/s on water (drive-averaged, gate rate × inboard), 3.14 m/s on a Concept2; `HandleForceVelocity.onwater()` / `.ergometer()` now sourced; `rung2_clock` applies the own-pace reference to the F–V. With it (no free parameter) bending passes the eight 0.802, four 0.778, [CR06] rung 2; [BR24] rings. Papers received and noted: [NDT25], [BBM15], [BWBM16], [HKY02]. | `coxswain/crew/handle_fv.py`, `research/crew/rung2_clock.py`, `tests/unit/test_handle_fv.py` | — |
| **Bending rework, step 4: measured sweep shaft, sourced hold, blade waste profile** (2026-11-06, SOURCES §221). `OarBending.measured_sweep` (Prinsen & Wilkins 1986 EI 8000; Concept2 spec agrees): sweep boats pass Kleshnev's bands with bending at hold 4 (four at 1, eight 0.024 short at 1). `research/crew/hold_from_strength.py`: Anderson's knee/hip torque–velocity give β ≈ 0.57 / 0.67. `research/blade/blade_waste_profile.py`: waste sits at peak load (0.2–0.5 of the drive). Corrects §220's "blade 0.05 too inefficient" (a soft-shaft artefact). | `coxswain/crew/oar_bending.py`, `research/crew/hold_from_strength.py`, `research/blade/blade_waste_profile.py`, `efficiency_definition.py`, tests | data/local/validation/efficiency_definition_k07_measuredsweep_*, blade_waste_profile_*; crew/logs/hold_from_strength.log; literature/prinsen1986_oar |
| **Race-day product, sprint 1 skeleton** (2026-10-08): plan `docs/RACEDAY.md`; `coxswain/raceday/` (NWS hourly forecast reader; target time + sheltered wind -> splits by section between bridges, head/tail/cross labels); `scripts/race_card.py`; private phone race card (artifact 72R1Wr3wYbZ4k9WTQLVRNP, data in its db `cards/four`); 4 unit tests | `coxswain/raceday/`, `scripts/race_card.py`, `tests/unit/test_raceday.py` | — |
| **Race card round 3** (2026-10-08): goal ranges (`coxswain/raceday/goals.py`), the 50+ eight's card (medal / beat 2025 / requalify / forecast), landmarks (Powerhouse and big turn from the line's heading, mile markers, wooden pier, all confirmed by the cox), target selector, crew switch and landmark timeline on the page, db `cards/eight`; wind cost now charged against the boat's own resistance (`card.wind_area`); 6 unit tests | `coxswain/raceday/`, `scripts/race_card.py`, `tests/unit/test_raceday.py` | — |
| **Race card: turning cost** (2026-10-08): rudder loss measured at Tail of the Lake 2026 (`research/raceday/rudder_totl.py`; dv/v = 0.0071 omega^2 four, 0.0099 eight), applied on the Charles from the line's smoothed curvature (`card.turn_rate`, `RUDDER_K`); rudder chips on the page; 7 unit tests | `coxswain/raceday/card.py`, `data/local/raceday/` | — |
| **Race plan R3: arch decisions** (2026-10-08): `coxswain/raceday/plan.py` (`arch_costs` over all legal arch combinations with the card's evaluator and turning cost; `key_decisions` with verdict free / cheap / last resort / no choice); in the card JSON and a key-decisions card on the page; unoptimised River St Cambridge -1 to -4 s was overturned by optimised lines (all three Powerhouse choices within 1-3 s); the cox's plan (Cambridge, Cambridge, centre) drives the four's line; plans cached by `race_card.py --plan`; 8 unit tests | `coxswain/raceday/plan.py`, `scripts/race_card.py` | — |
| **Race-day auto-refresh and coxswains' deck draft** (2026-10-09): scheduled tasks `charles-race-card-refresh` (hourly to 18 Oct) and `charles-race-morning-refresh` (every 15 min on 17 Oct) push both cards to the page; R6 coxswains' deck, 13 slides (artifact BcoXi6fXZDCdnVRFD4jadW; source `data/local/raceday/decks/coxswains/`) | `data/local/raceday/decks/` | — |
| **Race card R5/R9/R11/R12** (2026-10-09): traffic from bows and the field simulation (`coxswain/raceday/traffic.py`), push stretches from still-air river cost, live USGS flow and its effect (`flow.py`), the day factor from earlier events (`dayfactor.py`, `card.rescale`, CSV template), optimiser turn guard (`plan.MAX_TURN`); page sections for traffic, flow, day factor; 11 unit tests | `coxswain/raceday/` | — |
| **Decks R7/R8, plan letters, map R4** (2026-10-09): coach deck (artifact QhYVRU6SnTwLn1HgtN8RGz, 12 slides incl. turning chart and map), rowers' deck (Ya37KopwH6av76LUn9mkXe, 8 slides) with `coxswain/raceday/decks.py` no-odds check; `plan.variants` A/B/C on the card; `coxswain/raceday/map.py` map on the card and in the coxswains' and coach decks; TOTL and practice days too calm to test the wind model (station data saved); 14 unit tests | `coxswain/raceday/`, `data/local/raceday/decks/` | — |
| **Rowers' deck for the eight, runbook, Sammamish splits, target check** (2026-10-09): eight's rowers' deck (Vw1JoPHcoiGP7E1z96co9U); RACEDAY §11c race-week runbook; `scripts/lake_equivalents.py` and the card's Sammamish training split per goal; four's requalify target checked against the 2019-2025 half-field cuts (mean 21:22, SD 19 s) | `scripts/lake_equivalents.py`, `docs/RACEDAY.md` | — |
| **Self-updating race card site** (2026-10-12): `scripts/wind_table.py`, `raceday_site.py`, `raceday_encrypt.py`, `build_site_index.py`, `raceday_site_loader.js`; encrypted static page on GitHub Pages fetching NWS and USGS in the browser; start times from the published schedule (`start_times.json`); bows checked against RegattaCentral; wind-line check for Saturday's NW (keep the line) | `scripts/`, josh-porg/charles-race-card | — |
| **Short course, race-day river, field update, 2026 analysis** (2026-10-15): `card.short_course` + site `shortOf` (Riverside start, own traffic); NWM flow forecast and basin level in the targets (`flow.forecast_at`, `flow.basin_level`, `river_conditions.py`); older Charles results for crews without 2025 times (`charles_update_2026.py` 5b; Marlow 2024 winners); site password (held in `data/local`) and email for the eight's coxswain; `analysis_2026.py` and `scripts/charles_2026_report.py` -> out/report/charles_2026.html | `coxswain/raceday/`, `scripts/`, `out/report/` | — |
| **Gusts switch; map wind layers corrected** (2026-10-16): `coxswain/raceday/gusts.py` (gridded NWS `windGust`; allowance = half the wind table's curvature in speed x speed variance, intensity (G-1)/3); `race_card.py` writes `card["gust"]` (targets stay steady-wind); switch "Steady wind / Count gusts" on the race card (`race_card.html`, site loader), briefing map (totals, lines table, wind/total layers) and `out/report/charles_2026.html`. Saturday: four +6 s, eight +3 s. `fields_2026.py` map pace layers charged wind against the 260 N default (3.2x): area rescaled; `wind` grid key no longer overwritten by the forecast tuple (`wind_forecast`) | `tests/unit/test_raceday.py` (3 gust tests: exact for a quadratic cost on and between table speeds); river: `flow.forecast_at` falls back to the short range's last hour within 18 h | — |
| **Both arch lines; results reading; live day factor; same-day backtest** (2026-10-16): `race_card.py --arches`, `ARCH_OPTIONS`, `option_suffix`; Arches switch in `race_card.html` / site loader; map lines "Planned line" / "Other practised line"; `scripts/rc_event_summary.js` (read an open RegattaCentral results page), `scripts/day_from_results.py` (due/add/build, BASE_2025 = 1.02), `data/local/raceday/results/` (summaries 2024-2026, `rc_events_2026.json`, `backtest_dayfactor.py`); site uses the card's day factor automatically; race-morning task reads results | backtest numbers in docs/RACEDAY.md log (16 Oct) | — |
| **HOCR 2026 race review + replay** (2026-10-19): `research/raceday/race_review_2026.py` (GPS on the course, arches, observed weather), `race_review_opt.py` (wind calibrated to the day, Powell optimum through our arches, 150 m free points, 4 m margin), `race_review_page.py` + template (map, straightened offsets, stretches, canvas replay with a ghost on the optimum, both banks), `race_review_site.py` (encrypted review.html/review.enc on the site); bestline.row3r.com tracks `data/local/bestline/` | artifact 9HJDekNn7LcGaQ8agY5JE6; https://josh-porg.github.io/charles-race-card/review.html | — |
| **HOCR 2026 shallow-water check** (2026-10-21): `research/raceday/shallow_check.py` (per-stroke GPS speed against the model's depth term on each crew's own line, depth on/off with wind, current and turning held equal; Newey-West regression; three depth models), `shallow_bathy.py` (which contours each crew position is interpolated between), `shallow_shore.py` (lidar bank vs chart edge vs corridor vs crews, raw bestline tracks), `shallow_gap.py` (re-optimised gap under default and research physics); `card.depth_boat` hands research-stamped boats to the race-day evaluator. Findings: PHYSICS_PROGRAMME "Shallow water on the Charles, tested against HOCR 2026 GPS"; corridor decision in Open. | `tests/unit/test_raceday_depth_boat.py` (shipped and unstamped boats keep the default path) | — |
| **Lake Whatcom rowing conditions** (2026-10-19): `data/local/whatcom/` (OSM shoreline, routes traced from screenshots, `build_whatcom.py`: fetch, forest-shore IBL shelter, terrain Sx shelter, JONSWAP chop per 75 m cell x 16 directions), live page at https://josh-porg.github.io/charles-race-card/whatcom/ (Open-Meteo HRRR/GFS at 3 points, NWS alerts, KBLI). `tools/fetch_dem.py` now stores decimetres above 320 m (int16 centimetres clipped at 327.67 m) | page tested live | — |
| **Lake Whatcom live stations + calibration** (2026-10-19): four lakeside CWOP stations (Agate Bay, north shore, Geneva, Sudden Valley hillside) relayed from findu.com every 15 min by a GitHub Action (`site/.github/workflows/whatcom-relay.yml`, `site/relay/whatcom_relay.py`) to the `whatcom-data` branch (live.json + history since 27 Aug); `research/lakes/whatcom/fetch_history.py`, `calibrate.py`: 838 station-hours vs the archived forecast; per-station siting constants; terrain-shelter strength not identifiable (fit 0.95 vs prior 0.5 within 1%), prior kept; live correction (weighted, fades over 3 h) cut the next hour's error 15-35% in backtest. Floathaven Airstrip (WA90) has no weather instruments. Keepalive against GitHub's 60-day inactivity switch-off: weekly re-enable call from the workflow itself (Sundays 17:03 UTC) and from the laptop (Task Scheduler "Whatcom relay keepalive", Sundays 10:00, `data/local/raceday/keepalive_relay.py`, log `data/local/raceday/logs/keepalive.log`). Kill switches: disable the workflow in the repo's Actions tab; `Unregister-ScheduledTask -TaskName "Whatcom relay keepalive" -Confirm:$false` | runs 39339763785, 39340321452 green | — |
| **Lake Sammamish conditions; lake pipeline generalised** (2026-10-19): `data/local/lakes/` (`lake_geometry.py`, `build_lake.py`, `fetch_history.py`, `calibrate.py`, shared `index.html`) driven by `data/local/<lake>/lake.json`; Whatcom rebuilt identically. Sammamish: OSM shoreline, 3DEP 30 m, routes from SRA CoxBox GPS (`research/lakes/sammamish/make_routes.py`: north arm loop 25 Sep, north end to mid-lake 7 Oct, whole lake), stations GW8062 (Redmond, 800 m from the lake, no nowcast skill), GW1372 and EW8450 (hills, ~28% next-hour error cut each); terrain-shelter strength kept at the prior 0.5. Relay generalised: `lakes-relay.yml` + `relay/lake_relay.py` + `relay/lakes.json` -> `lakes-data` branch (replaces whatcom-relay/whatcom-data). Live: https://josh-porg.github.io/charles-race-card/sammamish/ | run 39341191346 green, both pages checked | — |
| **Lake Sammamish: King County buoy calibration + live** (2026-10-19): `research/lakes/sammamish/fetch_buoy.py` (ASP.NET download, met data 2023-2026, 15-min, 129k readings; years back to 2000 available), `calibrate_buoy.py` (time base PDT all year; models M0-M3 fit 2023-24, tested 2025-26: raw forecast 1.48 -> 1.38 m/s RMS, windy hours 2.04 -> 1.75, windy bias +0.88 -> +0.36; sectors S/SW x1.25, E x1.11, NW x0.73; alpha 0.49 confirms the 0.5 prior) -> `lake.json` `forecast_correction` applied on the page and in `research/lakes/calibrate.py` (station constants refitted). Relay reads the buoy from GenerateMapData.aspx (hourly, ~1.5 h late; weight 0.046) | run 39342246949 green | — |
| **Fog at practice (both lakes)** (2026-10-19): `research/lakes/fog_history.py` (IEM ASOS visibility/present weather 2023-now at KRNT / KBLI; Open-Meteo historical forecast at the airport and the lake), `fog_calibrate.py` (logistic: log visibility, dew-point depression, RH, wind, low cloud, fog code, hour, season, evening-before depression; fit 2023-24, test 2025-26: Brier skill vs climatology 36% Sammamish (lake features) / 47% Whatcom (airport features), AUC 0.98/0.97, lifting within 1 h on 85%/84% of foggy mornings) -> lake.json `fog_model`; page card with launch-time selector (default 5:00). Labels are airport fog, not lake fog: lake-fog dates from the crews would calibrate it on the lake | both pages checked | — |
| **Lake pages: stations read live** (2026-11-24): GitHub ran the relay's 15-minute cron only 5-8 times a day in October and 3-4 in November (163 runs since 10-19, all green), so the pages' station data were 4-12 h old. Site `relay/live_worker.js`, a Cloudflare Worker (free plan, the user's account): `?lake=<lake>` returns live.json's format, reading findu.com and the King County buoy when a page opens, only for the stations in `relay/lakes.json` (main), each answer kept 2 min, merged with the relay's readings (the buoy's last hours and its water temperature; a station findu cannot reach keeps the relay's readings). `lakes/index.html`: one shared feed (lake.json `live`, else the relay, else NWS) for the station table, the nowcast and the fog model's water temperature; the relay fallback now says how old its readings are. Relay kept for history. Kill switch: remove `live` from lake.json, or delete the Worker | Worker tested in the browser against saved findu/King County replies (parse, merge, bad lake, one station down, buoy down, 2-min memo); page tested live path (1-6 min old) and fallback (relay, 80 min old) on a local copy; site 2b34087. Deployed as lake-stations (workers.dev), lake.json `live` set (site b3926a6); both published pages checked: stations 1-11 min old, buoy water temperature, map/forecast/fog intact, no errors | — |
| **Lake Sammamish fog: over a practice, the north end, a forecast range; the Marymoor field camera** (2026-12-03, after 2 Dec: the north end fogged from before 5:00 to ~8:20 while the page said ≤20% and "lifting by 6"). Replay (`research/lakes/fog_hindcast.py`): the buoy (south half) saw almost nothing (RH 92%, sun barely dimmed), and the forecast ran ~2 °C warm and dry at every lake point (no valley cold pool). `research/lakes/sammamish/north_end.py`: GW8062 (Redmond, by the river) from findu's archive (only from 2026-10-11): north end saturated on 35 of 52 dry mornings, buoy fog on 21; the page averaged 21% where the north end was saturated 55% of dry practice hours. `research/lakes/fog_window.py`: hour-to-hour chain (lake.json `fog_chain`; 2025-26 test Brier 0.097 for "fog at some point 5:00-7:30", hours-as-independent 0.132) and the north end recalibrated (`north_fog`, week-out CV Brier 0.14 vs 0.29 as is). Page: practice window chosen (start/end, saved), two lines (north end: mist or fog, i.e. saturated air; open water: fog) with chance at some point, in the last hour, and when it clears; 10-90% range over the 31 GFS ensemble runs (departures added to the main forecast's inputs); north end now from GW8062's humidity via the live feed (ignored in rain); link to the field camera. Worker and relay carry humidity and rain (relay keeps `history/<call>_rh.csv`). Daily Action `marymoor-cam.yml` + `relay/marymoor_cam.py`: the club's time-lapse measured every 10 min 3-11 h (treeline contrast, horizon/far/near sharpness, IR flag), numbers + horizon strip to lakes-data `sammamish/camera/`; kill switch: disable "Marymoor field camera" in Actions. `lake_fog.py` airport hour² term /9 -> /10 (matches the airport model and the page); model refitted through 12-03 | local copies of both pages (live start, rain, Whatcom fallback, phone width), published page checked; camera Action run 47158545740 green, output identical to the local run; site 0a898d6. Open: Worker redeploy (humidity), north end relabelled on camera fog after ~4 weeks (calibration register) | — |
| **Lake fog every hour: a scrollable timeline, the live camera picture** (2026-12-03, user: scroll through times like other forecasts, not fixed windows). `lake_fog_data.table` covers every hour (water lagged 12 h, dew-point depression 9 h before; the morning inputs kept as `tw_eve`/`eve_dpd`). `lake_fog.py` `all_hours()` → fog/lake_fog_model_24h.json: no airport score or clock; sun elevation, rising, hours of sun so far, hours since sunset, fog code. 2025-26 test: practice hours (3-10) Brier 0.0204 vs the morning-only model 0.0205; skill against month-by-hour climatology 36% overall (00-02 h 36%, 03-10 h 44%, 11-16 h 30%, 17-23 h 5%). `fog_window.py` uses it (lake.json `lake_fog_model` replaced; water fields kept): chain refitted on every hour with hours-from-sunrise round the clock (`lake_fog.to_sunrise`) and a 4 h spin-up (5:00-7:30 Brier 0.097, 8:30-10:30 0.079); north end refitted on every dry hour (a 3.06, b 1.25; week-out CV 0.138 vs 0.248 as is). Page: hourly timeline from now (north end and open water, chances carried forward from what is seen now), scrollable; tap an hour or move the hour slider to set the practice (start :00/:30, length 1-4 h, remembered per lake); Whatcom keeps the airport morning model (3-10 h). Field camera latest picture (4K) on tap. Camera Action measures every 10 min all day (strip 3-11 h; 23:20-23:50 fall between videos). Field-station history: not scraped from Weather Underground (bulk download is a paid Premium feature); options: the club exports it, Premium bought by the user, or Synoptic/MesoWest with the user's own token | local copies of both pages: timeline, tap, slider sync, length, picture, Whatcom, no console errors; camera script on a synthetic 720-frame day; site edfa07c | — |
| **Field camera read live; fog literature review and station inventory** (2026-12-03). Worker `relay/live_worker.js` `?cam=marymoor`: the club's latest still (it changes about every 2 min 20 s) with CORS, kept 5 min, `X-Picture-Time`; page (Sammamish, daylight, lake.json `camera`) shows it at 848x480 and measures treeline contrast as `marymoor_cam.py` does (browser vs Python on the same still: 0.73 vs 0.726; sharpness not comparable, so not quoted); verdict only for a washed-out treeline (interim, from 2 Dec); until the user redeploys the Worker the page falls back to tap-to-show. Review: data/local/reports/Lake fog models and data fusion.md (notes in research_notes/): no published small-lake steam-fog model; raw NWP visibility fails in cold pools; recommended next: an HMM forward filter (the chain plus per-sensor likelihoods), a per-lead-hour regression baseline with current observations, a cold-pool bias term, the RH>90-95% & calm rule, HRRR humidity, SEDI and Brier skill vs persistence. Stations: no aviation sensors on the lake; ~30 more CWOP stations, ~40 WSDOT cameras, the State Parks boat-launch camera (only over-water view), USGS lake level | browser test of the page with a saved still; Worker module parsed and routed in a browser; site f427e3d deployed | — |
| **Fog sensor fusion: hidden Markov forward filter** (2026-12-03, the review's top recommendation). `research/lakes/fog_filter.py`: the fog chain from 6 h before the issue hour on the forecast, then each live sensor's likelihood ratio given the forecast score (logistic P(F|z, reading) over P(F|z); a first version with unconditional ratios applied every hour double-counted and scored worse than the forecast alone). Open water, 2025-26 (8679 issue hours, fog season), Brier for fog in the next 3 h: forecast alone 0.054; live now without buoy humidity 0.053; with buoy humidity an hour old 0.046 (15% better; at 1 h ahead 0.031 vs 0.040); with it current 0.038; persistence 0.050; per-lead logistic baseline 0.057. North end (week out, 849): filter 0.097 = hard start 0.097 (kept the hard start); the river station adds nothing to the open water. Page: open-water start = the filtered chance (lake.json `fog_filter`), with an 'Open water now' line (rain at Renton sets the detector to 0, as in its fit); Renton's weather from the NWS present-weather list (its raw METAR is often empty). Worker: the buoy's 15-minute weather from King County's download page (Data.aspx, three requests, kept 10 min; works without cookies), the map feed's air temperature; until redeployed the page uses Renton only | backtest above; Worker's buoy path run in a browser against recorded King County responses; page tested on a mock feed (rain and dry cases), Whatcom unaffected; site f75e0f8 | — |
| **Fog replay of 2 Dec; free-data plan and requests** (2026-12-03). `research/lakes/fog_replay_day.py <lake.json> <date>`: the page's window chances from the forecast alone and from each issue hour with the live start, beside the buoy detector, the river station and the field camera (→ `fog/replay_<date>.json`). 2 Dec (fog 5:00-8:00 at the north end, clear by 8:30; the old page said 11%): north end 83% from the forecast alone for 5:00-7:30, 95-100% live from 2:00; open water 8-19% (buoy detector peaked 27%, no open-water fog). Weakness shown: the north line holds 75-90% through 8:30-10:30 because its label (river air saturated) stayed saturated to 10:00 - it cannot call the lifting; north-end recalibration includes this day (in-sample). Free-data plan `data/local/reports/Free fog data around Lake Sammamish.md`; four requests (DATA_REQUESTS §20, sent 2026-12-03 on approval); `data/local/keys.env` gitignored for keys the user adds | replay run; requests sent | — |
| **North-end fog false alarm of 4 Dec fixed: saturation is not fog** (2026-12-05). The page said 93% (evening) and 98-100% (live) for 5:00-7:30 on Friday 4 Dec, with no fog (field camera clear). Cause: the north line's label was 'GW8062 saturated', and the station reads 99% at most and does so on most calm nights (36% of all readings), so the label marked 55% of practice hours. New label `north_end.fog()`: saturated, calm, dry and the river air >= 6 C colder than the lake (Saunders steam fog; one function, used by fog_window, fog_filter, the replay and the page). Refit a = 1.512, b = 0.972; page live start and text use the gap (lake.json `north_fog.min_gap_c`). Replay: 4 Dec live 35% at 4:00, 23% at 5:00 (was 98-100%); 2 Dec live 95% from 4:00 (fog). Still weak: the evening-before north chance (4 Dec 66%, 2 Dec 52%). Also: river history now merges findu downloads (`findu_GW8062_raw*.html`, never overwritten); camera night infrared brightens the treeline under fog (2 Dec 70-84 vs 25-31), a night fog signal for the camera labels | replays; page tested locally with the live Worker (no console errors); site 6bc3a2d | — |
| **Sammamish fog checked on the newest mornings; routine refit** (2026-12-06). Data refreshed: GW8062 (findu over http; https timed out), buoy met/hourly/profile, forecasts; airports from the NWS API because IEM did not answer (`fog_history.py` now falls back to `nws_recent`, appending the NWS's last ~7 days). `fog_replay_day.py` now applies the page's north-end adjustments (nowcast shift in practice hours, evening gap overnight). 5 Dec (camera clear): live north 5:00-7:30 3-8% from 4:00. 6 Dec (dense fog: Renton visibility 1/4-1/2 mi 4:35-10:30, buoy detector 85-94% 4-11 h): north 97-100% (forecast alone and live), 8:30-10:30 95-100%; open water live 85-99%; the river air cooled steadily from 18:00 (gap 5.4 → 7.2 C by midnight, 10.2 by 7:00). The proxy label held fog to 11:00 while Renton lifted to mist at 10:34 (to check on the camera). Camera labels now 4 mornings (2 Dec fog; 3-5 Dec clear), all agreeing with the proxy; 5 Dec reached a 6.0 C gap with no fog, so the 6 C line stays (the 4.8-5.2 C suggestion of 12-05 withdrawn). Refit through 6 Dec: north a 1.51 → 1.59, b 0.97 → 1.00; evening gap k2 0.415 → 0.418 (5:00-7:30 issued 21:00 CV 0.130 vs 0.180); nowcast shift s2 0.472 → 0.473 (next 3 h CV 0.061 vs page 0.094). No structural change needed | replays; refit; site 06eccf0 | — |
| **Lakeshore fog dataset and a pooled ("foundation") model test** (2026-12-06, user: use better-documented lakes, pool lakes with geography). `research/lakes/lakeshore/find_sites.py`: 285 USGS lake sites with continuous water temperature (state by state) + 15 Great Lakes CO-OPS stations with water temperature, matched to 2045 NCEI hourly airports within 12 km → `data/local/lakeshore/candidates.json`; 11 kept by hand (airport near the shore of the measured lake), 4 dropped for no 2023-25 water record (Winnipesaukee, Monona, Gary, Pontchartrain). `fetch_sites.py` → `data/local/lakeshore/<ICAO>/`: NCEI Global Hourly 2023-01 to 2025-08 (its feed stops then for many airports), USGS/CO-OPS/King County water, Open-Meteo archived forecasts (HRRR/GFS) with 925 hPa and mixing height, Copernicus 90 m terrain rings (relief 2/5/10 km), lake area and shore distance (approximate). `pooled_model.py` (checks 4-9 local, Oct-Mar, fog in the next 3 h; 7 sites scored, Duluth too little fog): a logistic trained on the OTHER sites (zero-shot) beats the site's own model at Renton (0.0208 vs 0.0219; persistence 0.0375), Peachtree City (0.0240 vs 0.0244) and Storm Lake (0.0166 vs 0.0168), not at the Great Lakes sites or Champlain (Menominee 0.0169 vs 0.0102); pooled + site tuning 0.0215-0.0231 at the small lakes; boosted trees worse than logistic; with only the first 8 weeks of local data (Sammamish's situation) zero-shot beats site-only at Renton (0.0204 vs 0.0258) and Peachtree (0.0258 vs 0.0274). `apply_sammamish.py`: a variant without visibility and fog-now (GW8062 has neither) applied to the north end: with geography features it fails (Renton zero-shot 0.074, worse than the usual rate 0.049: six lakes are too few, the static features act as site labels); without them Renton 0.024. On Sammamish: 4-5 Dec 2% (clear, right), 6 Dec 60-76% (fog, right), 2 Dec 1-3% (local steam fog while Renton was clear: missed); it puts north-end fog at ~10% of practice hours against the proxy's 38% - either the north end fogs far more than airports or the proxy overcalls; the camera record decides. Not wired | CV above | — |
| **Gentle IEM retry for the lakeshore airports** (2026-12-06, user: try IEM again slowly after a safe period). `research/lakes/iem_gentle.py`: nothing sent before 02:00 on 2026-12-07 (~14 h after the last failed try, ~30 h after the 12-05 burst); one small probe, then probes 3/6/12/12 h apart, giving up after 3 days; once IEM answers, one request per airport-year (14), 30 s apart, no retries. Writes `data/local/lakeshore/<ICAO>/airport_iem.csv` (Aug 2025 to today, airport.csv columns, METAR weather mapped to WMO codes); `pooled_model.load` appends it after NCEI's last report. Kill switch: create `data/local/iem/STOP`; log `data/local/iem/log.txt`. Using the extra 2025-26 season also needs water.csv and forecast.json refetched past 2025-08 (fetch_sites.py END). **Result:** IEM answered the probe at 03:25 on 12-07; all 14 requests succeeded 05:28-05:35 (7 airports, 2025-08-25 to 2026-12-07, 14-34 k reports each) | done (water/forecast extension not yet) | — |
| **Lakeshore dataset extended to 2026-12-07 + forward-season test** (2026-12-07, user: "Yes, extend it"). `fetch_sites.py` END = today; existing water.csv/forecast.json are appended (a failed year now saves nothing, so a rerun refills it; Champlain's Sep-Dec 2025 was refetched after a dropped connection). IEM vs NCEI fog flags on 2024-25 (2 IEM requests): Renton 120/120 fog reports agree (+3 IEM-only, FG at ~1 km), Burlington 97/97; NCEI carries no fog codes, IEM's FG adds almost nothing; so season-to-season shifts in fog rate are real. Checks per site now 1282-3227 (Renton 3058). `pooled_model.py` adds a **forward test** (fit before 2025-07-01, score 2025-26 + autumn 2026, a season no model saw): zero-shot without geography beats the site's own model at Renton (0.0236 vs 0.0249; persistence 0.0369, climatology 0.0689), Menominee (0.0074 vs 0.0093), Duluth (0.0070 vs 0.0101), Champlain (0.0031 vs 0.0063); pooled in-domain best at Storm Lake (0.0127 vs 0.0155); geography features hurt forward at Champlain (0.0068) and Renton (0.0255). Week-CV over all seasons: site-only and pooled now close (Renton 0.0225 / in-domain 0.0225 / trees 0.0219). Sammamish second opinion retrained: 6 Dec 69-81%, clear mornings 1-4%, north-end fog ~12% of practice hours vs proxy 38% (unchanged conclusion). Old results kept as `*_2023-25.json` | forward test above | — |
| **Extra weather stations for the lakes' wind and chop forecasts** (2026-12-07, user: do the new sensors improve wind/chop at Sammamish; anything similar at Whatcom). New sensors with wind: none on the water (PurpleAir has no wind; the SRA boathouse station has no feed). `research/lakes/wind_stations.py`: WSDOT's public map layer lists 24 CWOP/APRS stations around Sammamish (page uses 3) and 10 around Whatcom (page uses 4); findu history 2026-10-15 on fetched for all; WSDOT's own road stations (I-405 NE 195th, Renton airport, Lake Samish park-and-ride) keep only ~1 week of history in the Traveler API (1 Nov and 10/20/30 Nov empty), so they must be collected going forward. No Lake Whatcom buoy or public lake wind record found (WWU/City searched). `research/lakes/wind_extra_stations.py` (truth: Sammamish buoy vs the page's M3 correction; Whatcom lake-level home stations; ridge on standardised live anomalies, week CV, 1194 buoy hours): Sammamish +1 h RMS forecast only 1.269, buoy 2 h late 1.214, + page stations 1.172, + all extra 1.155 (practice 1.160->1.148, windy 1.907->1.869); +3 h practice 1.179->1.146; one station (DW3422, Kirkland, 13.6 km) carries most of the extra gain; Renton's ASOS speed adds nothing. Chop is linear in the wind (Hs = kH U), so the same percentages. Whatcom: the target's own last reading dominates; extra stations do not help consistently (all-extra worse, GW1826 at Agate Bay -3%). **Found: the published live correction hurts.** `research/lakes/whatcom/live_correction_check.py` and the page method in wind_extra_stations: Sammamish page method at the buoy +1 h 1.55 vs 1.27 forecast only (acts in 1/3 of hours: 1.57 -> 2.20 there; windy 2.09 -> 2.58); Whatcom at Agate Bay +1 h 1.34 vs 1.02 without correction. Causes: weights from each station's self-prediction (a stuck sensor predicts itself), near-dead anemometers FW6124 (0.05 m/s mean since 10-15) and GW1372 (0.12) clamped to ratio 0.3, a plateau station 120 m up given the largest weight. `forecast_buoy.json` (no fetch script before) is now extended by wind_extra_stations.buoy_forecast with a units check. Fix not yet made (STRUCTURAL_ISSUES S22) | CV above | — |
| **Lake pages' live wind correction refitted (S22 fixed)** (2026-12-07, user: "Yes, fix it"). `research/lakes/live_correction.py` mirrors the page exactly (forecastAt's 3-point blend with the buoy correction, from the forecast archive at the points; station = mean of the last 65 min, buoy 90-150 min old; anomaly in units of its spread; stations under 0.3 m/s mean left out) and fits per-lead ridge weights (no intercept) to the target; page applies k = clamp(1 + delta/max(P, 1 m/s), 0.3, 3) lake-wide, fading 6-8 h; stuck-sensor guard on the page (3 h calm while forecast >= 2.5 m/s). Gate: >= 2% better than the plain forecast at 1-3 h in week-out CV. **Sammamish** (target the buoy, 1258 h, 2026-10-15..12-07): +1 h 1.221 -> 1.098 m/s (-10%), +3 h -7%, +6 h -4% (page stations alone -8%/-5%); weights led by DW3422 Kirkland and the buoy's late reading, EW8450 negative (plateau decoupled from the lake), GW8062 small; GW1372 left out (0.12 m/s mean). **Whatcom** (lake-level stations leave-one-out): +1 h -0.3%, worse later -> correction **off**, page says why; FW6124 and EW7158 left out (FW6124 read 5 mph on 12-07, so intermittent, not dead). `index.html` `nowcastAnomaly()` (old method kept when calibration has no `live`); DW3422 added to relay/lakes.json (Worker and relay read it from main). Site d1fcd00 | backtest above | — |
| **MADIS public archive for the lakes' station history** (2026-12-07, user: the email has the answer). MADIS Support: public anonymous access (no account; FTP gone). Probe: the 2024-01-15 15Z mesonet file (24.6 MB, netCDF3) has 47 stations in the Sammamish box (APRSWXNET + MesoWest/WSDOT) and 14 at Whatcom (incl. TSAMI, the WSDOT Lake Samish station whose Traveler API keeps a week). Whole files 2023-now would be ~850 GB, so `research/lakes/madis_archive.py` uses the public viewer's box query (3 h/query, ~40 KB, ~30 s server time; 5 s gap; 3 failures stop; STOP file; resumes from progress.json; newest first; `--seasons` Oct-Mar). Test day: 3109 records, 27 stations incl. G8062, G1372, E8450, D3422, KRNT 5-min. Sammamish fog seasons started in the background 2026-12-07 (~1450 queries per season, ~14 h). Uses waiting on it: refit the live wind correction over several seasons (not 7 autumn weeks); the north-end fog label and second opinion over 3 seasons; Whatcom's correction with years of station data | running | — |
| **Encoder-only transformer for lakeshore fog** (2026-12-08, user: a transformer without the decoder). `research/lakes/lakeshore/encoder_model.py`: 15 hourly tokens (12 h observed up to issue + 3 h forecast; obs, forecast, water minus air, Saunders mixing excess, hour of day), a classification token with day of year, d=32, 2 layers, 4 heads (~18k parameters), no geography; trained on every Oct-Mar hour before 2025-07-01 at the 7 lakeshore sites (35k samples, early stop on Jan-Jun 2025), 5-seed ensemble; scored on pooled_model's forward 4-9 am checks (7802, fog 4.0%). Brier skill against persistence, all sites: current hand-feature logistic 0.373, transformer 0.409, logistic on the same flattened tokens 0.415, boosted trees on the same tokens 0.469. The gain over the current model is the 15-hour window and 4x samples, not attention; trees best at the three foggy sites (KFFC, KRNT, KSLB), tied or slightly worse at the near-fogless ones. Block bootstrap (4000 resamples of whole site-days, 1469, and site-weeks, 246; Brier differences): trees beat the current model (+0.0022, 95% [+0.0010, +0.0035], both block sizes); the transformer's gain over the current model is not significant (+0.0008 [-0.0006, +0.0023], 87-88%); transformer = same-input logistic (-0.0002 [-0.0015, +0.0012]); trees over the transformer borderline (98% day blocks, week interval touches 0). Leaving out any one site, trees stay first (skill 0.39-0.48); without Atlanta (KFFC) the transformer falls behind the token logistic. Verdict: attention adds nothing at this data size (~800 fog hours); the useful finding is boosted trees on the raw 15-hour window. Not on Sammamish itself (not in the lakeshore set). Results data/local/lakeshore/encoder_results.json, every forward prediction encoder_predictions.csv; samples cached in encoder_cache.pkl (run ~30 min cached) | done | — |
| **Window trees on Sammamish's open-water fog** (2026-12-08, user: try Sammamish). `research/lakes/sammamish/window_trees.py`: boosted trees per target on 12 past hours (Renton visibility/fog/ceiling/rain, score z, buoy air 1 h late, optionally the buoy fog detector 1 h late) and 6 forecast hours (z, hours from sunrise, dew-point depression, wind, low cloud, visibility, water minus air, mixing excess), on exactly fog_filter.py's test (label: detector >= 50%; fit 2023-24, score every Sep-Mar hour of 2025-26, 8762 issues, 2193 at 4-9 am; day/week block bootstrap). Fog in next 3 h, Brier: model alone 0.0540, page filter (live now) 0.0526, trees on the same live readings 0.0511 (not significant, 73%; at 4-9 am the filter is better, 0.0750 vs 0.0828, 96%); filter with buoy humidity 1 h old 0.0458, trees with it 0.0374 (significant at leads 1-3 h and next 3 h, day and week blocks; 4-9 am 0.0653 vs 0.0561). Verdict: no gain with what the page reads live; an 18% gain if the buoy's humidity reached the page. Caveat: the label is the buoy detector, built from that humidity, so a model reading the detector's history is partly predicting its own label (cf. S22); the Marymoor camera is the independent check before any adoption. Results data/local/sammamish/fog/window_trees.json | done | — |
| **Camera as the fog reference: audit of the proxy labels** (2026-12-08, user: the fog label should be based on the camera; the buoy can lie). The Marymoor field camera serves only the previous day (no archive): record 2026-12-02 on, 6 days (lakes-data branch, copied to data/local/sammamish/marymoor_cam/camera/). `research/lakes/sammamish/camera_vs_sensors.py`, hourly, camera fog (>= half the labelled frames) or clear (none), mixed left out: buoy detector (open-water label) 10 hits, **13 misses**, 1 false alarm, 74 both clear; river label (north) 16 hits, 5 misses, 1 false alarm. Checked on the horizon strips: 5 Dec 07:10-08:00 shallow fog over the field (detector 0.28-0.48, river label clear); 6 Dec fog 03:00-07:00, a thinning 07:00-08:00 the camera labels clear, dense fog 08:10-11:00 (detector 0.9 throughout). Part of the misses is place (camera ~1 km north of the lake, buoy in the south half). Consequence: every fog model so far (detector, chain, filter, trees) is fitted and scored on a proxy (STRUCTURAL_ISSUES S23). Plan: the camera's hourly label as the reference; as days accrue, fit P(camera fog | detector, river, Renton) and use it to re-label 2023-26 softly before training; score every fog model against the camera. Windy.com's archive ruled out (no documented API archive; free tier link/embed only; Professional 9,990 EUR/yr). **Three camera sites as the label (2026-12-08, user: use all three; keep our own copy of the field camera):** site `relay/wsdot_cam.py` + `.github/workflows/wsdot-cam.yml` records WSDOT 520vc01225 (Marymoor Park, far view) and 520vc01169/01183/01184 (W Lake Sammamish Pkwy exit) every 10 min, Sep-Mar, numbers + a grey far-view strip, self-chaining ~5 h 40 min runs (kill switch: disable 'WSDOT lake cameras'); field camera strips now all day; `research/lakes/sammamish/sync_cameras.py` copies both records into data/local weekly (laptop keepalive) and pushes the backup; `camera_label.py` combines the sites (field: eye-set thresholds; WSDOT: far/near sharpness against its own 21-day clear reference, fog < 0.35, clear > 0.70, provisional until fog days overlap the field camera); `camera_vs_sensors.py` audits the proxies and scores the page's lines on it: so far 21 issues on 5 days (8 foggy): fog in next 3 h Brier open model alone 0.094, open live filter 0.082, north hard start 0.290, north live filter 0.120, camera persistence 0.143 (far too few to rank; re-run as days accrue) | in progress | — |
| **Fog in space: high ground as an early warning of valley fog** (2026-12-08, user: fog seen descending the Sammamish Plateau may warn of valley fog). Historical test on Renton's METARs (`research/lakes/sammamish/stratus_lowering.py`, Oct-Mar 2023-26): of 61 fog onsets, 36 came after a ceiling at or below 500 ft (cloud on the hills, the plateau ~400 ft above the valley) in the 3 h before (top-down), 23 from clear or high cloud (bottom-up), 2 after 500-1500 ft. From hours without fog (18-09 h), fog within 3 h: 26% with the ceiling on the hills (n=344) against 2.3% overall (n=8996); ceilings 500-1500 ft gave 0.5-0.7%; cross-validated Brier at 3 h 0.0190 with the ceiling against 0.0207 without (climatology 0.0224). (First run read the file's Pacific times as UTC, shifting the 18-09 h window by 8 h: 19% / 1.6%, published for about an hour on 2026-12-08, corrected the same day.) **On the page since 2026-12-08:** lake.json `fog.cloud_warning` + index.html renderFog: a 'Cloud on the hills' note when Renton's base is <= 500 ft, no fog, no rain, 18-09 h. Cameras for the spatial picture: the City of Sammamish's plateau cameras (Sahalee Way at NE 37th, offline 12-08; 228th Ave NE at NE 25th, 12th, 4th; 228th Ave SE at SE 16th, Issaquah-Pine Lake Rd) added to the site's camera recorder (`relay/wsdot_cam.py`, group plateau; same Action and kill switch); the field camera now also measures the hills behind its treeline (`c_hills`, the plateau's edge). `camera_label.py` keeps them as high-ground sites outside the valley label; `fog_spatial.py` counts top-down vs bottom-up onsets, high-ground spells reaching the valley, and fits the warning once 8 valley onsets have high-ground readings (0 so far). Renton's obs file (obs_KRNT.csv) ends 2026-12-06 and needs a refresh before the ceiling joins the live warning | in progress | — |
| **Fog camera network: forecasting fog at one place from visibility drops at others** (2026-12-08, user: pull traffic cameras and home weather stations across greater Seattle east to SR 203; proper machine learning, several approaches; then a physics-informed model for the place we need). **Recording (no agency keeps an archive):** site `relay/cam_network.py` + `.github/workflows/cam-network.yml` measure 532 cameras every 10 min (WSDOT 302, Seattle 77, Redmond 63, Issaquah 44, King County roads 38, Sammamish 8; 494 until the King County cameras joined on the first evening; sea level to 433 m; list `relay/cameras.json` from `research/lakes/camnet/build_catalogue.py`, one camera per ~1.3 km per source, every camera within 9 km of the lake; Bellevue serves video only) and save numbers only (six band medians, sharpness, spread; no images) to the `cams-data` branch `net/<date>.csv`, plus ~140 public weather stations hourly from NOAA MADIS (`stations/`). ~3 MB a day, Sep-Mar, self-chaining; kill switch: disable 'Fog camera network' in Actions. Local copy via `sammamish/sync_cameras.py` -> `data/local/camnet/`. **Models, on the sensors that do have a history** (`camnet/fog_network_ml.py`; 13 Puget Sound airports, IEM 2018-26 via `fetch_airports.py`, 547k Sep-Mar hours not in fog; fit to 2024-06, tune 2024-07..2025-06, test 2025-07 on, 88k hours; target fog within 1/2/3 h; Brier skill against a node-month-hour climatology). Place with its own visibility sensor (A), 2 h: own readings logistic 0.122, own trees 0.179, + network summaries logistic 0.135, **network trees 0.216**, + physics terms 0.221, node-attention transformer 0.219. Place with a weather station only, as the lake (B), 2 h: own logistic 0.055, own trees 0.077, network logistic 0.088, **network trees 0.167** (average precision 0.19 -> 0.33; alert at the tuned threshold catches 64% of onsets against 45%, 73% against 80% false alarms), physics 0.170, attention 0.159. Day-block bootstrap: network over own significant in both (B: +0.0023 [0.0017, 0.0030]); physics terms (Brunt square-root-of-time cooling to saturation, upwind-fog arrival time, cloud base time to ground) +0.0001, significant only in A; attention against trees not different. Leave one airport out (B, a place never seen): network trees beat own-weather trees at 10 of 13 (median skill 0.061 -> 0.140, average precision 0.17 -> 0.30); Renton, 16 km from the lake, -0.07 -> 0.15 (AP 0.10 -> 0.41). One airport (PLU) is badly over-forecast unseen (-1.5): a new place needs its own calibration, which at the lake means the camera. **At the lake** (`camnet/lake_apply.py`: the airport-trained B models given GW8062's weather and all 13 airports; `camnet/lake_network_pred.csv`): 53 camera-clear hours on 6 days with 1-4 fog onsets; Brier at 3 h 0.062 (network) against 0.070 (constant), probabilities ~3x higher before fog than otherwise. A first look, not a validation. **Scored properly for a rare event** (2026-12-09, user: a hit rate means nothing without the base rate; `camnet/verify.py`, re-scoring the saved predictions `fog_network_pred.npz`; test year, fog within 2 h, base rate 2.7% of hours not in fog). Weather station only (B): ROC area nearest-airport rule 0.750, own trees 0.901, network trees 0.940 [0.934, 0.946]; precision-recall area 0.124 / 0.193 / 0.331 (4.6x / 7.1x / 12.1x the base rate); at the alert threshold tuned on the year before, equitable threat score 0.104 / 0.143 / 0.216 [0.200, 0.236], hit rate 0.42 / 0.41 / 0.63 at 6.8% / 4.3% / 4.7% false-alarm rate, precision 15% / 21% / 27%; by event, 50% / 53% / 74% of the 1,306 onsets warned (median 2 h ahead), 26% / 29% / 40% of alert episodes followed by fog, against 12% and 3% for random alerts at the same alert rate. A place never seen in training (U): network trees ROC 0.919, precision-recall area 0.224 (8.2x), ETS 0.168 [0.150, 0.186], 62% of onsets warned, 36% of episodes right, against own trees 0.887 / 0.156 / 0.114 / 56% / 25%. Probabilities reliable in B (reliability term 0.0001 of 0.0265 uncertainty). **Station positions** are published: MADIS returns latitude, longitude and elevation per station (`camnet/madis_region.py`, the relay's `stations_meta.json`; 144 stations in the box so far, 7 road-weather stations and the airports with visibility). MADIS's viewer returns only 120 minutes per request: the Sammamish archive had lost one hour in three, now being refilled (STRUCTURAL_ISSUES S25). **A physical field between the stations** (2026-12-09, user: a continuum between the discrete points, filled with terrain and water; `camnet/terrain.py`: USGS 3DEP 250 m tile 46.9-48.3 N, valley depth, water share within 2 and 10 km; `camnet/fetch_water.py`: Tacoma tide station water temperature 2018-26; `camnet/field_interp.py`): temperature and dew point = network mean + regime coefficients (height, valley depth, water; switched by a night-cooling index, a day-mixing index and water minus air; bounded by physics) corrected each hour by the stations, + distance-weighted remainder. Leaving each station out. Lake Sammamish home stations (26, ~3 km apart, 586 test hours Nov-Dec 2026), mean absolute error: temperature nearest 0.80, distance-weighted 0.69, hourly lapse rate 0.55, full field 0.57, trees on the same ingredients 0.57 C; dew point 1.05 / 0.85 / 0.77 / 0.81 / 0.82; near-saturation (T - Td <= 1 C, base rate 47%) ROC area 0.848 distance-weighted, 0.868 hourly lapse. Height is worth ~18% there; the valley and water terms are not yet distinguishable (one wet autumn of training). Airports (13, ~30 km apart, 7,459 test hours): temperature 0.97 distance-weighted, 0.95 field, 0.88 trees; dew point 0.83 distance-weighted against 0.89 field: at that spacing the terrain between airports explains little and plain distance weighting is as good. Cloud base treated as a level deck (height above sea level minus the place's own height) against interpolating ceilings: error 653 -> 522 m, ceilings at or below 150 m (base rate 9.2%) ETS 0.09 -> 0.26, ROC 0.744 -> 0.782. Fog at a place with no sensor at all, from the field alone: fog now (base rate 4.9%) ROC 0.872 nearby-fog rule, 0.925 field trees, precision-recall area 0.43 -> 0.48 (9.7x), ETS 0.30 -> 0.32; fog within 2 h (2.8%) ROC 0.752 -> 0.876, precision-recall area 0.126 -> 0.192 (7.0x), ETS 0.111 -> 0.148; the physical T/Td field adds nothing over distance-weighted T/Td there. A third network (every station with a position, ~125, `--set homes`) runs once the regional archive has 200 hours. **Picture of the field** (`camnet/fog_field_map.py`, user 2026-12-09): the no-sensor fog model asked on a 2 km grid for three hours of one night, the airports' own reports on top (`data/local/camnet/fog_field_<night>.png`). For the map the trees are not given the point's own terrain numbers (13 airports would only be memorised; terrain enters through the cloud deck against the ground and the T/Td fields); leaving airports out, that costs ROC 0.923 -> 0.921, precision-recall area 0.463 -> 0.441. Scored at airports only; between them it is extrapolation. **Cameras as nodes** (`camnet/camera_nodes.py`): each camera's far-to-near sharpness against its own clear reference (as `camera_label.py`), then fog at a camera within 1-3 h from the other cameras (nearest 8, fog share by distance and by higher/lower ground, the field's T - Td); fits once 28 days, 8 fog nights and 150 onsets exist; mechanics checked on a synthetic record only. **Runs by itself** (`camnet/auto_analyse.py`, started weekly by the laptop keepalive): each analysis re-runs when its data has grown by its step, writes `data/local/camnet/reports/latest.md`, commits the private backup; kill switch: the empty file `data/local/camnet/AUTO_OFF`. **Modern Hopfield network** (`camnet/hopfield.py`, `camnet/fog_hopfield.py`, user 2026-12-10: try modern Hopfield networks for the nowcast): the forecast is read from a memory of past hours (key = a learned encoding of the place's and its neighbours' readings, value = whether fog followed; one update step of the continuous Hopfield network, which is an attention look-up over stored data; the memory is stratified with weights, and a query's own night is hidden while fitting). Regime B, fog within 2 h (base rate 2.7%), net-gbt's samples, split and inputs, as ROC area / precision-recall area / ETS: net-gbt 0.940 / 0.331 / 0.216; net-attn 0.939 / 0.323 / 0.211; mlp (the same encoder, no memory) 0.936 / 0.324 / 0.216; hop (memory only) 0.936 / 0.313 / 0.213; hop+mlp 0.936 / 0.321 / 0.213; hop-raw (nothing learned, raw patterns) 0.884 / 0.179 / 0.132; hop-grow (memory extended each test month, no refit) 0.936 / 0.311 / 0.209; net-gbt+hop (trees given the look-up) 0.937 / 0.325 / 0.219. Day-block 95% intervals of the difference to net-gbt in precision-recall area: hop -0.034..-0.003, hop+mlp -0.027..+0.004; no Brier difference. So on a six-season record it equals the other neural models, sits just under the trees, is the best calibrated (reliability 0.0000 against 0.0001-0.0003), and its memory adds nothing over its own encoder; unlearned analogs are far worse; the look-up is diffuse (largest single weight under 1%), so it does not name a handful of analog nights. **Short record** (`--regimes S`: fitted only to a window of the fitting period, test period unchanged; ROC / precision-recall area): 4 weeks (8,096 hours, 239 fog-followed): trees 0.882 / 0.150, hop 0.884 / 0.168, hop with keys learned on all years and only the window in memory 0.937 / 0.322; 8 weeks: 0.901 / 0.191, 0.896 / 0.199, 0.937 / 0.322; 16 weeks: 0.927 / 0.275, 0.917 / 0.235, 0.938 / 0.327; one season: 0.932 / 0.286, 0.918 / 0.242, 0.938 / 0.327; two seasons: 0.937 / 0.315, 0.928 / 0.279, 0.937 / 0.328. So a young network lacks the metric, not the memory: fitted to weeks, hop is no better than trees after 8 weeks, but with keys learned on a long record four weeks of memory give the full score. That is the use for the cameras (keys from a long record on inputs the cameras also have, memory from the cameras' own weeks; no refit as nights arrive): not built yet, it needs the airports' and the cameras' inputs in one layout. Wired in: `camera_nodes.py` models hop and hop-grow (synthetic record only: 1 h ROC 0.937 / precision-recall area 0.504 against the trees' 0.954 / 0.442), and the automatic run's airports stage (`fog_hopfield --regimes B`). The look-up over ~55,000 stored hours is the cost (regime B: 70 min on the laptop, most of it look-ups). **A place never seen** (`--regimes U`: fitted and its memory stored without the place, 13 refits, 178 min with regime S; 88,461 test hours, 1,306 onsets; 2 h, ROC / precision-recall area / ETS): hop 0.903 / 0.179 / 0.134 against net-gbt 0.919 / 0.224 / 0.168 and own-gbt 0.887 / 0.156 / 0.114; paired day-block 95% interval of hop minus net-gbt in precision-recall area -0.057..-0.037, ROC -0.020..-0.012; the trees lead at 12 of 13 places. Onsets warned 48% against 62%, episodes followed by fog 33% against 36%. It is also over-confident there (Brier skill -0.007 against +0.085; highest tenth of forecasts 28% forecast, 16% observed; mean forecast 10% at 0S9 and SHN where fog followed 4-5% of hours); a likely cause, not tested, is that a memory holding none of the place's own hours cannot carry its base rate. So for a new place the memory must hold the place's own hours (the short-record case above) or the output needs a local calibration; hop is not the model for an unobserved point. Results `data/local/camnet/fog_hopfield.json`, `fog_hopfield_pred_U.npz`; regime A not run. **What limits the airport forecast** (`camnet/fog_diagnose.py`, user 2026-12-10: why are the scores what they are; net-gbt's saved regime B test forecasts cut by what the network could see, no refit; `fog_diagnose.json`): (1) not the learner: trees, transformer, plain network and Hopfield lie within 0.02 of precision-recall area, and the physics terms add 0.002; (2) not the length of record: two seasons give 0.315 of the six-season 0.331; (3) fog is smaller than the network: with one airport in fog, another 0-15 km away is in fog 49% of the time, 15-30 km 35%, over 80 km 25% (base rate 3-5%), and the median nearest neighbour is 16 km; 36% of onset hours come with no fog reported anywhere (38% of them warned) and 42% with the nearest fog over 30 km, while the 7.5% with fog within 15 km are warned 87% of the time; (4) the surface readings cannot say which saturated hours fog: 80% of onset hours start with a dew-point depression of 0-1 F, but only 8.7% of such hours (11.8% calm at night) are followed by fog, and inside that set the ROC area is 0.85; what decides it (cloud cover and long-wave loss, depth of the cold layer, wind just above, deposition) is not observed; even the place's own visibility and cloud base (regime A) raise the precision-recall area only to 0.40; (5) the label is flickery: 37% of onset hours begin an episode of one hour, warned 54% against 72% for episodes of four hours or more. For scale: the published NWP fog diagnostics score ETS under 0.05 and POD 5-25% (Zhou, DiMego & Gultepe 2010, in the literature report), against 0.22 and 63% here. So the limit is what is observed (surface only, 16 km apart, no column, no areal truth) and partly the question (any fog in a point-hour, scored at airports, none at the lake), not the model. **What would raise it, in order:** dense visibility truth (the cameras, 1-2 km apart: the 15 km case above); the column (HRRR analyses or soundings/aircraft profiles for the inversion and cloud cover; satellite fog and low-stratus at night for areal truth and labels); a target that matters and can be forecast (fog lasting through the practice window at the lake, not any point-hour); truth at the lake itself (the camera label, building since December). **Rowing target, cloud pulls, resources (2026-12-10, user: soft threshold for fog that impedes a practice for 10+ minutes, 30 m as the floor; station pulls in the cloud; never grind the laptop again):** `impairment.py` turns visibility into a 0-1 practice impairment (soft steps at 30/110/200/400 m, held 10 min by a soft minimum; values chosen, CALIBRATION_REGISTER). `fog_soft.py` scores it on the airports (regime B inputs, 2 h, test 2025-07 on, 88,455 hours): 1.04% of hours reach 0.08 (under 1/4 mile for 10 min), against 2.72% for the old label; only 38% of old-label fog hours reach it. Trees fitted to the soft target (Poisson loss) skill +0.100 over place-month-hour climatology, event ROC 0.944 / AP 0.174 / ETS 0.144; the old yes/no forecast rescaled +0.104 / 0.945 / 0.180 / 0.121. No gain from the soft target at airports, because there it is nearly yes/no: 11 of 13 airports never report below 1/4 mile, so their impairment tops out at 0.10; only SEA, TCM, GRF and BFI reach 0.2 or more. The 30-400 m range that matters for a crew is visible only to cameras (or ASOS one-minute extinction data). `camera_nodes.py` now also writes a soft camera label (Koschmieder visibility from the band ratio, 200 m span assumed): 3 days, 6,798 camera-hours, 5.9% at 0.05 or more, 0.8% at 0.2, none at 0.4. Column: `fetch_column.py` pulls the Open-Meteo archive of HRRR/GFS output (clouds, model visibility, boundary layer, 975-850 hPa temperature and humidity, winds) for the 13 airports, Sep-Mar since 2018 (profile from about 2021); `fog_soft.py` tests it against net-gbt refitted on the same rows (2 h, test 88,368 hours): sky fields (all seasons from 2018-09) AP 0.335 -> 0.357, paired 95% interval +0.012..+0.032, ROC 0.940 -> 0.943, ETS 0.225 -> 0.234; full column (profile from 2021-03; boundary-layer height empty in the archive, dropped) AP 0.312 -> 0.345, interval +0.019..+0.046, ROC 0.937 -> 0.941, ETS 0.210 -> 0.226. In the saturated hours (dew-point depression 0-1 F) ROC 0.848 -> 0.862: the column helps but does not settle which saturated hours fog. On the soft target, trees + sky skill +0.118 (from +0.100), event AP 0.208 (from 0.174). The archive joins each run's first hours, so these gains are slightly kinder than a live forecast. **One-minute sensor truth (2026-12-11, user: "pull it"):** `fetch_asos1min.py` pulled the airports' one-minute extinction record (IEM; 7 of 13 airports have it: BFI, OLM, PAE, RNT, SEA, SHN, TIW; fog seasons 2018-09 on; 411 months, 74-83% of minutes, RNT 57%). Optical range = 3/sigma miles (register). It sees what the hourly reports cannot: of hours the reports call "under 1/4 mile", the sensor puts 40% at impairment 0.2 or more (about 200 m, fleet out of sight), 5% at 0.4 (about 110 m), and 24% never under 400 m for 10 minutes; of "1/4-1 mile" hours, 10% reach 0.2. But it stops at about 50 m (sigma never above 100 per mile), so 30 m itself is still unseen. `fog_soft.py --truth sensor` (test 38,624 hours at the 7 airports): impairment 0.08+ in 1.01% of hours, 0.2+ in 0.36%; Poisson trees + sky: 0.08+ ROC 0.954 AP 0.197 ETS 0.133; 0.2+ ROC 0.971 AP 0.162 (45x its base rate) POD 0.55 precision 0.12 ETS 0.104; skill on the value +0.068 (the yes/no forecast rescaled +0.118: the squared error rewards caution on rare dense fog). Writes fog_soft_sensor.json. Station history (MADIS) now pulls in a GitHub Action (charles-race-card `madis-pull.yml`, branch `madis-data`, `madis_cloud.py` in 25-minute slices; stop: disable the workflow or commit STOP to the branch); `sync_madis.py` merges it into data/local (tested 2026-12-10: 3 chunks, 16,590 rows). `resources.py` (below-normal priority, one heavy job at a time, waits for memory, threads from idle cores, chunk sizes from free memory, pauses under 0.8 GB, checkpoints) is wired into hopfield.py, fog_hopfield.py, fog_soft.py and each stage of auto_analyse.py; a rerun of the Hopfield study resumed from its saved pieces in 1 minute. **Against published scores (2026-12-11, user: compare to published models; `data/local/research_notes/Lake fog models and data fusion/published_scores.md`):** network trees, fog onset within 2 h: POD 0.63, precision 0.27, F1 0.38, CSI 0.24, Peirce 0.58, SEDI 0.78 (1 h F1 0.29, 3 h 0.44). Published short-lead F1 is 0.44-0.85, but all are state forecasts (fog at +h whether or not fog now), where persistence alone gives F1 0.79 at 1 h (Ankara); FogNet (Kamangir et al. 2021) at 6 h: POD 0.61, FAR 0.40, CSI 0.38, Peirce 0.59, against HREF 0.36 / 0.64 / 0.27 / 0.35; an XGBoost METAR study (Cerda Castillo 2025, unreviewed) IFR at +3 h F1 0.44-0.55 against TAF 0.15-0.31; NWP fog diagnostics POD 0.05-0.25, ETS < 0.05. On the base-rate-independent Peirce score, our 2 h onset equals FogNet's 6 h state forecast. No published onset-only scores found; scoring ours as a state forecast is not done. **Fog that is already there (2026-12-11, user: how well does it do on persisting fog?; `camnet/fog_persist.py`, `fog_persist.json`):** every season hour, in fog or not (569,603 samples, 4.0% in fog now; test 92,870 hours, 4,409 in fog), target fog AT t+L (the published definition), trees on the network inputs plus either a fog-now flag (B+now: the lake with its camera) or the place's own visibility and cloud base (A), against persistence and a place-month-hour-fog-now rate (markov); thresholds by ETS on the tuning year. All hours, F1 (POD / precision): +1 h persistence 0.706 (0.70/0.71), B+now 0.709, A 0.725 (0.75/0.70); +2 h 0.568, 0.609, 0.620; +3 h 0.476, 0.551, 0.564. ROC all hours 0.98/0.97/0.96 (A), persistence 0.85/0.77/0.72; Peirce A 0.74/0.63/0.59 against 0.69/0.55/0.45. In fog now, fog still there at +1/+2/+3 h in 71/57/48% of hours: F1 for persisting A 0.844/0.778/0.741 against always-persists 0.828/0.726/0.648; ROC 0.79/0.80/0.82 against markov 0.61/0.66/0.71. Clearing as the event (own threshold): F1 A 0.56/0.67/0.70 (POD 0.53/0.67/0.61, precision 0.60/0.68/0.82) against always-clears 0.45/0.60/0.69. A fog-now flag (a camera) gives nearly all of what the place's own visibility sensor gives (F1 within 0.02). Hourly airport fog is short-lived (37% of onset episodes last one hour), so persistence is weaker here than at Ankara (1 h F1 0.79 there, 0.71 here). With one threshold for all hours the forecast is cautious on new fog (clear-now POD 0.25-0.33); the onset model (net-gbt) is the one for that. **On a published benchmark (2026-12-11, user: compare apples for apples; `camnet/fetch_metar.py`, `camnet/bench_ltac.py`, `data/local/benchmarks/ltac/`):** the Ankara Esenboga benchmark (github.com/AtaSakik/esenboga-fog-nowcasting: 13 techniques, fog = visibility < 1000 m on a 30-min grid, threshold by CSI on 2019-22, test 2022/23-2025/26) rebuilt from the same IEM record; labels reproduce the published counts exactly (446 fog slots of 70,073; persistence CSI 0.652/0.458/0.321/0.230/0.168/0.129). Our trees (net-gbt's inputs and settings, or settings chosen on the validation seasons), CSI at +1..+6 h: own station 0.728/0.545/0.397/0.356/0.298/0.293, + 11 neighbours 0.701/0.552/0.430/0.345/0.327/0.282, against the published best 0.729/0.544/0.472/0.384/0.346/0.341 (LightGBM 0.729/0.544/0.467/0.384/0.346/0.297); day-block intervals about +-0.08, every published value inside ours. Equal at 1-2 h, 0.02-0.06 behind at 3-6 h, where the benchmark's 77 hand-built inputs and sequence models lead; the network adds nothing there (3 sparse neighbours at 33-37 km, the rest 150-240 km), unlike Puget Sound (16 km spacing). **Richer single-station inputs (2026-12-11, user: add the benchmark's inputs; `fog_network_ml.rich_features`, `camnet/fog_rich.py`, `fog_rich.json`):** for the target place only (25 weather inputs: absolute T, Td, humidity, wind components, calm, 1/3/6 h changes, cooling since the 12 h maximum, 6 h minimum dew-point depression and maximum humidity, wind mean and maximum, pressure and its 3/12 h change (airports' altimeter, pulled by `fetch_metar.py --fields "alti mslp"` into `airports_pressure/`), rain now and over 12 h, hours since sunset; 8 more at an airport: visibility minima and trends, fog share over 6/24 h, hours since fog, mist share). net-gbt refitted with and without, same samples and split (test 88,461 hours). Weather station only (B, the lake) PR-AUC / F1 at the tuned alert: 1 h 0.217 -> 0.240 / 0.291 -> 0.314; 2 h 0.331 -> 0.345 / 0.381 -> 0.406 (precision 0.27 -> 0.32, POD 0.63 -> 0.55); 3 h 0.390 -> 0.408 / 0.435 -> 0.449; paired day-block intervals of the PR-AUC gain [0.011, 0.035], [0.000, 0.027], [0.007, 0.028]. Airport (A): 0.318 -> 0.334, 0.397 -> 0.417 [0.012, 0.028], 0.439 -> 0.455. Pressure adds nothing (B 2 h without it 0.348). A small, consistent gain, about the size of the model sky fields' (0.335 -> 0.357); the two are tested together below. **Richer inputs + sky made the default (2026-12-11, user: "make default"; `camnet/inputs.py`, one definition for every study, `inputs.VERSION` in every checkpoint and saved prediction; commit 2fb593b):** net-gbt = the place's own weather + its memory/change inputs (pressure left out) + the model sky fields + the network; every study rerun one at a time (11:43-17:41; old results kept in `data/local/camnet/before_inputs_2026-12-11/`). Network study, 2 h, PR-AUC before -> after: B 0.331 -> 0.376 (1 h 0.217 -> 0.253, 3 h 0.390 -> 0.428; Brier skill +0.167 -> +0.199), A 0.397 -> 0.426, own trees B 0.193 -> 0.233, a place never seen (U) 0.224 -> 0.255 (better at 8 of 13 places, worse at BFI, GRF, PLU by 0.01-0.04). The B gain (+0.045) exceeds either part alone (rich +0.014, sky +0.022): they add. Verify, B 2 h: POD 0.61, precision 0.31, ETS 0.239 (from 0.216), 74% of onsets warned, 43% of alert episodes followed by fog (40% before). Hopfield: B hop 0.313 -> 0.366 against net-gbt 0.376; U hop 0.179 -> 0.245 (ROC 0.922, Brier skill -0.007 -> +0.077, reliability 0.0014 -> 0.0006) against net-gbt 0.255: the over-confidence at a new place is mostly gone, the trees still lead. Short record, 2 h PR-AUC (trees / hop / hop with keys from all years): 4 weeks 0.205 / 0.215 / 0.368, 8 weeks 0.243 / 0.193 / 0.371, 16 weeks 0.309 / 0.273 / 0.378, one season 0.327 / 0.290 / 0.377, two 0.348 / 0.308 / 0.376: the pre-trained-keys result holds (four weeks of memory give the full score). Soft target on reports, event 0.08+ PR-AUC: Poisson trees 0.174 -> 0.192, + sky 0.208 -> 0.221. On the one-minute sensor (test 38,624 hours, 0.2+ in 0.36%, about 140 hours, so noisy): Poisson + sky 0.08+ 0.197 -> 0.184, 0.2+ 0.162 -> 0.143 (ROC 0.971 -> 0.968); event x impairment trees 0.2+ 0.132 -> 0.163 (ROC 0.967), now the best there; changes of this size are within the sampling noise of 140 hours. Persisting fog, all-hours F1 for A at +1/+2/+3 h 0.725/0.620/0.564 -> 0.733/0.625/0.576 (persistence 0.706/0.568/0.476); B+now 0.709/0.609/0.551 -> 0.715/0.618/0.566; clearing F1 A 0.562/0.674/0.697 -> 0.576/0.665/0.726. Lake (`lake_apply`): the camera check now has 110 clear hours on 9 days with 6 fog onsets within 2 h (53 hours and 3 before, so not comparable): Brier network 0.038, physics 0.037, own weather 0.045, airport base rate 0.052; still a first look. **Station spacing, Puget Sound (2026-12-11, user: what makes it a paper, without waiting; `camnet/fog_spacing.py`, `fog_spacing_puget.json`; `fog_network_ml` now takes the region (AIRPORTS, TZ, LAT) as module settings, Puget Sound by default):** net-gbt's inputs without the model sky, fog onset within 2 h, every neighbour closer than R km hidden (summaries and the 8-node block from the nearest beyond R), same 13 targets, rows and split (test 88,461 hours, 2,410 fog-followed). Precision-recall area: own weather only 0.233; all neighbours 0.345 (ROC 0.944, F1 0.403); beyond 10 km 0.339, 20 km 0.339 (loss interval [-0.002, 0.015] and [-0.002, 0.015]), 30 km 0.329 [0.005, 0.027], 50 km 0.318 [0.012, 0.040]. So three quarters of the network's gain survives with no neighbour within 50 km (a regional signal), and nearer neighbours add a small, significant part; the median nearest airport is 16 km, so the regime the cameras would add (1-10 km) is not sampled here. **Iowa (2026-12-11, `fog_spacing.py --region iowa`, `fog_spacing_iowa.json`; 143 airports in Iowa and the bordering states, 2018-2026 from IEM, 30 Iowa targets spread by farthest point, nearest neighbour median 33 km, range 13-60):** test 211,678 hours, 2,325 fog-followed (base rate 0.011). Precision-recall area: own weather only 0.125; all neighbours 0.337 (ROC 0.954, F1 0.381, ETS 0.230); beyond 30 km 0.328 [0.001, 0.019], 45 km 0.323 [0.001, 0.025], 60 km 0.303 [0.023, 0.044], 90 km 0.265 [0.055, 0.093], 130 km 0.254 [0.065, 0.103]. The loss grows steadily with the hidden radius: 7% of the network's gain over its own weather is lost without neighbours inside 45 km, 16% inside 60 km, 34% inside 90 km, 39% inside 130 km. Six tenths of the gain is still there with no airport within 130 km, so on flat ground as in Puget Sound most of what neighbours give is regional; the nearest tens of kilometres add a small, significant part, and below the 13 km closest pair the airports say nothing. The Iowa camera pull (cloud, `iowa_cams.py`) is rate-bound at one request a second, so since 2026-12-12 it takes the foggy days first (`iowa_dates.py`: 72 of the 2024-25 season's 182 days had a camera airport at or below 1 mile, 54 more at or below 3 miles). **Water nodes (2026-12-11, user via a side chat: mixed sensor types, starting with water temperature; `camnet/fetch_water_net.py`, `camnet/fog_water.py`, `fog_water.json`):** NDBC buoys and shore stations (New Dungeness, Angeles Point, Port Townsend, Friday Harbor, Port Angeles, Tacoma, with Point Wells, Carr Inlet and Hansville holding under 1,800 hours; Seattle has no water record after early 2019 at NDBC or CO-OPS) and King County's Lake Washington and Lake Sammamish buoys (archive offered from 2008 for water, 2000 for Sammamish weather; 2018-22 now pulled with `sammamish/fetch_buoy.py`). Inputs from the nearest node within 25 km (water temperature, water minus the place's air, wind over the water, water-side air minus water, distance) + median Sound water minus the place's air. 10 of 13 airports have a node within 25 km; 53% of test rows have a reading. net-gbt with and without, 2 h: B 0.376 -> 0.371 (gain interval [-0.011, 0.001]; at the places near water [-0.006, 0.011]), A 0.426 -> 0.421 ([-0.010, 0.001]; near water [-0.007, 0.007]). No gain: at airports the water stations add nothing the network and sky do not already carry. So step 2 of the side chat's plan (sensor-type tokens in net-attn, trained with the Great Lakes) is not started; water may still matter on the lake itself (steam fog), which needs the camera label to test.  **Not yet:** a real camera-network result (needs the record), the home stations as forecast nodes, a lake calibration on the camera label, the Hopfield keys pre-trained for the cameras, anything on the page. | in progress | — |
| **New data used: PurpleAir slopes, the evening river gap, camera fog labels** (2026-12-05). `research/lakes/sammamish/fetch_purpleair.py` (user's read key in `data/local/keys.env`): 65 outdoor sensors in the lake's box, hourly temperature and humidity 2026-10-08 to 12-05 (`data/local/sammamish/purpleair/`, index and position only; 366k of 1M points spent). `research/lakes/sammamish/cold_pool.py` screened evening predictors of the north end's 5:00-7:30 fog (44 mornings with two or more dry hours, 23 foggy; week-out CV): the PurpleAir cold pool (median of 17 sensors at 450-600 ft minus the 2 north sensors under 100 ft, less its afternoon median) did not help at any evening hour (21:00: 0.223 against 0.205 recalibrated chance; 1 F resolution, sensors by houses; fog and no-fog medians -0.5 and -1.0 F); GW8062's gap (lake minus river air) did. `fog_window.py evening_gap()` → lake.json `north_fog.evening_gap`: issued 19:00-03:00, the next morning's 4-10 h north score zn' = k0 + k1 zn + k2 gap (k0 -2.98, k1 0.848, k2 0.415 per C); hourly Brier 0.131 against 0.165 (CV); 5:00-7:30 issued 21:00 0.134 against 0.184 (CV, 33 dry mornings); at 18:00 it made things worse (0.174 vs 0.165), so not used. Page applies it with a live note. Early December it lowers the false alarms (4 Dec 66 → 43%, 5 Dec 62 → 36%) but also 2 Dec's fog (52 → 33%): that fog formed from cooling after midnight (gap 4.2 C at 21:00, 5.3 at 2:00). `research/lakes/sammamish/camera_fog.py`: per-frame fog / clear / unknown from the time-lapse (night: infrared treeline bright and contrast gone; day: contrast < 0.55) → `marymoor_cam/camera_fog.json`; agrees with the north label on 2, 3, 4 Dec (12-05 not yet on lakes-data); thresholds provisional | CV above; page tested locally with the switch forced on (north hours shift, note shown, no console errors); site 4a9b592 | — |
| **North-end fog nowcast for the hour before practice; relative readings** (2026-12-05, user: the page is read from a few minutes to an hour before practice for the next few hours; the night-before chance matters little; use relative readings). `research/lakes/sammamish/north_nowcast.py`: issued each hour 4-9 h on 45 mornings since 2026-10-12, target the north label in the next 1-3 h (238 checks; week-out CV). The page as it was barely beat persistence (fog at some point in the next 3 h: Brier 0.095 vs 0.097; usual rate 0.257) and was worse than the usual rate when fog was forming or lifting (26% of checks: 0.266 vs 0.307; third hour 0.333 - it holds fog too long). Relative readings: the river air's 3-h fall (d_gap3) with the gap helps most (logistic screen 0.058; where the state changes 0.178); PurpleAir relative readings (valley sensors' 3-h cooling, slope-minus-valley change, humidity rise) add little or nothing beyond it (0.059 with). In the page's form, lake.json `north_fog.nowcast_shift`: next 3 h north score zn + s0 + s1 (gap - 5) + s2 d_gap3 (s0 -1.82, s1 0.14, s2 0.47/C), tapered to 0 by 6 h ahead (display only): 0.066 vs 0.095 overall, 0.211 vs 0.266 where the state changes, third hour where it changes 0.183 vs 0.333. Page reads d_gap3 from the live feed (~6 h of GW8062 kept), no PurpleAir key needed. Camera against the proxy label, hour by hour: 2 Dec camera fog from 2:00, label from 4:00 (gap 5.3-5.8 at 2-3 h, rising); clear 3-4 Dec gap flat 4.1-4.7: MIN_GAP_C 6 likely a little high (4.8-5.2 fits all three; not refitted on three days). All scores are against the river-station proxy, not seen fog | CV above; page tested locally with the switch forced on (dgap3 from the live feed, note, no console errors); site ffce02f | — |
| **North-end nowcast: longer context and a light learned model** (2026-12-05, user's question). `research/lakes/sammamish/north_context.py`, same 238 practice-hour checks (week-out CV, fog in the next 3 h; page 0.095, 0.266 where the state changes): logistic page + gap + river air's change over 1 h 0.0525 (0.170), over 3 h 0.058 (0.178), 6 h 0.059 (0.186), 12 h 0.067 (0.205); adding 12-h max gap, hours saturated, 6-h wind, or all eight together 0.057-0.059; boosted trees on the 12-h sequence (36 numbers) 0.064 (0.213); strongly regularised logistic on it 0.080. More context or capacity does not help at ~45 mornings; the last 1-3 h carry the signal. Page unchanged (3-h shift kept: the 1-h change is noisier live at 5-min sampling and only marginally better) | CV above | — |
| **Physics nowcast, physics terms, mixtures of experts, soundings; Lake Washington as a test bed with seen fog** (2026-12-05, user's request). Data: King County's Lake Washington buoy (`fetch_buoy.py` now takes `BUOY=Washington` → `data/local/washington/buoy/`, met/hourly/profile 2023-26; profiles gitignored, 75 MB) with Renton airport's visibility on the lake's south shore (real fog labels); soundings (`research/lakes/fetch_soundings.py` → `data/local/soundings/`): Open-Meteo archived gfs_seamless (HRRR first day) model soundings 1000-850 hPa hourly at the north end and at Renton 2023-26, and Quillayute's 12 UTC (4 am PST) balloons from IEM (no radiosonde nearer; Sand Point's 915 MHz profiler with RASS ran 2001-07 only). `research/lakes/physics_nowcast.py`: projection of the shore air 1-3 h ahead (night: Brunt sqrt-time cooling, amplitude from the last 3 h's measured cooling, low-cloud scaling from the forecast; day: the forecast's warming; dew point capped at the air), then Saunders' supersaturation against the lake and the radiation-fog margin (cooling below the dew point). Week-out CV, practice-hour checks (4-9 h), fog in the next 3 h. **Lake Washington / Renton, seen fog** (3145 checks, 610 mornings Oct-Mar, fog 5%): persistence 0.0366, usual rate 0.0485; HRRR/GFS visibility forecast alone 0.0277; current readings 0.0293 (3-h changes add nothing); + forecast 0.0226; physics alone ~ usual rate (steam 0.047, radiation 0.048 - Renton's fog is not steam fog, and the radiation margin carries the dew-point spread's information, smoothed); physics terms, sun-gated or fog-now-gated two-expert mixtures add nothing (0.0225-0.0227); model inversion (975 hPa - 2 m) helps a little (0.0238 → 0.0226 on 1845 checks with soundings); Quillayute's 4 am balloon inversion (200-400 m above the ground minus the surface; 995 of ~1435 days) makes it slightly worse (0.0245 → 0.0253; coastal, 200 km away). **Sammamish north end, proxy label** (238 checks): statistical (page + gap + 1-h change) 0.0525; physics alone worse overall (0.092-0.21) but best where the state changes (23 cases: radiation margin 0.124, projected gap and humidity 0.179, against 0.285 statistical); physics terms 0.054; sun-gated mixture 0.058, fog-now-gated mixture 0.0514; model inversion and mixing height add nothing, the Quillayute balloon makes it worse (0.054 → 0.063) (the page's score already has inv925/inv850, the forecast visibility and Saunders' mixing). Nothing wired: no addition beats the page's 3-h shift by enough to justify the change on 45 proxy-labelled mornings. Foundation models: none found for station fog nowcasting (deep-learning visibility work is per-site: Informer, boosted trees, physics-informed lightweight ML) | CV above | — |
| **Charles wind findings re-run with the wind charged against the boat** (2026-10-08): `raceday.py` and `wind_scenarios.py` scale the crew's drag area to the boat (`card.wind_area`; `--unscaled-wind` for the old charge), `ReducedModel` default untouched. Masters eight at 4.23 m/s: 719 N denominator vs 261 N own resistance. Wind cost at 8 m/s now -26 to +155 s (was "up to 133 s", 57.5 s on today's code unscaled); re-steering for the wind 0.2-0.9 s at 4 m/s, up to 5.1 s at 8 m/s from 340 (was 0.1-0.5 s). RACEDAY.md finding and report row updated | `scripts/raceday.py`, `scripts/wind_scenarios.py`, `scripts/make_report.py`, `docs/RACEDAY.md` | SOURCES §176 |
| **Email replies recorded.** Kleshnev sent an elite M1x averaged stroke ([BR24], SOURCES §156, data gitignored); Buckeridge referred us to McGregor. Drafts of both follow-ups are in DATA_REQUESTS. | `docs/DATA_REQUESTS.md`, `docs/SOURCES.md` | — |

### [BR24] like-for-like tooling (one athlete, measured stroke)

| what | where | pinned by |
|---|---|---|
| **Channel calibration from the data**: seat zeroed at the catch, trunk relative to the seat at shoulder height (momentum fit 0.583 m), rower CoM travel 0.71–0.74 m. | `research/biorow/calibrate_channels.py` | SOURCES §156 |
| **The research model as his boat** at his 432 W: variants swap in his arc, trunk sweep, slide and drive fraction; the nearest reachable oarlock position is searched and reported. | `research/biorow/like_for_like.py` | SOURCES §158 |
| **Shape and momentum diagnostics**: speed and force timed from the catch; his force shape as the pull; the model's body re-timed onto his seat and trunk curves; the [CR06] finish study on his force. | `research/biorow/shape_br24.py`, `measured_body.py`, `finish_br24.py` | SOURCES §158 |

The measured stroke is commercial and stays in `data/local/biorow/`; every script prints derived numbers only.

| what | where | pinned by |
|---|---|---|
| **Handle power by its real definition** (sprint 1 #6): `mean_handle_power(boat, definition="handle")` dots the handle force, (1 − r_h/L) of the oarlock force on [F09]'s ideal lever, with the handle velocity. The default `"oarlock"` is unchanged for the frozen trainer. | `coxswain/crew/exertion.py` | `tests/test_crew_effort.py::test_handle_power_definition_is_the_lever_share_of_the_oarlock_one` |
| **NK LiNK export importer** (sprint 1 #8): `ingest.py session --export` reads CoxBox Core / SpeedCoach / CBGPS per-stroke exports into a session's `boat.csv`, keeping Empower oarlock fields. | `research/callmodel/ingest.py` | `research/callmodel/test_ingest.py::test_nk_export_round_trip` |
| **Blade depth from a measured vertical oar angle** (sprint 1 #2): `BladeDepth` with Grift's immersion curve; `zero_offset` and `reference` named and swept; `DynamicOarSimulator.blade_depth` (default `None`, arithmetic unchanged) reaches every slip-law path. Worth ≤0.2 IVV points on [BR24]. | `coxswain/crew/blade_depth.py`, `coxswain/sim/dynamic_oar.py` | `tests/unit/test_blade_depth.py` (8); SOURCES §162 |
| **On-water single-scull timing and the on-water driver** (sprint 1 #3): `OnWaterTiming` ([K05], predicts [BR24] and [CR06] to 0.006); `Boat(sequencing=)`; the driver study. The shared timing moves IVV <1 point. Research option, no profile. | `coxswain/crew/stroke.py`, `coxswain/boats/boat.py`, `research/biorow/onwater_driver.py` | `tests/unit/test_onwater_timing.py` (5); SOURCES §162 |
| **Kinematic-drive reference and the blade-law check** (sprint 1 #1 groundwork): his oar angle, blade depth and body prescribed ([CR06]'s architecture); and the slip law evaluated on his kinematics with no simulation, with the centre of pressure swept and his C_N against attack angle. | `research/biorow/kinematic_drive.py`, `research/biorow/blade_law_check.py` | SOURCES §162 |
| **Sourced blade options** (sprint 1 #5): [LB19] added mass beside Patton's (a sourced range), allowed with tier 2; strip integration across the span with the load at the centre of pressure; Coppel / [ST09] full-size tier 2 coefficients. All off by default, in the matched-torque cache key. Validation harness on [BR24] and [CR06], nothing fitted. | `coxswain/crew/blade_added_mass.py`, `coxswain/crew/blade_strips.py`, `coxswain/crew/liftdrag.py`, `coxswain/sim/dynamic_oar.py`, `research/blade/validate_blade.py` | `tests/test_blade_added_mass.py`, `tests/unit/test_blade_strips.py`, `test_blade_strips_sim.py`, `test_blade_coefficients.py`; SOURCES §163 |
| **Population drive law** ([K05] Fig. 1 digitised; hands' drive time law from the on-water population; reproduces [BR24]'s oar angle unfitted). | `research/k05/extract_fig1.py`, `coxswain/crew/drive_law.py`, `data/literature/k05_fig1_onwater.csv` | `tests/unit/test_drive_law.py`, `test_paper_reproduction_blade.py`; SOURCES §170 |
| **Drive law smoothed; blade added mass with hands on the handle** (cubic smoothing spline at the digitisation's ±0.03 m/s; `handle_torques`, coupled hull row with the oar prescribed; w_n-derivative consistency check). | `coxswain/crew/drive_law.py` `smooth_progress`, `coxswain/sim/dynamic_oar.py`, `research/crew/handle_added_mass.py` | `tests/unit/test_drive_law.py`, `tests/unit/test_handle_mode.py`; SOURCES §171 |
| **Blade immersion at the catch** (BioRow norms: wetting at w_n = 0, buried over 4° of oar travel; load × wetted fraction; added mass ∝ wetted height², F_a = −d(m_a w_n)/dt; population sweep). | `coxswain/crew/blade_immersion.py`, `coxswain/sim/dynamic_oar.py`, `research/crew/immersion_study.py`, `data/literature/biorow_catch_norms.csv` | `tests/unit/test_blade_immersion.py`; SOURCES §173 |
| **[K05] Fig. 1 completed** (handle force, recovery branches, boat acceleration; each checked against the paper's table) and the **population test** (population hands + body, `k05_body.py`); **physical turning points** in the drive law (`turning_progress`, default). | `research/k05/extract_fig1*.py`, `research/crew/k05_body.py`, `research/crew/k05_population_test.py`, `coxswain/crew/drive_law.py`, `data/literature/k05_fig1_*.csv` | `tests/unit/test_paper_reproduction_blade.py`, `tests/unit/test_drive_law.py`; SOURCES §174 |
| **Population leg and trunk travel in the K05 body** (`leg_weights`, momentum-consistent scaling) and the **athlete rerun** on population kinematics. | `research/crew/k05_body.py`, `research/crew/athletes_population_body.py` | SOURCES §175 |
| **On-water body study** (stature-scaled [K05] segment travel, footboard for a straight-arm catch). | `research/crew/onwater_body.py`, `coxswain/crew/stroke_data.py` (`scale_trunk_amplitude`) | SOURCES §169 |
| **Finite depth and fin lift against their papers** (§168): Sretenskii reproduces Doctors, Day & Clelland's steady Wigley at depth Froude 0.34 and 0.60; Whicker & Fehlner's eq. [1] added as an unused fin-law option (`lift_model="whicker_fehlner"`, `reflection`). | `coxswain/hydro/appendages.py`, `data/literature/doctors2010_steady_wigley.csv` | `tests/unit/test_paper_reproduction_fins.py`, `test_paper_reproduction_blade.py`; SOURCES §168 |
| **Steering study on Whicker & Fehlner's fins** (§169): `PhysicsProfile.fin_law / fin_reflection / fin_crossflow / munk_factor`; research and learned on eq. [1] at reflection 2.0, C_Dc 0.80, Munk 0.50 (refitted 0.49–0.50 at every reflection 1–2); Ω corrected to the quarter-chord sweep; the CasADi fin follows the law; fins, Munk factor and `roll_friction` added to `_match_key`. Shipped unchanged. | `coxswain/physics.py`, `coxswain/hydro/appendages.py`, `coxswain/river/hydro_casadi.py`, `coxswain/sim/dynamic_oar.py`, `coxswain/sim/simulator.py`, `coxswain/river/sixdof.py`, `scripts/steering_study.py` | `tests/unit/test_research_fin_law.py`; SOURCES §169 |
| **Phase 4.3 rung 1, hands on the handle**: `DynamicOarSimulator(crew="handle")` — oar on the hands' sweep all stroke, blade in and out by [CR06] eq. 16, handle force as the constraint reaction, power an output; harness on both athletes. | `coxswain/sim/dynamic_oar.py`, `research/crew/handle_rung1.py` | `tests/unit/test_handle_mode.py`; SOURCES §167 |
| **Hull roll damping against the printed formulas**: Ikeda's lift OG² term fixed (inert); Kato's friction as printed, research profile (`roll_friction="kato"`). | `coxswain/hydro/radiation.py`, `coxswain/physics.py`, `coxswain/sim/simulator.py` | `tests/unit/test_paper_reproduction_roll.py`; SOURCES §166 |
| **Paper reproductions and clash guards** (map follow-up): [CR06] Model 1 reproduced (3.80 vs 3.83 m/s); [CG07] Big Blade, Coppel Table 3.7, Grift's printed values and Patton's 1.3 kg reproduced from committed digitisations; Coppel's full-size correction corrected to per-angle ratios; deep depth refused on the fitted C2, [CG07] and [ST09], strips refused on the fitted C2; the [CR06] finish-fix study ported into the repo. | `research/cr06/reproduce_model1.py`, `research/coppel/extract_coppel.py`, `research/cr06/finish_fix_cr06_unclipped.py`, `coxswain/crew/liftdrag.py`, `coxswain/sim/dynamic_oar.py`, `data/literature/cg07_*`, `coppel2010_*` | `tests/unit/test_paper_reproduction_blade.py`, `test_paper_reproduction_cr06.py`, `test_blade_coefficients.py`; SOURCES §165 |

## Fixed

| what it was | how it was found |
|---|---|
| **The HOCR arch rules were swapped at the trestle and BU Bridge (fixed 2026-10-22).** Every optimised Charles line went through two arches no crew uses. Full record below, "Fixed, in full". | Checking all 17 HOCR 2026 tracks against the rules (sec. 6.1, 10.4). |
| **The line optimiser pinned every bridge point (fixed 2026-10-22).** Skewed bridges, and two further faults. Full record below; the local search stays open (Open, "The racing-line search is local"). | bestline's shortest legal line timed 7.9 s faster than our four's "optimum". |
| **The [CR06] digitised traces were lost with a session scratchpad (2026-09-27); rebuilt the same day** by `research/cr06/extract_fig3.py` into `data/literature/cr06_fig3_measured.csv`. Full record below. | A study could not be rerun. |
| **Two [CR06] studies diverged at their own step once the research profile fitted the scull blade (fixed 2026-10-24).** `self_consistent_cr06.py` and `self_consistent_body_cr06.py` integrated at `estimate_step/2` = 3.1 ms. Since `research.scull_c2` = 140.88 (2.4x the computed 58.7, adopted 2026-09-18) the blade's drag damps the oar alone (oar-only inertia 1.24 kg m^2), at a rate 2 C2 |slip| r^2 / I = 742 /s per m/s of slip; RK4's real-axis limit 2.785/rate is passed above ~1.2 m/s of slip at 3.1 ms (at 58.7, only above ~2.9). Both now use `estimate_step/4`, as the other seven oar-only studies already did. Under today's profile they give 4.075 m/s (recorded 4.101, before the fit) and 4.078 / 4.083 / 4.088 m/s (recorded 4.105 / 4.111 / -); velocity rms 0.136 / 0.124 / 0.085 / 0.044. SOURCES §179 | Rebuilding rung 5 (`coupled_trunk_cr06.py`, which execs the body study's prelude) overflowed at t = 0.41 s; bisected to the fitted C2 by setting it back to `None` (runs) and halving the step (runs). Running the committed body study at HEAD overflowed the same way. |
| **The leg masses were measured from the wrong end (research and learned only; shipped frozen).** `segment_state` placed the thigh CM 40.95% from the *knee* (de Leva: from the hip), and applied the lumped shank+foot fraction to the shank link from the *ankle*. Now `PhysicsProfile.segment_com = "de_leva"` for `research` and `learned`: thigh from the hip, shank 44.59% from the knee, foot mass held at the ankle because it is strapped to the stretcher. `shipped` stays `"legacy"`. The placement is in `kinematics_signature`. **What it moved:** crew CoM travel +0.009–0.010 m (1x 0.771 → 0.780, 8+ 0.728 → 0.737, [BR24]'s 97 kg / 1.91 m athlete 0.789 → 0.799); IVV +0.5–0.75 points on the prescribed oar and +0.9–1.05 points on the research oar (1x 67.7 → 68.7%, 8+ 56.5 → 57.4% at 260 W); speed +0.1–0.2%. It moves the model *away* from [BR24]'s 0.71–0.74 m, and is kept because it is anatomy, not a fit (SOURCES §157). Tests: `tests/unit/test_kinematics.py::test_de_leva_thigh_cm_is_measured_from_the_hip` and `…shank_is_measured_from_the_knee_with_the_foot_fixed` fail without it; `tests/test_physics_profiles.py::test_the_leg_correction_moves_the_research_crew_not_the_shipped_one` checks both sides of the freeze. | Chasing the crew CoM travel gap against the new [BR24] target: `com_fraction` is documented from the proximal joint, and two of the four limb placements read it from the distal one. Upper arm, forearm+hand and trunk checked and correct. |
| **Crews that moved differently shared one matched torque.** `DynamicOarSimulator._match_key` covered mass, rig, hull, pull and stamp, but not how the crew moves. So a research boat with a different leg placement, or a different stature at the same mass, was handed the first crew's cached sweep-catch torque. The key now carries every rower's `kinematics_signature`. `tests/test_torque_for_power.py::test_a_crew_that_moves_differently_is_a_different_cache_entry` fails without it. | Measuring the leg fix above: the second research run finished in 21 s against 49–96 s, a cache hit. Those numbers were discarded and re-run in separate processes at matched power. |
| **Two pull shapes shared one matched torque.** `_match_key` still omitted the force profile, so a boat built with `OarForceProfile(shape="cr06")` was handed the default shape's cached sweep-catch torque. That shape's mean is 1.108× the default's, so the boat rowed **11–12% above its stated power** on every Holt class. The key now includes the profile's shape, peak shift, shift per spm and reference rate. `tests/test_torque_for_power.py::test_a_different_pull_shape_is_a_different_cache_entry` fails without it. The first `holt_cr06_shape.py` rows were measured at that wrong power and are discarded. | The study's settled power read 371.5 W against a 334 W target, and its matches finished in 15–21 s against 55–69 s: a cache hit, not a settle. The hull-shape omission fixed hours earlier was the same class of bug. |
| **Two hulls with the same name shared one matched torque.** `DynamicOarSimulator._match_key` covered mass, timing, rig, profile, wave model and depth, but not the hull's offsets. So a boat rebuilt with a different hull under the same name would be handed the first hull's cached sweep-catch torque, at the wrong power, without complaint. The key now includes the offsets' station, beam and depth arrays. `tests/test_torque_for_power.py::test_a_different_hull_shape_is_a_different_cache_entry` fails without it. | Planning the [L9701] hull study, which rebuilds the single at other dimensions. The study's boats carry distinct names, so its numbers were never affected. |
| **`BladeModel`'s docstring said [CR06] fitted `C₂`.** They computed it, as ½ρC₀A₀ with C₀ ≈ 1.3 from Hoerner and measured blade areas. The value that best fitted their singles was about 2.4× that. Docstring corrected; no number changed. | The ledger's audit question on whether `C₂` is a fit. |
| **The research blade acted at the oar's tip, not its centre.** Concept2 measure an oar's overall length "from the end of the grip … to the edge of the blade", and the rig's 3.70 m and 2.88 m are those overall lengths — but `Oar` documented `length` as blade centre to handle end, and the dynamic oar took `length − inboard` as the blade lever arm: 2.56 m sweep and 2.00 m scull, half a blade too far out. [CR06], whose `C₂` the research blade uses, applies its force at `outboard − blade_length/2`; its Table 1 implies 0.52 m and 0.43 m blades, matching Concept2's Big Blade. Now `Oar.blade_centre_outboard` (2.30 m sweep, 1.785 m scull), read by `OarDynamics.from_boat` and so by the reduced model, the dynamic oar and the figure; the shipped trainer never reads it. **What it moved, at 380 W:** eight rate 28 5.619 → 5.530 m/s, drive fraction 0.400 → 0.376, blade efficiency 0.586 → 0.559; eight rate 32 5.56 → 5.461, 0.467 → 0.440; coxed four rate 32 4.900 → 4.829, 0.510 → 0.481, 0.592 → 0.566; single rate 30 4.217 → 4.171, 0.559 → 0.525, 0.636 → 0.614. Every boat stays in its published pace band; the drive shortens toward on-water timing; blade efficiency falls further below Kleshnev's band. Reduced-model gate 8.9 → 6.4, full-hull gate 1.81 → 1.57, both passing. A prescribed sweep's impulse now crosses zero at 4.36 m/s on the eight at rate 28 (it was ~4.85). | Answering the ledger's audit question on where ℓ is measured, against Concept2's published definitions and the USRowing rules. |
| **A sculler's body was counted once per oar.** The dynamic oar averaged each oar's own balance, and each carried the rower's whole reflected inertia, so a sculler's two oars did not balance as one body: 2.2% of the handle work over a drive went unaccounted for. Now one seat balance, `(I_crew + n I_oar) φ̈ = −n τ + Σ blade`, in both the dynamic simulator and the reduced model; sweep seats are bit-identical. The single at 380 W went from 3.99 m/s — the recorded 2.6% miss below its published band — to **4.22, inside 4.1–4.7**, and its drive from 0.628 of the stroke to 0.559. | Drawing the blade-path figure: the single's drive filled most of the stroke, and closing the energy books over one drive showed the residual. |
| **The optimiser and the simulator disagreed about the rudder.** `hydro_casadi.surface_load` used `lift_curve_slope * angle` where the numpy path uses Whicker–Fehlner — dropping both the `cos` that stalls the surface and the cross-flow term. Up to **6.5% low at 15°**, and unbounded growth past stall, which is exactly the sort of thing an optimiser exploits. The CasADi path is what `PathMPC`, `ReducedModel` and the route optimiser run on, and `SOURCES.md` §10 says steering is already marginal against the tightest bends. | Investigating why 14 CasADi tests had been failing. The comparison against numpy was there and had been **unable to run since 26 August**, so nothing was checking. Now agrees to 0.0 across every appendage, deflection and sideslip tried, and `tests/unit/test_hydro_casadi.py` sweeps the lift curve degree by degree from −45° to +45° instead of sampling it, carries a planted-failure test so the guard can fail, and checks the surface stalls instead of growing without limit. |
| **14 CasADi appendage tests silently disabled for 17 days.** `0b35995` gave the eight one combined `_fin_with_rudder`, and the module fixture was `catalog.eight()`; every test picking `[s for s in appendages if not s.controllable][0]` raised IndexError or compared the wrong surface. The suite was reported green when it was not. | Running the full suite before starting the physics programme. The fixture is now a four (which still has one of each) and **asserts** it has both, so the next catalogue change fails with a sentence rather than an IndexError. |
| **v0.12 crashed before the first frame.** The minimap read the boat as `state` in the windowed loop, where it is `pose`. | A rower's crash log. Every bench and screenshot used `--shot`, which returns before that loop, so nothing here ever ran it. Guarded by `tests/test_no_undefined_names.py`, and by starting the downloaded build before each release. |
| **The pause menu called a function that did not exist** (`_blit`, since `4103ad3`), and **the setup menu used a settings module imported in a different function.** Both crashed on use. | pyflakes, run over the package after the crash above. |
| **A bucket rig rowed as a standard rig.** The setup menu returned the lineup and `main` read `boat`, `race` and `rate` from it and nothing else; a sub-menu also reset it to `None`. So no editor lineup ever raced. | Reported from the boat. |
| **Two tests pinned bugs in place.** One asserted the crashing line was present; one sliced from a later anchor to an earlier one, got an empty string, and passed every assertion about it. | Fixing the crash made the first fail. Both now assert the text that works, and that the slice is not empty. |
| **The released build was far behind the code** — v0.6 predated every physics change. | Releases are now cut per change set, checked on each platform's build, and started from the download. |
| **Diagonal line on the water.** The 110 m detailed water patch met the flat far plane at a hard edge; world-axis-aligned and following the boat, so it read as a moving diagonal. | Appeared in an overhead shot taken for something else, after three failed attempts to reproduce it from the seat — where the edge is past the horizon. |
| **The drawn crew ignored the timing.** Physics offset every seat by `phases[i] * period`; the renderer posed every rower and oar at the same `t`, so the crew was drawn in perfect time whatever the model did. | Reported as "it didn't really look like it". |
| **Seven models written, tested, and never called.** `CrewVariability`, both halves of `BladeContact`, `PhaseAuthority`, `StrokeTrim`, `CoupledCrew`, the Michell table, the wind model — each reachable behind a default of `None` or an unset attribute. | Asked what was actually wired, rather than what existed. |
| **The catalog rowed at ~470 W/rower**, above world class, sustainable for 68 s. Nothing noticed because nothing related the force *scale* to watts. | Tracking the reserve made it immediate. |
| **Wind would have double-counted.** The flat wave coefficient was absorbing the unmodelled still-air drag. Fixed by applying only the *excess* over still air. | Adding the full aero load put an eight 9% above its own calibration reference. |
| **The blade teleported in and out of the water.** Depth was taken straight from the drive flag, so it stepped 190 mm at the catch and again at the finish, inside one frame. | Asked to confirm oar heights through both phases. |
| **Blades were a quarter-turn out of phase**, flat through the drive and on edge through the recovery. | Looking at it. |
| **Windows CI job hung for 52 minutes**, silently, blocking the whole release. | The macOS job did the same work in 5. |
| **`macos-13` runner retired**, so the Mac job queued forever. | Asking why it was slower than the Linux build had been. |
| **Every port rower wore starboard arms.** The kinematics signature that shares one chain across identical rowers omitted the side, so a matched crew was one group led by the stroke seat. 0.15 m on eight arm masses; a yaw bias. | Tabulating the crew made the exact path's error measurable against a per-seat table. |
| **Startup spent 14 s in a pure-Python point-in-polygon.** | The first profile, sorted by internal time. |
| **The physics ran at 100 Hz for no reason.** 60 Hz is the same boat to 0.2 mm over 24 s. | Counting derivative evaluations per frame. |

## Fixed, in full

*Items moved here from Open on 2026-10-25, with their original text, so the record of how each was
found and fixed is kept. The one-line rows above point here.*

### The HOCR arch rules were swapped at the trestle and BU Bridge — fixed 2026-10-22
**Impact: high for every optimised Charles line; every one went through two arches no crew uses.**

`bridges.HOCR_ARCH_RULE` had the Grand Junction trestle on `"centre"` (arch 3 of 6) and BU Bridge on
`"second_from_cambridge"`, which on BU's three modelled openings resolved to its centre. HOCR rules
(2023, `data/raw/hocr_rules_2023.pdf`) sec. 6.1: the trestle's "second arch from the right (Cambridge
shore) is the mandated lane"; sec. 10.4 penalises the trestle's and Anderson's Cambridge arch and any
bridge's Boston arch, nothing at BU Bridge but its Boston arch. All 17 HOCR 2026 tracks (three CoxBox,
13 bestline, bestline's shortest line) pass the trestle's arch 5 and BU Bridge's Cambridge-side opening,
so the evaluator called every crew's line illegal at both. Now `"second_from_cambridge"` at the trestle and
`("centre", "cambridge")` at BU Bridge; SOURCES "The rules are asymmetric" corrected. Tests:
`test_the_trestle_lane_is_second_from_cambridge`, `test_bu_bridge_bars_only_the_boston_arch`.

*Still open:* **Eliot.** The table bars Eliot's Cambridge arch (with Anderson's), and SOURCES and
`test_anderson_and_eliot_are_centre_arch_only` say so, but sec. 6.1 lets "the right ... arch of four of
those remaining bridges" be used, "the exception being the Lars Anderson Bridge", and sec. 10.4 names
only Anderson and the trestle. No crew used it in 2026, so nothing measured moves; it needs the 2026
rules or the Figure 6.1.2 traffic guide read before it is changed.

### The line optimiser pinned every bridge point — fixed 2026-10-22
**Impact: high for the review gaps and the race-card plans.**

Three faults, found when bestline's shortest legal line timed 7.9 s faster than our four's "optimum":

1. *Skewed bridges.* `lines.arch_route`, `pinned_arch_route` and `legalise` put a bridge's control point
   at the bridge's own station with the arch centre's offset. On the Grand Junction trestle (41 degrees
   skew) that line crosses the deck metres from the arch centre: outside the narrow mandated arch once
   the rule above was fixed, and the course would not even build (`legalise` added a twin station).
   Now the point sits on the deck itself (`lines.arch_point`), and `legalise` tests where the line
   really crosses the deck (`lines.crossing_along`, `lines.illegal_bridges`), the same test as
   `RouteEvaluator._arch_violations`. The two used to disagree. `legalise` repeats until stable,
   because a point added at one bridge bends the spline at its neighbours.
2. *Arch centres fixed.* The review search (`race_review_opt.py`, `line_review.py`) and
   `plan.optimised_time` held every bridge point at its arch's centre and both ends on the centreline,
   so a line could not use the width of an arch. `plan.optimise_line` makes the crossing a bounded
   variable inside the arch (4 m pier clearance across the boat's path, `arch_window`), frees the ends,
   keeps a point every 150 m, and warm-starts from the crew's line, bestline's shortest line and the
   straight pinned line. `optimised_time` is now a thin wrapper over it (same few free stations,
   Nelder-Mead), so the race card's arch pricing gets the fixes too; the planned line itself uses the
   full search (`race_card.crew_plan`).
3. *Legality as a wall.* A line pulled out of an arch scored 1e6, which a search cannot see past; now
   it is +300 s per bridge, steep enough that no line gain pays for it.

On our four's day: optimum 1419.1 s against the shortest line's 1428.1 s (which also breaks the 3 deg/s
turn limit) and the crew's own 1434.8 s. Tests: `tests/unit/test_arch_lines.py` (every pinned arch
combination legal by both checks; `legalise` leaves a legal line alone and fixes the centreline).
`shallow_gap.py` (2026-10-21) still has the old search; its table in PHYSICS_PROGRAMME is marked
superseded.

*Still open:* the search is local (Powell from the best warm start). With depth corrected the cost is
nearly flat across the start stretch, so a better line through a different bend is not excluded; the
arch choices themselves are priced separately (`plan.arch_costs`).

### The [CR06] digitised traces were lost with the session scratchpad (2026-09-27) — **rebuilt the same day**
*Resolved:* `research/cr06/extract_fig3.py` re-extracts Fig. 3 from the open preprint's vector figure into the committed `data/literature/cr06_fig3_measured.csv` (all five series in one file). It reproduces the recorded checks: mean boat speed 4.190 m/s, velocity 3.061–5.126, leg travel 0.582 m, turn-round −44.36°. The old study scripts in `data/local/cr06_study/` read the two former files and need their paths pointed at it when rerun.

**Impact: medium — the one-athlete studies (SOURCES §§45–60, the finish fix, 4.3a) cannot be rerun until rebuilt.**

`cr06_fig3_measured.csv`, `cr06_fig3_body.csv` and the extraction script
`cr06/traces_fig3_body.py` lived only in the temporary scratchpad and were cleaned away.
The study scripts that read them survive in `data/local/cr06_study/`. The source is open
(Cabrera, Ruina & Kleshnev 2006, Fig. 3, a vector figure), so the traces can be
re-extracted; when they are, they go in `data/literature/` with their provenance, and the
recorded checks (mean boat speed 4.19 m/s against the stated 4.18) are the acceptance test.

