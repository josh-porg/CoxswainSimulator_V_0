> **Archived 2026-12-07.** This is the physics programme's plan and progress log as it stood from 2026-09-12 to
> 2026-12-06, kept verbatim: phases 0-3 in full, phase 4's design and the phase 4.3 progress log (SOURCES
> §167-288), the blocked-items table as it was, the squad-data and HOCR shallow-water notes. The current plan is
> [PHYSICS_PROGRAMME](../PHYSICS_PROGRAMME.md); the current model is [docs/model/](../model/README.md). Links in
> this file are relative to docs/ and may need `../`.

# The offline physics programme

Fixing two defects in the physics **offline**, while the released trainer
stays exactly as it is. This file is the project record: what phase we are
in, what the gate for leaving it is, and what is outstanding.

- **Bugs and open modelling questions** live in [TRACKING.md](TRACKING.md).
- **Where every empirical number comes from** lives in [SOURCES.md](SOURCES.md).
- **This file** is the plan and its state. One line changes per completed
  task; nothing here is a duplicate of the other two.

Started 2026-09-12.

---

## Why

Two defects, both known, both recorded:

1. **The blade carries no velocity term.** `oar_force(t, timing, side)` takes
   stroke phase and side, so a crew makes the same force at 2 m/s as at 6.
   The steady balance then forces `η ∝ v` — a line through the origin, which
   is measured and now scored.
2. **The crew kinematics come from a stationary ergometer**, and the
   stochastic augmentation on top of them was chosen rather than measured.
   Ritchie (2008) measured that an ergometer cannot reproduce the recovery,
   which is where the hull is fastest and its drag highest.

Neither fix may reach the shipped trainer until it has been justified
against the validation scorecard.

## How the split is held

`coxswain/physics.py` resolves physics **by name**. Nothing constructs it
implicitly.

| profile | blade | rower | who runs it |
|---|---|---|---|
| `shipped` | tier 0, prescribed | prescribed, erg-fitted | the game, the online report |
| `research` | tier 1, dynamic oar → 2 | prescribed now; forward-dynamic, torque-driven next | the validation scorecard, and the offline report (the four only — see Blocked) |
| `learned` | tier 2 | a trained policy | training and study runs |

**`research` is PARTIAL, and says so.** Until 2026-09-12 it resolved to the
efficiency-only wiring, which collapses the boat, and its summary said
UNSTABLE. It now makes the oar angle a dynamic state on the full 6-DOF hull,
which held phase 2's gate. What is still unfinished is named in its own
summary: the crew is prescribed from ergometer data and does not follow the
dynamic oar, only synchronised crews run, and only the validation scorecard
is ported. **The prescribed oar block refuses a boat carrying this stamp**,
so nothing -- the report included -- can silently simulate the shipped oar
under the research label.

`shipped` is **frozen, not current**. The freeze is held by a source scan
over everything the trainer can execute, not by convention — a behaviour
test cannot cover a path no test exercises, which is exactly how v0.12
shipped its crash.

## The blade tiers

| tier | model | state |
|---|---|---|
| 0 | prescribed force profile, a function of stroke phase | **shipped** |
| 1 | [CR06] Model 1 — normal load from blade slip, oar angle a dynamic state | **on the full hull, in `research`** — crew still prescribed |
| 2 | [CR06] Model 2 family — lift and drag resolved against angle of attack | **wired into the dynamic oar** (`blade_law="liftdrag"`) and measured on the full hull, on provisional coefficients [CG06a]; not yet a profile |
| 3 | (rower, not blade) transformer policy outputting joint torques | planned |

---

## Phases

| # | phase | gate | status |
|---|---|---|---|
| 0 | Scaffolding: profiles, validation battery, freeze guards | scorecard reproduces every number the report already claims | **done** |
| 1 | ~~Tier 1 blade as an efficiency factor~~ | **failed its gate — merged into phase 2** | **closed** |
| 2 | Tier 1 blade: slip-quadratic **force**, oar angle a dynamic state | η against v — is the line through the origin gone, and does net propulsive impulse survive at race pace? | **gate passed on the full 6-DOF hull; `research` repointed, PARTIAL** |
| 3 | Tier 2 blade: lift and drag on angle of attack | reproduces the sign and timing of Grift's measured tangential force | **wired and measured; Grift's thesis supplies the force decomposition as figures (2026-09-27); on [BR24] it fixes the catch dip at [CG07] amplitudes but is 4.5% too efficient** |
| 4 | Forward-dynamic rower (Rongère's recursion, driven by joint torques — the torque drive is ours, not theirs) | predicted CoM excursion lands in the measured band **without being fitted to it** | **4.1 closed on a finding; 4.3 next, segment inertias in. [BR24] (2026-09-27): the ergometer body is ~4 of 12 IVV points; an on-water driver is sourced** |
| 5 | Tier 3 infrastructure: vectorised env, delay channels, BC dataset | throughput, measured, against the 10⁶–10⁷ steps training needs | planned |
| 6 | Tier 3 training: BC then constrained PPO | the five acceptance tests, none of them trained on | planned |
| 7 | Uncertainty, and the coupled-oscillator replication | — | planned |
| — | Promotion to `shipped` | a scorecard that justifies it | deferred, explicitly |

**A phase can fail its gate, and one already has.** Phase 1 was scheduled
as "switch the blade model on" and phase 2 as "then make the oar angle a
state". Phase 1 turns out to have no viable operating point at all — the
boat collapses from 3.92 m/s to 0.63 — because the efficiency factor is
the *destabilising* half of the blade physics and the restoring half lives
in the force model. The two are not separable. Recorded rather than
quietly re-planned; see [TRACKING.md](TRACKING.md).

### Phase 0 — done

- [x] Profile registry; `shipped` frozen, `research` and `learned` declared
- [x] `resolve()` and `resolve(None)` both give `shipped`
- [x] Blade coefficient follows the rig (84.5 sweep / 58.7 sculling); outboard from the boat, not [CR06]'s 2.28 m
- [x] Trainer physics pinned in one place (`viz/menu.build_boat`)
- [x] Source scan failing if the trainer names a non-frozen profile, with a planted-offence test so the guard can fail
- [x] Validation battery: targets carry provenance; `pending` carries its reason; above-tier targets are `n/a`, never `pass`
- [x] Baseline recorded for `shipped` on the eight and the four
- [x] One definition of the efficiency measurement, shared by the scorecard and the test that found the defect
- [x] `make_report.py --physics`, defaulting to `shipped`, with the profile **stamped on the page** so a figure cannot silently change meaning between runs
- [x] The `research` profile advertises that it is currently unstable, so nobody resolves it and quotes a speed

**Gate met. Getting there turned up four defects**, all now in
[TRACKING.md](TRACKING.md), none of which any test was catching:

1. **Handle power moved +53%** at `a053540` and nothing noticed. It is the
   unit that converts watts into `power_scales`, so the boat is driven 35%
   softer for the same crew watts, and **every speed the report published
   is stale**. The scorecard found it on its first run.
2. **The suite was not green.** 26 failures at HEAD, reported as none. 14
   CasADi tests had been unable to run since 26 August; 12 more in
   `test_paper_validation.py`.
3. **The optimiser and the simulator disagreed about the rudder.** Behind
   those 14: `hydro_casadi` used the small-angle limit of the simulator's
   lift curve, dropping both the stall term and the cross-flow term — up to
   6.5% low, and unbounded past stall, which an optimiser will exploit.
   Fixed; they now agree to 0.0.
4. **The drive is 18–28% too long**, because `drive_fraction` was refitted
   to ergometer data and no longer matches on-water pairs. Defect two of
   this programme, in the most measurable quantity in the stroke.

That is the argument for phase 0 having been worth a phase, and it is
recorded here because the argument was made before the evidence existed.

### Phase 1 — closed, gate failed

- [x] Construct the blade model on the `research` profile and measure what moves
- [x] Establish whether the efficiency-only wiring has an operating point — **it does not**
- [x] Rule out the sweep shape as the cause (flatness 0.00 / 0.30 / 0.60 all collapse)
- [x] Identify the mechanism and pin it (`tests/test_blade_tier1.py`)

The boat collapses to 0.63 m/s from 3.92. Efficiency is evaluated at the
instantaneous surge, whose minimum coincides with peak oar force; thrust is
cut to 63%, the boat slows, the dip deepens. Positive feedback with no
restoring term, because the restoring term is in the force model.

**It also corrected the record.** `SOURCES.md` §7 says switching the blade
model on costs "5.10 to 4.28 m/s". That was measured at 70 s, and 70 s is
not convergence — from 3.4 m/s it reads 1.88 at 70 s and 0.63 at 250 s.

### Phase 2 — gate passed on the full hull; report ported (the four), tier 2 built alongside

Tier 1 properly: the slip-quadratic **force** from [CR06] Model 1, with the
oar angle as a dynamic state per seat. The rower drives the handle, the
blade resists, the angle follows.

- [x] Torque balance about the pin, as a standalone unit (`coxswain/crew/oardynamics.py`), tested in isolation before anything is wired in
- [x] The comparison that justifies the change, measured rather than asserted
- [x] Inertia **derived** from de Leva masses and the joint chain, not fitted — and it varies sevenfold across the drive, so the balance carries the `½(dI/dφ)φ̇²` term
- [x] Drive fraction predicted, unfitted — and on the oar alone, at a fixed 4.85 m/s under a constant pull, it lands on the on-water measurement. **On the full model it does not**: no single power gives both on-water drive time and published pace (below)
- [x] Couple it to hull surge on a reduced model, and answer the gate (`coxswain/sim/oarloop.py`)
- [x] A seam in the shipped simulator (`RowingSimulator._oar_loads`), cut as a verbatim move and held **bit-identical** by the golden trajectory
- [x] `DynamicOarSimulator` on the full 6-DOF hull: one oar angle per seat, blade load applied at the blade, slip against the water-relative **oarlock** velocity so a turning boat's two sides differ (`coxswain/sim/dynamic_oar.py`)
- [x] Handle power is closed-form — work per drive is `peak × ∫shape dφ` whatever the speed — and the integrated measurement agrees to 1%
- [x] The gate on the full hull, with the crew's surge swing present — **passes, but weaker** (below)
- [x] `research` repointed at the dynamic oar; UNSTABLE retired for PARTIAL, which names what is left
- [x] The prescribed oar block refuses a dynamic-oar boat, so no consumer can run the shipped oar under a research label
- [x] The scorecard settles dynamic-oar boats at **stated watts**, not power scales -- the only scale-to-watts conversion in the project is the questionable `mean_handle_power`
- [x] The report refuses `--physics research` at argument parsing, before any expensive stage
- [x] `scorecard.run("research")` end to end: both defect targets pass on the eight and the four, where `shipped` fails both
- [x] Score `blade_efficiency_level` on the dynamic oar, **measured on the run** — and it **fails**: 0.586 on the eight and 0.590 on the four at race pace, against 0.754–0.816
- [x] Drive the dynamic oar the way every consumer drives a simulator: `DynamicOarSimulator.run()` on the base class's contract, and `simulator_for(boat)` choosing the simulator from the boat's stamp, with a dynamic-oar boat refused unless it states `handle_watts`
- [x] `fit_reduced_model` asks the factory, so steering authority is fitted with the physics the stamp names
- [x] Report ported: `--physics research` runs. The four is driven at its own erg watts; the **masters eight's simulated parts are left off the page** — no sourced wattage — while its lines are still priced
- [x] The report's door now refuses only physics that does not exist (`learned`), and its caveats that stated the shipped defect as fact are functions of the profile
- [x] **Run end to end** (`--physics research --quick --steer-leg 150`, 229 s, clean log): page stamped research, the eight's gap stated, no shipped-only claim on it. The four steers through the dynamic oar — reactive 1.96 m rms, predictive 1.10 m rms with **0 / 285** solver fallbacks — and the quasi-steady evaluator's optimism on the four reads **+5%** (3.63 m/s priced against 3.47 settled), against **+35%** recorded under `shipped`. One quick run, not yet a sweep
- [x] Blade-path figure in the inertial frame, key events labelled (`coxswain/viz/bladepath.py`): drawn from the dynamic run, on the offline report under its own tab, and drawing BOTH load components when the simulator runs tier 2. Under the TIER 1 blade it showed the second flow reversal belongs to the prescribed schedule, not to rowing. **Under tier 2 that does not hold**: the eight at rate 28 and 380 W shows three slip reversals, one of them a re-anchor near the finish, with the blade anchored 11% of the drive. Tier 2 normal load peaks at 2231 N against 720 N for tier 1 at the same power, and the tangential load at 188 N, 8% of the normal. So whether a real blade re-anchors near the finish is a question for measured traces, not a settled finding of either tier
- [ ] Immersion curve — **blocked on data**, see below
- [ ] Entrainment term in place of a constant added mass — **blocked on the same data**

**Gate:** does the η-against-v line stop passing through the origin?
Measured on the baseline it crosses zero at 2.0% of mean speed on the eight
and 0.07% on the four. And does net propulsive impulse survive at race
pace, where the prescribed-angle substitution gave ≈ 0?

#### The unit works, measured before wiring

`OarDynamics` integrates `I·φ̈ = τ_handle(t) + l·F_n(φ, φ̇, v)` from the
catch to the finish angle. Catalogue eight at rate 28, constant 900 N·m
pull, propulsive impulse `∫F_n cos φ dt` over the drive:

| v (m/s) | prescribed angle | **dynamic angle** |
|---|---|---|
| 2.80 | +459.3 N·s | **+256.1 N·s** |
| 4.85 | **+0.2 N·s** | **+162.5 N·s** |
| 6.00 | **−171.2 N·s** | **+126.7 N·s** |

At racing speed the prescribed model delivers **nothing**, and above it the
blade **brakes the boat** — `v·cos φ` overwhelms `l·φ̇` through mid-drive,
slip changes sign, and the oar is dragged through the water on a timetable
regardless of whether there is anything to push against.

Let the angle respond and the impulse is positive everywhere and **falls as
the boat speeds up** (256 → 163 → 127 N·s). That falling thrust is the
restoring term the efficiency-only wiring lacked, and the reason that
wiring ran away while this one should not.

Drive duration, now an output, comes out at 0.970 / 0.720 / 0.634 s across
the same three speeds for the same pull.

One thing the unit made obvious that the prescribed model could not: **at
the catch the water helps the rower.** With the sweep rate zero the only
relative motion is the boat carrying the blade, the water resists *that*,
and the resulting torque drives the oar towards the finish. It is the
anchored part of the drive — slip positive — and it is why the blade-path
figure shows the blade running backwards through the water only later in
the stroke. A blade is not purely a brake, and a test written here on the
assumption that it was asserted the wrong sign and failed.

#### Two things that become outputs

Worth stating before the work starts, because they are the reason it is
worth doing and they are also how it gets validated:

- **`flatness` stops being a parameter.** The shape of the sweep becomes
  whatever the torque balance produces. `SOURCES.md` §7 says the default of
  0.0 is "probably too peaked" and that 0.30 reproduces Kleshnev, but keeps
  0.0 because the change "should be made on the strength of a measured
  oar-angle trace rather than on one indirect constraint". Make the angle
  dynamic and nobody has to choose.
- **Drive duration stops being a formula.** With the angle dynamic you may
  prescribe *when* the rower extracts or *at what angle*, not both. Real
  rowers extract at a body position, so the finish angle is the natural
  input and the drive duration becomes a **prediction** — testable directly
  against [HF09]'s on-water pairs, which is exactly the measurement the
  current ergometer-fitted formula misses by 18–28%.

#### The gate: passed, on a reduced model

`coxswain/sim/oarloop.py` couples the oar balance to hull surge — the
smallest model that can answer the question. Two equations: the hull
accelerating under blade thrust minus drag, and the oar under handle
torque minus blade resistance.

Scored the way the baseline was — *where the fitted η-against-v line
reaches zero, as a multiple of mean speed*:

| | zero crossing |
|---|---|
| baseline, prescribed force | **0.020** — through the origin |
| the floor the target sets | 0.15 |
| **reduced dynamic model** | **8.9** |

η is now nearly flat, 0.571 → 0.604 across 3.00 → 5.24 m/s, **and at a
level a blade efficiency could actually have**. The baseline had it
rising 0.24 → 0.52 over the same range.

| peak τ | speed | W per rower | η |
|---|---|---|---|
| 200 N·m | 3.00 | 79 | 0.571 |
| 450 | 4.04 | 178 | 0.597 |
| 900 | 5.24 | 356 | 0.604 |

*Re-measured 2026-09-13 after the blade-centre correction* — the blade force now acts at [CR06]'s `l`, 2.30 m on the eight, not the oar's tip at 2.56 m (TRACKING, Fixed): the zero crossing is **6.4** (was 8.9), still about forty times the
floor, and η runs 0.528 → 0.569 across 2.92 → 5.13 m/s (200 N·m: 2.92 m/s,
0.528; 450: 3.95, 0.557; 900: 5.13, 0.569).

**And it reaches published race pace at a power a rower could produce.**
Driven at one stated 380 W per rower, the eight at rate 32 settles at
5.33 m/s (published band 5.0–5.6) and the four at 4.76 (band 4.5–5.1).
*Re-measured after the blade-centre correction:* 5.21 and 4.66, both still
in band.
The prescribed model needed 720 W and 795 W to get there and overshot
every band anyway — which is why that regression test is a strict xfail.
The boat-class ordering falls out too: at equal power per rower, eight >
four > double > single, imposed nowhere.

**What this does not show.** The crew's mass does not move in the reduced
model, so there is no intracycle surge swing — and the swing is what
destroyed the efficiency-only wiring. A pass here is necessary and not
sufficient. It settles the shape of η(v); it cannot settle whether the
coupled model stays stable once the crew is moving again. That is what the
full wiring is for.

**Two bugs the level check caught**, both of which the shape check would
have passed straight through:

- The rig's **gearing was applied to the blade force** as well as to the
  handle force, by analogy with `hull_load`. For the hull-plus-crew system
  the only external horizontal forces are the blade force and the drag —
  the pull on the handle, its reaction, and the stretcher force are all
  internal. The lever sets how hard the rower must pull for a given blade
  force, not how much of it reaches the boat. Charging it twice cost a
  factor of 3.2 and put η at 0.18, which no blade has.
- A **sculler was charged for one oar and credited with two**, which
  flattered the single by a factor of two in power and put it 28% above
  its published race pace.

#### The gate on the full hull: holds, and weaker than the reduced model promised

`DynamicOarSimulator` puts the oar physics on the full 6-DOF simulator, with
the prescribed crew surging on its own clock. That is the thing the reduced
model said it could not show.

**It does not collapse.** On the eight at rate 28 — the regime where the
efficiency-only wiring fell to 0.63 m/s — runs started at 3.4 and at 6.5 m/s
meet at a racing speed, with the swing present. The restoring term the force
model supplies is what the efficiency factor lacked.

**The gate passes, by twelve times the floor.**

| | η zero crossing | η/v spread |
|---|---|---|
| baseline, prescribed force | 0.020 × mean speed | 2.7% (flat) |
| floor the target sets | 0.15 | — |
| reduced model, no crew swing | 8.9 | — |
| **full 6-DOF hull** | **1.81** | **39%** |

| peak τ | speed | W per rower | η | surge swing |
|---|---|---|---|---|
| 200 N·m | 2.97 | 79 | 0.557 | 78% |
| 450 | 4.21 | 178 | 0.665 | 58% |
| 900 | 5.48 | 355 | 0.691 | 46% |

The crossing is 1.81 on the full hull, not the reduced model's 8.9: η still
rises with speed, 0.557 → 0.691, where the reduced model's was nearly flat.
The swing is back, and it is largest exactly where the boat is slowest.

*Re-measured 2026-09-13 after the blade-centre correction* — the blade force now acts at [CR06]'s `l`, 2.30 m on the eight, not the oar's tip at 2.56 m (TRACKING, Fixed): the full-hull crossing is **1.57** (was 1.81) and the η/v spread 37% (was
39%) — still ten times the floor. 200 N·m: 2.90 m/s, η 0.518, swing 80%;
450: 4.13, 0.633, 59%; 900: 5.39, 0.660, 47%.

**The obvious explanation is wrong, and was measured before it could be
written down.** The guess was that the swing starves the blade at low speed,
as it did the efficiency-only wiring. Blade efficiency weighted by force, at
instantaneous against mean speed:

| peak torque | swing | instantaneous / mean |
|---|---|---|
| 200 N m | 77% | **1.089** |
| 450 | 58% | 0.923 |
| 900 | 46% | 0.873 |

The reverse of the prediction: the swing slightly *helps* the blade when the
boat is slow and costs it more when fast. So the blade channel is not why
eta is low at low speed. The next candidate is the drag channel -- drag power
is steeply nonlinear in speed, so a large swing spends power that the
numerator R(v_mean) v_mean never counts (Hofmijster's velocity efficiency).

**Measured, and it is half the story.** Drag power averaged over a settled
stroke, against drag power at the mean speed:

| peak torque | swing | ⟨R(v)·v⟩ / R(v̄)·v̄ | η at mean speed | η, charged for the swing |
|---|---|---|---|---|
| 200 N·m | 77% | **1.164** | 0.558 | 0.650 |
| 450 | 58% | 1.074 | 0.665 | 0.715 |
| 900 | 46% | 1.062 | 0.692 | 0.734 |

The swing wastes 16% of the drag power at 3 m/s and 6% at 5.5 m/s. Charge
for it and the rise in η across the range halves, from 24% to 13%. What is
left is the blade itself: force-weighted blade efficiency at mean speed rises
0.563 → 0.671 over the same range, because a slower boat lets the same pull
slip more. That is not a defect — SOURCES §7 already records blade efficiency
rising with boat speed as a real term in the power budget — and it is exactly
the speed dependence the prescribed model could not have.

**So the residual is physics, not a phase 2 bug.** Half is the blade slipping
more on a slower boat. Half is power lost to the surge swing, which is real,
but whose size rides on the crew's prescribed motion — defect two, and phase
4's job. Pinned by `test_the_residual_rise_in_eta_is_half_swing_and_half_blade`.

#### The scorecard, on the same harness as the baseline

`scorecard.run("research")` — the first time the research physics has been
scored by the battery that recorded the defect. Dynamic-oar boats settle at
stated watts per rower (80–360), not power scales.

| target | band | `shipped` | `research` eight | `research` four | tier 2 eight | tier 2 four |
|---|---|---|---|---|---|---|
| η zero crossing | ≥ 0.15 | 0.020 **fail** | 1.462 pass | 1.592 pass | 2.214 pass | 2.370 pass |
| η/v spread | ≥ 0.08 | 0.027 **fail** | 0.380 pass | 0.389 pass | 0.429 pass | 0.440 pass |
| surge swing | 30–60% | — | 46.1% pass | 49.6% pass | 42.0% pass | 45.5% pass |
| blade efficiency level | 0.754–0.816 | n/a | 0.586 **fail** | 0.590 **fail** | 0.664 **fail** | 0.671 **fail** |

*Tier 2 columns:* `scorecard.run("research", blade_law="liftdrag")`, stamped
`research+liftdrag` on every score. A study, not a profile — the coefficients
are provisional until their primary source is read. On the battery that
recorded the defect, tier 2 moves every target the right way: both defect
targets pass by a wider margin, the surge swing comes down, and the efficiency
level rises from 0.59 to 0.67 — still failing the band, which matches the
bespoke full-hull measurement to the third decimal. Lift is part of the
efficiency gap, not all of it.

*Re-measured 2026-09-13 after the blade-centre correction* — the blade force
now acts at [CR06]'s `l`, 2.30 m on the eight, not the oar's tip (TRACKING,
Fixed). Same battery, same boats, rate 28:

| target | band | tier 1 eight | tier 1 four | tier 2 eight | tier 2 four |
|---|---|---|---|---|---|
| η zero crossing | ≥ 0.15 | 1.222 pass | 1.300 pass | 2.115 pass | 2.368 pass |
| η/v spread | ≥ 0.08 | 0.356 pass | 0.363 pass | 0.425 pass | 0.440 pass |
| surge swing | 30–60% | 47.2% pass | 50.4% pass | 42.9% pass | 46.4% pass |
| blade efficiency level | 0.754–0.816 | 0.559 **fail** | 0.566 **fail** | 0.631 **fail** | 0.639 **fail** |

Every pass and fail is unchanged. A blade closer to the pin sweeps more slowly
for the same slip, so the defect targets pass by a little less and the
efficiency level falls about 0.03 further below the band, on both tiers.

Both defect targets that `shipped` fails, `research` passes, on both boats.

*Re-run 2026-10-31 for the research profile's new blade* (the cross-flow normal law, strips; SOURCES §202,
`data/local/validation/scorecard_research_2026-10-31.log`). Same battery, rate 28; the slip column is today's
model with the old blade (`blade_law="slip"`), so the two differ by the blade alone:

| target | band | slip eight | slip four | **cross-flow normal eight** | **cross-flow normal four** |
|---|---|---|---|---|---|
| η zero crossing | ≥ 0.15 | 9.30 pass | 9.18 pass | 5.76 pass | 5.61 pass |
| η/v spread | ≥ 0.08 | 0.514 pass | 0.517 pass | 0.496 pass | 0.494 pass |
| surge swing | 30–60% | 41.9% pass | 45.1% pass | 40.7% pass | 43.8% pass |
| speed at 360 W per rower | — | 5.77 m/s | 5.04 m/s | 5.90 m/s | 5.16 m/s |
| blade efficiency level | 0.754–0.816 | 0.714 **fail** | 0.684 **fail** | **0.793 pass** | **0.765 pass** |

**Every implemented target now passes on both boats**: the blade efficiency level, which the research profile had
failed on every run since phase 2, lands inside Kleshnev's band on the eight and the four, with nothing fitted to it.
(The crossing reads 1.46 here against 1.81 from the torque sweep above: the
operating points differ, and the scorecard's is the canonical number.)

**The level target fails, and it is measured, not inferred.** A dynamic-oar
boat carries no `blade_model` and no sweep to read a level from, so it is now
measured on the run itself: `1 − |slip|/|blade speed|` from the blade model's
own definition, weighted by the blade force the water actually applied, at
the integrated oar angle and rate and the oarlock's instantaneous water
speed — so the crew's surge swing is inside it.

| boat | watts per rower | speed | measured on the run | the schedule-based level at that speed |
|---|---|---|---|---|
| eight | 80 | 2.96 | 0.615 | 0.491 |
| eight | 360 | 5.51 | **0.586** | 0.811 |
| four | 80 | 2.58 | 0.636 | 0.431 |
| four | 360 | 4.78 | **0.590** | 0.738 |

Two things, and they pull in different directions:

- **The defect's signature is gone from the level too.** Evaluated on the
  prescribed schedule, the level rises with speed — 0.49 to 0.81 on the eight —
  which is η ∝ v restated at the blade. Measured on the dynamic run it is
  flat, and falls slightly with power.
- **But it sits a quarter below Kleshnev's 0.785 ± 0.031.** A real miss, kept
  on the page and pinned in `test_research_passes_the_defect_targets_shipped_fails`.

It also sets up a tension recorded in [TRACKING.md](TRACKING.md): the eight
and four reach published race pace at 380 W per rower **with** blades a
quarter less efficient than measured ones. Either something upstream is
generous, or 380 W is high. **It is not the efficiency definition:** measured
energetically on the same runs — propulsive power over the power put into the
blade — the level is 0.622 on the eight and 0.624 on the four at race pace,
about +0.035 on the instantaneous figure and still well below 0.754. The gap
is physics; the next candidate is the missing lift, which is tier 2.

**Published race pace at 380 W per rower, full hull:**

| boat | speed | band | |
|---|---|---|---|
| eight, rate 32 | 5.557 | 5.0–5.6 | in |
| four, rate 32 | 4.902 | 4.5–5.1 | in |
| single, rate 30 | 4.22 | 4.1–4.7 | in |

**The single used to miss** — 3.993 m/s, 2.6% below its band — and it was
recorded as a miss rather than tuned away. The cause turned out to be a bug,
not the power: a sculler's two oars were each balanced against the rower's
whole reflected inertia, so the body was counted once per oar and 2.2% of the
handle work over a drive went unaccounted for. With one seat balance —
`(I_crew + n I_oar) φ̈ = −n τ + Σ blade` — the energy books close and the
single settles at 4.22, inside its band. Sweep seats are bit-identical, so the
eight and four above did not move. (The reduced model's 4.05 was measured
before the same fix and has not been re-measured.)

#### An unfitted prediction — true of the oar alone, not of the full model

**Corrected 2026-09-13.** This section used to be headed "an unfitted
prediction that lands on the water" and called it the best result so far. The
measurement it rests on is real, but it was taken on the oar balance **alone**,
at a **fixed** 4.85 m/s, under a **constant** pull. On the full 6-DOF hull, at a
stated power and the measured front-loaded pull, it does not hold.

What was measured, and still stands as a statement about the unit: eight at
rate 28, boat held at 4.85 m/s, constant handle torque swept across a 4.4x
range of power —

| | drive fraction |
|---|---|
| the oar alone, 183–808 W per rower | 0.319 – 0.406 |
| measured on the water, [HF09] pairs, 20.6–31.5 spm | 0.296 – 0.395 |
| the ergometer-fitted formula | 0.378 – 0.465 |

What the full model does, settled at a stated power with the measured pull:

| boat | rate | W per rower | speed | drive fraction | on the water [HF09] | erg formula |
|---|---|---|---|---|---|---|
| eight | 28 | 180 | 4.23 | 0.534 | 0.362 | 0.445 |
| eight | 28 | 380 | 5.62 | **0.400** | 0.362 | 0.445 |
| eight | 32 | 380 | 5.56 | **0.467** | 0.395 | 0.468 |
| eight | 32 | 500 | 6.16 | 0.420 | 0.395 | 0.468 |
| eight | 32 | 650 | **6.78** | **0.377** | 0.395 | 0.468 |
| four | 32 | 380 | 4.90 | 0.510 | 0.395 | 0.468 |

At rate 28 and a race power the eight's drive sits between the water and the
erg formula. At rate 32 the drive *time* barely changes (0.856 s to 0.875 s),
so its fraction climbs to the erg formula's value. On the water crews shorten
the drive as rate rises, and they do it by pulling harder — and the model does
that too: at 650 W the eight's drive fraction reaches the on-water 0.377. **But
it is then doing 6.78 m/s**, far past the published 5.0–5.6 for an eight at
rate 32.

So **no single power reproduces both the on-water drive time and the published
race pace.** At the power that gives the pace the drive is 18% long; at the
power that gives the drive time the boat is 20% fast. That is physics, not a
missing input. Tracked in [TRACKING.md](TRACKING.md).

**It is probably not the blade-efficiency gap**, which this section first said
it very likely was. Tried on the oar balance alone — eight at rate 28, boat held
at 4.85 m/s, the torque 380 W needs — with a *draft* tier 2 blade on the
provisional [CG06a] coefficients: energetic efficiency rises from 0.624 to
0.735, most of the way to Kleshnev's floor, and the drive fraction does not move
at all (0.399 both ways; 0.361 and 0.359 at 5.5 m/s). More grip closes the
efficiency gap and leaves the drive time where it was, so the two gaps look
like separate causes. Oar alone and a draft blade, so this is evidence, not a
result, until it is measured on the full hull.

Two qualifications on the comparison itself: [HF09] measured coxless **pairs**,
so an eight and a four are not like-for-like against them; and there is no
sourced on-water drive fraction for a single.

#### Tier 2 on the full hull — half the efficiency gap, and the boats get too fast

`DynamicOarSimulator(..., blade_law="liftdrag")` runs the tier 2 blade: lift
and drag on the angle of attack, both load components applied to the hull, the
normal one turning the oar. The default law is still tier 1, arithmetic
untouched. Same boats, same stated 380 W per rower, 14 strokes:

| boat | blade | speed (m/s) | drive fraction | measured blade efficiency | surge swing |
|---|---|---|---|---|---|
| eight, rate 28 | tier 1 | 5.62 | 0.400 | 0.586 | 45% |
| eight, rate 28 | **tier 2** | **6.00** | **0.379** | **0.663** | 41% |
| four, rate 32 | tier 1 | 4.90 | 0.510 | 0.592 | 54% |
| four, rate 32 | **tier 2** | **5.27** | **0.486** | **0.669** | 50% |

Three things, measured rather than expected:

- **It closes a little under half the efficiency gap.** On the scored
  definition the level rises from 0.59 to 0.67, against a floor of 0.754 — so
  it still fails, by less. (The oar-alone probe's 0.74 was the *energetic*
  definition, which reads higher; that offset was measured before.)
- **The drive shortens by about 5%, and only because the boat is faster.** On
  the oar alone, at a fixed speed, tier 2 did not move the drive at all. On the
  full hull the boat speeds up and the drive follows. The four at rate 32 is
  still 0.486 against 0.395 on the water, so most of that gap remains, and
  "separate causes" mostly holds — with that qualification.
- **A better blade makes the boats too fast at 380 W.** The four settles at
  5.27 m/s, above its published 4.5–5.1. That turns the tension recorded
  earlier — boats reaching published pace with blades a quarter less efficient
  than real ones — from a quirk of a leaky blade into a real question upstream:
  either something in the drag is generous, or 380 W per rower is high for
  those published paces. That is the published-race-power data item already
  listed as blocked, now with a sharper reason to want it.

On provisional coefficients from a secondary source, and not yet a profile:
`research` still runs tier 1, and nothing here moves until the primary is read
and the scorecard runs on tier 2.

#### The inertia question, answered — derived, not fitted

The open decision was whether to lump an effective inertia (cheap, but a
new fitted parameter) or wait for the forward-dynamic rower. **Neither was
necessary.** The generalised inertia for the coordinate φ is
`Σᵢ mᵢ |∂xᵢ/∂φ|²`, and every term is already in the model: de Leva segment
masses, and segment velocities from the joint chain. `reflected_inertia()`
computes it.

It is **not a constant**: about 93 kg·m² early in the drive falling to 13
at the finish, because the legs move a great deal of mass per radian of oar
and the arms very little. A handle speeding up through the second half of
the drive is that, not a change of effort.

So the balance carries the term a varying inertia requires —
`I(φ)·φ̈ + ½(dI/dφ)·φ̇² = τ` — and dropping it would be a first-order error,
not a refinement.

**Two honest limits.** The profile *diverges at both ends*: the prescribed
crew motion does not stop when the prescribed oar sweep does, so `vᵢ/φ̇`
blows up. That is an inconsistency in the current kinematics, not a
property of rowing, and it means the reduction to one coordinate is valid
only over the interior of the drive — samples below a quarter of the peak
sweep rate are dropped and the ends clamped. And the profile *inherits the
ergometer*, since the joint angles behind it are the erg-fitted ones. When
the rower becomes forward-dynamic this stops being computed and becomes a
consequence of the multibody chain.

#### The superseded design question: what inertia?

`I·φ̈ = τ_handle − τ_blade` needs an inertia, and **the oar's own is far too
small.** Measured on the catalogue eight: `inertia_about_lock = 4.44 kg m²`,
and mid-drive slip of 2.77 m/s gives a blade force of 648 N at 2.56 m
outboard — 1660 N·m, so **φ̈ = 374 rad/s²** on the oar's inertia alone. The
sweep it has to produce peaks at about 11 rad/s², thirty times less: the
oar would slam through the drive in a fraction of the time.

The missing inertia is the rower. Reflecting crew mass through the 1.14 m
inboard:

| reflected crew mass | I | φ̈ at 1660 N·m |
|---|---|---|
| oar alone | 4.4 kg m² | 374 rad/s² |
| 40 kg | 56.4 | 29 |
| 60 kg | 82.4 | 20 |
| 80 kg | 108.4 | 15 |

So the effective inertia has to be ~25× the oar's, and essentially all of
it is body. **The oar angle's dynamics are the rower's dynamics.**

From that, the choice looked like this, and it looked like a real one:

1. **Lumped effective inertia** — oar plus the crew's reflected mass, as one
   number per seat. Cheap, keeps the prescribed crew kinematics, and gets
   the feedback loop closed. But the effective inertia is a new fitted
   parameter, which is the kind of thing this programme exists to remove.
2. **Wait for the forward-dynamic rower (phase 4)** and let the inertia come
   out of the multibody chain, where it is geometry rather than a fit.

**Both were wrong**, because the quantity is computable from things already
in the model — see the section above. The instinct that a default inertia
would become a parameter nobody remembered fitting was right; the remedy,
making it a required argument and forcing a choice, was not. Kept on the
record because a wrong framing that survived a day of work is worth being
able to recognise again.

---

### Phase 3 — tier 2 built, wired, drawn and scored; its gate is blocked on data

Everything phase 3 can do without Grift's traces is done: the lift-drag blade
as a tested unit, wired into the dynamic oar behind `blade_law`, both load
components on the blade-path figure, and the validation battery run on it as a
study. Its gate — does tier 2 reproduce the sign and timing of the measured
tangential force — needs the time-resolved traces of Grift et al. (2021), and
the coefficients themselves need their primary source. Both are in Blocked,
below. Tier 2 stays a study, not a profile, until they arrive.

### Phase 4 — the forward-dynamic rower (4.1 closed on a finding; 4.3 next)

**Why this is next.** The two gaps phase 2 and 3 left open both point at the
crew, not the blade. The drive runs long at a race power and tier 2 does not
shorten it; and the reflected inertia the dynamic oar leans on diverges at the
catch and the finish, because the prescribed body does not stop when the oar
does. Both are symptoms of a crew whose motion is prescribed in time, from an
ergometer, while its oar is not.

**The formalism** stays as decided — recursive Newton–Euler on a
free-floating base, tree-structured with kinematic loops, the boat, oars and
crew topology exactly — driven by joint torques, not muscles.

*Corrected on reading the paper* ([RK11], SOURCES.md). This page used to
credit the torque-driven part to Rongère, Khalil & Kobus (2011). It is not
theirs. Their model is **inverse dynamics**: every active joint, the oar angle
included, follows a prescribed periodic B-spline, and the boat's motion and
the joint torques are what the recursion returns — a clock crew, as ours was.
Their one kinematic loop (legs, buttock, sliding seat) is closed by projection
through a pseudo-inverse of the loop Jacobian, not by constraint forces; the
rower has no arms, and the oars are driven independently of the body. And
they conclude what 4.1 found: a total inverse-dynamics approach "is not so
realistic", because the oar motion and force cannot be controlled correctly,
and "a better approach may be an hybrid approach composed of inverse and
direct dynamics". Step 4.3 is that hybrid. The recursion and the loop
bookkeeping are theirs to follow; the torque drive and the handle held by a
force are not in the paper and have to be built and validated here.

**The steps, in the order each can be validated before the next is built:**

- [ ] **4.1 — The hands follow the oar.** Before any torque-driven chain, make
  the prescribed crew kinematically consistent with the dynamic oar.

  *The baseline, measured first* (settled stroke, 380 W): the clock crew's
  hands sat up to **0.19 m** off the dynamic handle on the eight and **0.74 m**
  on the single, whose oar ran 48° behind the body mid-drive. The arms are
  0.7 m long, so the plan's "rest of the body solving to reach it" could not
  be an arm solve: the whole body has to follow.

  *Built* (`coxswain/crew/follow.py`, `DynamicOarSimulator(crew="follows")`, a
  study): through the drive the body's stroke time is the prescribed time at
  which the sweep had the current angle, read from the stroke table — which is
  therefore kept, not bypassed — with velocities and accelerations by the chain
  rule. The oar's inertia is built from exactly those velocities, so the body
  has one kinetic energy whether the hull or the oar is asked; before this the
  oar assumed a following body and the hull felt a clock one. The recovery is
  retimed from the dynamic finish to the next catch.

  *The criterion first written here was wrong.* The reflected inertia cannot
  stop diverging in 4.1: it diverges because the prescribed sweep's rate is
  zero at its ends, and that is 4.2's to remove. The criteria are now: hands on
  the handle (holds, under 2 mm), one kinetic energy (holds, to 1e-9), and
  **the crew hands the hull no momentum of its own — which fails.**

  *The gate failure.* The hull feels the crew only through Σm·a. On the eight
  at 380 W that integrates to **+361 N·s per stroke** against a real change in
  crew momentum of +108; the clock crew closes to 0.005. Nearly all of it is at
  the finish (−241 N·s), where the dynamic oar is stopped dead at the finish
  angle and a following body with it; −34 at the catch, where the retimed
  recovery arrives moving and the drive starts from rest; the rest inside the
  rate floor. The first settled run — eight 5.62 → 5.06 m/s, drive fraction
  0.400 → 0.424 — measured that defect, not the physics, and predicted the
  opposite of what I had stated beforehand. It is void. Pinned as a strict
  xfail in `tests/test_crew_follows.py`; TRACKING has the fix options.
  *The dead stop's mechanism is now sourced (2026-09-14; TRACKING, finish
  item).* On [CR06]'s single, Newton's law on the blade-out 1.2 kg scull,
  driven only by her measured handle force, turns the oar round at 0.999 s
  and −44.03°. She turns round at 1.025 s and −44.34°. The model's oar
  instead reaches that angle at 0.870 s, sweeping at 114 °/s, and freezes.
  Fix path: release by blade slip, then a dynamic blade-out oar under the
  rower's handle torque until it turns.
  - *Built as a study, validated:* with her handle force unclipped (her push
    carries the slip through zero), the blade releases at 0.909 s against
    her 0.894 s. The oar turns round at 1.023–1.025 s against her 1.025 s,
    travelling 5.3° against her 5.2°, and stops at ~0 °/s with no energy
    dropped. The hull is unchanged.
  - *Angles are 9.7° past hers at turn-round.* 8.1° of that is the model's
    drive lead at her release, which grows from mid-drive; the fix's phase
    adds 1.6°.
  - *Blocked:* with the torque clipped at zero, quadratic slip drag never
    crosses zero and the blade never releases. So promotion needs a sourced
    recovery-push law for the research pull shape.
- **Drive-angle lead traced to the blade coefficient** (2026-09-14).
  - *The evidence:* her traces alone imply C₂ = 2.3–3.4× the computed
    nominal 58.7, and 2.4× at mid-drive, which is [CR06]'s own best fit.
    With C₂ × 2.4 on her stroke (16 strokes, settled), the oar-angle rms
    against her falls from 8.87° to 2.26°. Power from her force drops from
    281 to 250 W, against her implied 260 W. Hull speed goes from −1.8% to
    −2.4%.
  - *What remains:* a 3–4° early-drive lag and a turn-round 47 ms late.
  - *Candidate research-profile option, not adopted.* The fit lumps
    transient added mass into C₂. The profile does not switch on the
    separate Patton blade added mass, so there is no double count today, but
    the two must stay exclusive. Holt's singles slips are the check before
    adopting it. Shipped value unchanged.
  - **Holt's singles check passed** (oar-only probe, equal power, control
    reproducing the recorded rows exactly).
    - Speed gap closes 3.0–3.5 points: M1x −1.0/−1.2%, W1x −4.5/−4.8%.
    - Blade efficiency 0.69–0.70 → 0.78–0.79, inside Kleshnev's
      0.785 ± 0.031, an independent population target.
    - Slips unchanged; force peaks 0.03–0.05 s later.
    - Sweep C₂ has no fitted value and is untouched.
    - **Decision: adopt as a research/learned `PhysicsProfile` scull blade
      coefficient**, exclusive of the Patton blade added mass, with tests.
      Shipped value stays 58.7.
  - **Tier 2 now has a measured test, and fails it** (2026-09-18,
    `cr06/blade_law_vs_her.py`). Scored against the normal blade load implied
    by [CR06]'s oar balance, tier 1 with the fitted C₂ gives rms 25.1 N and
    tier 2 as shipped 82.3 N, with tier 2's error concentrated at the catch
    (124 N) where it predicts 246 N against her 31 N. The cause is the lift
    term acting on the axial flow, which dominates the dynamic pressure at a
    small angle of attack. Her drive would choose A_l 0.25 / A_d 4.11 against
    the shipped 1.25 / 2.07, and even then beats the one-parameter slip law
    only 21.5 N to 25.1 N. **The [CG06a] constants should not be trusted for
    a catch, and tier 2 is not the fix for the early-drive lag.**
  - **Built** (2026-09-18): `PhysicsProfile.scull_c2`, `None` on `shipped`,
    140.88 on `research` and `learned`. Applied to sculling rigs only, read by
    `OarDynamics.from_boat`; `BladeModel`'s own defaults unchanged; sweep keeps
    84.5. `DynamicOarSimulator` refuses it together with
    `blade_added_mass="patton"`. Tests in `tests/test_research_scull_c2.py`.

  *Fix (b), and what it showed.* The velocity jumps are now handed to the
  hull as impulses through the system mass matrix, conserving the momentum
  of hull plus crew (unit-tested exactly). Measured with RK4's own weights,
  that leaves **+148 N·s a stroke on the eight** and +13.5 on the single,
  sitting in the first step off the catch and the last steps before the
  finish — inside the rate floor, where the pose runs through the stroke
  table at the true clock rate and the velocity is scaled by the capped one.
  Using the true clock rate in the acceleration was tried and overflowed (it
  reaches 7×10¹⁴ at the catch). The settled runs with the impulses — eight
  5.36 m/s against the clock crew's 5.62, single 4.20 against 4.22 — still
  carry that leak and are not results.

  *A requirement 4.3 inherits from [CR06]'s release rule:* the oar must be
  handed into the drive **already moving**. Wired in as a study, the rule
  froze the oar at the catch, because today the drive is started by the water
  loading a blade parked at rest under a zero pull (TRACKING). The rower that
  carries the oar through the recovery is what removes that. Blade added
  mass, wired in as a second study, needs the same: parked in a moving boat
  the blade enters at `w_n ≈ 3 m/s`, and the water it sets moving at entry,
  63 N·s per blade on the eight, swamps what added mass does through the
  drive (TRACKING).

  *4.3a, the catch, done as a study (2026-09-13).* That requirement did not
  need the torque-driven chain. `catch="sweep"` hands the oar in by [CR06]'s
  own entry rule: on the prescribed sweep, blade out, until the blade's normal
  velocity is zero (their eq. 16), then torque-driven with the sweep's angle and
  rate. The kinetic energy the sweep carries in (8.9% of handle power on the
  eight) is counted as rower work. At equal power the eight at rate 28 goes
  5.53 → 5.87 m/s and blade efficiency 0.56 → 0.71; the release rule now runs
  and never bites (TRACKING). The scorecard on it keeps every target's status
  and moves the failing blade-efficiency level from 0.56 to 0.71 on the eight;
  the efficiency-proportional-to-speed signature is gone (TRACKING). Power
  matching that counts entry work is in: profiles name their catch, and
  `torque_for_power` matches a sweep-catch crew's wattage on a cached settle,
  used by `simulator_for` and the scorecard. Since 2026-09-13 the `research`
  and `learned` profiles catch by the sweep: tier 1 blade efficiency 0.714 on
  the eight and 0.681 on the four, still short of the band; tier 2 on the four,
  0.795, the first pass of that target; and at the stated 380 W the eight and
  four now outrun their race-pace bands, which sharpens the unsourced-power
  tension (TRACKING). Blade added mass now runs on the sweep catch
  (2026-09-14): entry momentum left out is gone by construction, exit momentum
  at the finish angle remains, and at equal power added mass makes the boats
  1.1–2.0% faster with blade efficiency 0.726–0.769 (TRACKING). Next: the
  following crew on the sweep catch, and the finish, which is blocked on data.

  *A hypothesis for 4.3 to test, from Holt's measured force descriptors
  (2026-09-14, TRACKING's Holt singles item).* Gate force was derived from the
  signed body and oar balances. At equal power the research singles' catch
  slip is 21.5° and 26.0° against Holt's 7.7° and 9.7°, and the finish slip
  19.3° and 23.8° against 14.1° and 18.1°. The oar sweeps as fast as
  [CR06]'s measured oar after the catch but carries about a fifth of the
  measured gate force. Neither a pull shape fitted to [CR06]'s measured curve,
  the inertia clamp (`RATE_FLOOR` 0.25 → 0.60) nor Patton blade added mass
  moves the catch by more than 1°.
  - **Every force curve in use is measured handle or gate force** (Kleshnev,
    [CR06]'s F_hand, Holt). The dynamic oar applies it as **muscle torque**
    on a balance that also carries the body's reflected inertia.
  - Early in the drive most of that torque accelerates the body, so the
    handle lags: a long catch. Late in the drive the body returns it, so
    force lingers: a long finish.
  - Applied as handle force, the [CR06] curve gives 8.4° at Holt's M1x
    thresholds.
  - 4.3's torque-driven chain decides how muscle torque splits between body
    and handle. **Its gate: reproduce the measured handle-force curve's ends,
    not only its middle.**
  - *Probed the same day, by removing the body from the oar balance.*
    - Catch slip falls 6–8° (M1x 21.5 → 14.7°), still 5.6–10° long.
    - The finish does not move.
    - Peak/mean with the cr06 shape equals Holt's (1.91 against 1.90).
    - The singles' speed gap closes 3.3–3.9 points at equal power.

    So the body explains about half the catch, and the blade's entry the
    rest. The standard build also charges the rower for body energy that the
    dead-stop finish throws away, whereas Holt's handle power excludes it.
    4.3 must account for where that energy goes.
  - *Time-resolved targets for 4.3's gate, from Legge et al. (2026)*
    ([LE26], world-class scullers, digitised; TRACKING's Holt singles item).
    The model at their speeds misses every one of these, so none can be
    fitted to:
    - boat acceleration back above zero **0.07 of the cycle** after the catch,
      with a first peak of about 4 m/s² near 0.09 (model: 0.14, no first peak);
    - gate force of about **100 N per gate already at the catch** turning
      point, and a peak 0.38–0.41 s after it (model: zero, 0.48–0.52 s);
    - stretcher force **ahead of gate force into the catch**, 426 against
      203 N (both gates) at the catch and 0.11 s earlier to 300 N. The body is
      driven through the feet, which a torque-driven chain with a stretcher
      contact can represent and the present oar balance cannot.
  - *Two targets, not one (2026-09-14).*
    - **Force curve.** Taking the body off the oar balance fixes about 40% of
      the gate-force shape error. It does not move the hull.
    - **Hull.** Splitting the hull's acceleration around the catch shows why:
      it is ten times more crew reaction than blade. The prescribed,
      ergometer-fitted body tracks the approach to the catch within 1 m/s².
      But it reverses too gently: a −9 m/s² plateau through the catch,
      against a measured −14 m/s² dip that swings to +4 m/s² within 0.10 of
      the cycle. So 4.3 must also produce the body's reversal at the catch,
      as the stretcher and legs drive it.
    - **A target to check that against:** a measured on-water body motion,
      such as [CR06]'s seat and back traces.
    - **Checked against those traces.** [CR06]'s measured legs reverse
      at the catch with an acceleration of 12.0–15.4 m/s², robust to
      smoothing. The model's legs manage 6.9 m/s², a broad plateau. Measured
      leg velocity reaches half its drive peak in 0.075–0.078 s, the model's
      in 0.102 s. The measured trunk swings late in the drive; the model's
      opens 0.10–0.13 s early and travels 30% further. Leg travel agrees to
      millimetres. So 4.3's body targets, for one athlete:
      - leg acceleration at the catch above about 12 m/s²;
      - half drive leg velocity within about 0.08 s of the catch;
      - back 50% swing no earlier than about 0.58 s into a 1.94 s stroke.
    - **What the present kinematics can and cannot reach** (TRACKING,
      sequencing grid).
      - A trunk warp of −0.15 in the existing `SegmentSequencing` puts the
        back's 50% point at 0.583 s and halves its shape error.
      - No leg warp sharpens the catch. Leading the legs makes the reversal
        gentler (6.9 → 4.7 m/s²), and most leg leads leave the hands short of
        the handle.
      - The limit is the representation: Caplan & Gardner's four common
        keyframes through a few Fourier harmonics cannot make a sharp,
        short spike.
      - So 4.3's body must come either from a measured on-water joint
        trajectory or from joint torques whose catch reversal follows from
        the stretcher and blade loads, not from warping the keyframe fit.
    - *Corrected, 2026-09-14:* the model-side catch-window
      **accelerations** in this and the next items were first evaluated
      with the blade forced into the water through the sweep catch's
      pre-entry phase, which overstated catch deceleration by ~1–2 m/s².
      All were rerun with the true air mask (TRACKING, "the same artefact
      reaches five earlier [LE26] scripts"). Only the catch minimum moves;
      every conclusion stands.
      - **Smooth-body dip:** 29–30% shallower than measured.
      - **Leg time-law dip:** 25–28% too deep.
      - **Both measured inputs:** 26–29% too deep.
      - **Unchanged:** the return after the catch, first peaks, gate forces
        and power.
      - The [LE26] measurements and every [CR06] velocity result were never
        affected.
    - **The two targets are coupled, not separable** (TRACKING, measured
      leg time-law).
      - Driving the body on [CR06]'s measured leg motion makes the hull's
        catch dip sharp, as measured, though ~~34%~~ 25–28% too deep
        (corrected for the air-mask artefact, 2026-09-14).
      - It delays the return to positive acceleration (zero at 0.165 of the
        cycle against 0.069), with no first peak.
      - The return needs the blade loaded fast: [LE26] measures about 208 and
        416 N per gate at 0.05 and 0.10 of the cycle.
      - So 4.3's gate cannot be met by the body or the force curve alone. The
        stretcher-driven reversal and the early blade load come from the same
        catch.
    - **One athlete, every input hers: what is left for 4.3 (2026-09-14;
      TRACKING, [CR06] self-consistent test).** Driven by [CR06]'s single's
      own measured handle force (both hands summed), leg and back
      displacement, rig and rate, with nothing fitted:
      - **Speed:** 4.109 m/s against her 4.191 (−1.9%). The oar angle, a
        dynamic state, follows hers and reaches the finish at 0.455
        against her release at 0.461.
      - **Boat velocity rms:** 0.035 m/s, against 0.203 for the catalog
        body. The recovery is reproduced.
      - **Catch dip:** still 0.13 m/s too deep through 0.05–0.20 of the
        cycle, at the right time. Blade entry before the turning point is
        worth about 0.06 of that; about 0.08 remains.

      So the hull, blade and oar dynamics pass. 4.3's work narrows to two
      things:
      - a body whose leg and trunk time-laws match on-water motion, which
        the four-keyframe fit cannot produce;
      - the catch itself: force on the blade before and during entry, and
        the stretcher-driven reversal.

      The earlier [LE26] overshoot was not mostly cross-athlete mixing,
      because it survives with one athlete's own data.
    - **Step 4.3's first two rungs, on her stroke (2026-09-14; TRACKING).**
      *Scripts:* the originals were lost; rebuilt 2026-10-24 in `research/cr06/` (`stretcher_cr06.py`,
      `hip_topdown_cr06.py`, `trunk_forward_cr06.py`), compared with this record in `research/cr06/README.md` and SOURCES §178.
      - **Stretcher force** from the body's momentum balance.
        - *Target:* sourced. About 310 N at the catch from her data on a
          segmental body, and [LE26] measures 335 N. The stretcher leads the
          gate into the catch.
        - *Model:* 190 N, leading the gate force too. It is short because
          its hull brakes 1.9 m/s² harder through the catch, the known
          too-deep dip.
      - **Hip moment** (trunk on thighs), top-down from the handle on a
        rigid body on her time-laws.
        - *Checks:* kinematics round trip to machine precision; her hull
          still followed (0.030 m/s rms); linear and angular momentum books
          closed.
        - *Result:* 2.7 N·m/kg (both hips) at the catch, 3.5 at maximum
          handle force.
        - *Composition:* at maximum handle force the handle is about half,
          on a 0.23 m lever. The catch is weight and reversal.
        - *[BU13]:* its elite-ergometer pattern agrees. Its magnitudes are
          not reachable by top-down statics and serve only as order of
          magnitude.
      - **Knee and ankle:** the foot-force direction is now sourced for women
        ([BU15], ergometer: 36° above horizontal at maximum handle force;
        SOURCES §177). It settles the leg's support moment (knee extensor plus
        ankle plantarflexor): about 140–205 N·m at the catch, direction-free
        because her shank is vertical there, and 32 N·m (−10 to 75) at maximum
        handle force, where the force runs along the shank. The split between
        knee and ankle waits on where on the footplate the force acts.
      - **Trunk driven forward by the hip torque** (rung 3): the round trip
        returns her trunk angle to 0.003° (0.015° from the saved torque).
        But the open loop is an inverted pendulum. A 0.1° error grows 720×
        in one stroke, e-folding in about 0.29 s. So the torque-driven
        chain needs a stroke-tracking controller, as planned, and its
        requirement is now a number. Next: that controller around the
        rung-2 torque as feedforward, with a sourced sensory delay.
      - **A delayed feedback controller on that trunk** (rung 4).
        - *What holds:* PD at 5 rad/s holds her trunk at every sourced
          delay up to 117 ms. A 0.1° offset costs 0.6 N·m, but a 10 N·m
          bias leaves a 3–4.6° error.
        - *What fails:* at 10 rad/s it tracks to 0.7° up to 45 ms, reaches
          the edge at 75 ms, and fails at 100 ms.
        - *So:* at human latencies feedback can make only slow corrections,
          and the feedforward torque pattern must carry the stroke. That is
          a measured constraint on 4.3's stroke-tracking controller and on
          tier 3.
        - *Caveats:* one-way coupling to the hull; ζ fixed at 0.7.
      - **Two-way coupled** (rung 5). The controlled trunk now sits inside
        the simulator's state, so hull and trunk act on each other.
        - *Validated:* undisturbed, it reproduces rung 2's hull to 2 mm/s
          (velocity rms 0.0297 m/s) and her trunk to 0.002°, with no
          feedback torque.
        - *Under a 10 N·m bias:* it matches the one-way controller within
          0.1° and 0.3 N·m, and moves the hull by 1 mm/s.
        - ~~*So:* the delay findings carry over.~~ **Withdrawn:** with the
          feedback delayed 117 ms, the coupled system diverges over 12
          strokes (45.6° trunk error), where one-way over one stroke held.
        - *Linear check of the one-way loop over 40 s:* 5 rad/s is stable
          to ~132 ms; 10 rad/s only to ~72 ms, so rung 4's 75 ms "edge" was
          already unstable.
        - *Not the script:* the coupled loop holds at 45, 75 and 100 ms and
          matches the one-way results there. The real system's long-run
          boundary lies between 100 and 117 ms, below the linear ~132 ms.
          The coupling or the stroke-varying plant takes the margin; the
          runs do not separate which.
        - *Against sourced trunk latencies (103–117 ms, ~17 ms shorter
          anticipated):* the gentlest useful loop sits on its stability edge.
          So feedforward must carry the stroke, and anticipation is a
          requirement for a safely stable trim, not a refinement.
        - *Prediction, on the linear trunk mode:* a plain Smith predictor
          fails even with an exact model, as theory says for an unstable
          plant. A finite-horizon state predictor does work. It propagates
          the delayed measurement over the window with its own recent
          commands. With an exact model it restores the undelayed decay at
          117 and 200 ms; with the model's instability rate 20% wrong it
          still holds to 343–472 ms. So an internal model removes the
          latency limit, which is the job the plan gives tier 3's
          action-history context.
        - *In the nonlinear coupled simulation at 117 ms,* the predictor
          prevents the divergence (12.3° max instead of 45.6°). But under a
          10 N·m bias its steady offset is 3.2× the undelayed loop's.
        - *Mechanism, confirmed linearly:* an unmodelled constant load
          doubles the predictor's offset (5.43° against 2.59°), and a
          disturbance estimate removes it exactly.
        - *So:* 4.3's controller, and tier 3's learned rower, need an
          internal model that both predicts over the delay and estimates
          unseen loads.
        - *Confirmed in the coupled simulation:* predictor plus a slow
          disturbance observer, at 117 ms under the 10 N·m bias, holds the
          trunk to 4.44 / −3.61°. That is within 0.2° of the undelayed loop,
          with 27.6 N·m of feedback and hull velocity rms 0.0314 m/s.
          The estimate (−1.49 rad/s² against the bias's 1.13) also absorbs
          the stroke-varying model mismatch.
        - **Proposed tier-3 acceptance test:** a constant unmodelled load at
          a sourced delay, tracked to within the undelayed loop's offset.
        - **Reversed 2026-10-26 (SOURCES §182): the coupled results are reproduced.**
          With the gains designed on the coupled plant, the rebuild gives the
          record's bias error (−3.46° against −3.43°), diverges at 117 ms
          (linear boundary 114 ms), and reproduces the predictor (12.3°) and
          the predictor with an observer (5.5° against 4.4°), so the
          numbers above stand. The recoil finding stays: designed without
          it, the gains hold the trunk half as stiffly; designed with it,
          they lose delay margin (144 → 114 ms), into the measured trunk
          latencies. *What was written on 2026-10-25, superseded:*
        - ~~**Revised 2026-10-25 (SOURCES §179): the coupled premise is not
          reproduced.** Rung 5, rebuilt two-way (`research/cr06/coupled_trunk_cr06.py`),
          does not diverge at 117 ms: the hull's recoil lowers the trunk's
          effective inertia to ~6.3 kg·m², which with the one-way gains halves
          the net stiffness (10 N·m bias: 8.96°, not 3.71°) and raises the
          delay boundary to ~147 ms. The record's bias case matches a run in
          which the hull did not feel the trunk. So the coupled-simulation
          numbers above (45.6°, the predictor's 12.3°, the observer's 4.44°)
          rest on a run that cannot be reproduced, and need re-running on the
          rebuilt plant (their scripts were lost too). The linear findings
          (the predictor's offset doubling under an unseen load, removed by a
          disturbance estimate) do not depend on it and stand. **Next:** gains
          designed on the coupled plant, then the predictor and observer on it.~~

  *Qualified on reading [CR06] in full:* the direction of slaving decides
  it. [CR06] slaves the **oar to the body** — smooth prescribed leg, back and
  arm motions, the oar angle given by the hand-on-handle relation, arms free —
  and that is consistent by construction: no jumps, momentum exact, and the
  oar never stops. What fails is the direction 4.1 took, a body slaved to an
  oar whose angle is *integrated* under a torque. [CR06]'s price is that the
  oar is not predicted; the coordination is fitted.

  **Closed on a finding, not a pass.** A body slaved *kinematically* to the
  oar cannot hold its hands on the handle and conserve momentum at once,
  because the ergometer-fitted body is still moving where the sweep's rate is
  zero — the same inconsistency `reflected_inertia` already documents. The
  way out is to enforce hand-on-handle by a constraint force rather than by
  construction: the kinematic loop of Rongère's formulation, i.e. step 4.3.
  4.2 (the sweep as an output) needs that too, so it follows 4.3 rather than
  preceding it. The following crew stays as a study, marked as not
  momentum-consistent.
- [ ] **4.2 — Sweep shape becomes an output.** With the hands on the dynamic
  handle, `OarAngleSweep.flatness` has nothing left to set, and is deleted from
  this path. *Validated by:* the sweep that results, against a measured oar-angle
  trace when one is obtained.
- [ ] **4.3 — Joint torques drive the chain.** *Groundwork so far:* every
  segment now carries its principal moments of inertia from de Leva's own
  Table 4 radii of gyration, lumped segments by the parallel-axis theorem —
  the chain had masses and lengths but no rotational inertia. Recursive
  Newton–Euler on the
  free-floating base, with a stroke-tracking controller fitted to the erg data
  as ONE operating point, not as the model. *Validated by:* reproducing that one
  operating point without being tuned past it.
- [ ] **4.4 — Synchronisation and roll controllers.** Hand-written, per the
  plan: the classical baseline tier 3 has to beat. The coupled-oscillator model
  is kept as the null hypothesis.

**Gate:** does the predicted crew centre-of-mass excursion land in the measured
band without being fitted to it? That is the test the prescribed crew cannot
take, because for it the excursion is an input.

**What phase 4 is expected to move, stated before it is measured,** so the
measurement can contradict it: the drive fraction at race power (0.467 on the
eight at rate 32, against 0.395 on the water), and the part of the efficiency
gap tier 2 left (0.664 against a floor of 0.754).

## Blocked, and on what

Letters asking for the three datasets below are drafted in
[DATA_REQUESTS.md](DATA_REQUESTS.md) §9 (Grift et al., TU Delft — the
immersion curve and the tangential force traces) and §10 (Hill & Fahrig —
the boat speeds that go with their drive durations).

| what | blocked on | why it cannot be guessed |
|---|---|---|
| Immersion curve refit | Grift et al. (2019), JFM 866 — the full C_D against depth figure | Three points from the abstract (1.10 at the surface, 1.60 at ~20 mm, 1.30 deeper) are enough to show ours is *qualitatively* wrong — monotone where the measurement has an optimum — and not enough to fit. Three second-hand numbers are not a basis for physics. **2026-09-27: the curve is in [G20] Fig. 2.4** (Grift's open PhD thesis), read to ±0.03 at eleven depths (SOURCES §159). Unblocked for a refit; the exact data would still sharpen it. **2026-09-27, done for the dynamic oar** (`BladeDepth`, sprint 1 #2): worth ≤0.2 IVV points on [BR24]; no further data needed for this purpose (SOURCES §162). |
| Entrainment term | the same paper | They show a single added-mass coefficient does not capture prolonged acceleration and define an entrainment rate instead. The rate is in the paper, not in the abstract. **2026-09-27:** [G20] eq. 2.15 and Fig. 2.11c give the model and model-scale rates (2.7–6.2 kg/s); no full-scale scaling law, so still blocked on scaling, not on the paper (SOURCES §159). **2026-09-27: promoted in sprint 1 (#5)** — his measured blade loads with little normal slip (the slip law gives 37 of his 105 N·s per oar at his kinematics), which is what an unsteady load does; the full-scale scaling becomes a sourced range, swept; the athletes validate it and tune nothing (SOURCES §162, SPRINT rules 5–6). **Built (§163):** Patton and [LB19] added mass as a sourced range, with tier 2; worth 1–1.5 IVV points and within 0.4 of each other. Entrainment growth itself (Grift's rate) is still not built. |
| Tier 2 coefficients — **located, provisional** | Caplan & Gardner's own paper, to verify the constants | Found via a secondary source, [CG06a] in SOURCES: `C_L = A_l sin 2α`, `C_D = A_d sin²α`, with A_l = 1.25 and A_d = 2.07 for the Big Blade. The primary is paywalled. The shape is corroborated and the scale agrees with [CR06] in order, so tier 2 can be built on them — labelled as resting on a secondary source until the primary is checked. **Superseded 2026-09-18: [CG07], the primary, read and matching (A_d 2.07 at 90°, A_l 1.25 at 45°); quarter-scale and quasi-static, so full-size and moving-blade corrections (Coppel: −35% / +67% on drag) remain open (SOURCES §159).** |
| Tier 2 validation | Grift et al. (2021), JFM 918 — time-resolved force traces | The only source found that gives the tangential component, which the model has never had. **2026-09-27:** [G20] ch. 3 (the same study): 60% drag / 40% lift over the drive, lift dominating at the start, isolated hydrodynamic force small after the catch and peaking near −10°. Traces are figures only (SOURCES §159). **2026-09-27: a measured normal load and blade velocity together, on the water:** [BR24] gives his blade's C_N against attack angle — below tier 2 at the catch (0.17 against 0.39 at 0.1 s), far above a steady plate mid-drive (5.6–7.9 at 60–90°). The normal component only; the lever is a named, swept choice (SOURCES §162). **2026-09-29:** tier 2 reproduces [CG07]'s measured Big Blade points (rms 0.07 / 0.10 over 0–90°); the full-size correction is Coppel's per-angle ratio, re-read from his Figs 3.25–3.26 against Table 3.7 (SOURCES §165). |
| Coordination replication | the forward-dynamic crew (phase 4) | Nothing to run it against yet. |
| The masters eight in the research report | a sourced handle power per rower for a masters eight | The dynamic oar is driven at stated watts. `MASTERS_POWER` is a force scale, and the only scale-to-watts conversion in the project is the questionable `mean_handle_power`. Coaching material gives ranges (roughly 100–200 W for social masters), not measurements, so the eight's steering run and settled speed are left off the research page rather than invented. Its lines are still priced, because the route evaluator never runs the simulator. |
| Validating against published race pace | a published **race power** per boat class | The regression tests compare settled speed against published pace while driving each boat at `power_scales = 1.0` — which is 540 W per rower for an eight at 24 spm, 720 at 32, 854 at 38, 795 for the four and **1124 for a single at 30**, against roughly 330 W a crew can hold for six minutes. Every boat beats race pace, which is the only thing that could have happened. Scale 1.0 is a force scale, not a wattage, and it does not even mean the same thing between boats. Fixing the comparison means stating the power first, and that needs a source. **2026-09-26: one pair now exists** — [BR24]'s elite single, 432 W handle power at 4.641 m/s and 32.4 spm; the research model on his rig and arc gives 4.652 m/s (+0.2%). One athlete, not a boat class (SOURCES §158). |
| Putting the drive fraction right | a decision, not data | [HF09] on-water pairs and Telfer's ergometer rowers disagree by ~0.08 of the cycle and both are right about their own conditions. Choosing the on-water number moves the time base of every calibration in the project, so it belongs in `research` behind the scorecard. **2026-09-26:** a third point, [BR24]'s on-water single, keeps force above 10% of peak for 0.50 of the cycle — longer than Telfer's 0.47 and far longer than [HF09]'s pairs, so the on-water number is boat-dependent (SOURCES §158). |

---

## Phase 4.3 progress (2026-09-29)

- **Rung 1, hands on the handle** (`crew="handle"`, SOURCES §167): the constraint on the
  prescribed body; oar angle from the hands, handle force as the reaction, power an output.
  IVV 46–55% against the athletes' 49%; speed within ±2% at equal power. Open: the handle force
  peaks 0.16–0.20 s after entry against the population's 0.38–0.43 s.
- **Rung 2a, sourced hands** (SOURCES §169a–171): [K05] Fig. 1's on-water drive law, smoothed
  within its digitisation error, reproduces [BR24]'s oar angle unfitted. Rung 1 with it and the
  tier 2 blade: IVV 54 / 50% against 49%; force width in the populations' band (peak/mean
  1.94 / 1.71), peak early (0.11 / 0.28 s). Blade added mass runs with the hands on the handle;
  held constant from entry it spikes the handle; the cure is immersion-scaled added mass (§172),
  not Grift's entrainment, which keeps the potential mass from the first instant. *Built (§173):*
  BioRow's burial norm validates (catch-to-buried, entry timing); population force curves bound
  the entrained water at entry below ~0.1 of Patton, so the best catch is immersion without it.
  *Population test (§174):* [K05]'s hands **and body** with the slip law reproduce [K05]'s own force
  shape and catch dip; tier 2 fails; the drive law's turning points are now physical. With the
  population's leg travel its boat motion is reproduced (§175); the athletes still swing 12–20% over.
- **Rung 2, next:** relax the body — joint torques move it against the handle load, so the
  hands' time law is an output. The trunk rungs (TRACKING: hip moment, trunk forward dynamics,
  delayed PD) are its pieces; knee and ankle: the support moment is settled by [BU15]'s direction (§177); the knee/ankle split waits on the footplate centre of pressure.
- **Rung 2, built (§181), and what limits it (§183, 2026-10-27).** The hands' time law is an output; [CR06] passes
  S2.5's gate, [BR24] misses because the blade lets go: on his own measured motion every sourced quasi-steady blade
  (slip, lift-drag CG07/Coppel/Sliasas-Tullis, centre or span) carries 0.08-0.31 of his torque in the fourth fifth of
  the drive. **Next rower item: an unsteady blade load** (sourced form, tested open loop on [BR24] and [CR06] first).
- **Rung 2 on the sourced blade (§199–202, 2026-10-31): S2.5's gate passes on both athletes.** The tangential load the
  review blade carried is a construction artefact ([CG07]'s measured points and [H10] on the water put it at ~2–3 % of
  the normal load). The cross-flow normal law with no tangential load, nothing fitted: [CR06] −1.2 %, IVV 51.5 % (49.4);
  [BR24] +2.6 %, IVV 52.4 % (49.1); his muscle scale falls 1.70 → 1.60. [CR06]'s hands are worse than on the slip law
  fitted to her (3.3° against 1.9° rms). **Promoted to the research profile the same day** (Decisions; scorecard: every
  target passes on both boats).
- **The catch (§203):** the clock turns dynamic once the blade is buried (BioRow's 6° catch slip), not at the catch,
  where the clock coordinate degenerates; the entry spike is gone; [BR24]'s hands 0.016 rms, [CR06]'s 5.2° (the drive
  law's slow catch, 4.3a, now exposed).
- **The trunk in the loop (§204):** `research/crew/rung2_trunk.py`. Posture-only feedforward drifts 16–21° and fails
  the gate; an internal model of the body's own motion holds the trunk and reproduces rung 2. The remaining 3–4 points
  of IVV are not the trunk's control.
- **What the remaining IVV gap is (§205–206, 2026-10-31).** The placement made muscle-driven (clock dynamic from
  entry, immersion on) changes nothing: [CR06]'s fast catch is hers. **With each athlete's own leg and back timing as the
  posture path, rung 2 reproduces their IVV within 1.3 / 0.8 points** (50.7 / 49.9 % against 49.4 / 49.1) and speed
  within 2.3 %, nothing fitted: the gap is the body's sequencing. The trunk on the hands' clock needs an instant
  internal model; with an efference copy and 100 ms of perception and feedback delay it wanders 29–39°.
  **Next rower item: a multi-clock body** — legs, trunk and arms each on their own time law and muscles, sensed with
  realistic delays, so that sequencing is an output (then the torque-driven chain).
- **Literature review before building it (§207, 2026-11-01; docs/NEUROMUSCULAR_CONTROL_REVIEW.md).** The field's
  model of self-control is layered. At the bottom is the muscle's own zero-delay impedance. Above it are spinal
  reflexes (20–45 ms; trunk loop 40 ms) with phase-dependent gains, and possibly a pattern generator. On top, an
  efference-copy estimator corrected by delayed sensing feeds near-optimal feedback. The review accounts for both §206
  failures: reading τ'' late is a neutral delay loop with acceleration gain ≥ 1, and the trunk wander comes from all
  stabilising stiffness sitting behind 100 ms, where people have about half at zero delay and the rest at 40 ms. As an
  independent check, the trunk plant's λ_c² I matches the measured gravity term. **Build order, each step gated
  (review §12):**
  1. Hill-type leg, trunk and arm groups;
  2. activation-scaled intrinsic stiffness;
  3. spindle and tendon-organ reflexes;
  4. three excitation modules on one neural phase oscillator entrained to the catch and stretcher loads;
  5. a delay-aware estimator (rung 5's predictor generalised).

  Optimal feedback control, collocation and fatigue come after.
- **The build begun (§208, 2026-11-01).**
  - *Step 1:* the sourced joint muscles are built, but the capacity check fails at the catch because the knee and
    trunk angles there lie beyond the strength data (DATA_REQUESTS §13).
  - *The catch posture (§169a), fixed:* the hands follow the shoulders while the arms are straight
    (`BodyCoupledDriveSweep`, footboard for a straight-arm catch). This exposed two things, both now open:
    - the keyframed body moves the shoulders too early;
    - on the athletes' own timing the grips reach 1.12 arm lengths mid-drive, which needs a shoulder girdle. The
      hand-over to the arm draw is also too abrupt.
  - *Steps 2–3 on the trunk:* the sourced lower layers halve §206's wander to 13–17°, with the 100 ms PD on top, but
    cannot hold the trunk alone.
  - *Next:* the arms' own clock (a muscle-driven draw, which removes the abrupt hand-over), the shoulder girdle, and
    the delay-aware estimator for the trunk.
- **The arms on their own clock (§209, 2026-11-01).** The elbow's time law comes from population data: Pitto et al.
  2024, 12 scullers on water, fitted by a held 10.4° and a minimum-jerk draw from 0.465 of the drive (1.3° rms), the
  return to 0.751 of the recovery (`coxswain/crew/arm_draw.py`). The hand is the shoulder plus an arm of that reach
  around the whole cycle (`BodyCoupledDriveSweep` drive and recovery tables). The finish flexion is solved from body
  and rig and checked against the population's 100°.
  - The hand-over spike is gone: peak 1174 / 1039 °/s² against the law's 1220 / 1164 (was 6300).
  - On the athletes' own leg and back timing the finish elbow is 104.6° / 116.3° (in band) and the late drive
    matches to 2°. The ~10° mid-drive lead that remains is the shoulder girdle.
  - The draw is kinematic; a muscle-driven draw (elbow generator against the handle force) is its refinement, and
    this clock is its target.
  - *Next:* the shoulder girdle (sourced range and stiffness, DATA_REQUESTS §13), the legs' and trunk's own clocks
    (§205's sequencing, the dominant mid-drive error on the keyframed body), the trunk's delay-aware estimator.
- **The mid-drive reach is a stretch (§210, 2026-11-02).** The scapula's measured kinematics retract through the drive
  (Urbanczyk 2021, 36 rowers), so the girdle's posture is not the missing reach. Rebuilt from their own channels, both
  athletes' upper-back-to-hand chains stretch in proportion to handle force (spring 0.7° rms against a lag's 2°),
  11–14 cm at each rower's peak force; that form transfers across the two (2.5° / 1.5° whole-drive rms), a fixed
  stiffness does not.
  - Built as an option, off (`arm_draw.chain_stretch`): the value is the test athletes'. On the keyframed body it halves
    the error; the rest is sequencing.
  - *Next:* the legs' and trunk's own clocks (now the largest error); a source or third athlete for the stretch;
    the kinematic rower's elbow solve to accept it.
- **The trunk on the population's clock; a modular body (§211, 2026-11-02).** The keyframes' legs are within 3–5 % of
  both athletes' timing; their trunk opens and returns early. Pitto et al. 2024's upper-trunk (T6) timing fits both
  athletes better than the keyframes or each other, and becomes the trunk's segment clock.
  - Rung 2, sourced throughout: IVV 50.8 % ([BR24]) / 51.5 % ([CR06]) against 53.4 / 52.1 % on the keyframes
    (measured 49.1 / 49.4; own timing 49.9 / 50.7). The body-generated hand with the stretch: 2.1° / 3.3° from the
    measured oar.
  - Modular: `BodyOptions` (segment clocks, reach allowance) from `Boat(body=)` to every rower and its cache key;
    `HandChain` of named reach terms; the elbow solve takes the chain's allowance, so the stretch runs in a boat.
  - *Next:* the trunk's and legs' travel as a body option from [K05]'s population; a population leg clock; a source
    or third athlete for the stretch.
- **Population travel (§212, 2026-11-02).** `BodyOptions.travel` ([K05] racing, stature-scaled) improves the hand
  (1.9° / 4.3° from the measured oar; finish elbow 101° / 94°) but rung 2's IVV falls 3.5–4.3 points below measured:
  both athletes' legs travel 8–16 % more than the population's. Travel is individual; off by default.
  - Diagnostic: the trunk clock with [CR06]'s own travel gives 50.5 % (measured 49.4 %); [BR24] needs his own leg
    timing as well (46.5 % on his travel, 49.9 % with his timing).
  - *Next:* a population leg clock that holds the seat back early, if published; a per-athlete seat-travel input.
- **The trunk clock is the research default (§213, 2026-11-02).** `PhysicsProfile.body_clocks` on `research` and
  `learned`. Scorecard re-run: every target passes (eight 6.00 m/s at 360 W, surge swing 37.1 %, blade efficiency 0.806;
  four 5.25 m/s, 39.7 %, 0.777).
  - A population leg clock ([K05] Fig. 1, the seat course carried to the shank through the linkage) fits the athletes'
    seats better than the keyframes, but rung 2's IVV moves 53.2 / 50.1 % against 51.5 / 50.8 %: not a default.
  - *Next:* a leg time course measured in time; a per-athlete leg timing or seat travel as an input.
  - §214: no open on-water seat trace against time was found; the published landmarks cannot separate the
    candidates. Keyframe legs stay; BioRow's averaged curves (commercial) or an athlete's seat channel would settle it.
- **§215 (2026-11-02):** the trunk's long-latency layer on a predicted state (rung 5's predictor) cuts the wander to
  12.8° / 9.7° (from 16.4 / 16.2); a disturbance observer adds nothing. Recovery-only [K05] legs fit the landmarks but
  worsen IVV. The straight-arm body over-drives the blade when its hands are imposed (rung 1), so its muscle check and
  the muscle-driven arm draw need its hands as an output of rung 2 first.
  - *Next:* the straight-arm body in rung 2 (hands an output, power-matched); then its muscle check against Pitto's
    EMG timing; the trunk's excitation on a phase oscillator (review §12 step 4).
- **§216 (2026-11-03):** the muscle check runs inside rung 2 (power-matched). Hip and knee fail only at the catch angles
  (strength data stop short; DATA_REQUESTS §13); the elbow is feasible where in the data. Pitto's EMG (triceps early,
  flexors at 55 %) needs both elbow groups and the shoulder: a co-contracting arm, whose shoulder strength is unsourced.
  Oar bending in rung 2: speed +1.0–1.4 %, IVV ±0.4; a research default is the user's call.
- **§217 (2026-11-03): oar bending made a research default and withdrawn the same day.** The scull's stiffness had been
  misread (the abstract's 1.18° is a difference between shafts; the thesis measures 4.4–4.9° at 201 N, ~9× softer);
  with the measured shaft rung 2 moves away from both athletes (IVV 53.4 / 60.7 %, power unmatched) and the trunk-free
  stroke collapses; [RLBQV19]'s sweep law lags 20–38° into the finish. The research profile rows rigid again. The
  scorecard's blade efficiency is now Kleshnev's energy measure, eb = (Ph − Pwb)/Ph on the gate track, on each boat
  type's band (Table 2): eight 0.805 (0.798–0.908), four 0.777 (0.768–0.902), pass. Blade added mass with bending is
  refused; the trunk's learned clock model collapses the stroke (the efference copy stays).
  - *Next for bending:* the shaft's own dynamics instead of the quasi-static hinge, the bend solved inside the step, a
    release when the blade stops driving; tested on [RLBQV19]'s trial and the single before any boat. The inboard's
    stiffness, which may be part of the fitted chain stretch (DATA_REQUESTS §15).
- **§218 (2026-11-05): why bending broke the boat, and the first in-boat pass.** The bending shaft rang on the crew's
  reflected inertia at the drive's own period (√(K/I) ≈ 9.8 rad/s), because the crew's pull depended on position only
  (STRUCTURAL_ISSUES S14). A sourced handle force–velocity (linear F–v, V0 3.5–5.1 m/s, an option) damps it and leaves
  the rigid results in place (eight 0.799, four 0.769, rung 2 IVV ±0.3). With the oar's motion imposed, bending brings
  [CR06]'s handle force closer to her measured curve (rms 19.7 → 15.1 % of her peak, peak 44° → 8.8° against her 13.2°)
  but holds too much load in the late drive, which raises IVV ([CR06] 53.8 %, [BR24] 54.4 % against 49.4 / 49.1) and
  wastes energy (eight 0.702, four 0.646 against 0.798 / 0.768). Bending stays off. The UW foot-stretcher dataset
  (Engstrom et al. 2023, open, 11 rowers, all joints by rate) is in hand as an ergometer population time course.
  - *Next for bending:* the late drive, tested on her handle force (it now discriminates): the hinge's unbending speed
    in the blade's slip, the release, the shaft's own damping. Then rung 2 power-matched with the force–velocity.
- **§219 (2026-11-06): bending passes wherever the crew's motion is set.** On her own body timing with her motion
  imposed, the measured scull shaft brings her handle force from 20.2 % to 12.5 % rms error, matches her late drive
  (85 against 79 N) and her speed (4.200 against 4.191 m/s); his rung 1 improves too (speed +4 %, IVV −1.7). In rung 2
  she is level with the rigid oar given Sprague's force–velocity (IVV 52.7 against 52.4 %); his clock rings (60.8 against
  50.3 %). The full-text force–velocity (Sprague 2007, V0 6.16 m/s) only partly damps the mode; release slip ([K05]) is a
  force-curve measure, not blade exit. The open problem is the crew's impedance about its planned motion, not the shaft.
  - *Next:* the joints' own torque–velocity slopes (Anderson et al. 2007 surfaces, already in the muscle check) at
    rung 2's activation, summed through the linkage to the clock; then rung 2 on both athletes again.
- **§220 (2026-11-06): the crew's hold on its own pace, and a stiffer sweep shaft** (both from the user). A hold on the
  rower's own pace, force × (1 + β(1 − speed/own pace)), leaves the rigid runs unchanged and brings bending within
  0–0.6 points of rigid IVV for both athletes at β 1–2 (β above ~1 is beyond force–velocity alone: unsourced). By
  Concept2's spec a sweep shaft is ~2.6× a scull's stiffness; the bench sweep law was ~1.65× too soft
  (`OarBending.concept2_sweep`). The sweep boats improve (eight 0.50 → 0.75 on Kleshnev's measure, damped and stiffened)
  but stay ~0.05 below rigid and their bands. Bending stays off.
  - *Next:* the blade-track efficiency beside the gate-track on the sweep runs (waste or accounting?); a sourced hold
    (joint torque–velocity, reflex gains); a measured sweep shaft (DATA_REQUESTS §15).
- **§221 (2026-11-06): a measured sweep shaft, the muscles' hold, the blade's waste.** Prinsen & Wilkins (1986) measured
  a sweep shaft at EI 8000 N·m² (Concept2's spec on their span agrees); with it the sweep boats score with the rigid
  ones on Kleshnev's measure and pass at hold 4 (four also at 1; eight 0.024 short at 1). The muscles' own
  torque–velocity gives a hold of ~0.6–0.7, the trunk reflex perhaps 0.3 more. The blade's waste sits at peak load
  (local efficiency 0.77 at 0.2–0.5 of the drive). Bending passes the ladder at a hold of 1–2; the decision to enable
  it, and at what hold, is the user's.
  - *Next:* the arms' and reflexes' share of the hold (to source β up to ~2); the blade's force per slip at peak load
    (how much of [G19]'s transient the face-on 2.2 carries).
- **§222 (2026-11-07): the on-water force–velocity measured.** Nordez et al. 2025 (full text from the authors): on
  water, drive-averaged handle speed (gate rate × inboard, the model's definition), F0 971 N, V0 4.53 m/s; Concept2
  3.14 m/s. As a hold that is β ≈ 0.6–0.7 over the drive (~1 at peak speed), confirming §221's joint estimate. With it,
  no free parameter, bending passes the eight (0.802) and four (0.778) and [CR06]'s rung 2 (52.6 % vs rigid 52.4 %);
  [BR24] still rings (61.5 %). Bending stays an option. Also received: [BBM15], [BWBM16], and Hase et al. 2002 (joint
  moments that pass the statics check: hip ≈ 240 N·m per side, knee small) — a better phase-4.3 target.
  - *Next:* why [BR24]'s stroke rings at the measured F–V; the research body's joint moments against [HKY02].
- **§223 (2026-11-08): [BR24]'s bending stroke is unstable; joint moments pass against Hase 2002.** The ringing is a
  ~0.25 s swing that grows through the drive (not §218's 0.64 s mode) and does not converge with the time step
  (6.25 / 3.1 / 1.6 ms: 4.23 / 3.91 / 3.97 m/s): rung 2 with the quasi-static hinge is unstable at [BR24]'s force and
  marginal at [CR06]'s. A force swing to zero triggers the release mid-drive. §220's hold-2 pass is unconfirmed (default
  step). Bending stays off for rung 2. Joint moments: hip lever arm 0.49 / 0.53 m against [HKY02]'s 0.565; the knee's
  extensor-then-flexor shape matches, its early extensor is 1.7× too large.
  - *Next:* separate the energy source of the swing (hull recoil through the blade's slip vs the massless hinge) — a
    hinge solved inside each integration stage, or with the shaft's own small inertia, would test the second; the
    knee's foot-force direction through the drive.
- **§224 (2026-11-08): vibration analysis; the massless hinge retired; a dynamic shaft.** Frozen-time Jacobians (with
  the hull's surge) show the swing's crew–shaft–hull mode at 24–48 rad/s, damped; ATLAS's coupling-layer test clears
  the stagger (rho < 0.7, smaller at small steps); the beam FE puts the in-water first bending mode at ~1 Hz,
  overdamped, which the massless hinge cannot represent. [BL10]'s measured in-air modes confirm [L14]'s EI (0.3 %) and
  give 3.4 % damping. `BendDynamics` (blade + added mass on the hinge, monolithic with the hull) converges with the step
  and to the rigid-with-added-mass limit; rung 2 [CR06] 4.20 m/s, IVV 54 %; [BR24] stalls (both steps and catches).
  - *Next:* [BR24]'s stall — a light inner oar driving 13 kg of water through a soft shaft, or the population's muscle
    table against his own timing (run the table on his own rung 1, and with the trunk/arm compliance in the crew); the
    women's foot-force curves for the knee ([BU13] Fig. 5.7).
- **§225 (2026-11-08): the knee fixed; the stall narrowed.** The foot force's vertical now comes from the body's own
  vertical momentum and the measured seat load ([BWBM16]): [CR06]'s knee levers 0.115 / 0.160 m against [HKY02]'s
  0.094 / 0.141, and the implied direction matches [HKY02] at the catch and [BU15] at maximum handle force. [BR24]'s
  dynamic-shaft round trip is exact, so the stall is the population's handle force at the catch, not the dynamics;
  `--q-map split` (own body + population handle) improves [CR06] but not him.
  - *Next:* a load-responsive muscle at the handle (joint strength driving it) for rung 2 — the body build.
- **§226 (2026-11-08): the stall fixed; the gap measured.** The stall was the release rule taking the blade out right
  after the catch when the clock slowed; `release_after` restricts it to the second half of the arc (rigid runs
  unchanged). [BR24] rows with the dynamic shaft and converges. Rigid + added mass + split hand-over is within 1–2 IVV
  points of both athletes; the dynamic shaft is 4–6 high, not because of the added mass's size.
  - *Next:* how much of the blade's water inertia a flexible oar passes to the hull (rigid: it smooths IVV by ~2
    points; through the spring it does not); [BR24]'s low handle power on the rigid added-mass path.
- **§227 (2026-11-08): the rigid oar's match was an artefact; two bent-blade bugs fixed.** Rung 2 defaults to the split
  hand-over and the second-half release. Against [BR24]'s measured handle force the rigid oar + added mass spikes at the
  catch and goes negative mid-drive (the blade's water locked to the hands, ~67 kg at the handle), which is where its
  low IVV and low power come from. The dynamic shaft's release and catch read the gate's track, not the bent blade's
  (a driving blade pulled at −8°), and its loads pointed along the straight oar; one `_blade_track` now feeds every
  reader. Fixed: [BR24]'s force centre 0.49 against 0.49, power 419 W against 432, IVV 52.5 % (was 55.0), [CR06] 53.1 %;
  converged at half the step.
  - *Next:* the flexible shaft's early-drive force (87 / 162 N at 10 / 20 % against 133 / 222), the remaining 3–4 IVV
    points; [BR24]'s 3.9 % excess speed at his power (drag or blade efficiency).
- **§228 (2026-11-09): the validation ladder** (docs/VALIDATION_LADDER.md; `research/validation/ladder.py`). 21 of 23
  pass for the flexible shaft with the blade's water at κ 0.1 (the tank trial rejects the full added mass; §224's 1 Hz
  mode withdrawn); D2 fails, IVV +4.4 / +4.1 points. Bugs fixed: the own body under the profile's trunk clock (§213;
  `BodyOptions.measured`), a bent blade's wetting on the blade's angle. [BR24]'s speed is now +2.8 %.
  - *Next:* the catch's build-up — a quasi-steady blade on the measured shaft loads too slowly in the first ~0.15 s
    ([BR24] 65 N at 10 % of the drive against 133; [CR06] 48 against 99 in her first 10°; the blade review's first
    fifths 0.44 / 0.51). Candidates: an unsteady (entrainment) term with a source at catch accelerations ([G19] stops
    at 1.6 m/s²), or the blade's vertical entry loading the shaft before the slip does. Then the whole ladder again.
- **§229 (2026-11-09): catch study begun** (user: research the catch). Kobayashi & Kinoshita (2003) rotated a
  scull-sized plate through α 0 → π in a stream: the unsteady normal force is above steady while α rises and below it
  as α falls; our symmetric law is 0.5–0.85 of it on the rising side and 1.15–1.6 on the falling side — D2's residual
  shape. Sane & Dickinson (2002) obtained (rotational circulation; not directly applicable).
  - *Next:* an asymmetric angle law from [KK03]'s shape at stroke-average-neutral level, tank-tested on [GTW21],
    [LJH12], [RLBQV19] first; then rung 2 and the whole ladder.
- **§230 (2026-11-09): the asymmetry fails the tank test** (`research/blade/asymmetric_angle_law.py`): better on
  [GTW21] (rms 5.6 → 4.7 N), worse on [RLBQV19] (27.5 → 31.3 N; M_z 62 → 100) and [LJH12] (6.2 → 9.4 N). Not adopted.
  - *Next:* the blade's entry; [GTW21]'s early-drive lift by convective time as a tank-profiled lift slope; a data
    request for [KK03]'s on-water thesis data (on approval).
- **§231 (2026-11-09): a tank-profiled lift slope (k 1.2–1.4 common to the three tanks)** fails B1 at k 1.3 and moves
  D2 by 0.2–0.4 points; not adopted. With the force matched (C1) IVV is still +3.5–4: D2 is the hull and body.
  - *Next:* the measured cycle's stroke averaging (a timing-variability source); a rung-1 run on [BR24]'s measured
    handle force and body to isolate hull and body from the blade.
- **§232–233 (2026-11-10): channels smoothed by GCV; D2's band sourced; the ladder passes 25 / 25.** D2's band from
  Leão et al. 2025's between-rower spread (±6.7 / ±7.5 points; was ±3), D2b (SD/mean) added, D4 on BioRow's force
  lever. Known limitation kept: at ±3 D2 fails — the own-body model's catch approach.
  - *Next:* the body's leg and arm geometry at the catch approach against independent on-water kinematics (requests
    drafted); individual strokes to size the ensemble averaging; then bending as a research-profile option (the
    ladder's purpose) — the user's decision.
- **§234–237 (2026-11-10 to 13): the data author's newsletters; the population re-sourced.** RBN 2023/12's reference
  curves read from its vector figure, against drive *time* (§234–236's drive-length reading corrected). Its handle
  velocity is rung 2's population from here: both athletes' rung-1 oar timing 2.5× closer, and the flexible shaft
  reproduces the population's own force curve (10.2 points rms; rigid 23.2). Open loop on measured motion the flexible
  shaft beats the rigid oar for both athletes, with opposite residuals. Ladder 24 / 26: C1 (18.1 %) and [BR24]'s speed
  (+3.1 %) fail — force-level discrepancies of opposite sign in the two athletes.
  - *Next:* the first 20 % of the drive: wetting from the population's vertical angle (Fig. 1b) and the oar's inertia
    through the shaft; the recovery from Fig. 2; rung 2's muscles pulling the oar timing off rung 1's.
- **§238 (2026-11-14): the catch.** (1) Bug: `_catch` zeroed the dynamic shaft's bend at every stroke; fixed (the oar
  arrives bent by its own inertia; B2 9.5 points). (2) RBN 2023/12 Fig. 2 as numbers (`rbn2023_fig2.csv`); a
  sculling-specific whole-cycle population, `--pop-drive rbn2023-scull`: an option, not adopted ([CR06] worse,
  population force curve 20.7 points on a comparison that is not like for like). (3) `open_loop_shaft.py --bound`: a
  blade that does not slip, on [L14]'s shaft and the measured motion, carries 73 N where [BR24] measured 127 N at 10 %
  of the drive (220 / 227 at 20 %); [CR06] is inside her bound and matched. His early drive is an inputs question (oar
  stiffness, angle zero, channel filtering). (4) His in-air handle force is not inertia alone (corrected §239). Ladder
  24 / 26, unchanged.
- **§239 (2026-11-17): the sculling averages as numbers.** Like for like (scullers' hands, sculling force at rate 32)
  the rigid oar fits the population's force curve (12.4 points rms) and the flexible shaft lags by ~15 % of the drive
  (21.3); on Fig. 1's all-boat hands the reverse (11.7 vs 24.5). B2 and the rung-2 default unchanged: user's decision.
  - *Next:* the shaft's lag (stiffness of real sculls, blade water inertia early, wetting from the measured vertical
    angle by rate); B2's reference.
- **§240 (2026-11-17): code or physics.** Shaft coupling verified against an independent open-loop path (1–3 N);
  population force test ill-conditioned (early hand speed dominates) → B2 proposed as a diagnostic. [BR24]'s body
  channels low-passed at 6 Hz (artefact ruled out by his accelerometer) and his legs put on his own travel (S16): IVV
  50.4 % (49.1). Ladder 25 / 26 (C1 fails).
  - *Next:* [CR06]'s speed-swing excess (+3.5) — her catch-approach push against her digitised boat speed; the
    post-release ringing (a sourced hand impedance); C1.
- **§241 (2026-11-18):** C1 → expected failure (`ladder.py XFAIL`; user decision), resolving data requested. [CR06]'s
  swing excess localised to the extremes (aligned rms 0.057 m/s); her recovery push matches her implied push; left
  pending her original recordings.
  - *Next:* [BR24]'s dip after the catch (catch-approach push excess; a source for on-water leg kinematics).
- **§242 (2026-11-19):** [BR24]'s dip = catch-approach momentum (model −0.196 m/s vs accelerometer; [CR06] +0.007).
  Sculling-averages recovery hand law: option (better for him, worse for her, no material effect). Remaining excess
  waits on his oar mass / channel alignment (asked) or an on-water segment source.
  - *Next:* rung 2's muscles pulling the athletes' oar timing off rung 1's (0.014 → 0.036, 0.009 → 0.026).
- **§243 (2026-11-19):** reply to the data's author sent. Rung 2's timing drift = the force-level mismatch through the
  free clock (rates 0.968 / 1.052 against 0.950 / 1.122 predicted at fixed power). Waits on the same data.
  - *Next while waiting:* the post-release ringing (a sourced grip impedance for the imposed hands); B2's status
    (user's decision).
- **§244 (2026-11-19):** B2 well-posed (averaging gap 1–4 pts vs shafts' 9): stays pass/fail; §240's "ill-conditioned"
  withdrawn. Like for like (sculling) rigid 13.0 vs flexible 21.6: the flexible shaft's early-drive deficit is real.
  B2 → sculling reference awaits sign-off.
  - *Next:* the flexible shaft's early-drive deficit on physics grounds (entry grip / blade water inertia κ; wetting
    from the measured vertical angle by rate; the population's oar stiffness; lumped hinge vs distributed shaft).
- **§245 (2026-11-19):** early-drive deficit: κ, lift slope, catch angle, sourced stiffness (≤ ~1.2×) — none closes it;
  population, both athletes and [L14]'s rowers agree the model's flexible shaft delays force too much. Hypothesis: the
  angle sensor includes part of the bend (double-counted compliance) — testable when the sensor position is known
  (asked). Grip impedance deferred (sources recorded). Sensors 2023 request: recipient found, awaiting approval.
  - *Next:* wait for the data author; if the sensor is on the shaft, a measured-angle-at-sensor variant of the bend.
- **§246 (2026-11-19):** sensor capture f(d): 0.33–0.5 at d 0.18–0.33 m; gate sensor 0.03–0.10. Decided by the
  data author's answer on the sensor's position.
- **§247–248 (2026-11-19):** wetting a minor early factor; what-if ladder at f 0.33 (IVV +2.8 / +0.4, two shape
  criteria fail) ready for the answer.
- **§249–250 (2026-11-19):** B2s (sculling) added as an expected-fail follow-up (user); Sensors 2023 request sent.
  Post-release ringing: a sourced grip (Dong et al. 2007) damps it 4–8× faster — artefact confirmed; option
  `BendDynamics.grip_damping_ratio`, cosmetic.
  - *Next:* the population's 10–20 % (the shaft's lag against the blade's grip: blade water inertia near the surface,
    wetting from Fig. 1b); a sourced oar mass and balance; ask the data's author about [BR24]'s oars and channels
    (user's call); C1 and D1.
- **§251–252 (2026-11-19):** published sources on where oar angles are sensed (gate vs shaft). **Methodology (user):**
  physically motivated, sourced, non-failing changes go into the research default; docs/HYPOTHESIS_REGISTER.md and
  docs/MODELLING_ASSUMPTIONS.md created. Grip damping ζ 0.14 and release slip 16.6° made defaults (ladder 27 / 0 fail /
  2 expected fail). Audit finding R1: `PROFILES["research"]` lags the validated configuration (user's decision).
- **§253–255 (2026-11-19/20): the multi-clock body resumed** (docs/MULTI_CLOCK_BODY_PLAN.md). On-water EMG modules
  (Pitto et al. 2024), the leg module from indoor rowing (Vieira et al. 2020, flagged), `coxswain/crew/excitation.py`
  (modules + phase oscillator, tested). Today's body loads legs / trunk / arms ~105–160 / 125–180 / 260–330 ms too
  early against EMG; the straight-arm catch spike is the girdle's missing compliance (B3).
- **§256–257 (2026-11-20): step 4's first closed loop** (`research/crew/rung2_modules.py`): rung 2's clock driven by
  knee, hip and elbow muscles on the modules; stable; oar timing better than the population force for both athletes.
  The late-drive clock spike is the missing antagonists (trunk flexors braking the layback): adding them at equal
  amplitude removes / reduces it but worsens IVV, so not adopted (H37; level is blocker B4). Power-matched: [BR24]
  +2.8 % speed, IVV still +7 points.
- **§258 (2026-11-22): the data author's answers.** Angle sensor clamped 0.40 m *inboard* → H33 refuted (the inboard
  bend makes the real oar ×0.84–0.94 as stiff on a measured angle, H38); [BR24]'s shafts are the model's [L14] Skinny
  medium; channels synchronised; pre-catch / post-finish force not horizontal (sensor turns with feathering); [CR06]'s
  2006 recordings lost (C1 has no data route).
- **§259 (2026-11-23): blade areas from Concept2's photographs.** Smoothie2 Plain Edge scull ~0.071–0.077 m² against
  the model's 0.083 (H39); the Big Blade's photograph-scaled 0.068–0.074 conflicts with [CR06]'s stated 0.0903 (H40,
  recorded, not resolved). Concept2 asked (draft, DATA_REQUESTS #18).
  - *Next:* the ladder with [BR24]'s Smoothie2 area (adopt if non-failing); C1's sensitivity to [CR06]'s area
    (diagnostic); per-group module amplitudes (B4); segments as degrees of freedom; the early-loading deficit (B2s)
    with its two data-route candidates gone.
- **§260–263 (2026-11-23): open items reviewed (docs/OPEN_ITEMS_REVIEW.md).** Concept2 request sent. The oar's centre
  of mass from the feathered recovery (0.67 m outboard; inertia +28 %); `Oar.centre_of_mass`; cache key fixed.
  **[BR24]'s Smoothie2 area and Concept2's oar adopted** (ladder 27 / 0 / 2; D1 +1.9 %). C1 passes at the
  photographed Big Blade area (11.6 %), not adopted (sources conflict, H40). B2s not closed by the oar. EMG-assisted
  calibration of muscle levels and computed muscle control of the trunk both built; both fail for one reason: the
  kinematic body's timing is not producible by EMG-timed muscles.
  - *Next:* the trunk tracked on measured motion (feasibility), then the tracking lowered so the timing is an output;
    the sculling recovery law's ladder (H43); Concept2's reply.
- **§264–274 (2026-11-23 to 11-24): the trunk becomes muscle-driven.** Sculling recovery law adopted (H43); the
  early-loading empirical stiffness factor tested and found not generalisable (H48, §269); the trunk's passive tissue
  (Silder 2007 on Telfer 2023's anatomical hip angle; Dolan 1994's lumbar flexion-relaxation), hamstrings as their own
  group and a fair gate (clock on its reference force) built; **§274: excitations optimised over the stroke with
  activation dynamics pass the trunk gate** (0.6–2.1° at 0 ms feedback delay, 1.5–4.9° at 100 ms), extensor EMG
  centroid matched, best correlation at +69–97 ms (H51).
- **§275–278 (2026-11-24): the limbs.** The same optimisation reproduces knee and elbow moments but times the elbow
  flexors 185–236 ms early; on straight arms with the athletes' fitted 0.124 m chain stretch, the single sculler's arms
  land on their EMG; the sourced thoracic share (0.049 m, Telfer 2023) alone does not (§278). Blocker B3: a scapular
  source.
- **§279–281 (2026-11-30 to 12-05): blade areas from Concept2; C1 closed.** Concept2's surface areas replace the
  photograph estimates; [CR06] on the Big Blade (0.0779 m², the user's decision, assumed: her blade type cannot be
  recalled); [BR24] on the Smoothie2 Plain Edge (0.0822 m², confirmed). **Ladder 27 criteria, 0 fail, 1 expected
  fail (B2s).** For B3: Price 2016 (acromion–T1–acromion angle through the drive) and Urbanczyk 2021 (scapulothoracic
  rotation) give a sourced scapular glide, 0.051 m, held to mid-drive and released late (`hand_chain.ScapularTerm`,
  off by default); tested in §282: with the thoracic term the elbow flexors' centroid lands on the EMG (50 / 52 % against 50 %; 27 / 35 % without), but their peak sits at the finish, the triceps stay late and the catch spike grows: an option (H54).
  - **2026-12-05, R1 and the girdle (§283).** R1 adopted by the user: the validated rung-2 configuration is the research
  profile's `forward_crew` (`coxswain/crew/forward_crew.ForwardCrew`; `PhysicsProfile.forward_options`), and
  `rung2_population.py --research` reproduces the ladder's runs number for number (ladder 27 / 0 / 1, every row
  identical); second stage (the stroke clock into the package for `simulator_for`) open. The girdle's stiffness
  bracketed by muscle short-range stiffness (yield l0 / 23.4 = 4–11 mm; Hu, Murray & Perreault 2011) and swept 0–30 mm
  (`hand_chain.GirdleTerm`): the catch spike falls only 4–7 % in the sourced range, so compliance is not its cause
  (H55); the elbow flexors' timing is not identifiable under co-contraction (H54 revised). Request for stiffness at
  rowing forces drafted (Perreault; not sent).
  - *Next:* the triceps holding the straight arm as a muscle (the catch spike and the elbow's identifiability); B1 knee
  strength; releasing the clocks; Laschowski's reply (B2s).
  - **2026-12-05, the triceps and B1's knee (§284).** The triceps long head's early EMG is its shoulder role (H56,
  supported in timing): the shoulder-extension demand correlates 0.80 / 0.87 with it, the EMG ~150 ms ahead, where
  the elbow-extension demand peaks at the finish (r −0.36 / −0.38). B1's knee: Anderson's cosine reaches zero at
  136.6° (the whole "infeasible" knee at the catch); the clamp (0.67 of peak at 103°) is bracketed by Kukić 2022
  (0.62 at 100°; included angles, so inside Anderson's range) and Garnier 2022 (≈ 0.78 at 110°); 110–145° unmeasured.
  - *Next:* a biarticular long head in the limb optimisation (elbow + shoulder; Holzbaur 2005 geometry); releasing
  the clocks (a reactive girdle/arm series element); R1 stage 2.
  - **2026-12-06, releasing the clocks, stage A (§285).** The oar angle is rung 2's second coordinate through the drive
  (`research/crew/rung2_arm.py`, `ArmClockSim`; no new state: the base's oar angle, τ″ and φ″ solved together); the
  round trip returns the reference exactly on both athletes (τ′ within 0.996–1.002, φ within 0.022°). The reactive
  girdle is settled analytically: short-range yield is force-independent (~11 mm), so it cannot absorb the catch spike
  (H55 without caveat). Perreault request sent.
  - *Next:* stage B, the elbow coupling the coordinates (passive extension limit to source; Frey-Law and Pitto's
  modules), then the legs and trunk on their muscles on τ; the two-joint long head; R1 stage 2.
  - **2026-12-06, the catch spike was the model's own; the generated drive passes the ladder (§286).** The straight-arm
  "catch spike" (§254–285) sat entirely in the 40 ms before rung 2 released the clock: the placement was imposed until
  the blade was buried, on a muscle check that had stayed on the rigid as-built oar (S17). Either cure alone removes
  it (stretcher 2145 / 2503 → 879 / 1196 N with the clock released at the blade's first touch; → 846 / 1178 N on the
  validated oar). H03 revised and adopted on the research forward crew (takeover at entry; ladder 27 / 0 / 1, every
  row within 0.4). The drive generated by the model's body (straight arms, sourced thoracic and scapular reach)
  passes every D criterion through rung 2 with no athlete kinematics (H58; D5 0.034 / 0.014, D4 centre 0.49): the
  first configuration that predicts a stroke from rig, rate, size and power. One drive-window definition (S18);
  §276's [CR06] arm match withdrawn; H55 closed; H56 weakened.
  - *Next (as written on 2026-12-06 before §287):* R2 and with it R1 stage 2; the muscle check on the ladder's own
  stroke; the generated drive's catch-junction impulse and recovery table; stage B for the draw.
  - **2026-12-06, R2 adopted; the generated stroke's two blemishes traced (§287).** The user accepted R2: the
  research profile's forward crew is the body-generated stroke, R1's own-body configuration the cross-check; gate
  passed (the profile reproduces both, maximum difference 0); ladder 27 / 0 / 1. The catch impulse was the scapular
  term's straight-line interpolation (rate jumps 4–9 deg/s; fixed, 164 / 339 → 8 / −56 N, adopted with R2; H59). The
  recovery's ringing is the trunk clock's corner at the catch kept in 24 harmonics (H60); tapering it cleans the
  recovery but puts [BR24]'s speed at +3.03 % against ±3 (one failure by 1.4 mm/s), so it is not adopted. New
  structural class S19 (sourced curves through interpolants, then differentiated twice).
  - *Next:* [BR24]'s +3 % speed is the binding margin of the generated stroke (own-body +2.6): explain it before
  further body refinements; the taper is the user's call; the muscle check on the ladder's own stroke; stage B and
  R1 stage 2 on the generated stroke.
  - **2026-12-06, [BR24]'s +3 % is the hull's side; the hull carries its oars (§288).** Read from each athlete's own
  torque, oar angle and boat speed (`thrust_balance.py`): the model's blade is 3–6 % *less* efficient than theirs, and
  its hull takes 10.3 % less drag per speed² than [BR24]'s thrust implies, while [CR06]'s thrust agrees with it within
  1 % (H62). The two boats differ by 13 % more than their displacements explain; water temperature (±4 %), still air
  (+15 % if it is not already in the coefficients), the blade lever (∓2.8 %), wind and the hull itself are the sized
  candidates, none sourced for his day, so nothing is fitted. One piece is sourced: no stated boat mass includes the
  oars. `PhysicsProfile.oars_on_hull` (research, learned) puts them in the displacement and the surge inertia (H63;
  +1.0 % drag on a single); every hull-dependent ladder input regenerated: 27 / 0 / 1, D1 −1.0 / +2.5 %. The trunk
  taper (H60) now passes and waits on the user. The own-body cross-check fails A3 for [BR24] (0.87 pt), open.
  - *Next:* [BR24]'s conditions from the data's author (a held question); the still-air audit of the hull's
  coefficients (does the calibrated wave term stand in for the air?); the cross-check's half-step IVV; the muscle check
  on the ladder's own stroke; stage B and R1 stage 2 on the generated stroke.

## Calibration and validation data from the squad's own boats (noted 2026-10-08)

The race-day work turned up on-water data from the squad's own boats that the physics model should
be checked against. The rule stands (memory: *no single-athlete fits*): **sourced physics builds,
these validate**. A disagreement is a reason to look for missing or wrong physics, not a coefficient
to tune. The race card may use a measured number directly as a product correction; the simulator
may not.

| data | where | what it pins | test for the model |
|---|---|---|---|
| **Turning cost**, Tail of the Lake 2026, both squad boats (CBGPS per stroke: speed, rate, GPS position) | `data/local/coxbox/... 20261004 0803AM / 1237PM.csv`; analysis `research/raceday/rudder_totl.py` -> `rudder_totl.json` | speed lost vs turn rate, dv/v = k omega^2 (omega in deg/s, heading over ~28 m): **k = 0.0071 +- 0.0009 (masters 4+, 3.5 m/s), 0.0099 +- 0.0009 (masters 8+, 4.1 m/s)**; ~3-4% at 2 deg/s; the four's called turn lost 4% at 1.8 deg/s | Drive the simulator (research profile) through each measured turn's heading-rate profile at the crew's rate and power; compare the speed lost per stroke. `ReducedModel` (an eight throughout: `turn_drag` 8000, `split_drag` 250) has the right shape but is 8-9x too small (0.37-0.44% at 2 deg/s against 2.8-4.0% measured; TRACKING, 2026-10-09); the 6DOF hull with fins and rudder ([WF58] fins, SOURCES §169) is the model to test. Confound: those turns had pressure calls ("starboard press"), so the measured loss is rudder plus pressure split, which is the steering a crew really does. |
| **Wind cost, HOCR 2026 field** (14 Saturday events against 2025, plus 2024->2025 and Friday pairs) | `data/local/raceday/results/hocr_event_summaries.csv`, `backtest_dayfactor.py`, `race_review_opt.py` | The race-card wind model (ShelteredWind + wind_area) overstates the wind's effect on whole-race time 2-3x: Saturday 17 Oct measured +7% on still water vs +15% (forecast) / +26% (observed KBOS via charles_reference). Calibration target for the wind/shelter chain; not yet applied to the model (3 day pairs + 1 race day). | |
| **Race speed with a known power**, the same files plus the four's erg 5 k times | `scripts/hocr_crew.py` (Concept2 P = 2.80/pace^3 per rower), TOTL four 3.51 m/s mean at rate 30 | one masters-four pair: crew 5 k power ~ 500 W and race speed | The "validating against published race pace" row in *Blocked* needs a stated power; this is one measured pair for a masters four (one crew, one day, wind not removed). |
| **Wind cost on the water**, the same races by heading | TOTL GPS headings plus the day's wind: KBFI and KSEA 5-min observations pulled 2026-10-09 (`data/local/raceday/totl_2026-10-04_wind_*.json`) | **not testable from this day**: 0-9 km/h (under 2.6 m/s), direction shifting, at both stations through both races; the model's predicted effect at that wind (1-2%) is inside the stroke-to-stroke noise | Still needed: a steady piece there and back in 4+ m/s of measurable wind (see *To collect*). The wind charge scaled to the boat's own resistance (`card.wind_area`, SOURCES §176) remains unvalidated on the water. |
| **Speed against rate**, 7 Oct 2026 practice (800 m pieces at set rates, warm-up) | `data/local/coxbox/... 20261007 *.csv` (per stroke, GPS) | the four's speed-rate curve within one session | Shape of the power-speed relation at masters speeds (relative, no absolute power). |
| **Shallow water, HOCR 2026** (three Sammamish CoxBox tracks, 1,923 strokes; 13 bestline.row3r.com tracks, positions only) | `research/raceday/shallow_check.py` -> `shallow_check.json`; `shallow_bathy.py`, `shallow_shore.py`, `shallow_gap.py` | per-stroke speed against the model's depth term on each crew's own line, wind/current/turning held equal: the default evaluator's term (Schlichting factor x **whole** resistance) is rejected, slope -0.06 +- 0.03 (1 = model); the research (Sretenskii) term is not seen pooled either, -0.11 +- 0.12, but is weakly tested | Section below (2026-10-21). |

**To collect** (cheap, at practice, CoxBox GPS on):
- a deliberate turning test: the same rate and pressure through set turns, once as one long even arc
  and once late and hard on the rudder, with the cox noting rudder use; separates the rudder from
  pressure-split steering and tests omega^2;
- a there-and-back steady piece in a measurable wind (note the time; the station history gives the
  wind) for the wind charge;
- the same from the eight, so the eight's k is the squad's 50+ eight's rather than the mixed
  eight's.

## Shallow water on the Charles, tested against HOCR 2026 GPS (2026-10-21)

**The question.** The HOCR 2026 reviews (`race_review_opt.py`, `line_review.py`) put about 45 s of the two
faster crews' 32-33 s gap to the model optimum on depth: the Cambridge bank from the start to Powerhouse
and after Eliot Bridge, modelled at 1.0-1.5 m, where every crew rows (our three CoxBox tracks and all 13
bestline tracks). For our slower four the same analysis found 2.9 s. Is the depth cost real?

**Why it came out that large.** `card._evaluate` built `RouteEvaluator` without a boat, so it used the
default speed table, `F(v, h) v^3 = v_ref^3`: the Schlichting factor (capped at 3) on the **whole**
resistance. That is the known defect in TRACKING ("The shipped route and pacing optimisers charge depth
to the whole resistance"); [D11] and `hull_resistance` scale the wave term only. At race pace wave drag
is 17% of the masters four's deep-water resistance at 3.53 m/s, 12% at 4.35 m/s and 9% of the eight's
at 4.69 m/s, so the reviews charged depth 3-6x what the boat's own resistance model would. Seconds lost
to depth on each crew's own GPS line (depth under the boat's actual position, wind/current/turning as
calibrated for the day):

| crew | pace | evaluator (factor x total) | factor x wave term | research (Sretenskii) |
|---|---|---|---|---|
| our W VET 4+ | 3.53 m/s | 62.2 s | 24.6 s | 22.4 s |
| W MSM 4+ | 4.35 m/s | 156.2 s | 31.6 s | 35.9 s |
| W GM 8+ | 4.69 m/s | 150.5 s | 26.1 s | 25.8 s |

Per metre, at 4.35 m/s: 1.3 m of water costs 22% of speed in the evaluator and 6.7% in the research
model; 2.0 m, 10% against 4%; 3.0 m, 3% against 0.5%. The faster crews are hit hardest because their
critical depth `v^2/g` (1.9-2.2 m) puts most of the course inside Schlichting's amplified band, so the
evaluator's optimum chases depth the whole way; the four's (1.3 m) reaches it only at the bank, which is
why its gap was 2.9 s.

**The on-water test** (`shallow_check.py`). Per stroke, the model's speed along the crew's own line,
twice: depth term on and off, everything else identical. Regress `log(v_gps / v_model_without_depth)`
on `log(depth factor)` with log stroke rate and a constant per crew; Newey-West errors (lag 15
strokes). Slope 1: the boats lost what the model says; 0: nothing measurable.

| depth model | pooled | + wind rescaled, fade per crew | our 4+ | MSM 4+ | GM 8+ | start stretch only | Eliot to finish only |
|---|---|---|---|---|---|---|---|
| evaluator (factor x total) | -0.06 +- 0.05 | **-0.06 +- 0.03** | +0.04 +- 0.12 | -0.07 +- 0.09 | -0.11 +- 0.06 | -0.04 +- 0.16 | -0.06 +- 0.06 |
| factor x wave term | -0.28 +- 0.17 | -0.10 +- 0.12 | +0.10 +- 0.24 | -0.63 +- 0.28 | -0.37 +- 0.24 | +0.56 +- 0.36 | |
| research (Sretenskii) | -0.16 +- 0.17 | **-0.11 +- 0.12** | +0.17 +- 0.20 | -0.45 +- 0.31 | -0.49 +- 0.27 | +0.24 +- 0.16 | +0.08 +- 0.22 |

(The start-stretch and Eliot rows hold the wind and the bend nearly fixed; depth varies there with the
crew's offset.) What it says:

* **The evaluator's depth term is rejected outright.** It predicts losses of 5-20% of speed (spread 10%
  across strokes) and the boats show none of them, in every crew and every subset. The 45 s, and the
  32-33 s gaps built on it, are an artefact of the factor-on-total path, not of the river.
* **The research term is not seen either, but the test is weak there.** Its prediction is 2-3% (spread
  2.7%) against 5% stroke-to-stroke residuals; the shallow stretches are also the first four minutes
  and the finish approach, where pacing differs; and the depth under the crews is an interpolation
  (below). The pooled bound is about 0.13 of Sretenskii's cost (3-5 s a crew) at 95%, while the start
  stretch alone allows 0.24 +- 0.16. One race day and three crews: under the rule (*no single-athlete
  fits*; sourced physics builds, these validate) this is a bound to beat, not a coefficient to fit.
  **Sretenskii stays as the research wave model**; the shallow factor's cap and relaxation are not
  refitted.
* It sits oddly with [D11], who found quasi-steady wave resistance *under*-predicts near critical; here
  the measurement is at or below the quasi-steady figure. Candidate reasons, unresolved: the water under
  the crews is deeper than charted; or the boat sweeps through critical within each stroke and spends
  less of it near the peak than the mean speed suggests. Either is a reason to measure, not to tune.

**The depth map near the bank** (`shallow_bathy.py`, `shallow_shore.py`). The source is the CRAB / MIT
Sea Grant 2016-17 sonar survey (Lowrance HDS-7, track lines 9-18 m apart, contoured in ReefMaster at 1
ft); the model triangulates the contour vertices (SOURCES sec. 9). At every crew position on the shallow
stretches the depth is interpolated across a triangle about 25 m wide between the 2-ft and 5-ft (or 4-
and 6-ft) contours; the nearest 1-ft contour is 32-35 m away; the cross-section is a straight ramp from
about 3 m mid-river to 1.2 m at 65-70 m off the centreline. The USGS 3DEP lidar
(`coxswain/data/charles_dem.tif`, water hydro-flattened) puts the Cambridge bank 86-135 m off the
centreline from 300 to 950 m, where the chart's water ends at 70-91 m: **the survey stops near its 2-ft
contour, short of the bank**, and the shelf beyond it is unsurveyed. CRAB name Magazine Beach as a
shoaling area of concern, so the shelf is real. At the crews' 65-75 m its depth is good to about one
contour (+-0.3 m), and the chart is nine years old on a bank CRAB report as shoaling. After Eliot the
lidar bank is 49-67 m out, the chart edge 38-58 m, the crews 13-52 m.

*Verdict on the map:* no change. It is the best source there is and nothing measured contradicts it, but
quote its near-bank depths as +-0.3 m. What would settle it: about 20 soundings from a launch along the
Cambridge bank between the start and Powerhouse, 55-80 m off the centreline, or CRAB's raw ReefMaster
tracks.

**Changed.** `card.depth_boat`: `card._evaluate` now hands the boat to `RouteEvaluator` when it carries a
non-shipped profile (`physics.resolve("research").apply(boat)`), so race-day and review runs on a research
boat price depth through Sretenskii, wave term only. Unstamped and shipped boats keep the old path, so
race cards, the site and the report do not move. Test: `tests/unit/test_raceday_depth_boat.py`. The
first research table for a hull takes about 75 s to build and is cached for the process (0.04 s after).

**What the gap becomes** (`shallow_gap.py`; each crew's pace re-set so its own line takes its GPS time
under each physics, then the same Powell search through its own arches):

| crew | physics | pace (still air) | own line | optimum | **gap** | depth on own line | depth on optimum |
|---|---|---|---|---|---|---|---|
| our W VET 4+ | default | 1365 s | 1434.7 s | 1431.8 s | **+2.9 s** | 32.2 s | 20.0 s |
| | research | 1389 s | 1434.7 s | 1435.9 s | **-1.2 s** | 6.1 s | 6.7 s |
| W MSM 4+ | default | 1107 s | 1227.3 s | 1194.9 s | **+32.5 s** | 82.1 s | 37.9 s |
| | research | 1167 s | 1227.3 s | 1219.1 s | **+8.2 s** | 25.5 s | 9.5 s |
| W GM 8+ | default | 1026 s | 1139.5 s | 1105.7 s | **+33.8 s** | 92.6 s | 46.3 s |
| | research | 1109 s | 1139.5 s | 1133.4 s | **+6.1 s** | 19.8 s | 5.7 s |

The default rows reproduce the reviews (2.9, 32.5 and 33.3-33.8 s), so the harness is the same. Under
the research depth term the faster crews' gaps fall to 6-8 s, and our four's line is already as good as
the search finds. What is left still comes from moving 10-35 m off the Cambridge bank on the start
stretch (the depth difference between the lines is 10-16 s of it), and the GPS test above bounds the
research term's depth cost at about 0.13 of the model's at 95%. So the evidence supports **at most a
few seconds** for any crew from leaving the bank, not 32-33 s. Two caveats: these lines are still
clamped to the 60 m corridor (so the crews' own depth cost is understated, 25.5 s against 35.9 s at the
true GPS positions for the MSM four), and the "optimum" inherits the corridor decision below.

**Superseded the next day (2026-10-22): the optimiser was wrong too.** Re-run with the depth fixed,
bestline's shortest legal line came out 7.9 s faster than our four's "optimum". Two bugs, neither
physics (TRACKING, "The HOCR arch rules were swapped at the trestle and BU Bridge" and "The line
optimiser pinned every bridge point"): the arch table sent every optimised line through the trestle's
centre arch and BU Bridge's centre, where the rules mandate the trestle's second arch from Cambridge and
all 17 measured tracks use it; and the search fixed each bridge point at its arch's centre, at the
bridge's station, which on the skewed trestle crossed the deck outside the arch. Fixed, with
`plan.optimise_line` (bridge points free inside their arches, ends free, warm starts from the crew's
line and bestline's shortest line). The reviews on the research boat now give:

| crew | own line | optimum | **gap** | of which distance | depth | wind |
|---|---|---|---|---|---|---|
| our W VET 4+ | 1434.8 s | 1419.1 s | **+15.7 s** | +11.5 | -1.0 | +4.7 |
| W MSM 4+ | 1226.7 s | 1205.5 s | **+21.2 s** | +1.9 | +15.2 | +4.4 |
| W GM 8+ | 1139.7 s | 1122.2 s | **+17.4 s** | +1.5 | +14.0 | +2.2 |

Our four's gap is now mostly distance: its line was 40 m longer than the optimum's, which no physics
question touches. The two faster crews' gaps are mostly depth, the part the GPS test bounds at about
0.13 of the model's figure, so read their 14-15 s of depth as an upper bound and their robust gap as
about 4-6 s (distance and wind).

**The corridor** (TRACKING, "The Charles corridor stops at the 1.22 m contour, capped at 60 m"): the
Cambridge-side limit should follow the water, as HOCR Rule 6.2 does, but only together with the
research depth term; see TRACKING for the decision and what it needs.

## Decisions taken


| date | decision | why |
|---|---|---|
| 2026-10-31 | **The research (and learned) profile's blade is the cross-flow normal law, in strips** (`blade_law="liftdrag"`, `"crossflow-normal@2.2"`); the fitted scull C2 is retired from both (user decision) | Sourced and unfitted to any athlete; fits two measured blade loads open loop; [CG07] and [H10] put the tangential load at ~2–3 % of the normal; passes rung 2's gate on both athletes and, for the first time, every scorecard target on both boats (blade efficiency 0.793 / 0.765 in Kleshnev's band). SOURCES §199–202; scorecard above |
| 2026-11-19 | **Physically motivated, sourced changes that do not fail validation go into the research default** (at the conservative end of their range); every hypothesis and its outcome in docs/HYPOTHESIS_REGISTER.md; each assumption class audited model-wide (docs/MODELLING_ASSUMPTIONS.md) (user) | Improvements had been tested, found better and left as options; a PhD audit needs every hypothesis and its outcome on record |
| 2026-11-19 | B2 keeps its all-boat test; the like-for-like sculling test B2s is added as an expected failure to follow up (user) | Both references are sourced; demoting a rung to make progress is not allowed |
| 2026-11-19 | **Multi-clock body** resumed in review §12's order, on named placeholders where data are missing (user) | The body is the largest remaining error on the coxing questions; placeholders keep progress moving without reporting them as sourced |
| 2026-11-18 | C1 an expected failure pending data (user); 2026-11-22 the data route closed (originals lost) | The force-level excess is one athlete's, opposite in sign to the other's; no single-athlete fit |
| 2026-11-23 | Blade area from Concept2's own face-on photographs and published outline, and Concept2 asked for the figures (user) | The stronger athlete's blade type is now known; its area was assumed |
| 2026-09-12 | Torque level, not muscle level | Hill-type muscles buy fidelity we cannot validate without EMG; gross efficiency is known to be 0.20 and rate-independent, so the metabolic layer is a scalar applied afterwards |
| 2026-09-12 | Tier 1 before tier 2 | Tier 1 fixes the defect; tier 2's value is decided by phase 1's gate |
| 2026-09-12 | Phase 0 is worth a whole phase | The baseline gets set before anyone has a stake in beating it. It found two bugs on its first run, which settles the argument |
| 2026-09-12 | Coupled-oscillator replication is in scope | Promoted to a tier 3 acceptance test, so it sits on the critical path rather than beside it |
| 2026-09-12 | The 1.7× fluctuation gap was a data problem | It rests on [IVV25] alone, whose extremes are skewed opposite to a real boat-speed curve. Against Holt the model is +10–31%, an ordinary discrepancy |
| 2026-09-12 | Policy runs slower than the physics (20–50 Hz) | Voluntary motor bandwidth is a few Hz, not a hundred; it is both cheaper and more faithful, and it gives the delay requirement structurally |
| 2026-09-12 | Roll is a budgeted constraint, not a weighted penalty | A weighted sum silently picks a Pareto point nobody chose |
| 2026-09-12 | Phases 1 and 2 merged: tier 1 **is** the slip force with a dynamic oar angle | The efficiency factor alone is the destabilising half of the blade physics and has no operating point. Measured, not argued |
| 2026-09-12 | Settle measurements run to 250 s, not 70 | 70 s is not convergence for this system, and two recorded figures were unconverged transients quoted as equilibria |
| 2026-09-12 | Tier 3 tokenises on **stroke phase**, not time — 32 tokens per cycle, rate as a conditioning feature | Rate-invariant by construction; a time token covers a different amount of stroke at 20 spm than at 36, so the policy would see a shifted distribution for no physical reason |
| 2026-09-12 | Sensory delays are **per channel**, not one number: proprioceptive ~30–50 ms, vestibular ~50–100, auditory ~160, visual ~180–200 | They are different pathways with different latencies, and they map onto the mechanical-versus-sensory coupling already scoped in `PLAN_SYNCHRONISATION_AND_BLADES.md`. Values are textbook and need a citation before they reach the report. *2026-09-14:* the proprioceptive and trunk figures are now sourced (SOURCES, "Sensory and reflex delays"): limb reflexes at 20–45 and 50–100 ms [K15], and trunk muscle responses to sudden seated perturbation at 103–117 ms, ~17 ms shorter when anticipated [MS16]. Auditory and visual remain uncited |
| 2026-09-12 | The behaviour-cloning prior is **annealed out**, and constrains only what the erg genuinely establishes — joint limits, legs–trunk–arms sequencing, torque envelopes — not the torque trajectory | The trajectory is the part the fixed stretcher contaminates. A permanent L2 pull toward it is a pull toward the defect; PPO's KL term is a different regulariser toward a different centre |
| 2026-09-12 | PPO is the baseline; **short-horizon analytic gradients (SHAC family)** run alongside it | The CasADi path already gives analytic derivatives, which most RL problems lack. Also: one shared policy with a seat embedding and a centralised critic (MAPPO), and GRU and temporal-convolution baselines so the transformer has to earn its place |
| 2026-09-12 | Reward is **distance over a fixed number of stroke cycles**, under the existing `WPrimeBalance` energy budget | Instantaneous speed invites transient exploits; without an energy budget a policy produces unbounded power |
| 2026-09-12 | Broken regression tests are xfail-strict with the reason, never loosened or deleted | Four of today's findings were sitting in failing tests. A loosened test would have hidden all four; a deleted one would have lost the evidence |
| 2026-09-30 | Research fins on Whicker & Fehlner eq. [1] at **reflection 2.0**, C_Dc 0.80, Munk factor 0.50 | 2 is [WF58]'s own definition, the only sourced value; the sweep 1–2 is recorded (SOURCES §169). The Munk refit returned 0.49–0.50 at every reflection, so the literature value is kept. The coxswain's ~3× response ratio would prefer a lower reflection but is one rough report and was not used to choose |
| 2026-10-21 | Charles depth: race-day and review runs on a research boat price depth with Sretenskii (wave term only); Sretenskii kept, shallow factor not refitted; CRAB map unchanged, near-bank depths quoted +-0.3 m; Cambridge-side corridor to follow the water, opt-in and only with the research depth term | HOCR 2026 GPS rejects the factor-on-total depth term (slope -0.06 +- 0.03) and shrinks the faster crews' optimum gaps from 32-34 s to 6-8 s; the research term is bounded, not refuted, by one race day of three crews (sourced physics builds, data validate) |

## Open questions

- The neural-network rowing paper neither of us can place. Proceeding as
  though the application is genuinely open; rowing NN work found is all
  estimation, and generative muscle control has never been pointed at an oar.
- `mean_handle_power` dots the **oarlock** force with the **handle**
  velocity; under the ideal lever those are not a conjugate pair. It sits
  underneath every power number in the project.

  *2026-09-26:* [BR24] measures handle power directly (432 W). On the ideal lever the oarlock carries 1.46× his handle force, so this definition would read about 630 W for his stroke (SOURCES §158). Not a measured pin force.