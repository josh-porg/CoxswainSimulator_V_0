# The multi-clock body: build plan, what exists, what blocks it, and the placeholders

The user, 2026-11-19: "multi clock bodies and noting where we are blocked ... lets take a look at what we can do safely
now with things in place for what we are currently missing and make as much progress as possible." The architecture
is docs/NEUROMUSCULAR_CONTROL_REVIEW.md §12 (approved 2026-11-01, SOURCES §208). Each step has a gate; a step proceeds
on a **placeholder** where data are missing, and every placeholder is named here and carried in the code's docstrings,
so that a result built on one is never reported as sourced.

## Why it matters

The body is the largest remaining error that bears on the coxing questions: the stronger athlete's catch approach takes
~0.2 m/s too much out of the hull (§242), the single sculler's swing is +3.5 points (§241), and in rung 2 the body moves
on clocks (the population's or the athlete's channels) rather than responding to the boat (MODELLING_ASSUMPTIONS A1,
priority H). A rudder hit or a call can only change the crew's timing in a model whose timing is an output.

## Steps, state, and gates

| step | what | exists | gate | state |
|---|---|---|---|---|
| 1 | actuators: hip and knee (Anderson et al. 2007), elbow (Frey-Law et al. 2012), activation dynamics (Zajac / Thelen) | `coxswain/crew/joint_muscles.py`; the capacity check `research/crew/muscle_capacity.py` (§208, §216) | the required activations ≤ 1 at the athletes' strokes | **fails only outside the data's angles** at the catch (knee 138–145° flexion; the data stop at 100°) — blocker B1 |
| 2 | zero-delay layer: activation-scaled intrinsic stiffness and damping | trunk: `TrunkImpedance` (Moorhouse & Granata 2007) | trunk static stiffness in their range | **trunk done**; legs and arms not started |
| 3 | spinal layer: spindle / tendon-organ feedback at 20–45 ms | trunk: `ReflexState` (40 ms) | the identified trunk admittance | **trunk done** (a velocity reflex); legs and arms not started |
| 4 | excitations from modules on a phase oscillator, entrained to sensed events | **started (§253)**: `coxswain/crew/excitation.py` — on-water modules from Pitto et al. 2024 (trunk extensors, arm pullers, trunk flexors, arm return, arm extensors) and a phase-resetting oscillator with period adaptation (tests `test_excitation.py`) | the legs → trunk → arms sequence and the hands' time law emerge; rung 2's IVV improves on the shared clock; nothing fitted | building — see "next" |
| 5 | long-latency layer: delay-aware estimator (forward model + efference copy) | trunk: rung 5's predictor in `rung2_trunk_layers.py` (§213: wander 10–13°, not a few degrees) | stable at sourced delays; trunk error < 5° | trunk partial |
| 6 | options: LQG to derive amplitudes and gains; collocation for the optimum stroke; fatigue | — | — | later |

**The sequencing check, today's body against on-water EMG** (`research/crew/sequencing_vs_emg.py` on
`muscle_capacity.py --rung2` re-run 2026-11-19, `data/local/crew/muscle_capacity_rung2_s253.json`; §253): the model's
hip-extensor demand peaks at 28–29 % of the drive and its elbow-flexor demand at 25–26 %; rowers' trunk extensors fire at
40 % and their arm pullers at 56 % (triceps, holding the arms straight, at 35 %). A muscle's force follows its EMG by
~50–100 ms, so the model's body loads the trunk ~150–200 ms and the arms ~300–350 ms **too early** — the sequencing gap
of §205, now measured against on-water muscle timing. Step 4's modules are the remedy (the arm pullers' excitation is
near zero until mid-drive); this is step 4's gate baseline. (On an older model state the hip demand peaked late; the
stored file of that run, `muscle_capacity_rung2.json`, is superseded.)

## Blockers and the placeholders used meanwhile

| | blocker | what would remove it | placeholder (named in code) | effect on claims |
|---|---|---|---|---|
| B1 | hip and knee strength beyond the tested angles (the catch flexes the knee 138–145°; data stop at ~100°; hip at 75°) | strength at deep flexion (a data request). **Hip resolved** by the anatomical angle and passive tissue (§268, §271). **Knee bracketed at the clamp's edge (§284):** 0.62 of peak at 100° (Kukić et al. 2022, seated; their angles are included angles, 50–100° of flexion) and ≈ 0.78 at 110° (Garnier et al. 2022, supine) against the clamp's 0.67; unmeasured 110–145° (searched again 2026-12-08, nothing new). **Hip past 75° bracketed (§297):** Bober 2002's knee-flexed hip falls to 0.82 of peak at 90°; with it the hip's peak activation is 1.15 / 1.61 against held 0.95 / 1.33 | hold the angle factor at its value at the last tested angle (no extrapolation to zero) | step 1's gate is reported "inside the tested angles"; catch activations flagged extrapolated |
| B2 | no on-water knee-extensor EMG (Pitto et al. recorded none) | **resolved with a flag (§255)**: Vieira et al. 2020 (CC BY), vasti on an indoor rower | the leg module is the ergometer vasti, drive and recovery mapped onto the on-water cycle; flagged ERGOMETER in `Modules.sources` | leg-timing results carry "ergometer EMG" |
| B3 | shoulder strength **sourced 2026-12-08 (§297): Bober 2002, men, 1 rad/s; the women's ratio and speed shape assumed; the ladder stroke reads 2.19 / 1.76 × the scaled means**; the girdle's stiffness bracketed, not measured (kinematics sourced 2026-12-05: Price 2016, Urbanczyk 2021, `hand_chain.ScapularTerm`, §282; stiffness: short-range yield 4–11 mm, `hand_chain.GirdleTerm`, swept 0–30 mm in §283: catch spike −4–7 %, not its cause; elbow flexor timing not identifiable under co-contraction) | a shoulder-girdle force–displacement relation; shoulder extension strength by angle | the arm pullers are driven at the elbow (Frey-Law), the shoulder taking the rest kinematically | arm forces are elbow-limited |
| B4 | the module amplitudes (how hard each group is driven), including the antagonists' co-contraction level (§257) | step 5's estimator, or LQG (step 6); for the antagonists a rowing %MVC source | matched to the athlete's measured power, as rung 2 scales its muscles (one scale per athlete, not a fit of shape); antagonists off by default | the same status as rung 2's scale; H37's level open |
| B5 | the auditory delay (for coxswain calls) | a sourced auditory-motor delay in rowing | not needed until calls drive the crew | none yet (searched again 2026-12-08: no rowing measurement) |
| B6 | the data author's answers (oars, angle sensor, original recordings) | **answered 2026-11-22 (§258)**: sensor inboard (H33 refuted), shafts confirmed, [CR06]'s originals lost | — | C1 has no data route; B2s's cause open; blade areas now from Concept2 (§259, request #18 drafted) |

## Step 4's gate, fully specified (§255)

With legs, trunk and arms excited by the modules on the phase oscillator, each group's demand peak must follow its EMG
peak by ~50–100 ms (excitation to force), nothing fitted. **Today's body: legs −55, trunk −80, arms −220 ms** (the
demands peak at 25–31 % of the drive against EMG at 33 / 40 / 56 %): every group early, the sequence compressed toward the
catch. The straight-arm catch spike is the shoulder girdle's missing compliance (B3), not the elbow's (a straight arm
carries no elbow moment); the arm-chain stretch placeholder halves it.

## Step 4's first closed loop (§256)

`research/crew/rung2_modules.py`: rung 2's clock driven by the knee, hip and elbow muscles excited on the modules
(placeholders: d 0.075 s, one amplitude per athlete, B1's angle clamp). Stable on both athletes; against the borrowed
population force on the same (model) body: oar timing better for both (rms 0.035 / 0.016 against 0.039 / 0.019), speed
better for [BR24], IVV better for [CR06], worse for [BR24]. The segments still move on their clocks along τ; making each
a degree of freedom is next.

## The late-drive spike and the antagonists (§257)

The clock's rate spike (1.52 / 1.77) is in the last 5 % of the drive's progress, and it comes from the module force,
not the single clock: the population force on the same body stays ≤ 1.15. At the finish the agonist modules are low and
the trunk flexors are at peak (Pitto et al. 2024; their eccentric braking of the layback is the documented role). With
the trunk flexors and triceps added at the same amplitude (`--antagonists`), [CR06]'s spike is gone and [BR24]'s is
reduced, but the IVV worsens (+4.8 / +1.6 points). The mechanism is confirmed but the level is not (H37). The
antagonists' level joins B4. Power matching (`--iterate-power 2`) reaches the measured power exactly; [BR24]'s IVV gap
(+7 points) is not the amplitude.

## The muscles' levels and the trunk on its muscles (§261–262)

The literature's remedy for antagonist levels is EMG-assisted calibration (Lloyd & Besier 2003; Sartori et al.
2012): EMG fixes each muscle's timing, a fit to the inverse-dynamics joint moments fixes its level (rowing EMG cannot
be MVC-normalised). Built (`rung2_modules.py --calibrate`) and as computed muscle control on the trunk
(`rung2_trunk_modules.py`, Thelen & Anderson 2006). **Both fail for one reason:** the calibration target is the
kinematic body, whose demands come 0.1–0.3 s before rowers' muscles fire. Knee and elbow fits r² < 0.1, and the trunk
needs 1.24–1.46× maximal strength; the muscle-driven trunk wanders 27° at no delay. The CMC structure works and the
target is wrong. **Per the literature's order: track measured trunk motion (the athletes' own channels) to test
feasibility, then lower the tracking so the timing becomes an output.** B4 is now "the levels, after the target is
right".

## Next (in order)

1. Re-run the sequencing check on today's rung 2 (`muscle_capacity.py --rung2` on the current defaults) — the baseline
   for step 4's gate.
2. The arms on steps 2 and 4: the elbow as a degree of freedom, held near straight by the arm-extensor module's
   activation and intrinsic stiffness and drawn by the arm pullers (activation dynamics, Frey-Law's elbow), replacing
   the kinematic arm clock; gates: the elbow angle against Pitto et al.'s measured flexion
   (`data/literature/pitto2024_elbow_*.csv`) and the arm demand's timing against the EMG — **baseline (§254): the default
   bent-arm body needs the elbow flexors 215–220 ms before rowers fire them (best correlation 0.89 / 0.95); the rigid
   straight-arm body spikes at the catch.** Nothing fitted.
3. The trunk on step 4: the trunk-extensor and flexor modules as the trunk's feedforward in `rung2_trunk_layers.py`
   (replacing the reference run's hip moment), with steps 2, 3 and 5 as built; gate: wander < 5°, IVV on the shared
   clock.
4. The legs: blocked on B2; until then, their sourced clock.

## Safe progress elsewhere in the project now (not blocked on replies)

- **Charles trajectory optimisation:** the Cambridge-side corridor (decided 2026-10-21, not built), then the stochastic
  problem with the uncertainty models available today (current: discharge loaded, field uniform — a placeholder; crew
  variability: `coxswain/crew/variability.py`).
- **The research profile (R1 in HYPOTHESIS_REGISTER):** moving the validated, uncontested pieces into
  `PROFILES["research"]` — the user's decision.
- **Back-filling the hypothesis register** for SOURCES §1–§155.

## Step 4 on the trunk: passed (§274)

The trunk's EMG-timed muscles became feasible once read on the anatomical hip (Telfer et al. 2023's open data, §268) with passive hip (Silder 2007) and lumbar (Dolan 1994, flexion-relaxation, §271) tissue. Computed muscle control with module-shaped excitations stayed outside the gate (18–48°, §272–273). **The optimisation step (excitations solved, timing an output) passes it: 0.6–2.1° with instant feedback, 1.5–4.9° at the trunk's 100 ms delay**, activations ≤ 0.97, and the solved extensor timing matches the on-water EMG (best correlation at +69–97 ms). Next: the legs (knee extensors, hamstrings; Vieira 2020) and the arms (Pitto 2024) the same way, then the segments coupled in the stroke.

## Releasing the clocks: the oar angle as the second coordinate (§285)

Stage A built and passed: `research/crew/rung2_arm.py` (`ArmClockSim`) makes the oar angle φ rung 2's second coordinate through the drive (the base simulator's own oar state; three derivative evaluations per stage solve τ″ and φ″ together). Driven by the reference's own Q_τ(τ) and Q_φ(τ), the free run returns the reference exactly ([CR06]: τ′ 0.996–1.002, φ − φ(τ) ≤ 0.022°; [BR24]: 0.998–1.000, ≤ 0.008°; speed / IVV / power unchanged). Stage B (next) couples the coordinates through the elbow: θ_e(τ, φ) closes |H(φ) − S(τ)| = r(θ_e); the elbow torque (Frey-Law flexors − extensors on Pitto's modules, plus the passive extension limit) enters Q_φ = τ_e ∂θ_e/∂φ and Q_τ += τ_e ∂θ_e/∂τ; the legs and trunk drive τ. Needed first: a passive elbow extension moment near full extension (candidates: Exp Brain Res 2003, doi 10.1007/s00221-003-1564-8; a TU Delft passive-impedance thesis), Frey-Law's strength below 15° (held), the shoulder track on the athlete's own body. Gates: elbow angle against Pitto's flexion; arm demand timing against the EMG; ladder speed, power and IVV in band. The reactive girdle is settled analytically (short-range yield is force-independent, ~11 mm): the force-limiting element is the retractors' eccentric force–velocity.

## The catch spike was the placement; the body-generated drive passes the ladder (§286)

The "catch spike" that this plan's arm steps were built around (the "Next" list's item 2, B3's girdle compliance, §285's stage B premise) was not the body. All of it sat in the 40 ms before rung 2 released the clock: the placement was imposed until the blade was buried, on a muscle check that had stayed on the rigid as-built oar (S17). With the clock released at the blade's first touch (H03 revised and adopted on the research forward crew) and the validated oar, the straight-arm stroke's handle force is a smooth bell (stretcher peak 2145 / 2503 → 852 / 1181 N). **The muscle studies run from here as `muscle_capacity.py --rung2 --catch-posture straight-arms --hand-terms thoracic scapular --research-oar --fv --catch entry`.**

What changes in this plan:

- **The baseline body is the straight-arm, body-generated drive** with the sourced thoracic and scapular reach. Through rung 2 on the research forward crew it passes every D criterion of the ladder with no athlete kinematics (H58; D5 0.034 / 0.014, D4 centre 0.49). The bent-arm body's 0.2 s early arm load is no longer the reference problem.
- **§276's [CR06] arm match is withdrawn** (the drive window, S18). On the spike-free stroke both athletes show the same arm picture: flexors' centroid near the EMG's (49 / 65 % against 50 %) with the peak at the finish, triceps late, and the shoulder demand on the posterior deltoid's timing (r 0.77, EMG 45 ms ahead). H56 (the long head's shoulder role) is weakened.
- **Knee:** on the spike-free stroke the extensors' centroid is 36 / 42 % against the EMG's 40 %, and [BR24]'s peak 40 % against 33 %.
- **Stage B (the elbow as the coordinate joining τ and φ) keeps its machinery and loses its premise.** Its job is now the draw as an output (the flexors' finish peak and the late extension demand come from the prescribed draw and the generated arm's geometry), not absorbing a spike. The passive extension limit is still needed before it runs. **2026-12-07 (§293):** the generalised force on φ is τ_e ∂θ_e/∂φ + τ_s ∂θ_s/∂φ, so stage B also needs a sourced shoulder-extension strength; the elbow's central-range passive moment is negligible (Kodek & Munih 2003), the end range waits on Engin & Chen 1987 / DTIC ADA182574, or a stiff stop with its stiffness swept. **2026-12-07 (§294):** the end range is sourced (Chen 1986, Table 5.3, ten men): a soft cubic, mean 7 / 12 / 20 N·m at 10 / 15 / 20° past full extension, valid to ~20° only; no stiff stop. Full extension itself is swept (0–5° flexion).

Next, in order: (1) the muscle check on the ladder's own stroke (the split map; force centre 0.49 against the check's 0.55); (2) the generated drive's two blemishes (the catch-junction impulse, the recovery table's accelerations); (3) the generated drive on the athletes' own channels as a cross-check of the model's body; (4) stage B for the draw.

## R2 adopted: the generated stroke is the baseline (§287)

The user accepted R2 on 2026-12-06. The research profile's forward crew is now the body-generated stroke (held-arm catch, the hands on the model's shoulders, thoracic and scapular reach), with R1's own-body configuration as the cross-check (`rung2_population.py --research --crew own-body`). Both read 27 / 0 / 1 on the ladder.

Of the previous section's "Next" list, item 2 is done:

- **The catch-junction impulse was the scapular term's straight-line interpolation** (H59, S19): fixed, 164 / 339 N on the catch sample → 8 / −56 N, adopted with R2.
- **The recovery's ringing is the trunk clock's corner at the catch** (H60): the remedy (a taper on the retimed trunk's harmonics) cuts the recovery's hand-force scatter by a third to a half and improves most of [BR24]'s rows, but puts his speed at +3.03 % against ±3. Not adopted; the user's call.

What this plan now starts from:

1. **[BR24]'s speed is the binding margin** (+2.6 % own-body, +3.0 % generated, at 1.6–4.2 % less than his measured power). Every further body change is run on the ladder before it is adopted; a change that is right but adds 1 mm/s fails. Explaining the +3 % (§264's remaining excess, the system mass, his oar) is now worth more than any single body refinement.
2. The muscle check on the ladder's own stroke (the split map; `muscle_capacity.py` still runs its own rung 2).
3. Stage B (the elbow joining τ and φ, the draw as an output) on the generated stroke; stage A (`rung2_arm.py`) still runs R1's configuration and moves first.
4. R1's second stage (the stroke clock in the package), which R2 makes possible for a crew with no measured kinematics.

## The binding margin explained and eased (§288)

Item 1 above is answered as far as the data allow. [BR24]'s excess is not in the body or the blade: the generated
stroke and the own-body cross-check give the same hull number, and the model's blade is less efficient than his. His
own thrust implies 10 % more drag per speed² than the model's hull carries ([CR06]'s agrees within 1 %), most of it
unidentified until his conditions are known (H62). The sourced part, the oars' mass on the hull (H63), is in the
research profile since 2026-12-06 and moves him from +2.997 % to +2.5 % (ladder 27 / 0 / 1), so a body refinement no
longer fails on a millimetre per second: the trunk clock's taper passes (27 / 0 / 1) and waits on the user.

The order from here: (1) the user's decision on the taper; (2) the muscle check on the ladder's own stroke; (3) stage B
on the generated stroke; (4) R1's second stage. Beside the plan: the cross-check's half-step IVV for [BR24] (0.87 pt),
and the still-air audit of the hull's coefficients.
