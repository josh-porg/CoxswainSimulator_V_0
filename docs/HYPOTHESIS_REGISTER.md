# Hypothesis register

Every physical hypothesis the model has been tested against: what it claimed, the source that motivated it, the test,
the outcome, the decision, and where it is recorded. The audit trail for the model (user, 2026-11-19: "do we keep
documentation of the hypothesised things that might impact stuff and then the outcome of our test on them? because
those are going to be important for our code to be PhD auditable").

**Rule since 2026-11-19 (§252; memory `adopt-physical-improvements`):** a change that is physically motivated, sourced,
and does not fail validation goes into the **research** default (never the shipped game's), at the conservative end of
its sourced range. An option is kept only for genuinely competing or unsourced alternatives, and a physically real change
that makes a rung worse is a finding to investigate, not a reason to drop it silently. The **Re-review** column flags
past decisions that do not meet this rule.

Scope: this first edition covers the physics hypotheses of the validation era (SOURCES §156–§251) in full, and lists
the earlier withdrawn or rejected results by section for back-filling (bottom). Status keys: **adopted** (in the
research configuration), **option** (available, off), **rejected** (tested, failed), **withdrawn** (a claim taken back),
**finding** (a result, not a model change), **pending** (waits on data or a decision).

## Where the "research default" lives — an audit finding (2026-11-19), R1 adopted (2026-12-05)

**R1, first stage, done 2026-12-05 (user: "adopt R1"; SOURCES §283).** The validated rung-2 configuration is now one
object, `coxswain/crew/forward_crew.ForwardCrew`, carried by `PROFILES["research"]` (and `"learned"`) as
`forward_crew`; `PhysicsProfile.forward_options(boat)` gives the hands-on-the-handle simulator's options by one path
(the profile's blade plus the crew's immersion, release, added mass and dynamic shaft). `rung2_population.py --research`
reads every setting from the profile; its output is **identical number for number** to the command-line run the ladder
was validated on (2416 numbers, maximum difference 0; the half-step run likewise), so the ladder now runs the profile.
Items H03, H10–H13, H18, H20, H26, H27, H35 and H43 are **adopted (profile)**. Second stage, open: move the stroke clock
and the population's muscle tables (`research/crew/rung2_clock.ClockSim`) into the package so `simulator_for` builds the
forward crew for any boat; until then tools that go through `simulator_for` (the scorecard, route studies) row the
prescribed crew, and the profile's summary says so. The studies that set rung 2's settings piece by piece
(`muscle_capacity.py`, `rung2_modules.py`, …) are unchanged and migrate one at a time.

The finding as recorded on 2026-11-19:

The validated configuration is **not** the research physics profile. `coxswain/physics.py` `PROFILES["research"]` still
has a prescribed crew and a rigid oar, and none of: the blade's added mass (Patton × κ 0.1), the blade's immersion /
buried-catch handover, `release_after`, the measured on-water handle force–velocity, the flexible shaft with bend
dynamics, the grip damping, the RBN 2023/12 population drive. These are switched on by the research scripts
(`research/crew/rung2_population.py`; the ladder's command lines) and validated there (docs/VALIDATION_LADDER.md:
27 criteria, 0 fail, 2 expected fail). Anything that uses the profile — the scorecard (E1), route studies — runs the
older physics. Several of the items are tied to the open flexible-versus-rigid question (B2s; §244–§248), so moving
them into the profile is **pending the user's decision** (listed as R1 below).

## Register

| ID | Hypothesis | Motivation / source | Test | Outcome | Decision | Status | Re-review | SOURCES |
|---|---|---|---|---|---|---|---|---|
| H01 | The blade's load follows the fins' cross-flow law (Helmbold slope, face-on 2.2), normal only | Whicker & Fehlner; [CG07], [H10] | three tank loads open loop; rung 2 both athletes | fits; gate passes, nothing fitted | user 2026-10-31 | adopted (profile) | — | 188–202 |
| H02 | The tangential blade load is a construction artefact | [CG07] points resolve to −0.035 bias | decomposition | confirmed | normal-only | adopted | — | 201 |
| H03 | The catch is dynamic only once the blade is buried (BioRow 6° slip) | BioRow catch slip | rung 2 entry spike | spike gone | takeover at buried | adopted (profile, R1 §283) | done | 203 |
| H04 | The trunk follows the on-water population's timing | Pitto et al. 2024 | athletes' back channels | 0.051 / 0.074 vs keyframes 0.122 / 0.089 | user 2026-11-02 | adopted (profile) | — | 211, 213 |
| H05 | The legs' and trunk's travel come from the population | [K05], Telfer 2023 | rung 2 | mixed | defaults unchanged | option | **yes**: decision reason not recorded beyond "travel off" | 212 |
| H06 | The legs follow [K05]'s population clock | [K05] | athletes' seat channels | no open on-water seat trace to decide | keyframes kept | option | no (no source decides) | 214 |
| H07 | Recovery-only leg timing | — | landmarks | positions without accelerations | option only | option | no (unsourced) | 215 |
| H08 | Arm-chain stretch (1.12 arm lengths) | force-proportional stretch | — | the value is a fit | off | option | no (fitted value) | 210 |
| H09 | Oar bending, quasi-static hinge, [L14] scull | [L14] thesis | rung 2 | rang on the crew (undamped) | withdrawn same day | withdrawn | — | 217–218 |
| H10 | The crew's pull has a force–velocity (on-water, V0 4.53) | Nordez et al. 2025 | rung 2 ringing; rigid unchanged | damps the mode, rigid results unchanged | used in the ladder | adopted (profile, R1 §283) | done | 218, 222 |
| H11 | The bend is a dynamic state with the blade's mass and water | Breitschädel & Løset 2010; §224 modes | step convergence; tank bend | converges; B1 1.19° | ladder configuration | adopted (profile, R1 §283) | done | 224 |
| H12 | The handle crew's release must not fire near the catch (release_after 0.5) | stall diagnosis | rung 2 | stall gone; rigid unchanged | user | adopted (profile, R1 §283) | done | 226 |
| H13 | The blade's water near the surface is κ ≈ 0.1 of Patton's | §173 bound; [RLBQV19] bend | B1 at κ 0.1 / 0.5 / 1 | 1.19 / 2.20 / 3.62° | κ 0.1 | adopted (profile, R1 §283) | done | 228 |
| H14 | A rotating plate's asymmetric angle law ([KK03]) adds early force | Kobayashi & Kinoshita 2003 | three tank datasets | better on one, worse on two | not adopted | rejected | no (fails validation) | 230 |
| H15 | A tank-profiled lift slope (×1.3) | three tanks agree 1.2–1.4 | ladder | B1 fails (bend 1.60–1.80°, M_z 1.26); D2 barely moves | not adopted | rejected | no (fails B1); open trade noted | 231 |
| H16 | Channels must be smoothed before differentiation (GCV) | Woltring 1986 | rung 2 | IVV −0.8 ([BR24]) | adopted, superseded by H26 | superseded | — | 232 |
| H17 | Stroke averaging explains the IVV gap | RBN 2017/12 | the author's own check | peaks lowered ~1 % only | closed | rejected | — | 234 |
| H18 | The blade comes out over BioRow's release slip (16.6°, half out at 90 %) | RBN 2017/12, 2023/12 | ladder | late force 20 → 17 %; D2b tipped by 0.01 then (§235); re-tested §252: 0 fail, D2 [BR24] +1.3 → +0.9, C2 [CR06] 13.7 → 13.5, B2s 21.5 → 22.4 (already an expected fail) | option (§235) → **default** (§252) | adopted (profile, R1 §283) | done §252 | 235, 252 |
| H19 | The force peak is late because of the shaft | [L14] Table 12 | stiffness sensitivity on population | model +3.8 vs rowers +0.2 | finding | finding | — | 236 |
| H20 | RBN 2023/12 Fig. 1 hands for the population | Kleshnev, >50 000 strokes | athletes' oar timing | 2.5× closer | default | adopted (profile, R1 §283) | done | 237 |
| H21 | The bend reset at each catch | — (bug) | test | fixed | — | fixed (S15) | — | 238 |
| H22 | Scullers' own hands (Fig. 2) for the population | RBN 2023/12 Fig. 2 | athletes, population | worse for [CR06]; no better for population | option | option | no (mixed, competing) | 238 |
| H23 | [BR24]'s early drive is reachable by some blade law | no-slip bound | open loop | not on the assumed shaft | inputs question | finding / pending | — | 238 |
| H24 | [BR24]'s in-air force is the oar's inertia (2.1–2.3 kg m²) | — | ratio over time | not constant | — | withdrawn | — | 238, 239 |
| H25 | The closed-loop bend coupling is right | — | open-loop path on the same motion | 1–3 N | — | finding (verified) | — | 240 |
| H26 | Channels low-passed at the rowing standard 6 Hz | Urbanczyk 2021 (Buckeridge 2015, Pollock 2009) | accelerometer rules out > 6 Hz | IVV −0.2 | default | adopted (profile, R1 §283) | done | 240 |
| H27 | [BR24]'s legs on his own travel (S16) | his seat channel | rung 2 | IVV 52.3 → 50.4 % | default | adopted (profile, R1 §283) | done | 240 |
| H28 | The population force test is ill-conditioned | §240 sensitivity | Jensen test | averaging gap 1–4 vs 9 points | withdrawn | withdrawn | — | 240, 244 |
| H29 | A sculling-averages recovery hand law | the author's averages | athletes' recovery hands | better for [BR24], worse for [CR06]; no material effect | option | option | no (mixed, competing) | 242 |
| H30 | Rung 2's timing drift is a separate muscle-transfer defect | — | clock rates vs force-level ratios | explained by the force-level mismatch | — | finding | — | 243 |
| H31 | B2 judged on the like-for-like sculling reference | sculling averages | ladder | flexible fails (21.3 vs 12.4) | user: keep both, follow up | expected fail (B2s) | pending | 244, 249 |
| H32 | κ, lift slope, catch angle or sourced stiffness close the early-drive deficit | — | population candidates | none closes it | not adopted | rejected | no (unsourced or fail) | 245 |
| H33 | The angle sensor captures part of the bend (double-counted compliance) | [CR06]'s bracket-on-shaft telemetry | f(d); what-if ladder | needs d 0.18–0.33 m outboard; IVV better, two shape criteria fail. **Answered (Kleshnev 2026-11-22): the sensor is clamped ~0.40 m *inboard*.** On a rigid-inboard model that makes the real oar ×0.84–0.94 as stiff on a measured angle (inboard EI 1–3× [L14]), the opposite sign | **refuted** | rejected | the cause of the early-loading deficit is open again; the rigid inboard is a new A1 entry (H38) | 246, 248, 251, 258 |
| H38 | The inboard's own bending matters to the measured-angle comparison | Kleshnev 2026-11-22 (sensor 0.40 m inboard); three-point bending | `sensor_bend_capture.inboard_sensor` | g = 0.06–0.19 (softer) on the bracket of inboard EI | inboard EI unmeasured; model inboard rigid | open (A1) | test when an inboard EI is sourced; it worsens, not closes, the deficit | 258 |
| H39 | [BR24]'s blade is smaller than the model's 0.083 m² | Kleshnev 2026-11-22 (Smoothie2 blades); Concept2's outline and face-on photographs | `concept2_blade_area.py` | Plain Edge 0.071–0.077 m² (8–17 % below); Vortex Edge smaller | Concept2 (2026-11-30): Smoothie2 0.0807–0.0822 m²; at 0.0815 the ladder passes 27 / 0 / 2 (D1 +2.7 %, D2 +0.6 pt, C2 19.0 %) | **adopted: Concept2's figure (§279)**; edge confirmed Plain (Kleshnev 2026-12-03): 0.0822 m², ladder 27 / 0 / 1, D1 +2.8 % (§281) | adopted | done | 259, 263, 279, 281 |
| H40 | [CR06]'s stated 0.0903 m² overstates her blade (C1's +12–17 % force) | photograph-scaled Big Blade 0.068–0.074 m² against the 2006 paper | `bending_handle_force.py --blade-area` (§261) | at 0.071 m²: C1 18.2 → **11.6 %** (passes), rung-1 speed 4.365 → 4.201 (meas. 4.191), power 294 → 273 W (261); rung 2 IVV +0.9 worse, oar timing better | Concept2: Big Blade 0.0779 m² (unchanged since); the paper's 0.0903 exceeds every Concept2 scull blade; at 0.0779 C1 = 14.0 % (passes) and every D criterion passes | **adopted (user, 2026-11-30, §280)**; the data's author cannot recall her blade type (2026-12-03, §281), so the Big Blade stays an assumption: C1 14.0 % (passes), her open loop 7.3 % (from 13.5) | adopted | follow-up sent to confirm her blade type | 259, 261, 279, 280 |
| H41 | The model needs [H10]'s entry/release parallel force, [GTW21]'s tangential lag and [G19]'s entrainment growth | Wagner / impulsive-plate literature; [H10], [GTW21], [G19] | sizes from §199–200, §173, §245 | each smaller than the gaps; the lag would deepen B2s; no full-scale coefficients | — | not now | revisit when a full-scale coefficient or a criterion needs it | 263 |
| H42 | [BR24]'s oar is heavier with its centre further out than the uniform 1.2 kg rod | feathered-recovery weight moment (Kleshnev: sensor in the vertical plane); Concept2 scull ~1.375 kg | `recovery_oar_moment.py`; ladder candidate (§260) | m x_cg 0.92 kg m → x_cg 0.67 m, I 1.56 vs 1.22 kg m² | `Oar.centre_of_mass` (optional, tested); ladder 27 / 0 / 2; B2s not closed (22.3 vs 22.4) | **adopted** for [BR24] (§263) | adopted | done | 260, 261, 263 |
| H43 | The measured sculling recovery law should be the research default | Kleshnev's sculling averages (recovery handle speed) | ladder with `--pop-recovery sculling`, athletes and population (§265) | 27 / 0 / 2; small gains ([BR24] D1 +1.8 %, [CR06] IVV 52.7 %); B2 peak at its band's edge (50 %) | `POP_RECOVERY = "sculling"` | **adopted (§265)** | done | 242, 265 |
| H44 | EMG-assisted calibration sets each group's level, antagonists included (B4) | Lloyd & Besier 2003; Sartori et al. 2012; static optimisation underestimates antagonists (Kian 2019) | `rung2_modules.py --calibrate` | hip r² 0.5–0.6 (flexors ~0.75–0.9 of strength); knee and elbow r² < 0.1; trunk extensors 1.24× strength | built | **circular on the kinematic body** | calibrate after the segments are dynamic, or on measured kinematics | 261 |
| H45 | The trunk can run on its EMG modules with its feedback layers (computed muscle control, one joint) | Thelen & Anderson 2006; Hase et al. 2002 | `rung2_trunk_modules.py` | [CR06] wander 26.7° (fb 0 ms), 63.7° (100 ms) against 6.9 / 24.1° with the reference feedforward; [BR24] 27.0° (fb 0); calibrated levels 1.24–1.46× maximal strength | built; CMC structure works | **fails the gate: the target (the kinematic trunk clock) is not producible by EMG-timed muscles** | measured trunk motion tried (§264): extensors still 1.29–1.32× at 0–150 ms delay; full feedback layers (§266) halve the wander to 37 / 31° (reference feedforward 11 / 9°): still outside 5°. B1 is the critical path; then collocation / predictive | 262, 264, 266 |
| H46 | Passive hip tissue carries the early-drive demand EMG-timed muscles miss | Silder et al. 2007 (eq. A.5, Table 4; to 100° hip flexion) | `rung2_trunk_modules.py --passive` | breaks the calibration (extensors 0, r² < 0.15): applied at the model's lumped trunk–thigh angle (to 180°) it gives 470–520 N m | built, off | **not testable until H47** | apply on the anatomical hip angle | 267 |
| H47 | The model's "hip" angle lumps the lumbar spine and pelvis into the hip (A2) | the model's own range (67–180°); rowing lumbo-pelvic kinematics (lumbar ~37° at the catch, range 59–67°) | angle range check (§267) | confirmed: the catch reads 179–180°; split from Telfer et al. 2023 (11 rowers, open data): anatomical hip 41→121° | `--anatomical`; with the passive hip the trunk extensors need 0.91–0.99× strength on measured motion (r² 0.66–0.77) | **resolved (§268)**: the strength gap was largely the definition | gate still fails (22–32°): next, tracking / predictive optimisation | 267, 268 |
| H48 | One empirical effective-stiffness factor fixes the early loading and generalises | four references (B2, B2s, both athletes' open loop) | stiffness scan ×1–3 (§269) | B2 ≤×1.5 (peak leaves its band above), athletes ×1.5–2, B2s ≥×3 | — | **rejected: not generalisable** | decided by measured soft vs medium scull forces (#19) | 269 |
| H49 | The trunk modules' timing can be optimised to pass the gate (tracking optimisation, timing an output) | Thelen & Anderson 2006; collocation literature | `--optimise-timing` (§270) | best fit: extensors −100/−150 ms, flexors +100/+150 ms from the EMG (r² 0.84/0.79); forward wander 30/44° | built | **rejected for the gate; the shift itself is the finding**: the model's trunk hip moment is not one the recorded muscles produce | decompose the hip moment's early peak; then collocation | 270 |
| H50 | The early-drive hip moment is carried by passive lumbar tissue (flexion-relaxation) | Dolan, Mannion & Adams 1994 (25 -> 120 / 77 N m at full flexion); the flexion-relaxation literature | `trunk_hip_moment_terms.py`, `--passive-lumbar` (§271) | early peak = gravity + inertia at the catch; with the passive spine the measured EMG timing fits (r² 0.73–0.86, best 75 ms delay; extensors 0.70–0.86) | built (study) | **supported** | fair gate (§272): exact feedforward 0.00°, muscle feedforward 22° (instant feedback) to 34–56° (100 ms): the muscle model's ~20 % unexplained moment variance; next, more muscle structure or predictive optimisation | 271, 272 |
| H51 | Solving the trunk's excitations (optimal control, timing an output) with the sourced muscle model passes the gate and reproduces the EMG's timing | Thelen & Anderson 2006; optimal-control literature; Pitto 2024 EMG as independent check | `trunk_excitation_optimisation.py` (§274) | r² 0.995–0.999; gate 0.6–2.1° (0 ms), 1.5–4.9° (100 ms); extensor EMG centroid matched, best r at +69–97 ms; flexor peak matched | built (study) | **passes the gate; validated** | extend to legs and arms; the flexors' co-contraction needs an effort-plus-stability objective | 274 |
| H52 | The same optimisation reproduces the knee and elbow moments with EMG-consistent timing | Pitto 2024, Vieira 2020 EMG as independent checks | `limb_excitation_optimisation.py` (§275) | moments r² 0.87–0.99 at the strength limit; elbow flexors 185–236 ms early (r 0.81–0.82 at that lead); knee extensors early, poorly correlated | built (study) | **rejected for the limbs on today's kinematics: the timing exposes the kinematic body (§254–255)** | straight arms + stretch (§276): [CR06]'s triceps on its EMG at zero lag, flexors within 6 points; knee centroids match; the catch spike (B3) and [BR24]'s late arm remain: a sourced girdle compliance next | 275, 276 |
| H53 | The arm-chain stretch (B3) is the rigid trunk's missing thoracic flexion plus scapular glide | Telfer et al. 2023 open data; glenohumeral traction study (14 kg, no significant separation) | thoracic change catch → mid-drive (§277) | 8.7° (SD 10.9) ≈ 45–53 mm, ~40 % of the 110–140 mm stretch | — | **partly supported** | tested (§278): the thoracic share alone (0.049 m) does not time the arms (flexors 27–35 % vs EMG 50 %); the scapular remainder is what matters: a scapular source (B3) ; the scapular remainder now sourced (Price 2016): H54 | 277, 278, 282 |
| H54 | A sourced scapular glide (protracted at the catch, held to mid-drive, released late) times the arm pullers | Price 2016 (acromion–T1–acromion angle, 12 rowers); Urbanczyk 2021 (scapulothoracic rotation); ANSUR II breadth | `hand_chain.ScapularTerm` (0.051 m) with the thoracic term, `limb_excitation_optimisation.py` (§282) | elbow flexor centroid 50 / 52 % against the EMG's 50 % (thoracic alone 27 / 35 %) | — | **partly supported; centroid not robust (§283)** | §283: the flexors' timing flips between an early (~30 %) and a finish peak with millimetres of girdle yield (elbow co-contracted, both groups 0.86–0.99), so the 50 % centroid is one of two equivalent solutions; the flexor peak sits at the finish (98–100 % vs 56 %), triceps still late (67–71 % vs 34 %), catch spike larger; an option, not a default; B3 narrows to the girdle's stiffness | 282, 283 |
| H55 | The straight-arm catch spike is the shoulder girdle's missing series compliance | §282 reading; muscle short-range stiffness (Cui 2008; Hu, Murray & Perreault 2011): retractor yield l0 / 23.4 = 4–11 mm | `hand_chain.GirdleTerm`, `girdle_sweep.py`: yield 0–30 mm (§283) | stretcher peak down 4–7 % at 4–11 mm, 14–20 % at 30 mm; speed unchanged | option (girdle, 11.3 mm default) | **rejected as the cause** (compliance helps a little; the spike stays) | next: the triceps holding the straight arm as a muscle (S9/S14); revisit with a measured stiffness at rowing forces (DATA_REQUESTS §13.3) | 283 |
| H34 | The blade wets from the measured vertical angle | sculling averages' vertical angle | timeline | minor, early only; conflicts with the entry rule | not implemented | pending | **yes**: a sourced entry rule should be designed, not left | 247 |
| H35 | A real grip damps the post-release ringing | Dong et al. 2007 hand-arm model | coupled modes | ζ 0.14–0.28 vs 0.034 | option (§250) → **default 0.14** (§252) | adopted (profile, R1 §283) | done §252 | 250, 252 |
| H36 | The hands' timing can come from the body's own joint muscles fired on measured muscle timing (step 4) | review §12; Pitto 2024, Vieira 2020; Anderson 2007, Frey-Law 2012 | rung 2 with a module-driven force, against the population-driven force on the same body | stable; oar timing better for both athletes; speed better ([BR24]), IVV better ([CR06]) and worse ([BR24]) | first closed loop; next: segments as degrees of freedom | finding (option, research) | under development | 256 |
| H37 | The module-driven clock's late-drive spike is the missing antagonists (trunk flexors braking the layback) | Pitto 2024 (trunk flexors peak at 88 % of the drive); review of rowing EMG (eccentric trunk-flexor braking); Pollock 2009 | rung 2 module-driven with/without the trunk flexors and triceps, equal amplitude (B4) | spike removed ([CR06] 1.52 → 1.02) / reduced ([BR24] 1.77 → 1.63); IVV +4.8 / +1.6 points worse; [BR24] oar timing worse | mechanism confirmed; level unsourced; option `--antagonists` | not adopted (degrades IVV at the only level available) | revisit with B4's per-group amplitudes or a %MVC source | 257 |

**R1 — the research profile.** *Adopted 2026-12-05 by the user, flexible oar included (first stage; see the section
at the top and SOURCES §283).* As recorded before: H03, H10–H13, H18, H20, H26, H27 and H35 were validated in the
ladder's configuration but were not in `PROFILES["research"]`; they now are, through `forward_crew`. The second stage
(the stroke clock into the package, so `simulator_for` builds the forward crew) remains.

## Earlier results withdrawn or rejected (to back-fill into the table)

From SOURCES, by section (each records its own reason): §7 ([H20] comparison), §28 (the §27 IVV result), §35 (added
mass off by default, later used at κ 0.1), §38, §41 (drive timing falsified), §47 (§46's position), §49–50 (Telfer's drive
fraction rejected, then reversed), §52–53, §55–57, §99–104 (Lake Union geometry, withdrawn until recomputed), §121, §156
(the double's IMU diagnosis), §163 (blade parts off by default, later the research blade), §168, §179, §184 (tier 1
shape rejected on a measured load), §194–195 (synchronisation options off by default: `period_adaptation` and others —
**re-review under the rule**).
