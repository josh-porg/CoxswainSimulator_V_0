# Modelling assumptions, by class

When one instance of a modelling assumption is found to matter, the whole model is searched for the same class (user,
2026-11-19: "when we find something like the rigid hands thing have we checked to see if the general class of modelling
assumption exists in other parts of the model ... we should be systemically doing that"). docs/STRUCTURAL_ISSUES.md does
this for code-bug classes; this file does it for physics assumptions. Each instance: where it is, what reality has
instead, the evidence on whether it matters, and its status. Priority: **H** could move a validation rung or a coxing
result; **M** could move a secondary quantity; **L** unlikely to matter at the model's resolution.

## A1. A prescribed (infinitely stiff) constraint where reality has a finite impedance

Found by: the post-release ringing (§240, §250) — the hands imposed as a rigid motion leave the oar's in-air mode damped
only structurally; a sourced grip (Dong et al. 2007) damps it 4–8× faster.

| instance | where | reality | evidence | priority | status |
|---|---|---|---|---|---|
| hands on the handle, recovery | `DynamicOarSimulator(crew="handle")`, the planned sweep | the grip is a spring-damper (Dong 2007) | ringing ×4–8 too persistent | M | **addressed**: `BendDynamics.grip_damping_ratio` 0.14 default (§252) |
| hands on the handle, drive (rung 1) | rung 1 imposes the hands | the rower's force–velocity yields | rung 2 replaces the imposed hands by muscles with F–V (Nordez 2025) | H | addressed in rung 2; rung 1 is a diagnostic by design |
| the body's segments relative to the hull | the clock crew / own-body field (`crew_field`) moves the body on a clock, not in response to hull acceleration | the body is a compliant, controlled multibody | the catch-approach push excess ([BR24] −0.196 m/s, §242); rung-2 trunk control studies (§179, `rung2_trunk.py`) | **H** | **open** — the multi-clock body (review §12) is the planned remedy |
| the arms in the straight-arm posture | a rigid link (arm clock, `BodyCoupledDriveSweep`) | the elbow held by the triceps' activation-scaled stiffness, the girdle compliant | catch spike 638 / 1242 N, knee activation 15 (§254); the default bent-arm body instead loads the arms ~0.22 s early | **H** | **cause found (§286): not the arm**. The spike was the row below (the placement) on a rigid oar; what follows is §283's reading, kept for the record. §283: the girdle's compliance tested at its sourced short-range yield (4–11 mm, `hand_chain.GirdleTerm`) and beyond: the spike falls only 4–7 % (14–20 % at 30 mm), so the remaining instance is the elbow held as a rigid link, not as the triceps' stiffness — step 2 for the arms (MULTI_CLOCK_BODY_PLAN next 2) |
| the blade's placement in rung 2 | `rung2_clock.TAKEOVER_DEG`: the clock held at its entry rate until the blade is buried (6°) | the body slows as the blade loads | on the straight-arm body the handle force ran to 1747 / 1935 N in the 40 ms before the release of the clock, then fell to 453 / 310 N (§286): the "catch spike" of §254–285 | **H** | **addressed 2026-12-06**: the clock dynamic from the blade's first touch (`ForwardCrew.takeover = "entry"`, H03 revised); the ladder reads the same (27 / 0 / 1) |
| the scapula's glide between digitised points | `hand_chain.ScapularTerm`: straight lines, each phase on its own | a tissue moves with a continuous velocity | rate jumps 4–9 deg/s at the catch, the finish and every point; 164 / 339 N on the catch sample (§287) | H | **addressed** (§287): one periodic shape-preserving curve in real time; default with R2 |
| the trunk on a population clock with a corner | `SegmentClock.pitto2024_trunk` through a 24-harmonic retiming | the mean T6 inclination does turn sharply at the catch, but a trunk does not ring at 12 Hz through the recovery | shoulders ±5 m/s² every 50–100 ms; recovery hand force 49 / 63 N rms against 32 / 49 tapered (§287) | M | **remedy built, not adopted**: `taper` fails D1 [BR24] by 0.03 % (H60); the user's call |
| the feet on the stretcher | rigid contact | shoe and heel compliance | no source found yet | L | open (search) |
| the oarlock / pin / gate | rigid pin, no play | gate play ~1–2 mm, pin compliance | no source found yet; series compliance would make the oar *softer*, the opposite of what the fits want (§245) | L | open (search) |
| the rigger | rigid | riggers deflect under 500–1000 N | in series with the shaft: softer, not stiffer; magnitude unknown | M | open — a source for rigger stiffness would bound it |
| the seat on its rails | rigid, Kato roll friction | wheel and rail compliance | friction sourced (Kato) | L | adequate |
| the hull | a rigid body | hull flexes slightly | negligible at stroke frequencies for a single | L | adequate |
| the blade face | rigid | the blade flexes and twists a little | no source | L | open |
| the inboard shaft | rigid (the bend is outboard of the pin only) | the inboard bends under the handle force (three-point bending about the pin) | with the angle sensor 0.40 m inboard, the real oar is ×0.84–0.94 as stiff on a measured angle (H38, §258); inboard EI unmeasured | M | open — needs an inboard EI; it would deepen the early-loading deficit, not close it |
| the shaft, vertical bending and torsion | only horizontal bending | the shaft also bends vertically and twists | the vertical load is small; torsion sets the blade's pitch | L–M | open |

## A2. A measured quantity compared with a model quantity defined differently (STRUCTURAL_ISSUES S12)

| instance | status |
|---|---|
| IVV (max−min)/mean against SD/mean | fixed (§233: both reported) |
| handle force on BioRow's lever (0.06 m from the top) | fixed (§233) |
| blade wetting on the gate's travel, not the blade's | fixed (§228) |
| the catch: the model's first wet sample against the data's turning point | handled in the speed-trace overlay (§241) |
| **the oar angle: where the sensor reads the shaft** | **answered (§258)**: clamped ~0.40 m inboard of the pin (Kleshnev); the outboard-capture hypothesis H33 refuted |
| the handle force before the catch and after the finish | **answered (§258)**: the shaft's force sensor turns with the feathering, so the recorded force there is not the horizontal force (Kleshnev); any use of it (§238's in-air inertia check) is void |
| **the "hip" angle: the model's trunk–thigh angle (to 180° at the catch) against anatomical hip flexion in the strength and passive data** | **found (§267) and handled (§268)**: mapped onto the anatomical hip from Telfer et al. 2023's open data (41→121°); with the passive hip the trunk muscles are feasible. Still lumped in the body model itself (one rigid trunk) |
| the stroke-averaged measured cycle against one model stroke | examined: ~1 % of peaks (§234) |

## A3. A measured input applied to part of the model and not the rest (STRUCTURAL_ISSUES S16)

| instance | status |
|---|---|
| [BR24]'s trunk travel scaled, legs not | fixed (§240) |
| the arms follow the model's hand law, not the athlete's measured hands | open — a deliberate rung design; recorded (§242: not the excess) |
| [CR06]'s boat mass: Table 1's 19.7 kg against the paper's 15.8 kg rigged boat | checked: 19.7 = 15.8 rigged + 3.9 kg of telemetry (`validate_blade.CR06_HULL`; SOURCES line ~210) — consistent |
| the implied-impulse check's system mass leaves out the oars | recorded (§242); asked — Kleshnev did not measure them (§258); Concept2 asked (#18); **the model's own total now carries them (§288, class A5)** |
| [BR24]'s blade: Concept2 Smoothie2 Plain Edge, 0.0822 m² (Kleshnev 2026-12-03 confirms the edge; Concept2's surface area) | **resolved (§279, §281, H39)**: ladder 27 / 0 / 1 |
| [CR06]'s blade: Concept2's Big Blade, 0.0779 m², over the 2006 paper's 0.0903 (larger than any Concept2 scull blade) | **assumption adopted by the user (§280, H40)**; the data's author cannot recall her blade (2026-12-03), so it stays an assumption |

## A4. A synthetic reference built from mixed sources

| instance | status |
|---|---|
| the population stroke: [CR06]'s rig, [K05]'s body, Kleshnev's hands, a fixed rate | recorded (§240, §244); its rigs' arc split matters for the rigid oar (§245) |
| the shoulder-extension strength (§297): Bober 2002's untrained men at 1 rad/s, scaled by weight × height; a woman's from Frey-Law's elbow-flexion ratio (0.63); speed dependence from Frey-Law's elbow flexion; the side view's flexion angle and moment (a sculler's abduction not counted) | recorded; the muscle check only, no model reads it |
| strength from untrained population means read against two athletes (hip, knee: Anderson; shoulder: Bober; lumbar: Graves 1990, not scaled to the body; L5/S1 from Dumas 2007, not scaled) | recorded (§297): the upper body's joints read 1.5–2.2 × these means on the ladder stroke; rowers' own strength norms are the missing input (DATA_REQUESTS #13) |

## A5. A total that leaves out a part modelled elsewhere, or a load folded into a coefficient (added 2026-12-06, §288)

Found from [BR24]'s speed: his own thrust implies 10 % more drag per speed² than the model's hull. The class: a
bookkeeping total (a mass, a resistance) that every consumer reads, narrower than the physical quantity.

| instance | what reality has | evidence | status | priority |
|---|---|---|---|---|
| `Boat.total_mass` = hull + crew + coxswain: the oars (2.4–2.75 kg a single, 21.6 kg an eight) displaced no water and carried no surge momentum; every stated boat mass is without oars | the hull carries them | +1.0 % drag on a single; ladder 27 / 0 / 1 with them, D1 −1.0 / +2.5 % | **fixed for research and learned** (`PhysicsProfile.oars_on_hull`, H63); shipped frozen without | H |
| the oar's centre of mass moves fore and aft relative to the hull as it swings; only its rotation about the pin is modelled | a reaction on the pin, roughly 8 % of the rower's own mass × travel and opposite in sign | not run | open | M |
| still-air drag: the simulator charges only the excess over still air, on the ground that the resistance coefficients contain it; the friction line (ITTC-1957, form factor 1.0) and Michell's wave do not, and the constant wave coefficient was calibrated to an eight's total | [K13]: about 13 % of total resistance at racing speed (+15 % of a single's water drag) | [BR24]'s thrust is matched within 3 % with it and [CR06]'s overshot by 12 %; without it [CR06]'s is matched within 1 % and [BR24]'s is 10 % short: the two athletes point opposite ways | **open audit**; not changed on two athletes. §291: no accessible source gives a single's absolute steady water resistance to test the hull against (secondary sources disagree on still air's share: [K13] about 13 % of total, Dudhia's notes "a few %" of water resistance); the deciding paper is DATA_REQUESTS #21. **§297: answered.** Day et al.'s tank (no rower, no air) matches the research hull within 3 % at 3.3–4.0 m/s, so the water side is right and still air is genuinely missing (about 4–5 % of speed); adopting it moves the ladder, the user's decision. **§298: the ladder what-if** (`PhysicsProfile.still_air`, charged symmetric): 27 / 2 / 0; [CR06] D1 −5.6 % and D5 0.054 fail, [BR24] D1 +2.4 → −2.6 %. Off in every profile | H (for the user) |
| water at 15 °C for every run (`FRESH_WATER`) | 5–25 °C on the water | +4.0 % drag at 5 °C, −3.2 % at 25 °C on a single | recorded; neither athlete's file gives it (asked for [BR24]) | M |
| wind on the athletes' days taken as calm | unknown | 2 m/s of headwind doubles a single's air drag | recorded; asked for [BR24] | M |
| the telemetry's mass: [CR06]'s 3.9 kg is in her boat mass; [BR24]'s 18 kg boat is as stated in his file | — | consistent as far as stated | recorded | L |

## A6. A distributed load lumped at one point (added 2026-12-08, §298)

Found when still air was first charged in full: the hull yawed. The class: a load spread over the boat applied at a
single point, so that it carries a moment the real, distributed load does not.

| instance | what reality has | evidence | status | priority |
|---|---|---|---|---|
| `AeroModel`'s oar air area (half the calibrated total) acts at `oar_offset` 0.85 m to one side of the centreline | a sculler's two oars, or a sweep boat's two sides, are symmetric about it in still air and in a head or tail wind | charged in full, still air was a constant yaw moment (the first §298 what-if: 7 fails, negative CVV) | **still air: fixed** (`loads(symmetric=True)`, `tests/unit/test_still_air_switch.py`); **the excess in a head or tail wind still uses the one-sided lump**: a spurious yaw moment, not quantified. **§300:** the lump itself is a static share (Filter's tunnel); on a measured stroke, feathered, the oars carry about half of it, 83 % in the recovery, each on its own side: a per-oar model replaces the lump (H66). **§301: built** (`coxswain/hydro/oar_air.py`; `PhysicsProfile.oar_air`, off everywhere): each oar's shaft and blade in strips at their own points, so a head or tail wind's moments cancel between sides and a crosswind's act where the oars are; with it on, the lump's oar share is removed. The lump stays where the switch is off (the shipped game; the research profile until adopted) | H |

## How to use this file

When a new modelling assumption is found to matter, add its class (or a row to an existing class), search the model for
the same pattern (`grep` the constraint, the input, the comparison), and give every instance a status and a priority.
Close an instance only with a test or a source.
