# Validation ladder: the rung-2 rower with a flexible oar

*Created 2026-11-09 (SOURCES §228). User: "see whats worth following up on to get this model validated. get me a
validation ladder and make it pass". Evaluator: `research/validation/ladder.py` (reads the runs' outputs, prints the
table, writes `data/local/validation/ladder.json`). Memory: `oar-bending-withdrawn` (its "how to apply" names this
ladder).*

## The model under test

*Current as of 2026-12-07 (SOURCES §291). Every change to it is in the history below; the model itself is described in
[chapters 2–3](model/README.md) of the model reference.*

Rung 2 of the research profile's forward crew (R2): `DynamicOarSimulator(crew="handle")` driven by the stroke clock,
run by `research/crew/rung2_population.py --research`.

| part | setting | since |
|---|---|---|
| stroke | **body-generated**: the footboard set for a held-arm catch; the hands from the model's own shoulders (Pitto et al.'s elbow law, the sourced thoracic and scapular reach); no athlete's kinematics; the population supplies the muscles only | R2, 2026-12-06 (§287) |
| population | RBN 2023/12's reference curves (`POP_DRIVE = "rbn2023"`) | 2026-11-13 (§237) |
| muscles' force | the population's force by drive progress, scaled by power; the on-water handle force–velocity (Nordez et al. 2025, V₀ 4.53 m/s) on the rower's own pace | §222 |
| trunk clock | Pitto et al. 2024's T6 course, Lanczos-tapered | 2026-12-06 (§290, H60) |
| catch | the clock released at the blade's first touch | 2026-12-06 (§286) |
| finish | the second-half release (`release_after` 0.5); extraction over BioRow's 16.6° release slip; the recovery handed over at the release, located inside its step | §227, §252, §291 |
| recovery | the sculling averages at the boat's rate | 2026-11-23 (§265) |
| blade | the research cross-flow normal law in strips; its water at κ 0.1 of Patton's added mass | §202, §228 |
| oar | [L14]'s measured scull shaft as a dynamic hinge (`BendDynamics`: blade mass, structural damping; grip damping 0.14 out of the water) | §224, §252 |
| hull | the research hull, carrying its oars' mass | 2026-12-06 (§288) |

**The cross-check.** R1's own-body configuration must pass the same ladder (`--research --crew own-body`): each
athlete's legs and back on their own channels (GCV-smoothed, §232; low-passed at 6 Hz, §240), the rig as built, and
the population's handle law split into the athlete's own body part and the population's handle part.

**Command and standing inputs.** `research/validation/run_ladder.sh`. The hull-dependent standing inputs (the four
population runs, C1's `c1_handle_force_s290.json`, the scorecard `scorecard_research_2026-12-06_s290.log`, and B2s's
`population_rung2_generated_*_rbn2023-scull.json`) were regenerated when the oars went on the hull (§288) and under
the taper (§290); `run_ladder.sh` names them. A change moves onto the profile only when
`research/validation/same_numbers.py` shows the profile reproducing the what-if. A change that alters every boat is
gated by the full ladder on regenerated inputs. `--oars off-hull` reproduces R2 as adopted in §287.

**Adopted state: 27 criteria, 0 fail, 0 expected fail**, recorded in `research/validation/ladder_baseline.json`
(rule 5).

## Rules

1. **Bands are fixed before the run they judge** and are not moved after it. A band that turns out to be wrong is
   changed only with a new source, recorded here with the date and the reason, and every rung is re-run.
2. **Nothing is fitted to an athlete** (memory `no-single-athlete-fits`). A failing rung is a reason to find missing or
   wrong physics; a fix must be sourced or structural, and then the *whole* ladder is re-run.
3. A band is marked **sourced** (from a measurement's own scatter or a published comparison) or **chosen** (a
   judgement, stated before the run, with the reason). Chosen bands are tightened when a source appears.
4. A rung passes only if every criterion in it passes, for every athlete it names.
5. **The adopted state is recorded, and every change of it is reported** (user, 2026-12-07). `research/validation/ladder_baseline.json` (and `ladder_baseline_ownbody.json` for the cross-check) holds each criterion's status in the adopted ladder, now 27 / 0 / 0 (SOURCES §291). Every `ladder.py` run compares with it and prints **STATE CHANGED** for any criterion whose status changes, any criterion added or lost, and any change in the counts; `ladder.json` keeps the list. A change is adopted only once written up here (history), in SOURCES and in STATUS; **a new expected failure needs the user's sign-off**. Then `--record-baseline "SOURCES §N"` re-records it and `tests/unit/test_ladder_baseline.py` (which pins `XFAIL` to the baselines and the adopted counts) is updated with it. A what-if prints STATE CHANGED and is not recorded.

## The rungs

| rung | what | criterion | band | kind |
|---|---|---|---|---|
| **A1** | shaft stiffness and modes: beam FE with [L14]'s EI against Breitschädel & Løset 2010's eight clamped sculls (`research/blade/oar_modes.py`) | mean predicted / measured first frequency | 0.95–1.05 | chosen (their SE is 0.01 Hz; 5 % allows the uniform-beam idealisation) |
| **A2** | the dynamic shaft's stiff limit (`test_bend_dynamics.py::test_a_stiff_dynamic_shaft_converges...`) | speed gap to the rigid oar with the same water at K = 3e5, and falling with K | < 0.5 %, halving | self |
| **A3** | step convergence of rung 2 (half the step) | speed / IVV change | < 0.5 % / < 0.5 points | self |
| **A4** | rigid invariance of the release and blade-track fixes (`test_release_after_...`, `test_the_blade_track_...`) | rigid run unchanged | 1e-9 | self |
| **B1** | the shaft and its water in a tank, motion imposed: [RLBQV19]'s full-size trial (`research/blade/bench_dynamic_shaft.py`) at [RLBQV19]'s own face-on regime (1.3, SOURCES §191) | bend rms against the measured bend; bend peak's angle; M_z impulse ratio | ≤ 1.5° (20 % of the 7.5° peak); within 10° of 85°; 0.85–1.15 | chosen |
| **B2** | the population's own stroke (rung 1 on RBN 2023/12's handle velocity and body timing) against the population's own force curve, per 10 % of drive time (`research/validation/population_kinematics.py`) | force rms; the force peak's time | flexible < rigid; peak within the reference's 40–50 % | comparative — added 2026-11-13 after its first run was seen, so no tuned band |
| **C1** | in the boat, motion imposed (rung 1), [CR06]'s own body: handle force against oar angle (`research/blade/bending_handle_force.py`) | rms over the drive as a fraction of her peak; peak's angle | ≤ 15 %; within 10° of hers | chosen (the best earlier model, §219, was 12.5 %; the digitised figure's channel offsets dominate below ~10 %, §191) |
| **C2** | the blade and shaft alone on each athlete's measured oar angle and boat speed, open loop (`research/validation/open_loop_shaft.py`) | handle-force rms as a fraction of the measured peak | flexible < rigid, each athlete | comparative — added 2026-11-13 after its first run was seen |
| **D1** | rung 2, both athletes: mean boat speed | model / measured − 1 | within ±3 % | chosen ([CR06]'s own model predicts her speed to 1.9 %; wind and water on the day are unknown) |
| **D2** | rung 2, both athletes: IVV (max − min) / mean of the last stroke | model − measured | **within 0.75 × the between-rower relative SD × the measured IVV: ±6.7 points ([BR24]), ±7.5 ([CR06])** — was ±3 until 2026-11-10 | sourced: Leão et al. 2025 (*Sensors* 25:4696; 23 single scullers, 2000 m races): IVV 5.78 ± 1.05 km/h (men), 5.50 ± 1.11 (women), relative SD 18.2 / 20.2 %; 0.75 keeps the first band's stringency (3 points over Loschner & Smith's ~4-point SD). Changed after the first run at the user's instruction ("source the band"); see History |
| **D2b** | rung 2, both athletes: the velocity coefficient of variation, SD / mean (BioRow's own measure, per the data's author) | model − measured | 0.75 × relative SD × measured: ±1.74 points ([BR24]), ±2.03 ([CR06]) | sourced: Leão et al. 2025, CVV 14.13 ± 2.02 % (men), 11.64 ± 1.93 % (women); added 2026-11-10 with D2's change |
| **D3** | rung 2, both athletes: handle power | model / measured − 1 | within ±10 % | chosen (power is an output; gate power meters read to a few %) |
| **D4** | rung 2, [BR24]: handle-force shape against his measured cycle (`research/crew/handle_force_shape.py`) | force centre (fraction of the drive); peak force; least force 10–80 % of the drive | within ±0.05 of 0.49; within ±15 % of 424 N; > 0 | chosen. Since 2026-11-10 the model's force is compared on BioRow's lever: the measured handle force is the inboard bending torque expressed 0.06 m from the handle's top (sculls; the data's author), the model's torque over the full inboard — ×0.875/0.815 (S12) |
| **D5** | rung 2, both athletes: oar progress against measured (the timing the muscles are scaled to) | rms | ≤ 0.05 | chosen (§201's pass level) |
| **E1** | regression: the research profile's scorecard (rigid oar; nothing here changes it) | every scorecard target | as `coxswain/validation/targets.py` | sourced there |

[CR06] has no measured handle-force *cycle in time* beside her angle trace, so D4 is [BR24]'s; C1 is her force against
angle. Both athletes are held-out tests: nothing in the model was fitted to either.

## History

- **2026-11-09, ladder set** (bands above, before the first run). First run: see SOURCES §228.
- **2026-11-09, first full run: 21 of 23 pass** (`data/local/validation/ladder_flexible_kappa0.1.log`). The model as
  above with the blade's water at κ = 0.1 of Patton's (B1 and §173), after three fixes found on the way (the own body's
  trunk clock, the bent blade's wetting, §227's release and load direction). **D2 fails for both athletes: IVV +4.4 /
  +4.1 points.** Cause traced to the catch's build-up (the flexible shaft's quasi-steady blade loads too slowly in the
  first ~0.15 s; SOURCES §228 section 5). Bands unchanged. The rigid oar under the same settings passes D2 (+1.3 /
  +1.5) and fails C1 (22.7 %) and D4 (force centre 0.32).
- **2026-11-09, user decision:** research the catch; D2 stays failing until sourced physics closes it, then the whole
  ladder is re-run. First source: Kobayashi & Kinoshita 2003 (SOURCES §229). Its rising/falling asymmetry failed the
  tank test (§230: worse on two of three measured loads); not adopted, D2 unchanged.
- **2026-11-09, a tank-profiled lift slope (k 1.3, §231)**: B1 fails, D2 moves 0.2–0.4 points. Not adopted. With the
  force matched (C1, rung 1, her own body and oar motion) IVV is still +3.5–4 points: D2's residual is in the hull and
  body dynamics, not the blade. Ladder stands at 21 / 23.
- **2026-11-09, the athletes' channels smoothed by GCV before differentiation (§232)**, a processing fix chosen before
  the run: [BR24] IVV 53.1 → 52.3 % (+3.2), [CR06] 53.9 % (+4.5). D2 still fails; 21 / 23. The excess push sits where
  the model's posture geometry carries the channels to the thighs and arms.
- **2026-11-10, user decision: "known limitation, draft data request, source the band and continue".**
  - **Known limitation (kept on record):** at the first band (±3 points) D2 fails for both athletes, +3.2 / +4.4.
    Cause traced (SOURCES §228–232): the own-body model's legs and arms slow the hull ~20–30 % harder at the catch
    approach than the athletes' accelerometer allows, though their seat and trunk channels are reproduced faithfully.
  - **Band sourced** (rule stated before the evaluation, SOURCES §233): D2's band is 0.75 × the between-rower relative SD
    of IVV in Leão et al. 2025 (23 single scullers) × the measured IVV, sex-matched: ±6.7 / ±7.5 points. D2b (SD/mean,
    the data author's own measure) added on the same rule. D4 compared on BioRow's force lever (the data author's
    definition). The other bands are unchanged.
  - **Result: 25 of 25 pass** (`data/local/validation/ladder_2026-11-10.log`). Narrow: [BR24]'s D2b (+1.73 against
    ±1.74) and D4's force centre (0.54, the band's edge). The ladder passes on a band set by the population's spread,
    not on the tighter first band; any narrowing of the band (a within-athlete variability source) re-opens D2.
  - Data requests drafted for approval (the data's author: other rates, per-stroke data; an on-water segment-kinematics
    group), not sent.
- **2026-11-13, the population re-sourced; 24 of 26** (SOURCES §237; `data/local/validation/ladder_2026-11-13.log`).
  RBN 2023/12's reference curves were read as numbers from its vector figure (and on the right axis: drive *time* —
  §234–236 had compared on drive length). Its handle velocity fits both test athletes' oar timing 2.5× closer than
  [K05]'s and, imposed on the population with its body timing, the flexible shaft reproduces the population's own
  force curve (10.2 points rms; rigid 23.2), so it is the default population from here. Rungs B2 and C2 added
  (comparative, no tuned band; both pass). Bands unchanged. **Two rungs now fail:**
  - **C1**, [CR06]'s rung-1 handle force: 18.1 % (band 15 %; 10.4 % before). With hands that follow hers the model gives
    12 % more power than she measured; the earlier pass leaned on [K05]'s slow early hands.
  - **D1** for [BR24]: speed +3.1 % (band ±3; +2.8 before).
  Both are force-level discrepancies of opposite sign in the two athletes (open loop: [CR06] +17 %, [BR24] −29 % of
  impulse), so no common change to the blade removes them; they stay failing. Improved: D4 centre 0.52 (0.54), D2b
  +0.86 / +1.32 points (+1.47 / +1.73), D2 +3.5 / +3.4.
- **2026-11-14, the bend carried through the catch; 24 of 26** (SOURCES §238;
  `data/local/validation/ladder_2026-11-14.log`). A bug fix, not a change of model: the dynamic shaft's bend was zeroed
  at every catch (`DynamicOarSimulator._catch`), unloading the handle of the oar's inertia for ~50 ms. B2 9.5 points
  (10.2); C1 18.1 % (still failing; peak 8.6° from hers, was 4.3°, band 10°); D1 [BR24] +3.1 % (still failing); D4
  centre 0.51, least mid-drive force 96 N; the rest within rounding. Bands unchanged. A sculling-specific population
  (RBN 2023/12 Fig. 2, `--pop-drive rbn2023-scull`) was built and not adopted (worse for [CR06], population force curve
  20.7 points). A no-slip bound on the measured motion (`open_loop_shaft.py --bound`) shows [BR24]'s first 10–20 % of
  the drive is beyond any blade law on the assumed shaft (bound 73 N, measured 127 N at 10 %): an inputs question,
  recorded as such, not a rung.
- **2026-11-17, two own-body input errors fixed; 25 of 26** (SOURCES §240; `data/local/validation/ladder_2026-11-17.log`).
  Not model changes: (a) [BR24]'s body channels carried a 6–7 Hz artefact his accelerometer rules out; they are now
  low-passed at the rowing-kinematics standard 6 Hz (chosen from the literature before the run); (b) his legs ran on
  the model's travel while his trunk ran on his own (STRUCTURAL_ISSUES S16). D1 [BR24] passes at +2.97 % (narrow);
  D2 [BR24] +1.3 points. C1 still fails (18.2 %). Bands unchanged. Also tested: the closed-loop shaft coupling agrees
  with an independent open-loop path to 1–3 N, so the flexible lag on the population is physics, and the population
  test is ill-conditioned (early force is set by a few points of early hand speed). **Proposed, awaiting the user:**
  B2 becomes a diagnostic rather than a pass/fail rung.
- **2026-11-18, C1 marked an expected failure** (user decision; SOURCES §241; `ladder_2026-11-18.log`): **26 criteria,
  0 fail, 1 expected fail.** `ladder.py` `XFAIL`: reported XFAIL while failing, XPASS if it passes (then re-examined);
  the band is unchanged. Reason: [CR06]'s handle force level is +12–17 % on her paper's own blade area, oar mass and
  lengths, opposite in sign to [BR24]'s −29 % (his blade assumed). **Resolving data:** her original 51.9 Hz recordings
  (digitising) and both athletes' oar specifications (blade type, shaft stiffness) — requested in the unsent reply to the
  data's author (DATA_REQUESTS #2). The entry is removed when they arrive and C1 is re-run.
- **2026-11-19, B2 stays pass/fail** (SOURCES §244). The user allowed B2 to become a diagnostic only if the science
  backed it. Tested: the force of the mean hands and the mean of the forces agree to 1–4 points against a 9-point
  difference between the shafts, so B2 is well-posed; the 2026-11-17 proposal is withdrawn. **Proposed, awaiting the
  user's sign-off:** B2's reference moved from RBN 2023/12 Fig. 1 (all boat types) to the data author's sculling
  averages at the boat's rate (like for like for a single scull). On that reference the flexible shaft fails B2
  (21.6 against rigid 13.0 points). Until signed off, B2 stays as written (passing, 9.5 against 23.2).
- **2026-11-19, B2s added as a follow-up item** (user: "keep both tests, mark one as something to follow up on later";
  SOURCES §249; `ladder_2026-11-19.log`). B2 (all-boat) unchanged and passing; **B2s** — the population on the
  scullers' hands against the sculling averages at rate 32, comparative (flexible must beat rigid) — fails (21.3
  against 12.4) and is listed as an expected failure to follow up, pending the oar-angle sensor's position.
  **27 criteria, 0 fail, 2 expected fail (C1, B2s).**
- **2026-11-19, the research default updated under the user's rule** (SOURCES §252; `ladder_2026-11-19.log`):
  physically motivated, sourced changes that do not fail validation go into the research default. The grip damping
  (ζ 0.14 out of the water, Dong et al. 2007) and the blade's extraction over BioRow's release slip (16.6°) are now
  default. **27 criteria, 0 fail, 2 expected fail** (C1, B2s). Bands unchanged.
- **2026-11-22, the expected failures' routes after the data author's answers** (SOURCES §258; no re-run, no band
  moved): **C1**: [CR06]'s 2006 recordings are lost and her oars unknown, so the data route is closed; it stays an
  expected failure, open until an independent check of the digitised curves or a third athlete. **B2s**: the
  double-counted-bend hypothesis is refuted (the angle sensor is 0.40 m inboard, which makes the real oar softer on a
  measured angle, not stiffer); the cause of the early-loading deficit is open. Still 27 criteria, 0 fail, 2 expected
  fail.
- **2026-11-23, the stronger athlete's oar corrected** (SOURCES §259–263; `ladder_2026-11-23.log`): his Smoothie2
  blade at 0.074 m² (Concept2's outline and photographs) and Concept2's 1.375 kg scull with the centre of mass his
  feathered recovery measures (0.665 m outboard) are the rung-2 research default. **27 criteria, 0 fail, 2 expected
  fail.** [BR24] D1 +1.9 % (was +2.97 %); C2 open loop 23.1 % against rigid 27.7 % (was 18.5 / 23.5: the smaller
  blade lowers his open-loop force further, consistent with his force channel reading high, §161). C1: passes at the
  photographed Big Blade area (11.6 %) but stays expected-fail (sources conflict, H40). B2s: the oar's mass
  distribution does not close it. Bands unchanged.
- **2026-11-23, the measured sculling recovery law adopted** (SOURCES §265; `ladder_2026-11-23_s265.log`): athletes and population on Kleshnev's sculling averages through the recovery. **27 criteria, 0 fail, 2 expected fail**; B2's force peak at 50 % sits on its band's edge (narrow). Bands unchanged.
- **2026-11-30, the stronger athlete's blade from Concept2** (SOURCES §279; `ladder_2026-11-30.log`): Concept2's own Smoothie2 area (0.0815 m², edge unknown) replaces the photograph estimate. **27 criteria, 0 fail, 2 expected fail**; [BR24] D1 +2.7 %, D2 +0.6 pt, C2 19.0 % (rigid 24.1). C1 at Concept2's Big Blade area (0.0779 m²) is 14.0 % (passes) but stays expected-fail until her blade type is known. Bands unchanged.
- **2026-11-30, C1 closed** (SOURCES §280; `ladder_2026-11-30_s280.log`): Concept2's Big Blade area for [CR06] (user's decision). **27 criteria, 0 fail, 1 expected fail (B2s).** C1 14.0 %; C2 [CR06] open loop 7.3 % (rigid 17.4). Bands unchanged.
- **2026-12-05, R1: rung 2 from the research profile** (SOURCES §283; `ladder_2026-12-05_r1.log`): the validated configuration moved into `PROFILES["research"].forward_crew`; `rung2_population.py --research` (the documented command from now on, with `--dt 0.003125` for A3) reproduces both inputs number for number (2416 / 4736 numbers, maximum difference 0). **27 criteria, 0 fail, 1 expected fail (B2s)**, every row identical. Bands unchanged.
- **2026-12-05, the stronger athlete's blade edge confirmed** (SOURCES §281; `ladder_2026-12-05_s281.log`): Smoothie2 Plain Edge (Kleshnev), Concept2's 0.0822 m² for the mean 0.0815. **27 criteria, 0 fail, 1 expected fail (B2s).** [BR24] D1 +2.8 % (band ±3 %), C2 18.7 % (rigid 23.8). Bands unchanged.
- **2026-12-06, the catch takeover moved to the blade's first touch** (SOURCES §286; `ladder_2026-12-06_s286.log`): rung 2 held the clock at its entry rate until the blade was buried, an imposed placement; on the straight-arm body that produced the "catch spike" of §254–285. The clock is now dynamic from the blade's first touch (`ForwardCrew.takeover = "entry"`, H03 revised; adopted under the user's rule: sourced, more physical, non-failing). `rung2_population.py --research` reproduces the what-if number for number (2416 / 4736 numbers, maximum difference 0). **27 criteria, 0 fail, 1 expected fail (B2s).** Against R1: D1 −1.0 / +2.6 % (−0.9 / +2.8), D2 +3.9 / +1.0 pt (+3.7 / +0.6), D2b +1.06 / +0.78 (+1.04 / +0.74), D3 −0.4 / −1.6 % (−0.3 / −1.2), D5 0.031 / 0.026 (0.030 / 0.027), D4 0.50, 450 N, 107 N (0.50, 452, 110); A3 0.04 % / 0.11 pt. `--takeover buried` reproduces R1. Bands unchanged.
- **2026-12-06, a second configuration passes: the body-generated drive** (SOURCES §286, H58; `ladder_2026-12-06_whatif_generated.log`; not the model under test, recorded as a what-if until the user decides R2): straight arms, the handle law generated by the model's own body with the sourced thoracic and scapular reach, no athlete kinematics, the oar and muscles as above (`rung2_population.py --research --catch-posture straight-arms --hand-terms thoracic scapular`). **27 criteria, 0 fail, 1 expected fail (B2s)** on its rung-2 rows: A3 0.02 % / 0.24 pt and 0.02 % / 0.14 pt; D1 −0.5 / +2.9 %; D2 +4.7 / +1.1 pt; D2b +0.79 / +0.94; D3 −0.9 / −4.5 %; D5 0.034 / 0.014; D4 centre 0.49, 479 N, least 162 N. Thin margins: [BR24]'s speed (+2.9 against ±3) and peak force (479 against 488). Rungs A1, B, C, E are the oar's and unchanged. Bands unchanged.
- **2026-12-06, R2 adopted: the body-generated stroke is the model under test** (user: "we accept the new R2 improvements"; SOURCES §287, H58, H59; `ladder_2026-12-06_r2.log`). Adopted with the scapular reach term smooth round the cycle (straight-line interpolation had left rate jumps of 4–9 deg/s at the catch, the finish and every digitised point: the one-sample 164 / 339 N impulse at the catch, now 8 / −56 N). Gate: `--research` reproduces the what-if and `--research --crew own-body` reproduces R1's files, number for number (maximum difference 0). D1 −0.5 / **+3.0 %** (+2.997), D2 +4.6 / +0.6 pt, D2b +0.78 / +0.91, D3 −0.9 / −4.2 %, D5 0.034 / 0.014, D4 0.48, 470 N, 162 N; A3 0.02 % / 0.04 pt and 0.06 % / **0.48 pt**. **27 criteria, 0 fail, 1 expected fail (B2s).** [BR24]'s speed and half-step IVV change are at their bands' edges; bands unchanged.
- **2026-12-06, what-if, not adopted: the trunk clock tapered** (SOURCES §287, H60; `ladder_2026-12-06_whatif_generated_tapered.log`). Lanczos' σ factors remove the 10–12 Hz ringing of the T6 course's corner at the catch (recovery hand force 49 / 63 → 32 / 49 N rms). D2 +3.9 / +0.2 pt, D4 459 N, D5 0.036 / 0.013, A3 0.10 / 0.33 pt, but **D1 [BR24] +3.03 %: 27 criteria, 1 fail, 1 expected fail**. Held as an option; the failing margin (1.4 mm/s) is smaller than the half-step change (0.06–0.08 %), and it is the user's call whether that blocks it.
- **2026-12-06, B2s under R2: unchanged, by construction** (SOURCES §287 part 9). B2s scores the population on imposed sculling hands (rung 1); R2 changed the athletes' rung 2 only, so it still reads 22.4 pt (rigid 12.5) and stays an expected failure. Beside the same sculling averages, rung 2's own force curves read 13.0 / 14.1 pt on the generated stroke (own-body 15.4 / 18.5; B2s's flexible run 26.5 and its rigid run 7.8 at the same six points): a diagnostic (`force_curve_vs_sculling.py`), no band. A like-for-like criterion on the model under test would need the population as a rung-2 crew and a band fixed beforehand: the user's decision.
- **2026-12-06, B2s's question on the model under test: a diagnostic, not yet a criterion** (SOURCES §287 part 10, H61; `population_rung2.py`). The population's own rower on the generated stroke through rung 2, read as B2s reads it: **9.7 pt** from the sculling averages on the flexible shaft against 41.7 rigid (15.1 against 40.3 with the muscles read from the scullers' own hand data; half step 9.4). B2s as defined (imposed hands): 22.4 against 12.5, unchanged. Its comparative rule is met on the model under test; redefining the criterion is the user's decision, and until then the count stays 27 / 0 / 1. Re-run with the oars on the hull (§288): 8.5 against 41.5; on the scullers' hand data 15.7 against 40.2.
- **2026-12-06, the hull carries its oars: adopted** (SOURCES §288, H63, under the adopt rule; `ladder_2026-12-06_s288.log`). Every stated boat mass is the boat without its oars, so 2.4 / 2.75 kg of the athletes' singles displaced no water (+1.0 % drag). Rung 2 at both steps, the four population runs, C1 and the scorecard regenerated under the changed profile: **27 criteria, 0 fail, 1 expected fail (B2s).** D1 −1.0 / +2.5 % (was −0.5 / +3.0), D2 +3.4 / −0.5 pt (+4.6 / +0.6), D2b +0.45 / +0.60, D3 −1.1 / −4.3 %, D5 0.035 / 0.014, D4 0.48, 465 N, 165 N, A3 0.06 % / 0.07 pt and 0.03 % / 0.10 pt (0.48), C1 13.6 %, B2 9.5 pt (rigid 22.7), B2s 23.5 pt (rigid 12.1), E1 10 of 10. Bands unchanged. The what-if on the athletes' hulls alone (`ladder_2026-12-06_whatif_oarsonhull.log`) read the same within 0.3 pt. Why it was looked for: [BR24]'s own thrust implies 10 % more drag per speed² than the model's hull, [CR06]'s agrees within 1 % (`thrust_balance.py`, H62); the oars are the one sourced piece of that, about a tenth of it.
- **2026-12-06, what-if: the trunk clock tapered now passes** (SOURCES §288 part 7, H60; `ladder_2026-12-06_s288_whatif_tapered.log`): 27 criteria, 0 fail, 1 expected fail; D1 −0.9 / +2.5 % (it failed at +3.03 % in §287), D2 +2.7 / −0.9 pt, D4 454 N, A3 0.04 % / 0.01 pt and 0.01 % / 0.03 pt. Not adopted: the user's decision.
- **2026-12-06, the trunk clock tapered: adopted; B2s redefined on the model under test; the stronger athlete's residual closed within uncertainty** (the user: "adopt the now passing. yes refine the xfail test to reflect the model"; SOURCES §290, H60, H61, H62; `ladder_2026-12-06_s290.log`). **27 criteria, 0 fail, 0 expected fail.** D1 −0.9 / +2.5 %, D2 +2.7 / −0.9 pt, D2b +0.43 / +0.60, D3 −1.3 / −4.4 %, D5 0.036 / 0.013, D4 0.48 / 454 N / 169 N, A3 0.05 % / 0.00 pt and 0.01 % / 0.03 pt, B2 9.5 pt (rigid 22.4), **B2s 17.4 pt (rigid 43.9)**, C1 13.6 % / 4.4°, E1 10 of 10. The adopted profile reproduces the what-if to 0.004 % in speed (the profile's clock now also reaches the population's rower). Bands unchanged; the criterion's rule (flexible < rigid) unchanged, its model changed by the user's decision.
- **2026-12-06, the own-body cross-check under the changed profile: one failure** (SOURCES §288 part 8; `ladder_2026-12-06_s288_ownbody.log`): D1 −1.4 / +2.1 %, D2 +2.8 / −0.7 pt, D3 −0.4 / −1.7 %, D4 0.50 and 447 N, but **A3 [BR24] half-step IVV change 0.87 pt (band 0.5; 0.11 in §286)**, in the recovery's peak hull speed. The cross-check is not the model under test; open, not investigated.
- **2026-12-07, rung 2's recovery handed over at the release, located inside its step** (SOURCES §291, STRUCTURAL_ISSUES S20; `ladder_2026-12-07_s291.log`, `ladder_2026-12-07_s291_ownbody.log`). The clock ran one step free after the release before the recovery took over; fixed and the release interpolated within its step. **27 criteria, 0 fail, 0 expected fail on both the model under test and the own-body cross-check** (the cross-check's A3 [BR24] IVV 0.87 → 0.01 pt). D1 −0.9 / +2.4 %, A3 0.03 % / 0.05 pt and 0.05 % / 0.16 pt. Bands unchanged.
- **2026-12-07, the adopted state recorded** (rule 5; user: "now we have 0 x fails make sure if something changes it gets noted correctly"). Both §291 ladders re-run from their inputs with `--record-baseline`: identical to their logs, 27 / 0 / 0. A what-if dropping five criteria was reported as STATE CHANGED, as intended.
- **2026-12-07, the muscle check on the ladder's own stroke** (SOURCES §292; not a ladder criterion, no band). `muscle_capacity.py --ladder` reads the rung-2 stroke the ladder validates; hip strength on §268's anatomical angle with the passive hip. [CR06] feasible in every group (peak 0.95); [BR24]'s hip up to 1.33× his group's mean strength for 19 % of the drive. Rests on strength data past their tested angles (DATA_REQUESTS #13).
- **2026-12-08, still air charged: a what-if, not adopted** (SOURCES §298; `ladder_2026-12-08_whatif_stillair.log`). `rung2_population.py --still-air` (`PhysicsProfile.still_air`, off in every profile) charges the still-air load with the oars' share on the centreline. **27 criteria, 2 fail, 0 expected fail**; STATE CHANGED: D1 [CR06] 4.155 → 3.957 m/s (−0.9 → −5.6 %, band ±3 %) and D5 [CR06] 0.036 → 0.054 (band 0.05). [BR24]'s D1 +2.4 → −2.6 %. The standing inputs (population runs, C1, the scorecard) were not regenerated. Baseline not re-recorded; `ladder.json` restored to the adopted state. A first run with the oars' air lump one-sided yawed the hull (7 fails), an artefact (MODELLING_ASSUMPTIONS A6).
- **2026-12-09, still air charged with the oars in strips: a what-if, not adopted** (SOURCES §301–302; `ladder_2026-12-09_whatif_stillair_oarair.log`). `rung2_population.py --still-air --oar-air`: each oar's own air load (`PhysicsProfile.oar_air`, off in every profile; the lump's oar share removed). **27 criteria, 2 fail, 0 expected fail**: D1 [CR06] 3.972 m/s (−5.2 %, against §298's −5.6 %), D5 [CR06] 0.054; [BR24] D1 −2.1 %. Standing inputs not regenerated; baseline not re-recorded; `ladder.json` restored. Without still air the switch charges only the excess, zero in a calm, so it leaves the calm ladder unchanged (unit-tested, and confirmed by a rung-2 run identical to §291's to the last digit, §303).
