# Open items: literature review, tests and answers (2026-11-23, SOURCES §260–263)

The user, 2026-11-23 (/goal): address the open items with a literature review, then implement and validate solutions;
send the Concept2 request; explain the failures to reproduce papers; say how far the model is from right; and progress
from kinematics to dynamics following the biomechanics literature. Each section: the question, what the literature
says, what was run, and the decision. Hypotheses go to docs/HYPOTHESIS_REGISTER.md (H41–H45).

## 1. "Reproducing a paper should not fail if we copy its method"

Two different things have been called "reproducing" in this project:

* **Replication**: run the paper's *own model and method* and recover the numbers it prints. Here a failure means a
  copying error, and every one found was fixed. Replications that pass: [CR06]'s finish turn-round from her data
  (0.999 s against 1.025 s), the trunk rungs 3–5 rebuilt and reproduced to 0.03°, Michell against Lazauskas's Wigley
  curve, [L14]'s shaft stiffness against Breitschädel & Løset (0.3 %), Pitto's elbow law (1.3° rms), the [K05] travels.
* **Validation**: run *our* model and compare it with the paper's *measurements*. A difference here is the model
  being wrong or its inputs differing from the experiment's, not a copying error, and it is how missing physics is
  found. Every listed "failure to reproduce" is of this kind: [H10]'s parallel force at entry and release, [GTW21]'s
  lagging tangential load, [G19]'s entrained water and Holt's singles are measurements our quasi-steady blade or
  inputs do not produce; C1 and B2s are our model against measured force curves.

So the reading "we must be copying their methods wrong" does not apply: none of the open items is a replication. They
are places where the model's physics or inputs differ from the experiment's. Two were traced this round to *inputs*
rather than physics (blade area, oar mass distribution; §2, §5).

## 2. Do we need [H10]'s entry/release parallel force, [GTW21]'s unsteady tangential lag, [G19]'s entrained water?

**Literature.** On an impulsively started plate, potential-flow added mass supplies part of the force at once and the
rest builds as the wake and the leading-edge vortex form (Wagner; for a sharp-edged plate such as an oar blade a
leading-edge vortex forms from the start). Post-stall plates rise faster than attached ones. [G19] measured the
entrained water growing with time; [GTW21] measured the tangential load lagging the sliding; [H10] measured on water
that the parallel force costs ~15 % of blade losses, mostly at entry and release.

**Size of each, in this model.**

| effect | what it changes | measured size in our closed loop | direction for the open failures |
|---|---|---|---|
| [H10] parallel force at entry/release | blade losses at shallow immersion | at [H10]'s on-water level: −2.7 % / −0.3 % speed (§200) | none on C1 or B2s (drive-phase force level and shape) |
| [GTW21] tangential lag | phase of the tangential load | the tangential load is ~2–3 % of the normal on a stalled blade (§199) | a lag *delays* force: it would deepen B2s |
| [G19] entrainment growth | added mass rising after entry | κ ≤ 0.1 × Patton already bounded by two measurements (§173, §228); growth rates known at model scale only | adds force after entry, but every tested κ failed to close B2s (§245) |

**Decision: not now.** None of the three can be built without a full-scale coefficient we do not have, each is
smaller than the gaps it might touch, and the one with a direction on B2s points the wrong way. Recorded as H41.

## 3. How far is the model from right?

| quantity | model against measurement | the spread between rowers | verdict |
|---|---|---|---|
| boat speed at measured power | within ±3 % on both athletes (D1); population within 1 % | — | inside |
| speed swing (IVV) | +0.9 to +3.5 points | band ±6.7 / ±7.5 (0.75 of Leão 2025's between-rower spread) | inside |
| oar timing (rung 2) | 0.02–0.04 of drive progress rms | — | good |
| handle-force curve, all-boat population (B2) | 10.2 points rms | individual curves differ by 10–15 points | inside |
| handle-force curve, sculling like for like (B2s) | 21.3 points rms (rigid oar 12.4) | as above | **outside**: the flexible shaft loads too slowly early |
| [CR06]'s force level (C1) | 18.2 % rms at her paper's blade; **11.6 % at the photographed Big Blade** (§261) | band 15 % | depends on one input (§8) |
| energy and momentum books, round trips | close to < 0.1 % | — | the code does what it says |

**Nothing points to a fundamental error.** The books close, independent code paths agree to 1–3 N, and every
integrated quantity sits inside the between-rower spread. The two real gaps are the early-drive force time course
on a flexible shaft (B2s) and the body's sequencing (the kinematic body loads 0.1–0.3 s early, §255). Both are the
kind of local structure a validation programme expects to find.

## 4. Will the corrected blade areas fix tier 2's open issues?

No for the shape issues, yes for some level issues. Area scales every force component equally, so it cannot fix tier
2's catch overload (from its small-angle lift) or its tangential sign. Those are why tier 2 was superseded by the
cross-flow normal law (31 Oct). Area does move the *level*: on [CR06]'s measured motion the photographed area brings
speed, power and the force curve all closer (§8). On [BR24] the smaller blade brings his speed from +2.9 % to +1.9 %.

## 5. The oar's weight moment from the feathered recovery

Yes, it gives the oar's centre of mass. Feathered, the force sensor reads the vertical plane, so mid-recovery the
hands hold the oar's weight about the pin (§260, `research/biorow/recovery_oar_moment.py`):
`F_h l_h = m g x_cg cos ψ + I_v ψ''`. [BR24]: static moment **m x_cg = 0.92 kg m** (the two oars 0.88 / 0.96).
With Concept2's 1.375 kg (their Ultralight/Skinny scull), **x_cg = 0.67 m outboard** of the pin (1.54 m from the
handle end) against the uniform rod's 0.57 m. The inertia about the pin becomes ~1.56 kg m² against the model's 1.22.
The `Oar` docstring's claim that the rod is an upper bound is contradicted. `Oar.centre_of_mass` is now an optional
measured input (default unchanged), and the matched-torque cache key now carries blade area and centre of mass (both
were missing; STRUCTURAL_ISSUES S1).

## 6. τ(θ) "failing"

That ledger row is the **old research profile's prescribed torque shape**. Its middle matches Holt's and Kleshnev's
peaks, and its ends are contradicted by Holt's measured slips. In the validated configuration it is gone: the handle
force is an output of the hands (rung 1) or of the muscles (rung 2). It still matters wherever the project runs
`PROFILES["research"]` (the route optimiser, the trainer's research mode). The fix is not to tune its ends but
to move the rung-2 crew into the profile (R1; adopted 2026-12-05, first stage, SOURCES §283). Until then the cr06-fitted shape option halves
the end error.

## 7. A measured oar deceleration law

Yes, partly. Kleshnev's sculling averages give the handle speed through the whole recovery at rates 32, 36 and 40,
including the deceleration into the catch. It was built as `--pop-recovery sculling` (§242), where it fitted [BR24]'s
recovery better and [CR06]'s worse with no material effect, and was kept as an option. Under the adopt rule it is a
sourced, physically real change, so it was run through the ladder: 27 / 0 / 2 with small gains, and it is **now the research default** (§265). The finish's deceleration (the
turn-round) was reproduced from [CR06]'s own data (the ledger's finish row). No open source gives the oar's angular deceleration
directly; the handle-speed curve is the measured form of it.

## 8. The expected failures

**C1 ([CR06]'s force level).** Her paper states 0.0903 m²; Concept2's photographs put the Big Blade, the scull blade
of her era, at 0.068–0.074 m². At 0.071 m² her rung-1 handle force passes (11.6 % against 18.2 %; peak 4.5° from
hers), her imposed-motion speed falls from 4.365 to 4.201 m/s (measured 4.191) and her power from 294 to 273 W
(measured 261). Three quantities move toward her measurements together. But two sources conflict, and choosing the
one that passes would be a fit. **Not adopted:** C1 stays an expected failure with this as its leading explanation,
decided by Concept2's figures (asked, §259) or her blade's type.

**B2s (the early loading).** Literature and data together close three candidates this round: the angle sensor's
position (refuted, §258), the shaft spec (confirmed as modelled), and the oar's mass distribution (Concept2's mass
with the measured centre of mass: 22.3 points rms against 22.4, §261). What is left: the blade's early-drive
loading itself on a scull path, which the published tank data ([GTW21], [RLBQV19]) measure only on sweep motions.
B2s stays an expected failure; a measured scull-path blade load (asked of Barré & Kobus earlier) or the Sensors 2023
authors' data would test it.

**The stronger athlete's oar, adopted.** Smoothie2 0.074 m², 1.375 kg, centre of mass 0.665 m: the ladder passes
27 / 0 / 2, his speed from +2.97 % to +1.9 % (§263). Now the rung-2 research default.

## 9. The antagonists

**Literature.** Static optimisation is known to underestimate antagonist activity (e.g. at the shoulder, Kian et
al. 2019). The remedy in the field is EMG-driven or EMG-assisted modelling (Lloyd & Besier 2003; Sartori et al.
2012, CEINMS), in which measured EMG fixes each muscle's timing and a calibration fixes its level against the joint
moments from inverse dynamics. In rowing, normalising EMG to isometric maximal contractions has repeatedly **failed**
(rowers exceed their isolated MVCs during rowing; Journal of Sports Science and Medicine 2005; an ergometer–on-water
comparison), which is why on-water EMG is published peak-normalised. So an absolute antagonist level cannot come
from rowing EMG; it has to come from a calibration.

**What the flaw in our model was.** H37 gave every peak-normalised module the same amplitude, which assumes every
muscle peaks at the same fraction of its strength. The literature's approach replaces that with a per-group gain
fitted to the joint moments.

**Built** (`research/crew/rung2_modules.py --calibrate`, `rung2_trunk_modules.py`; §261–262). The calibration
gives the hip a fair fit (r² 0.5–0.6), with the trunk flexors at ~0.75–0.9 of their strength at peak. But the knee
and elbow fits fail (r² < 0.1), and the trunk extensors need 1.24× their maximal strength. **The calibration
target, the kinematic body's inverse dynamics, is itself wrong in timing** (the body loads 0.1–0.3 s early, §255). An
EMG-timed muscle cannot reproduce a demand the real body never makes. The calibration is circular until the body's
kinematics come out of its muscles (§10) or the target is measured kinematics.

**Measured kinematics, tried (§264).** On each athlete's own measured trunk motion the trunk extensors still need
1.29–1.32× their maximal strength, at excitation delays of 0, 75 and 150 ms alike. So the antagonists are physical
(the flexors take 0.7–0.95 of their strength late in the drive, as the EMG says), but **the extensors' strength at
the catch angles is the binding flaw**: blocker B1, where Anderson's data stop at ~75° of hip flexion and the
placeholder holds the strength flat. Other studies find hip-extension torque still rising to 90–100°, worth ~10–15 %,
about half the gap. A rowing-posture strength curve is requested (DATA_REQUESTS §13).

## 10. From kinematics to dynamics

**How the field does it** (gait, cycling, upper limb):

1. *Inverse pipeline.* Inverse kinematics, then inverse dynamics, then static optimisation or EMG-assisted muscle
   forces (OpenSim's standard workflow).
2. *Computed muscle control* (Thelen & Anderson 2006). A forward simulation whose excitations are recomputed each
   step to track the measured kinematics (feedforward plus PD feedback), with the activation dynamics and delays
   explicit. The kinematics are still prescribed, as a target.
3. *Tracking optimal control by direct collocation* (Ackermann & van den Bogert; Lin & Pandy; OpenSim Moco, Dembia
   et al. 2020). The whole stroke is solved at once with tracking terms in the cost; cycling has open models and code
   for 16 riders (Sci. Rep. 2023).
4. *Predictive simulation.* Drop the tracking terms and optimise a physiological objective. The kinematics become
   an output.

**In rowing**, Hase et al. 2002 (Biomechanics of Rowing II) built a control model for simulation (PD control, a
simple neural model, inverse dynamics as feedback, optimised control parameters), and Hase et al. 2004 ran the
inverse pipeline on ergometer rowing. A rowing optimisation-simulation exists as well. No open on-water predictive
musculoskeletal rowing model was found.

**The path here** follows steps 2 → 4 segment by segment, with the existing layers:

* the trunk first, as computed muscle control: its feedforward from the trunk extensor and flexor modules, its
  feedback the layers already built (`rung2_trunk_modules.py`, §262). **Done, and it fails its gate for a reason the
  literature predicts:** CMC tracks a *target*, and our target is the kinematic trunk clock, which its EMG-timed
  muscles cannot produce (wander 27° at no delay, 64° at 100 ms; calibrated levels above maximal strength). The
  structure works; the target must change. **Followed up:** on the athletes' *measured* trunk motion the muscles
  still need ~1.3× their strength at any delay (§264), and with the trunk's full measured feedback layers the
  muscle-driven trunk's wander halves to 37° / 31° but stays outside the 5° gate (§266; the reference feedforward
  itself reaches only 11° / 9° at 100 ms). **Not achieved:** a muscle-driven trunk inside its gate. The critical path
  is B1 (hip-extensor strength at catch angles); collocation or predictive simulation needs it too;
* then the legs (knee extensors, the seat as a state) and the arms (the elbow held by the triceps' stiffness, drawn
  by the pullers), each with the same structure;
* then reduce the tracking gains toward zero: the segments' timing becomes an output, which is the gate of step 4
  (sequencing emerges);
* then the predictive version (collocation over one stroke) when every segment is a state.

## Status of each item at the end of this round (2026-11-23)

| item | state | what would close it |
|---|---|---|
| Concept2 request with the updated blade numbers | **done** (sent 2026-11-23) | their reply |
| "Failing to reproduce papers" | **answered**: none is a failed replication; validation gaps only | — |
| [H10] / [GTW21] / [G19] effects | **answered**: not needed now (H41), sizes and directions given | a full-scale coefficient |
| How far off the model is | **answered**: inside the between-rower spread on every integrated quantity; two local gaps | — |
| Blade areas and tier 2 | **answered**: area cannot fix tier 2's shape or sign; it fixed [BR24]'s level (adopted) | — |
| Oar weight moment from the recovery | **done and adopted**: centre of mass 0.67 m, inertia +28 % | a third athlete's oar |
| τ(θ) | **answered**: superseded in the validated configuration; fixed by R1 (adopted 2026-12-05, §283) | R1 |
| Measured oar deceleration (recovery) law | **done and adopted**: Kleshnev's sculling averages (§265) | — |
| C1 expected failure | **not closed**: passes at the photographed Big Blade area (11.6 %), not adopted while two sources conflict | Concept2's figures (asked), or her blade type from Kleshnev (follow-up drafted) |
| B2s expected failure | **not closed**: sensor position, shaft spec and oar mass ruled out; literature agrees flexible shafts ramp slower | a measured early-drive force on a flexible scull: Laschowski's on-water shaft trials (request to his supervisor drafted, #19) |
| Antagonists | **reviewed and built** (EMG-assisted calibration); physical, with flexors at 0.7–0.95 of strength late in the drive; **the model's flaw located**: the extensors' strength at catch angles (B1) | a rowing-posture hip/lumbar extension strength curve to 120° |
| Kinematics → dynamics | **done for the trunk (§274)**: inverse pipeline, computed muscle control, then the optimisation step: solved excitations pass the 5° gate (0.6–4.9°) and match the on-water EMG timing | legs and arms the same way, then the coupled stroke |

## Update (2026-11-23, later; SOURCES §268–269)

* **Hip data, from the literature (the user's request):** open motion capture of 11 rowers (Telfer et al. 2023, MIT
  data) gives the anatomical hip (41° at the finish, 121° at the catch). Read on it, with Silder et al.'s passive hip
  tissue, the trunk's muscles need 0.91–0.99 of their strength on the athletes' measured motion (was 1.3): **feasible**.
  The muscle-driven trunk improves to 22–32° wander; the 5° gate still fails (the next literature step: tracking or
  predictive optimisation).
* **An empirical early-loading correction (the user's question):** the data are enough to *test* one, and the test
  says a single effective-stiffness factor does **not** generalise: the all-boat population wants ≤×1.5 (above it the
  force peak leaves its band), the athletes ×1.5–2, the sculling population ≥×3. Not adopted; the Nolte request (sent)
  is the data that would decide it.

* **Timing as an output (§270):** optimising the trunk modules' timing on measured motion wants the extensors 100–150 ms *earlier* than the EMG and the flexors as much later; even so the forward gate fails (30–44°). The remaining error is now localised to the model's inverse dynamics of the trunk (what makes its hip moment peak so early), not to the muscles, their strength or the angle definition.

* **The hip moment decomposed; flexion-relaxation (§271):** the early peak is gravity and trunk inertia at the catch with the spine deeply flexed. Adding the in-vivo passive lumbar moment (Dolan et al. 1994) lets the *measured* EMG timing fit (r² up to 0.86, best at a physiological 75 ms delay; extensors 0.70–0.86 of strength): the antagonists and extensors are now consistent with their EMG. The forward trunk reaches 18–34°; the exact inverse-dynamics feedforward itself only reaches 9–11° in this test, so the 5° gate is not attainable in this configuration and needs a fair reference.

* **The fair gate (§272):** with the clock on its reference force, the exact feedforward holds the trunk at 0.00°, so the test is fair; the muscle feedforward wanders 22° with instant feedback and 34–56° at 100 ms. The gate fails on the muscle model's ~20 % unexplained moment variance; passing needs more muscle structure (the hamstrings as a module, hip flexors, knee coupling) or predictive optimisation.

* **Hamstrings as their own group (§273):** r² 0.81–0.85, fair-gate wander 18° (instant feedback), 38–48° at 100 ms: a few degrees per added group. The gate needs the moment within a few per cent; the optimisation step (collocation) is the literature's route, and its muscle model is now sourced end to end (EMG timing, strength on the anatomical angle, passive hip and spine).

* **The optimisation step (§274): the trunk gate passes.** Excitations solved over the stroke (timing an output) with the sourced muscle model reproduce the hip moment (r² 0.995–0.999) and hold the trunk to **0.6–2.1° (instant feedback) and 1.5–4.9° (100 ms)** on the fair gate, under 5° for both athletes, at activations ≤ 0.97. The solved extensor timing matches the on-water EMG (centroid 35–38 % vs 38–39 %, best correlation at +69–97 ms, the excitation-to-force delay) without being fitted to it. **Kinematics to dynamics is complete for the trunk**; legs and arms next.

* **Legs and arms (§275):** the same optimisation reproduces the knee and elbow moments (r² 0.87–0.99) but its timing contradicts the EMG: the elbow flexors 185–236 ms early (§254's arm sequencing), the knee extensors early too. On the limbs the error is today's prescribed kinematics, not the method; their motion has to be fixed first (straight arms to mid-drive with a compliant girdle, B3; a sourced leg time course), then the same step.

* **Straight arms (§276):** on the straight-arm body with the girdle-compliance placeholder, the single sculler's arm muscles land on their EMG timing (triceps at zero lag, flexors within 6 points) and the knee extensors' centroids match the vasti; the catch spike (missing girdle compliance, B3) and the stronger athlete's late arm remain. Next: a sourced girdle compliance, then §274's optimisation on that body.

* **The arm-chain stretch (§277):** no sourced shoulder-girdle stiffness exists, and the glenohumeral joint barely separates under traction; but the open data show the upper back extending ~9° from catch to mid-drive, ~45–53 mm of shoulder travel, about 40 % of the stretch, which a rigid trunk cannot produce. A two-segment trunk would carry that part from data.

* **The thoracic share tested (§278):** the sourced 0.049 m alone does not bring the arms onto their EMG (flexors 27–35 % vs 50 %); the unsourced scapular remainder is what did in §276. The limbs stay blocked on B3 (a scapular source).

* **The scapular source found (§281–282):** Price 2016 measures the acromions' travel through the drive (held forward to mid-drive, released late; 0.051 m on ANSUR II breadth). As a reach term with the thoracic share (together 81 % of the fitted 0.124 m), the elbow flexors' solved centroid lands on their EMG (50 / 52 % against 50 %; 27 / 35 % with the thoracic share alone). Their peak sits at the finish rather than at 56 %, the triceps stay late and the straight-arm catch spike grows, which points at the girdle's stiffness, still unsourced (B3 narrowed). The stronger athlete's blade is confirmed Plain Edge (0.0822 m²); the ladder still reads 27 / 0 / 1.

* **R2 adopted, and what it leaves open (§286–287):** the catch spike was an imposed placement on a rigid oar, not the body; the stroke generated by the model's own body passes the ladder with no athlete kinematics and is the research forward crew since 2026-12-06 (the own-body configuration is the cross-check). Its catch impulse was straight-line interpolation of the scapular data (fixed). Open: [BR24] runs about 3 % fast in both configurations (+2.6 % own-body, +2.997 % generated, at 1.6–4.2 % less than his measured power), so the generated stroke sits on the edge of his speed band and a sound refinement (the trunk clock's taper, H60) fails by 0.03 %. His +3 % is now the binding item.
* **[BR24]'s +3 % is the hull's side (§288):** his own thrust implies 10 % more drag per speed² than the model's hull; the blade is not the cause (the model's is 3 % less efficient than his) and [CR06]'s thrust agrees with the hull within 1 %. The oars' mass, which no stated boat mass includes, is now on every research hull (+1.0 % drag; ladder 27 / 0 / 1, [BR24] +2.5 %). Open: the other 9 points of his drag (water temperature, still air, wind, the hull itself; his conditions are a question held for the data's author); whether the hull's calibrated wave term stands in for still-air drag; the own-body cross-check's half-step IVV (0.87 pt). The trunk taper now passes: the user's decision.
* **…and it is his recording's, not the model's (§289):** every drag term has the same share of both athletes' drag (viscous 84 / 83 %, wave 13 / 14 %, still air 15 / 14 %), so any model-wide fix that closed him would put [CR06] at about −6 % (fails). Ordinary conditions close it alone (0.24 m/s current on GNSS, 1.4 m/s head wind, a 12 % larger hull; cold water gives 4–6 points). Next: the conditions question to the data's author, on the user's approval.
* **Closed 2026-12-06 (§290, the user's decisions):** the trunk clock's taper adopted; B2s redefined on the model under test (17.4 vs 43.9, passes; the ladder has no expected failures); [BR24]'s residual stated within his recording's plausible uncertainty (−11.1 / +14.6 % on k against +10.5 %; the conditions question withdrawn). Still open: the own-body cross-check's A3 (0.87 pt), the still-air audit, the muscle check on the ladder's own stroke.
* **2026-12-07 (§291):** the own-body cross-check's A3 failure was a one-step lag in rung 2's recovery handover (S20); fixed and located within the step, both ladders 27 / 0 / 0. The still-air audit cannot be closed from accessible sources: it needs a single's absolute steady towing resistance (Day et al. 2011, Proc. IMechE Part M; DATA_REQUESTS #21), which also decides H64 (an unsteady +3 % of unknown basis). Still open: the muscle check on the ladder's own stroke.
* **2026-12-07 (§292):** the muscle check runs on the ladder's own stroke (`muscle_capacity.py --ladder`) and reads hip strength on §268's anatomical angle (one function with the trunk modules). [CR06] feasible in every group (hip 0.95); [BR24]'s hip needs up to 1.33× his group's mean strength for 19 % of the drive (no measurement of his strength; not fitted). The earlier "inf" and 2.06 were cosine fits past their tested angles and the lumped angle. Binding: strength at catch angles (DATA_REQUESTS #13).
* **2026-12-07 (§293):** stage 3's timing gate on the ladder's own stroke: the shoulder extensors pass (deltoid EMG 77 / 83 ms ahead); the trunk extensors' shape matches but ~100 ms late (175 / 198 ms); the knee loads at the catch (early, no lag fits); the elbow follows the prescribed draw (stage B's job). Stage B needs a sourced shoulder-extension strength as well as the elbow's (§285's design omitted the shoulder's torque). Elbow passive moment: central range sourced and negligible (Kodek & Munih 2003); the end range needs Engin & Chen 1987 or DTIC ADA182574 (retry). **Closed (§294):** Chen 1986's open dissertation, Table 5.3, gives it (ten men, 0–20° past extension). **For a decision:** the trunk modules credit the lumbar passive moment at the hip (§271), though the hip and lumbar joint carry the trunk-thigh moment in series. **2026-12-07 (§295):** measured for the decision: lumped vs series is ~0.1 of hip activation (no verdict changes) but carries the trunk timing (175 / 198 ms lead without the credit, 69–97 ms with it); the module mixes erector-spinae timing with hip strength; options A keep, B two joints in series (needs lumbar strength and L5/S1 offset), C drop the credit. Held for the user. **2026-12-07, the user:** "the physics should be maintained to be self consistent"; asked serial or hybrid. Answered in docs/model/04_muscles.md §4.8.1: serial skeleton with a loaded pelvis (seat force), mostly serial muscles with hybrid paths (psoas, latissimus dorsi, thoracolumbar fascia; hamstrings and rectus femoris across hip and knee); self-consistent form = a pelvis segment with muscles assigned to the joints they cross. Needs a lumbar extension strength and the L5/S1 offset (DATA_REQUESTS #13).
* **2026-12-08 (§297):** the missing inputs from open copies. Day et al. 2011's tank (Proc. IMechE M, no rower) matches the research hull's water drag within 3 % at 3.3–4.0 m/s, so still air is genuinely missing (about 4–5 % of speed; adopting it is the user's decision), and H64 is closed as contained (the +3 % is against steady towing at the mean speed, mostly the fluctuation's ⟨v²⟩ term). The shoulder (Bober 2002), the knee-flexed hip past 75° (Bober), the lumbar joint (Graves 1990) and L5/S1 (Dumas 2007) are in the muscle check. On the ladder's stroke the upper body reads 1.15–2.19 × untrained population means (shoulder 2.19 / 1.76, lumbar in series 1.74 / 1.54, hip with Bober's fall-off 1.15 / 1.61); the legs 0.16 / 0.26. Rowers' own strength norms decide it; nothing is fitted.
* **2026-12-08 (§298):** still air on the ladder (a what-if, `PhysicsProfile.still_air`, off everywhere): 27 / 2 / 0, [CR06]'s D1 −5.6 % and D5 0.054 fail, [BR24]'s D1 +2.4 → −2.6 %. Charged one-sided, the oars' air lump yawed the hull; still air is now symmetric, the headwind excess still one-sided (A6). Rowers' norms: trunk extension 1.40 × controls (McGregor, Hill et al., abstract; Parkin 2001 found none), which would bring the lumbar readings to about 1.24 / 1.10; no rower shoulder norms exist. Its knee comparison was withdrawn the same day (§299, H65 refuted): Buckeridge's knee fails §225's geometric bound, Halliday is the [HKY02] group, and [HKY02] is a fixed ergometer: on a fixed stretcher (`--frame ergometer`) the ladder stroke gives its catch extensor and peak-force flexor at 1.4–2.7 × its lighter men, while on the water the catch force is 0.17–0.22 of the fixed stretcher's and the knee works far less. Nothing left open at the knee.
