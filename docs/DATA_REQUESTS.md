# Data requests: data the model needs from other people

**How this file is organised.** The table below gives each request's current state. *Why these requests* says what
data would move the model now. Each request then has its own numbered section, numbered in the order it was added
(1–21), with its draft and record. After them come the replies received and the contact addresses. Follow-ups for
Gmail threads are drafted by the `outreach-followups` task after 14 days and are never sent without the user's
approval. Addresses come only from the paper or an official page (see *Addresses*).

## Status at a glance (2026-12-08)

**Waiting on a reply**

| § | who | asked for | sent | reply | next |
|---|---|---|---|---|---|
| 13.3 | E. J. Perreault (Northwestern; the address printed in Hu, Murray & Perreault 2011) | shoulder or endpoint stiffness at 400–500 N pulling forces, or the scapulothoracic contribution | **2026-12-06** (the user's approval) | waiting | follow-up after 2026-12-20, at most one |
| 19 | Dr Volker Nolte (Western University; vnolte@uwo.ca from Western's athletics page, now emeritus) | the on-water force/acceleration time series from Laschowski's thesis trials with soft and medium scull shafts (tests B2s, the early-loading gap) | **sent 2026-11-23** (user's instruction) | **answered 2026-11-23**: retired, no data; copied Brock Laschowski (the thesis author) | reply to Laschowski **sent 2026-11-24** on the user's approval; await his reply |
| 12 | Barré & Kobus | their 2010 paper (paywalled) | **2026-11-05** (Gmail, to Barré) | waiting | draft below; the closest prior work for the blade-law paper (review §4a) |
| 11e | Vieira & Giacomozzi | centre of pressure through the drive | 2026-10-24 | **Vieira declined 2026-10-26**: the raw insole data were collected by Giacomozzi, out of touch for ten years | reply asking him for her current address **sent 2026-10-26**; no verified address for her found; figures digitised meanwhile |
| 20 | four public data providers (the lake pages) | Lake Sammamish fog data | 2026-12-03 (the user's approval) | see §20 | the lake workstream |

**Answered or closed**

| § | who | asked for | sent | reply | next |
|---|---|---|---|---|---|
| 2 | Kleshnev (BioRow) | seat and trunk time series | 2026-09-19 | **data received 2026-09-25** ([BR24]) | follow-up (7 questions, new-address note) **sent 2026-10-25**; **answered 2026-10-28** (SOURCES §233: SD/mean fluctuation, trunk channel confirmed, handle force at 0.06 m from the top, two newsletters); reply **drafted 2026-11-10, revised after reading his newsletters (SOURCES §234), with background and an open invitation to advise or collaborate; **sent by the user 2026-11-10**: asks for the 2023/12 reference curves as numbers, other rates, per-point velocity SDs; **answered 2026-11-12**: sculling averages as numbers (rates 32/36/40; SOURCES §239); asked which athlete the other two requests meant. **Reply SENT 2026-11-19 (user's approval); ANSWERED 2026-11-22 (SOURCES §258): Concept2 Smoothie blades on Skinny medium shafts (unmeasured); angle sensor clamped ~0.40 m inboard (refutes H33); channels synchronised; pre-catch / post-finish force not horizontal (sensor turns with the feathering); [CR06]'s 2006 recordings lost; cite Kleshnev (2020); requests 2–3 unanswered**; **follow-up SENT 2026-11-30** (user's approval; updated with Concept2's areas): Smoothie2 edge type, and [CR06]'s 2006 blade type (confirms the Big Blade assumption, §280): correction (a), the M1x file identified, questions (b) (now including blade type and area), requests 2–3 repeated, and **new: the original 51.9 Hz recordings of the women's single sculler in Cabrera, Ruina & Kleshnev (2006) and those oars' shaft and blade type** — the data that resolves the ladder's expected failure C1 and [CR06]'s speed-swing excess (SOURCES §241). Earlier notes: (a) the sent email states the force comparison on drive *length*; his Fig. 1 is against drive *time* (SOURCES §237) — a one-line correction; (b) questions SOURCES §238 raises about the M1x file: which oars (make, shaft stiffness, mass), where the horizontal oar angle is sensed, and how the channels are filtered and aligned (his handle force at 10 % of the drive exceeds what a non-slipping blade on a medium shaft could carry on the measured angle and boat speed). **2026-12-03, answered:** the M1x blades were Smoothie2 **Plain Edge** (no Vortex): [BR24] 0.0822 m² (SOURCES §281); the 2006 sculler's blade type cannot be recalled, so [CR06] stays on the Big Blade (H40, §280). Closed: no follow-up due. **2026-12-06 (SOURCES §288), one question held, not drafted or sent (the user's approval first):** the conditions of the M1x file — wind and water temperature on the day, the hull's make and size class, and how boat speed was sensed (impeller or GNSS). His own handle force implies about 13 % more drag per speed² than [CR06]'s boat carried to his displacement **§289:** no model term can account for it without breaking [CR06], so the answer to this question decides it; the file's header adds the date (5 Feb 2024) and an 18 kg boat. **Withdrawn 2026-12-06 (the user's decision; SOURCES §290):** not asked; the deviation is stated as within the recording's plausible uncertainty |
| 21 | Day, Campbell, Clelland & Cichowicz (2011), Proc. IMechE Part M 225(3):282–294 | the full text: the steady towing curve and what "around 3 per cent" is measured against | **2026-12-07** (Gmail, the user's approval) | **not needed: open copy obtained 2026-12-08** (Strathclyde's Pure portal, downloaded by the user; SOURCES §297): C_T 1.86–4.0 m/s, 1+k 1.012; unsteady +3.0 % vs steady at the same mean speed | no follow-up due; a thank-you only if they reply |
| 4 | Formaggia et al. | added-mass and damping matrices | 2026-09-19 | answered 2026-09-19: partly declined, better than the ask; **an update on the model sent 2026-12-11** from Gmail, with the user's approval | closed (update: waiting) |
| 18 | Concept2 (info@concept2.com, from their sculls page) | scull blade face areas (Smoothie2 PE/VE, Big Blade, Fat2, Comp) and their definition; how the blade length is measured; a Skinny medium scull's mass and balance point; whether the Big Blade changed since the mid-2000s (SOURCES §259; H39, H40) | **sent 2026-11-23** (user's instruction; with the photograph areas) | **answered 2026-11-30** (Concept2 oar production): scull blade surface areas SM2 Plain 821.7, SM2 Vortex 807.3, Fat2 855.5, Comp 672.4, Big Blade 779.3 cm²; length along the shaft centreline; mass and balance not catalogued; Big Blade dimensions unchanged over the years (2016: thickness 5 → 3 mm) (SOURCES §279) | done |
| 11c | Buckeridge → McGregor | foot-force direction | 2026-09-19; McGregor 2026-10-21 | Buckeridge referred on 2026-09-25; **McGregor declined 2026-10-21** | direction now sourced from [BU15] (SOURCES §177) |
| 9 | Grift, Tummers & Westerweel | digitised force and drag curves | 2026-09-19 | none; his open thesis supplies the figures (SOURCES §159); **2026-10-27: the 2021 paper's motion and F_n, F_t traces extracted from its vector figures** (SOURCES §184) | the tabulated immersion and entrainment numbers only |

**Sent 2026-09-19, no reply**

| § | who | asked for | sent | reply | next |
|---|---|---|---|---|---|
| 1 | Cloud, Hubbard & Moore | rower-mounted sensor orientation in their 2019 dataset | 2026-09-19 | none | — |
| 3 | Caplan & Gardner | time series behind their 2010 joint angles | 2026-09-19 | none | — |
| 5 | Day, Campbell & Clelland | unsteady towing-tank data | 2026-09-19 | none (address may be dead) | — |
| 6 | Cuijpers, de Poel & Zaal | ergometer displacement and crew centre of mass | 2026-09-19 | none | — |
| 7 | Sliasas & Tullis | blade force and boat velocity coupling | 2026-09-19 | none | — |
| 8 | Knarr & Kwoun | IMU series, ergometer vs water | 2026-09-19 | none | — |
| 10 | Hill & Fahrig | boat speeds with their drive durations | 2026-09-19 | none | — |
| 11a, 11b, 11d | Sinclair; Baca; Smith & Loschner | foot-stretcher force components | 2026-09-19 | none | Draper route (below) not yet tried |

**Not sent**

| § | who | asked for | sent | reply | next |
|---|---|---|---|---|---|
| 17 | Mpimis, Gikas & Gourgoulis (NTUA / DUTh; Sensors 2023, 23:6150) | on-water single-scull seat, hip angle and GNSS/INS boat acceleration (to test the body model's leg geometry, SOURCES §232) | — | **drafted 2026-11-10; revised 2026-11-19 with the recipient from the paper's correspondence line (ampimis@central.ntua.gr, via the Europe PMC full text) and the catch-approach test as the purpose; **SENT 2026-11-19 (user approved); awaiting reply** (SOURCES §245) | the paper states the data are restricted for privacy; the draft asks for a small de-identified extract |
| 13 (1, 2, 4, 5) | no target yet | knee extension at 110–145°; hip and lumbar extension with the knee flexed; shoulder extension against angle and speed; lumbar extension strength and the L5/S1 offset | — | **from open sources, 2026-12-08 (SOURCES §297):** item 4 (Bober 2002, men, 1 rad/s), item 5 (Dumas 2007 offset; Graves 1990 lumbar strength, abstract level), item 2 to 90° (Bober's knee-flexed hip) | still open: item 1 (knee 110–145°; searched again 2026-12-08, nothing past Kukić's 100°), women's shoulder, shoulder speed dependence, hip past 90°; **rowers' own norms (2026-12-08, §298):** trunk extension 1.40 × non-rowing controls (McGregor, Hill et al., Isokinetics Exerc. Sci., abstract only: the full text sits behind human checks; angle and sex split wanted), but Parkin et al. 2001 found no difference; shoulder extension in rowers: no joint-torque norms in any open source (rowing tests lifts) |
| 14 | no target yet | an on-water seat time course against time | — | — | a cost decision for the user |
| 15 | no target yet | a scull's inboard stiffness; a sweep oar's on-water bend; rowing's handle force–velocity full texts | — | — | — |

*Numbering note: the request to Day et al. for the 2011 paper is #21. SOURCES §291 and TRACKING's rows of 2026-12-07
cite it as #20, a number already taken by the fog request of 2026-12-03.*

## Why these requests

*Rewritten 2026-12-07. The first requests (2026-09-19) were written when the model's boat-speed fluctuation was 56 %
against 37–41 % measured and the crew moved on ergometer kinematics. That problem is closed: the ladder's D2 passes on
both athletes (SOURCES §228–291; [chapter 5](model/05_validation.md)), and the stroke is now generated by the model's
own body. The original ask (densely sampled rower kinematics with hull velocity) is in git history.*

| what would move the model now | why | request |
|---|---|---|
| strength at a rower's joint angles: knee extension at 110–145°, hip extension at deep flexion, shoulder extension, lumbar extension | the muscle layer checks whether a human could make the generated stroke, and the strength surfaces stop short of the catch ([chapter 4](model/04_muscles.md)) | #13 (items 1, 2, 4, 5) |
| the L5/S1 position relative to the hip | the self-consistent trunk (a pelvis segment) needs it | #13.5 |
| the shoulder girdle's stiffness at rowing forces | the unsourced 19 % of the arm-chain stretch (B3) | #13.3 (Perreault) |
| an absolute steady towing curve for a full-scale single | the still-air audit: whether the model carries a single's real total drag ([chapter 1 §1.7](model/01_hull_and_water.md#17-air)) | #21 (Day et al.) |
| more athletes: synchronised kinematics, handle force and boat speed | the ladder rests on two athletes | #1, #2, #17, #19 |
| a crew boat recorded on the water with force and kinematics | every on-water criterion is a single | no target yet |
| an on-water seat (legs) time course against time | the legs' time course is still an input | #14 |

## Addresses

**Do not guess these.** Take the corresponding-author address from the
paper itself; several of these people have moved institution since
publishing.

---

## 1. Cloud, Hubbard & Moore — UC Davis / TU Delft

*Adaptive smartphone-based sensor fusion for estimating competitive
rowing kinematic metrics*, PLOS ONE 14(12): e0225690, 2019.

**The strongest contact: their data is already in use here.** This
request is also the most specific and the easiest to answer.

> Subject: Rower-mounted sensor orientation in your PLOS ONE 2019 rowing dataset
>
> Dear Dr Moore,
>
> I'm a coxswain building an open 6-DOF dynamics simulator for racing
> shells, and I've been using the CC0 dataset accompanying your 2019 PLOS
> ONE paper on smartphone sensor fusion. The differential-GPS baseline
> logs have been extremely useful — I've been able to recover your logged
> stroke rates to a mean absolute error of 0.21 spm, and the hull velocity
> traces are the anchor for my whole validation suite.
>
> I have one specific question. Alongside the boat-mounted phone, the club
> session includes a rower-mounted unit (`Pelvis2x-20180420T085631`) and
> the elite session a `Waist` unit. I would like to use these to measure
> the crew's motion relative to the hull, which is the quantity my model
> currently gets wrong. The obstacle is that the device frame rotates with
> the rower — the trunk swings some 50° through the stroke — so I cannot
> reliably resolve the signal onto the boat's surge axis. When I rotate
> using the logged CoreMotion attitude, the hull acceleration I recover
> disagrees with the device-frame figure that I can independently validate
> against your DGPS logs, so I have the rotation wrong somewhere.
>
> Could you tell me how those units were mounted and oriented on the
> athlete, and whether any attitude reference or calibration pose was
> recorded? Even a photograph or a sentence on axis convention would
> resolve it.
>
> If it is useful, I'm glad to share what I find, including two pitfalls in
> the logs that cost me some time: `log_time` is not monotonic (the file
> interleaves streams and must be sorted first), and `motion_user_
> acceleration` is in g rather than m/s².
>
> Sincerely,
> Joshua Poznanski

---

## 2. Valery Kleshnev — BioRow

Author of *Biomechanics of Rowing* and the BioRow newsletters; holds by
far the largest rowing biomechanics dataset in existence. Much of the
model's crew data comes from his published figures.

> Subject: Request: seat and trunk kinematics through the stroke, for an open rowing simulator
>
> Dear Dr Kleshnev,
>
> I'm a coxswain, and over the past months I've built an open-source
> six-degree-of-freedom dynamics simulator for racing shells — full rigid-
> body hull dynamics, a slip-based blade model, and a segment-level rower
> driven by measured joint angles. Your published work underpins several
> parts of it: the segment power shares (legs 43 / trunk 33 / arms 24), the
> trunk swing figure of 50.8°, and most recently the drive force curve,
> which I re-fitted to your reported peak at 40% of the drive length and
> decay to 74% of peak by 60%.
>
> The model now reproduces boat speed by class, steering response and
> within-stroke attitude against independent measurements. One quantity is
> still wrong: the boat's within-stroke speed variation, which comes out at
> 56% against 37–41% measured on differential GPS.
>
> I've eliminated the obvious causes, and what remains is that my rower is
> driven by a four-keyframe dataset. Four instants per stroke fix the
> postures but not the *shape* of the traverse between them, and the shape
> is what sets the hull's speed fluctuation.
>
> Would you be willing to share seat-position and trunk-angle time series
> through complete strokes — even a single athlete at one rate, at 50 Hz or
> better — for validation use? I would cite it however you prefer, and I'm
> happy to send back what the model does with it.
>
> Sincerely,
> Joshua Poznanski

---

## 3. Nick Caplan & Trevor Gardner

*A mathematical model of the oar blade–water interaction in rowing* and
the joint-angle data in J. Sports Sci. 28(3) 263–269, Table II.

**The model's rower is driven by their Table II.** They are the natural
people to ask for the underlying time series.

> Subject: Underlying time series behind the joint angles in your 2010 Table II
>
> Dear Dr Caplan,
>
> I'm building an open six-degree-of-freedom simulator for racing shells,
> and the rower in it is driven by the joint angles in Table II of your
> 2010 J. Sports Sci. paper — shank, knee, hip and trunk at the catch,
> mid-drive, finish and mid-recovery. It has served the model well: seat
> travel and trunk swing both land inside the published ranges.
>
> Its limit is now the binding one. Four instants per stroke determine the
> postures but not the shape of the motion between them, and I've traced my
> model's remaining error — it overstates the boat's within-stroke speed
> variation by about half — to precisely that. Interpolating four points
> cannot recover the traverse, and I've confirmed the error is not in the
> hull dynamics or the crew–hull coupling.
>
> If the original recordings behind Table II still exist as time series
> rather than sampled instants, would you be willing to share them? Even
> one athlete at one rate would let me test whether the traverse shape is
> the explanation. I'd cite it as you prefer and would gladly report back.
>
> I should say the SDs in Table II have been useful in their own right:
> they let me show that a change I was considering stayed well inside your
> measurement uncertainty, which is not something most published tables
> make possible.
>
> Sincerely,
> Joshua Poznanski

---

## 4. Luca Formaggia, Andrea Mola, Nicola Parolini, Edie Miglio — Politecnico di Milano / SISSA

*A model for the dynamics of rowing boats* (2009) and *A three-dimensional
model for the dynamics and hydrodynamics of rowing boats* (2010).

**This simulator's 6-DOF formulation is theirs.**

> Subject: Added mass and damping matrices in your rowing boat dynamics model
>
> Dear Professor Formaggia,
>
> I've built an open-source rowing simulator whose six-degree-of-freedom
> formulation follows your 2009 and 2010 papers, and I wanted first simply
> to say that the papers were clear enough to implement from, which is
> rarer than it should be.
>
> I have a question about the hydrodynamic loads. Your 2006 SIMAI paper
> splits them into a component proportional to the acceleration — the mass
> matrix ℳ — and one proportional to the velocity — the damping matrix 𝒮 —
> both obtained from a potential-flow solve. I have implemented added mass
> by classical strip theory instead, which gives me the mass matrix but
> leaves the velocity-dependent part represented only by an empirically
> scaled Munk moment.
>
> Would you be willing to share representative ℳ and 𝒮 for any of your
> hulls, or the numbers behind them? My immediate difficulty is calibrating
> the destabilising yaw moment: at its full ideal-flow value my eight
> broaches, at zero it becomes insensitive to losing its skeg, which
> contradicts what happens on the water.
>
> More broadly, if you have hull motion time series from those papers I
> would value them for validation — my model currently overstates
> within-stroke speed variation and I am trying to localise why.
>
> Sincerely,
> Joshua Poznanski

---

## 5. Alexander Day, Ian Campbell, David Clelland — University of Strathclyde

Experimental unsteady hydrodynamics of a single scull; drag coefficient of
a men's eight.

> Subject: Unsteady towing-tank data for a rowing shell
>
> Dear Dr Day,
>
> I'm building an open six-degree-of-freedom simulator for racing shells,
> and your experimental work on unsteady hydrodynamics of a single scull is
> directly relevant to a discrepancy I cannot close: my model overstates
> the boat's within-stroke speed variation, 56% against 37–41% measured.
>
> Your finding that acceleration measurably affects viscous drag is
> interesting to me precisely because an unsteady drag term is one of the
> few remaining candidates — my resistance model is quasi-steady, computing
> drag from instantaneous speed with no memory of acceleration.
>
> Would you be willing to share the measured drag-versus-acceleration data
> from those experiments, or the fitted coefficients? I would like to test
> whether an unsteady correction of the size you measured is enough to
> account for what I am seeing, and if it is not, to be able to say so.
>
> Sincerely,
> Joshua Poznanski

---

## 6. Laura Cuijpers, Harjo de Poel, Frank Zaal — University of Groningen

Rowing crew coordination dynamics; antiphase rowing and velocity
fluctuation losses.

> Subject: Ergometer displacement and crew centre-of-mass data
>
> Dear Dr Cuijpers,
>
> I'm building an open dynamics simulator for racing shells, and your work
> on crew coordination — particularly the finding that antiphase rowing
> recovers the 5–6% of power lost to velocity fluctuations — bears directly
> on the problem I'm stuck on.
>
> My model reproduces boat speed, steering behaviour and hull attitude
> against measurement, but overstates within-stroke velocity variation by
> about half. Since that variation is driven almost entirely by the crew's
> centre of mass shuttling along the boat, your mechanically-linked
> ergometer measurements would be an unusually direct test: they isolate
> exactly the coupling I suspect.
>
> Would you be willing to share the ergometer displacement time series, or
> rower centre-of-mass estimates, from those experiments? Even a single
> in-phase condition would let me check my crew model against a measured
> displacement rather than against inferences from hull motion.
>
> Sincerely,
> Joshua Poznanski

---

## 7. Anna Sliasas & Stephen Tullis — McMaster University

Shell-velocity-coupled blade hydrodynamics.

> Subject: Blade force and boat velocity coupling data
>
> Dear Dr Tullis,
>
> I'm building an open six-degree-of-freedom simulator for racing shells.
> Its blade model is slip-based after Cabrera and Ruina, and your
> shell-velocity-coupled work is the closest thing I know of to a proper
> treatment of the interaction I am approximating.
>
> My model currently overstates the boat's within-stroke speed variation,
> and one hypothesis I have not been able to test is that a blade planted
> in the water damps hull surge in a way a prescribed force profile cannot
> represent — that the blade should react to hull motion rather than being
> imposed on it.
>
> Would you be willing to share blade force time series coupled to shell
> velocity from your simulations, or to say whether your results show that
> damping effect at a magnitude that would matter? Either would help me
> decide whether to build a reacting blade model or rule the idea out.
>
> Sincerely,
> Joshua Poznanski

---

## 8. Cooper Knarr & Haley Kwoun

*Using IMU sensors to compare rowing ergometers with rowing on the water*,
Proc. IMechE Part P (with V. Kleshnev).

> Subject: IMU time series from your ergometer-versus-water comparison
>
> Dear Dr Knarr,
>
> I'm building an open dynamics simulator for racing shells. Your IMU
> comparison of ergometer and on-water rowing is relevant to a specific
> gap in it: my rower is driven by a four-keyframe dataset, which fixes the
> postures but not the shape of the motion between them, and I've traced my
> model's remaining error to that.
>
> Would you be willing to share the raw IMU time series — particularly
> anything mounted on the athlete rather than the hull? Seat or trunk
> motion through complete strokes at your sampling rate would let me
> replace an interpolation with a measurement.
>
> I should mention a practical detail in case it saves you a question: I
> have worked with athlete-mounted IMU data before and the sticking point
> was sensor orientation, since the device frame rotates with the rower. If
> your mounting convention is documented, that would be as valuable as the
> data.
>
> Sincerely,
> Joshua Poznanski

---

## 9. Ernst Jan Grift, Mark Tummers & Jerry Westerweel — TU Delft

*Hydrodynamics of rowing propulsion*, J. Fluid Mech. **918** (2021) A32;
*Drag force on an accelerating submerged plate*, J. Fluid Mech. **866**
(2019).

**Two blocked items depend on this**, both recorded in
`docs/PHYSICS_PROGRAMME.md`:

* The 2019 paper measures drag coefficient against immersion depth on an
  aspect-ratio-2 plate chosen to resemble an oar blade — 1.10 at the
  surface, peaking near 1.60 at 20 mm, settling to 1.30 deeper. Our
  `immersion_factor` is a monotone saturating curve whose own docstring
  admits it is "a *shape* chosen … and not a fitted law". **The
  measurement has an optimum and ours does not**, so it is qualitatively
  wrong, and three points read from an abstract are not enough to fit.
* The 2021 paper is the only source found that gives the **tangential**
  blade force through a realistic stroke. Our model's tangential
  component is identically zero. It is the primary validation target for
  the lift-and-drag blade model.

*2026-09-27: partly answered by the literature.* Grift's PhD thesis is open access and
carries both papers; the immersion curve has been read from its Fig. 2.4 and the
lift/drag split from chapter 3 (SOURCES §159). The ask narrows to the tabulated numbers
behind Figs 2.4 and 2.11c and the force traces of Fig. 3.10, and to how the entrainment
rate scales to a full-size blade.

> Subject: Digitised force and drag curves from your rowing-blade work
>
> Dear Dr Grift,
>
> I'm building an open 6-DOF dynamics simulator for racing shells, with
> every empirical constant traced to a source. Two of your results bear
> directly on the part of it I am currently unable to do honestly.
>
> My blade model is [CR06]'s Model 1 — a normal force proportional to the
> square of slip — which has no tangential component at all. Your 2021
> PIV-and-force measurements appear to be the only dataset that resolves
> normal and tangential through a realistic blade path. Would you be
> willing to share the time series behind those figures?
>
> Separately, my ventilation factor is a shape I chose to be monotone in
> immersion depth, which your 2019 plate measurements show is the wrong
> shape — there is an optimum. I have the three points quoted in the
> abstract, which is enough to know I am wrong and not enough to fix it.
> The C_D-against-depth curve would replace a guess with a measurement.
>
> Either would be used with attribution and the provenance recorded in
> the open source tree.
>
> Sincerely,
> Joshua Poznanski

---

## 10. James Hill & Bernhard Fahrig

*The impact of fluctuations in boat velocity during the rowing cycle on
race time*, Scand. J. Med. Sci. Sports **19**(4) 585–594.

Their Table 1 is already the model's independent check on stroke timing.
The ask is the **boat speeds** that go with the drive durations.

> Subject: Boat speeds alongside the drive durations in your Table 1
>
> Dear Dr Hill,
>
> I'm building an open dynamics simulator for racing shells. Your Table 1
> — eight elite coxless pairs at stepped rates, with measured drive
> durations — has been the out-of-sample check on my stroke timing for
> some time.
>
> I've now made the oar angle a dynamic state rather than a prescribed
> schedule, and as a result the drive duration stops being a formula of
> stroke rate and becomes a consequence of how hard the rower pulls and
> how fast the hull is moving. My model already predicts that the drive
> shortens as the boat speeds up. To test that against your measurements
> I need the **mean boat speed at each of the four rates**, which the
> table as published does not carry.
>
> If those are to hand it would turn a plausible prediction into a
> falsifiable one.
>
> Sincerely,
> Joshua Poznanski

---

## 11. Foot-stretcher force components (added 2026-09-14)

**Why.** Phase 4.3's joint moments stall at the knee and ankle. In the
model's plane, the seat's vertical load and the stretcher's vertical force
share one equation, so the split of stretcher force into vertical and
horizontal parts has to be measured (SOURCES, "Foot-force direction on the
water"). Every source found measured it but did not publish it in numbers:
men only, figures only, or horizontal only. **The ask is the same to each
group: vertical and horizontal (or plate-normal and plate-parallel)
stretcher force against stroke time, ideally with a women's or sculling
subset.** Take each address from the paper, as above.

### 11a. Peter Sinclair, Andrew Greene & Richard Smith — University of Sydney

*The effects of horizontal and vertical forces on single scull boat
orientation while rowing*, ISBS 27 (2009).

> Subject: Vertical and horizontal stretcher force from your instrumented single
>
> Dear Dr Sinclair,
>
> Your 2009 ISBS paper on boat orientation used a single scull with a 3-D
> instrumented foot stretcher. Your figures show the vertical stretcher force
> rising into the catch and falling through the drive as pin force takes
> over. I'm building an open simulator for racing shells and working through
> the rower's joint moments on a measured stroke, and the knee and ankle are
> stuck on exactly that split: without it the seat's and the stretcher's
> vertical loads can't be separated.
>
> Would the ensemble-averaged vertical and horizontal (fore-aft) stretcher
> force curves against stroke time from that study, even as numbers read
> off the figures, be something you could share? A few points through the
> drive would already be enough.
>
> Sincerely,
> Joshua Poznanski

### 11b. Arnold Baca, Philipp Kornfeind & Mario Heller — University of Vienna

*Comparison of foot-stretcher force profiles between on-water and ergometer
rowing*, ISBS 24 (2006).

> Subject: Vertical stretcher force from your single-scull dynamometer
>
> Dear Professor Baca,
>
> Your 2006 comparison of stretcher forces on the water and on the Concept2
> measured the plate-normal and plate-parallel components and converted
> them to horizontal and vertical force. Table 1 gives the horizontal peaks.
> I'm modelling the rower's joint moments on a measured single-scull stroke,
> and the knee and ankle need the vertical component alongside the horizontal.
>
> Would the vertical force, or the normal and parallel components with the
> plate angle, be available for the boat trials, as mean curves or a few
> values through the drive? I'd cite the source in the project's documentation.
>
> Sincerely,
> Joshua Poznanski

### 11c. Erica Buckeridge, Anthony Bull & Alison McGregor — Imperial College London

Buckeridge, PhD thesis (2013), doi:10.25560/28699, chapters 5–7; and
*Incremental training intensities increases loads on the lower back of elite
female rowers*, J. Sports Sci. 34(4) (2016).

> Subject: Vertical and horizontal foot force for the heavyweight women
>
> Dear Dr Buckeridge,
>
> Your thesis's instrumented Concept2 recorded vertical and horizontal foot
> force for GB heavyweight women scullers and sweep rowers, shown in Fig. 5.7.
> I'm building an open rowing simulator and have one on-water women's single
> stroke whose hip moment I've computed top-down from the handle. The knee
> and ankle need a foot-force direction for women, and yours is the closest
> measurement I've found.
>
> Would the group-mean vertical and horizontal foot force for the women at
> the catch and at maximum handle force, or the curves behind Fig. 5.7, be
> shareable? I'd be glad to show what the model does with them.
>
> Sincerely,
> Joshua Poznanski

### 11d. Richard Smith & Conny Loschner — University of Sydney *(added 2026-09-18)*

*The relationship between pin forces and individual feet forces applied
during sculling*, 3rd Australasian Biomechanics Conference (2000); and
*Biomechanics feedback for rowing*, J. Sports Sci. 20(10):783–91 (2002).

**Updated the same day: the project owner supplied the 2000 paper, so it is
read ([LO00] in SOURCES) and no longer the thing to ask for.** It measures each
foot separately but *propulsively only*, and its own conclusion defers
"transverse and vertical forces on the pin and stretcher" to a 1999 abstract.
So the ask narrows to two specific things.

Found through the reference list of *Over 50 Years of Researching Force
Profiles in Rowing* ([WA18], 2018), which credits this group with measuring
stretcher and pin force in the **non-propulsive (vertical and transverse)
planes** — the only such citation found anywhere in the search. Smith also
co-authors that review and the 11a paper, so the reviewer, the measurer and
the 11a author are one person; say so in the email.

> Subject: Vertical and transverse stretcher force from your Sydney sculling work
>
> Dear Professor Smith,
>
> I'm building an open simulator for racing shells and working out the rower's
> joint moments on one measured single-scull stroke. The knee and ankle come
> down to a split I have not found published in numbers: how much of the
> stretcher force is vertical and how much horizontal, through the drive.
>
> I've read your ABC3 paper with Conny Loschner on pin forces and individual
> feet forces — it has been genuinely useful, and its peak foot forces for the
> three W1x scullers are the closest match to my athlete I've found. Its
> conclusion points to transverse and vertical forces on the pin and stretcher,
> citing your 1999 IOC congress abstract on three-dimensional pin forces.
>
> Two questions, either of which would help:
>
> 1. Did the same rig record the stretcher in three dimensions as well as the
>    pin, and if so is there a mean vertical (or plate-normal) foot force
>    against stroke time or oar angle that you could share?
> 2. Is the 1999 abstract, or the fuller write-up behind it, available anywhere?
>    I have not been able to find it.
>
> Even a few points through the drive, or values read off your own figures,
> would be enough. I'd cite it in the project's documentation and would be glad
> to show you what the model does with it.
>
> Sincerely,
> Joshua Poznanski

### What not to ask for (2026-09-18)

**Don't ask a Peach PowerLine lab.** [LE26] Legge et al. state that their
gate and stretcher forces "were measured along the boat's longitudinal
axis" — the standard elite system records **one axis at the stretcher**, so
a PowerLine-equipped squad has no vertical component to send, however good
its data otherwise. Every addressee above was picked for custom
instrumentation (Kistler transducers, a footplate dynamometer, an
instrumented Concept2); keep it that way. See SOURCES, "Foot-force
direction on the water".

---

### 11e. Taian Vieira & Claudia Giacomozzi — Politecnico di Torino / Istituto Superiore di Sanità *(added 2026-10-24)*

*Textured insoles affect the plantar pressure distribution while elite rowers perform on an indoor
rowing machine*, PLoS ONE 12(11):e0187202 (2017). Its data statement offers the data on request
(taian.vieira@polito.it, verified from the paper). The ask: the fore-rear centre of pressure through
the drive, the one item that now blocks the knee/ankle split (SOURCES §177). *Meanwhile the paper's figures
are digitised* (CoP at 0.73 ± 0.05 of foot length through the loaded drive); the raw data would separate the
four women and give their own foot lengths.

**Sent 2026-10-24** from the project Gmail account (Gmail thread 1a1702778264f6ab; on the `outreach-followups` watch list):

> Subject: Centre-of-pressure traces from your 2017 textured-insole rowing study
>
> Dear Dr Vieira,
>
> I'm building an open-source rowing simulator and working out the joint moments of a measured
> women's single-sculling stroke. A published foot-force direction (Buckeridge, Bull and McGregor,
> 2015) now fixes the leg's combined knee and ankle moment, but how that splits between the knee and
> the ankle depends on where on the foot stretcher the force acts, from heel to ball, through the drive.
>
> Your 2017 PLOS ONE paper measured exactly that: the fore-rear centre of pressure through the drive
> with Pedar insoles. Would you be willing to share the control-insole centre-of-pressure and force
> time series, or the stroke-averaged curves, together with the insole coordinate origin and each
> participant's insole or foot length? The four women's data would be the most useful to me, but the
> whole group would help.
>
> I would cite the study and would be glad to share what the model does with it.
>
> Sincerely,
> Joshua Poznański

## 12. Sophie Barré & Jean-Marc Kobus — École Centrale de Nantes (LHEEA) *(added 2026-10-27, draft, not sent)*

*Comparison between common models of forces on oar blades and forces measured by towing tank tests*, Proc. IMechE
Part P **224** (2010) 37–50, DOI 10.1243/17543371JSET43. The closest prior work to the blade review's result (review
§4a): both common blade-model families against towing-tank data, the peak coefficients depending on an unsteadiness
(advance) parameter. Paywalled. Their flat-blade measurements are in hand through Leroyer et al. (JH12; SOURCES §191);
the paper's other cases (advance parameters other than 0.742) would test the face-on coefficient's dependence
directly. First route: a library copy; second, the authors.

> Subject: Your 2010 towing-tank comparison of oar-blade force models
>
> Dear Dr Barré,
>
> I am testing quasi-steady blade-force laws against published measurements of a blade's load on a known motion,
> including the flat-blade tank data in Leroyer et al.'s Journées de l'Hydrodynamique paper. Your 2010 Proc. IMechE
> paper is the closest prior work and I would like to read and cite it properly; I have no access to it. Would you be
> willing to share a copy, and, if possible, the force measurements for the other advance parameters you tested?
> They would be used with attribution, provenance recorded in an open repository.
>
> Sincerely,

---

## Status: sent 2026-09-19

The requests in this file were sent by the project owner on **19 September 2026**,
signed Joshua Poznanski. Nothing here is waiting on drafting any more — it is
waiting on replies.

* **Record answers against the section they answer**, and note in SOURCES whether
  the number arrived and what it changed. A reply that declines is still worth
  recording: it closes a line.
* **§11 update 2026-10-24: the direction is sourced.** [BU15] (the §11c group's published paper) gives elite women's RF = 0.81 ± 0.07 at maximum handle force on an ergometer (SOURCES §177). It settles the leg's support moment; what still blocks the knee/ankle split is where on the footplate the force acts. The on-water requests stay useful as confirmation, and the ask narrows to the centre of pressure (or heel-down timing) through the drive.
* **§11 was the one that blocked live work.** Phase 4.3's knee and ankle need the
  foot-force direction, and the search so far says no one has published it: the
  standard elite instrument ([LE26]'s Peach PowerLine) measures the stretcher on
  one axis only, [LO00] measures each foot but propulsively, and [F09] supplies the
  vertical component by assumption rather than measurement.
* **If nothing comes back on §11**, the fallback is not to guess a direction. It is
  to state in the model that the knee/ankle split is unidentifiable from the
  available on-water data and to carry the hip moment alone, which rung 2 already
  computes and checks.
* Work that does *not* depend on a reply continues meanwhile — 4.3a's catch entry
  is unblocked and is where the effort is going.

## Replies received

### §4 Formaggia — **answered 2026-09-19.** Partly declined, and better than the ask.

Prof. Formaggia replied that the details requested are **unavailable**, but supplied
**Andrea Mola's PhD thesis draft** and referred the project to Mola as its author.
Recorded in SOURCES as **[MOLA]**. The referral is the live thread: Mola is the
person to ask about the rower-motion reconstruction and the marker data behind it.

*What it closed:* the §4 ask as worded is answered — those numbers are not available.
*What it opened:* the thesis carries a **measured hand-marker path** and the full
provenance of [F09]'s rower motion, which is worth more to phase 4.3 than the
original request was. See [MOLA].

### §2 Kleshnev — **answered 2026-09-25. Data received; better than the ask.**

Dr Kleshnev sent a single athlete's **ensemble-averaged stroke (about 20 strokes of
steady-state rowing)**: an elite men's single at **32.4 spm**, rower 1.91 m and 97 kg,
boat 18 kg, inboard 0.875 m, oar 2.885 m, 51 samples across the 1.851 s cycle. Recorded in
SOURCES as **[BR24]** (§156). Stored at `data/local/biorow/` — commercial data shared for
validation, **gitignored and not to be redistributed**.

*What it closed:* the ask was seat-position and trunk time series through complete
strokes. Both are there, plus handle force and velocity for each oar, horizontal and
vertical oar angle for each oar, and the boat's own velocity and acceleration.

*What it opened:* the first **like-for-like** target for the model's largest known
discrepancy. The 37–41% IVV and 8.88 m/s² it had been compared against came from a
club double and a DGPS session, not from the athlete the model was set up as. Here
rig, rate, segment motion and boat response belong to one athlete.

*No longer blocked:* the origins turned out not to matter, and the frame and tracked
point were inferred from the data (SOURCES §156): rower centre-of-mass travel 0.71–0.74 m
relative to the hull. The reply below asks him to confirm that reading rather than to
supply it. *2026-09-27:* question 3 added (handle-force measurement point) after the
blade-at-his-kinematics tests (SOURCES §162) found the propulsive scale of that channel
open. *2026-10-02:* question 7 added (database mean blade burial at the catch, SOURCES §173).
*2026-10-25:* approved to send, with a note that replies should go to the project Gmail address (the
university address ends at graduation). **Sent 2026-10-25** to BioRow's published contact address (info@biorow.com, from biorow.com/contacts) from the
project Gmail account (Gmail thread 1a174397e307584f), with the address note first; on the `outreach-followups`
watch list. His reply had come to the university account; the 2005 paper's address was not used.

> Subject: Re: seat and trunk kinematics — thank you, and a few questions
>
> Dear Dr Kleshnev,
>
> Thank you — this is exactly what I needed, and more. Having the boat's own velocity
> and acceleration alongside the seat, trunk and handle data for the same athlete makes
> it the first like-for-like target I've had for the model's within-stroke speed
> variation. A first look: this stroke shows a velocity fluctuation of
> 48.9% of the mean and a hull acceleration range of 15.3 m/s², and the drive occupies
> 54% of the cycle by both oar angle and handle force.
>
> A few questions so I use it correctly:
>
> 1. I've read the channels from the data itself and would value a check. **Seat
>    position** appears zeroed at the catch. **Trunk position** appears to be measured
>    relative to the seat rather than the boat, tracking a point near shoulder height: a
>    momentum balance against the boat's acceleration puts it about 0.58 m above the hip,
>    where this athlete's shoulder joint would be. Is that right, and which point is it?
> 2. On that reading the rower's centre of mass travels about 0.72 m relative to the
>    boat. Does that match what you'd expect for him?
> 3. **Handle force**: how is it measured, and at what point along the handle? Is it
>    the component normal to the oar? Taken with the oar angle, the boat's momentum over
>    the cycle wants a propulsive force of about 0.41 of the handle force, which puts the
>    blade's effective centre of pressure near its tip (about 2.07 m from the pin against
>    a blade centre of 1.80). I'd like to know whether that is the blade or my reading of
>    the channel.
> 4. Were the 51 samples resampled from a higher native rate?
> 5. Do you have this athlete, or a comparable one, at **other stroke rates**? How the
>    fluctuation changes with rate is the test the model most needs.
> 6. How would you like the data cited?
> 7. **Blade burial at the catch.** Your row2k article on catch factor and blade slip gives
>    a target of about 4° of oar travel (60–70 ms) from the blade first touching the water to
>    fully buried at −3°, and a 6° target catch slip. Is there a database **mean** for the
>    catch slip to −3° in the single, by rate — or an average vertical-angle curve through the
>    catch? I am modelling the blade's immersion from your norms and would rather validate it
>    against the population than against the target. (This athlete buries in about 7.5°.)
>
> I'll send you the model's result against this stroke once it's run.
>
> Sincerely,
> Joshua Poznanski

### §11c Buckeridge — **answered 2026-09-25. Declined; referred on.**

Dr Buckeridge no longer has access to the thesis datasets (PhD completed 2013, since
relocated), and referred the project to her supervisor **Prof. Alison McGregor**
(a.mcgregor@imperial.ac.uk), who remains active in the area and may hold the original
data or have students continuing the work. She asked to hear how the simulator
develops.

*What it closed:* the thesis data are not available from the author.
*What it opened:* the referral is the live thread for the foot-force direction, which
is still the item that blocks phase 4.3's knee and ankle.

**Sent 2026-10-21** from the project Gmail account (Gmail thread 1a15eea2fd12d6f9; watched for a reply by the
scheduled task `outreach-followups`, which drafts a follow-up after 14 days and never sends). Text as sent:

> Subject: Foot-force data from the instrumented ergometer work — referred by Erica Buckeridge
>
> Dear Professor McGregor,
>
> Erica Buckeridge kindly suggested I contact you. I'm building an open-source rowing
> simulator, and her thesis's instrumented Concept2 recorded vertical and horizontal
> foot force for GB heavyweight women scullers and sweep rowers (Fig. 5.7). I have one
> on-water women's single stroke whose hip moment I've computed from the handle, and
> the knee and ankle need a foot-force direction for women — hers is the closest
> measurement I've found.
>
> Would the group-mean vertical and horizontal foot force at the catch and at maximum
> handle force, or the curves behind Fig. 5.7, be available from the group? I'd also be
> glad to hear of any students continuing this work.
>
> Sincerely,
> Joshua Poznanski

**Answered 2026-10-21 (same day). Declined.** Prof. McGregor: the data would be very hard
to find now. No referral, no mention of students continuing the work.

*What it closed:* the thesis foot-force data are not available from the author or the group;
§11c is exhausted as a source of raw data.
*What stays open:* the women's foot-force direction for phase 4.3's knee and ankle. Remaining
route: values printed in the group's published papers on instrumented foot stretchers, read
or digitised from their tables and figures.

> Subject: Re: rowing simulator — thank you
>
> Dear Dr Buckeridge,
>
> Thank you for the quick reply and the pointer to Professor McGregor — I'll write to
> her. I'll gladly send you an update as the simulator develops.
>
> Sincerely,
> Joshua Poznanski

### §11e Vieira — **answered 2026-10-26. Declined; referred on.**

Prof. Vieira (Politecnico di Torino) replied that the raw insole data were collected by his co-author Claudia
Giacomozzi, with whom he has not been in touch for over ten years, and suggested writing to her directly. No address for
her could be verified (her ISS-era papers list none; searches turn up only other people), so none is used. A short reply
thanking him and asking for her current address was sent 2026-10-26 (thread 1a1702778264f6ab).

## Contact addresses (compiled 2026-09-19)

**Verified means read verbatim out of the paper's own PDF.** Nothing in the
"verified" column was guessed from an institutional naming pattern, and no address
anywhere in this file has been constructed. Where none was found, the row says so
and gives the route instead — a fabricated address either bounces or reaches a
stranger, and neither is acceptable.

| § | who | address | provenance |
|---|---|---|---|
| 3 | Nick Caplan | `nick.caplan@northumbria.ac.uk` | **verified** — Caplan & Gardner (2007) PDF |
| 4 | Luca Formaggia | `luca.formaggia@polimi.it` | **verified** — Formaggia et al. (2009) PDF, and the 3-D companion paper |
| 5, 20 | Alexander "Sandy" Day | `sandy.day@strath.ac.uk` (current, 2026-12-07); `sandy.day@na-me.ac.uk` (old) | **verified** — Strathclyde's research portal (pureportal.strath.ac.uk, Emeritus Professor); the old address is the paper's own — the paper's own address; `na-me.ac.uk` was Strathclyde's Naval Architecture department and may since have folded into `strath.ac.uk` |
| 6 | Laura Cuijpers | `l.s.cuijpers@rug.nl` | **verified** — Cuijpers et al. PDF |
| 11d | Constanze Loschner | `Closchner@dsr.nsw.gov.au` | **verified but almost certainly dead** — printed in the 2000 ABC3 paper; NSW Dept of Sport & Recreation, 26 years old |

**Not found, and not invented.** §2 Kleshnev (BioRow — commercial, contact through
biorow.com), §7 Sliasas & Tullis (McMaster), §8 Knarr & Kwoun, §9 Grift, Tummers &
Westerweel (TU Delft), §10 Hill & Fahrig, §11a Sinclair, §11b Baca, §11c
Buckeridge, Bull & McGregor. For these, take the address from the paper's
corresponding-author footnote, or from the current staff page. Two were checked
directly and carry no public address: Sydney's profile pages render by script
(`profiles.sydney.edu.au/peter.sinclair`) and Vienna's staff page for Baca prints
none.

### A better route to §11 than any of the above

**Dr Conny Draper** is the best-connected person for the foot-force question, on
three separate counts:

* she **co-authors [LE26]** (Legge et al., *Assessment of rowing biomechanics
  during single sculling using functional clustering*) — the Peach PowerLine paper
  whose one-axis statement closed off the standard instrument;
* she **co-authors [WA18]**, the review whose reference list produced §11d;
* she was **Senior Sports Biomechanist for Rowing at the AIS** and now consults to
  national rowing teams — so she knows what instrumentation exists and who holds
  what.

`conny.draper@ausport.gov.au` appears in a 2010 document in the local library.
**Treat it as unverified for current use** — she has since left the AIS for
consulting, so it may be stale.

*One thing worth asking her directly rather than assuming.* §11d's paper is by
Constanze **Loschner** with Richard Smith; [WA18] and [LE26] are by Conny
**Draper** with, in [WA18]'s case, Richard Smith. Same first name, same narrow
field, same collaborator. It is plausible these are one person under a changed
surname, **but a search did not confirm it** and it should not be assumed in
writing. If they are the same person, she is the author of the very paper §11d
asks about, which would make her the single most valuable contact in this file.

The live corresponding author of [LE26] is **`natalie.legge@acu.edu.au`**
(verified, Australian Catholic University), and [WA18]'s is
**`john.warmenhoven@hotmail.com`** (verified). Either is a reasonable route to
Draper and Smith.

## 13. Strength at a rower's catch angles, and the upper-back-to-hand compliance under load *(added 2026-11-01, revised 11-02; no target yet, nothing drafted)*

The muscle-driven body (SOURCES §207–208) needs three things no source found so far gives:

1. **Knee-extension torque at 110–145° of flexion.** A rower's catch flexes the knee about 135°. The population
   strength surfaces stop at 100–103° (Anderson et al. 2007; Frey-Law et al. 2012; Kukić et al. 2022, 62 % of peak
   at 100°).
2. **Hip- and lumbar-extension torque against angle with the knee flexed**, out to the catch's ~120° of hip flexion
   plus lumbar flexion. Anderson's hip data were taken standing, knee near straight, to 75°. Elite rowers' isometric
   trunk extension is ~319 N·m, at one angle. **Now the binding item (§264, 2026-11-23):** on the athletes' own
   measured trunk motion, EMG-timed trunk muscles need ~1.3× the placeholder strength at any delay. Partial
   literature: hip-extension torque highest at 90° (handheld, 1.72× its 0° value; PubMed 28900559) and at 100° in
   older women; worth ~10–15 %. A rowing-posture (knee-flexed) hip/lumbar extension torque–angle curve to 120° is the
   request; candidate authors to be identified (rowing strength or low-back-in-rowing groups).
   **2026-12-07 (§292):** on the ladder's own stroke with the anatomical hip, [CR06] is feasible (0.95) and [BR24]'s
   hip needs up to 1.33× his group's mean strength at mid-drive, with 76–80 % of the drive's hip angles past
   Anderson's 75°: this item is what decides that verdict.
3. **The compliance of the chain from the upper back to the hands under a pull** *(revised 2026-11-02, §210).* The
   thesis (Urbanczyk 2021, Imperial; read from Spiral) shows the scapula's *kinematics* retracting through the drive,
   so the "1.12 arm lengths" is not posture. It is a stretch proportional to the handle force, 11–14 cm at each
   rower's peak force, measured on our two athletes only. Wanted, in order of use:
   - a published force–displacement relation of the shoulder complex (scapular glide on the thorax, glenohumeral
     translation) or the upper thorax under a forward pull of 200–500 N per arm;
   - rowing motion capture with the acromion, an upper-back trunk marker and the handle together (Urbanczyk's Vicon
     set may hold this: the author or A. McGregor / A. Bull at Imperial are the people to ask);
   - a third athlete with handle force and seat/trunk channels (BioRow format) to test the 0.124 m out of sample.
   **Partly answered from the literature (2026-12-05, SOURCES §282):** the second item exists in Price 2016 (Queen's
   MSc: acromion–T1–acromion angle through the drive, 12 rowers), which gives a sourced scapular glide of 0.051 m;
   with the thoracic share (0.049 m) 81 % of the 0.124 m is now sourced kinematics. Still wanted: the first item (the
   girdle's stiffness under load), which the straight-arm catch spike points to.
   **Bracketed from the literature, request drafted (2026-12-05, SOURCES §283):** muscle short-range stiffness
   (K = 23.4 F / l0; Cui et al. 2008, validated on the human arm's endpoint stiffness by Hu, Murray & Perreault 2011)
   puts the retractors' yield at l0 / 23.4 = 4–11 mm (rhomboids to latissimus dorsi), the stiff end; the sweep runs
   0–30 mm. A Gmail draft to E. J. Perreault (Northwestern; the address printed in Hu et al. 2011) asks for endpoint or
   shoulder stiffness at 400–500 N pulling forces, or the scapulothoracic contribution in a pulling direction:
   **sent 2026-12-06 with the user's approval** (Gmail thread 1a248336e90053d1; follow-up after 14 days, at most one).

4. **Shoulder extension torque against angle and speed, from ~50° of flexion to ~40° of extension** *(added
   2026-11-03, §216)*. The muscle-driven arm draw needs both elbow groups and the shoulder: Pitto et al.'s EMG has the
   triceps holding the arm straight early in the drive and the flexors and posterior deltoid drawing at 55 %. The
   only shoulder torque generator found (Bell, Nasr & McPhee 2024; Bell's open thesis) covers elevation 60–160° in the
   lifting direction, not a rower's extension. Wanted: isokinetic shoulder extension (latissimus, posterior deltoid)
   over the rowing range, ideally with the elbow flexed.
   **2026-12-07 (SOURCES §293):** stage B needs it too: the generalised force on the oar angle is
   τ_e ∂θ_e/∂φ + τ_s ∂θ_s/∂φ, so the shoulder's extensors carry the handle force with the elbow's. Searched again:
   only single-speed isokinetic norms (about 99 N·m per side at 60°/s in young men), no angle dependence.
5. **Lumbar extension strength, and the L5/S1 position relative to the hip** *(added 2026-12-07, SOURCES §295;
   docs/model/04_muscles.md §4.8.1).* A self-consistent trunk puts the erector spinae on the lumbar joint, in series
   with the hip, with Dolan's passive moment there. That needs a sourced lumbar (not combined hip-and-back) extension
   strength, men and women, ideally against flexion angle, and the L5/S1 joint centre relative to the hip joint
   centre (anthropometry). Literature first; no target yet, nothing drafted.

**Open-source search, 2026-12-07 (the Chen route: open copies before email). In the model's checks since 2026-12-08 (SOURCES §297):**
- *L5/S1 relative to the hip (item 5), found.* Dumas, Chèze & Verriest 2007 (via the open OpenMA implementation, `lyonwholebodymodel.cpp`): hip joint centres at (56, −75, ±81) mm from the lumbar joint centre in men, (54, −93, ±88) mm in women (x anterior, y up, standing reference). 3D hip–L5/S1 distance 124 / 139 mm; sagittal 94 / 108 mm. Németh & Ohlsén 1989 (Spine 14:604, CT, n 21, abstract): 122 mm, 6.9 % / 7.5 % of height. The two agree; OpenSim's gait2392 / Rajagopal pelvis (172 mm in 3D) is the outlier. §295's assumed 0.1 m is within about 10 % for men.
- *Lumbar extension strength against angle (item 5), abstract level.* Graves et al. 1990 (Spine 15:289, PMID 2141187; MedX, pelvis restrained, seated, knees flexed; 56 men, 80 women): linear, descending from flexion to extension, men 464.9 ± 150.7 N·m at 72° flexion to 235.8 ± 85.2 at 0°, women 237.3 ± 71.9 to 134.6 ± 53.2. Full text paywalled (USM repository holds metadata only).
- *Shoulder extension and knee-flexed hip extension against angle (items 4, 2), found.* Bober, Kulig, Burnfield & Pietraszewski 2002 (Acta Bioeng Biomech 4(2):49–61, open; 22 men, isokinetic 1 rad/s): normalised torque–angle polynomials over the sagittal range; shoulder extension −45° to 120° (peak at 90° of flexion; 61.41 + 0.72x − 0.001x² − 0.00002x³ %); hip extension supine, knee flexed 80°, pelvis stabilised, 10–90° (peak 70°). Checked against the figures (2026-12-08): the printed shoulder cubic is within 1–4 points of Fig. 2; the hip quartic is garbled in print. Both curves are digitised from Fig. 2 (normalised) and Fig. 1 (measured means and SDs, N·m; checked SE·√22 ≈ SD) by `research/crew/digitise_bober2002.py` into `data/literature/bober2002_*.csv`. Downloaded to `data/local/literature/actabio2002_shoulder_torque/`.
- *Day et al. 2011 (#21), open copy obtained 2026-12-08:* Strathclyde's Pure portal (files/8086945), downloaded by the user past the portal's human check; saved to `data/local/literature/day2011_single_scull/`; Fig. 11 digitised (`research/hull/day2011_tank_audit.py`).
- *Item 1 searched again 2026-12-08:* nothing past 100° of flexion. Kukić et al. 2022 (CC BY) use included angles (80–130° femur–tibia = 50–100° of flexion), as §284 already read them.
- *What they say on the ladder's stroke (§297):* the upper body reads above untrained population means: shoulder 2.19 / 1.76, lumbar (L5/S1, net, Graves) 1.74 / 1.54, hip with Bober's knee-flexed fall-off 1.15 / 1.61 ([CR06] / [BR24]); knee 0.16 / 0.26. **The new want, replacing items 2, 4 and 5's strength halves:** rowers' own trunk, lumbar and shoulder extension strength against angle (men and women; isokinetic or isometric), so these readings become verdicts. Candidates: rowing strength-testing groups (e.g. the elite rowers' 319 N·m trunk extension study in item 2); literature first.

Before writing to anyone, identify any lab with deep-flexion isokinetic or isometric data (e.g. squat or
rowing-specific dynamometry). For item 3, Imperial's rowing-shoulder group (above) is the first contact.

## Notes on sending these

* **Send them individually**, not as a mailing list. Each is written to
  the specific work; that is why they are likely to be answered.
* **Attach nothing on the first email.** Offer, don't send.
* **The UC Davis one is the highest-probability answer** — the ask is a
  single factual question about their own instrumentation, and you are
  already using their data productively.
* **Kleshnev's data is commercial.** He may decline, or offer a paid
  arrangement, and either is a reasonable answer to receive.
* If a reply asks what the project is for, the honest answer is a good
  one: a coxswain trying to test steering strategies computationally,
  building in the open, with the validation and the failures both
  published in the repository.

## 14. An on-water seat (legs) time course against time *(added 2026-11-02; no target yet, nothing drafted; a cost decision for the user)*

SOURCES §213–214. The research body's legs are the ergometer keyframes'; the only population on-water leg course in hand
([K05] Fig. 1) is timed through the handle speed and moves rung 2's IVV the wrong way for one athlete. Open papers give
landmarks only (McBride & Elliott; Kleshnev 2007; BioRow RBN 2026/03's summary), and the athletes span them widely.

Wanted: an averaged seat position or velocity trace against normalised time, on water, by boat type and stroke rate
(sculling at 30–34 spm first). The source that has it is BioRow's database (Kleshnev); the newsletter's full text and
figures are for paying members (biorow.com/membership). Options: a membership (cost: the user's decision), or a request
to Dr Kleshnev for the averaged curves for research use (his data are commercial; he may decline or ask for a fee).

## 15. Oar stiffness: the inboard of a scull, and a sweep oar's on-water bend *(added 2026-11-03; no target yet, nothing drafted)*

SOURCES §217. The scull's outboard stiffness is now measured ([L14], EI ≈ 2100 N·m² medium), but:

1. **The inboard (handle to pin) is unmeasured.** At the outboard's EI a uniform inboard bends ~5 cm at 500 N, which
   would be part of the athletes' fitted 11–14 cm "chain stretch" (§210, CALIBRATION_REGISTER). Wanted: a scull's
   inboard deflection under a handle load with the oar held at the pin, or EI along the whole shaft. Candidates:
   Concept2's engineering data (they test at the neck only in their spec), or a bench measurement on one of the
   club's sculls (a weight, a clamp at the button, a ruler: cheap).
2. *(Stiffness found 2026-11-06: Prinsen & Wilkins 1986 measured a sweep shaft's EI at 8000 N·m², which Concept2's
   spec reproduces; SOURCES §221. The on-water bend trace is still wanted as a dynamic check.)* **A sweep oar's bend on
   water at race load**, to test the sweep law that fails at the finish (§217: the model's blade
   lags 20–38° into the finish). The FlexOmega system measures on-water bending moments (Ungricht et al. 2023,
   validated); Sliasas's model reports the blade lagging the oarlock for ~45 % of the drive and then leading. Wanted:
   blade (or tip) deflection against oar angle through the drive for a sweep oar at racing rate.
3. **Rowing's handle force–velocity, full texts** (§218: the crew's force–velocity option uses abstract-level numbers).
   Sprague et al. (2007), *Med. Sci. Sports Exerc.* (11 collegiate men, inertial ergometer); the Concept2 study of 59
   rowers (F0 1322 ± 258 N, V0 3.50 ± 0.33 m/s); the on-water force–velocity study (linear, median R² 0.96, V0 31 %
   higher than on the ergometer). Wanted: whether "velocity" is the drive's mean handle speed or instantaneous, the
   slope at submaximal effort, and V0 on water. Open copies first (standing permission); a request only if none exist.
   *2026-11-05:* Sprague et al. 2007 found open and downloaded; the on-water study identified (Nordez, Delhaye,
   Teissier, Colloud, Peyrot & Samozino 2025, Sports Biomech. 24(9) 2750–2765) and requested from Nordez; Tullis &
   Galipeau 2020 (ISEA, open: a Hill force–velocity–length athlete coupled to the ergometer) read.
   *2026-11-07: answered.* Nordez sent the full text (`data/local/literature/nordez2025_onwater_fv/`): velocity is the
   drive-averaged handle speed (gate rate × inboard), force summed over both gates; on water F0 971 N, **V0 4.53 m/s**;
   the same rowers on a Concept2 V0 3.14 m/s (SOURCES §222). The submaximal slope remains unmeasured.

**Paper-copy requests sent 2026-11-05** (from the project Gmail, user approved; watched in
`data/local/outreach/gmail_threads.json`): Nordez (on-water F–v, 2025); Tullis (Sliasas & Tullis 2011, shaft bending);
Barré (Barré & Kobus 2010, §12); McGregor (Buckeridge, Bull & McGregor 2015; Buckeridge et al. 2016 stretcher height);
Lintmeijer (2017 power, 2018 centre of mass); Caplan (Caplan & Gardner 2005 stretcher height).
*Answered:* Nordez (2026-11-05, full text) and McGregor (2026-11-06, both papers) — in `data/local/literature/`
(`nordez2025_onwater_fv`, `buckeridge2015_lowback`, `buckeridge2016_stretcher`). Also received unrequested: Hase et al.
2002 (JSME Int. J. C 45(4), whole-body musculoskeletal ergometer model; `hase2002_rowing_msk`). Waiting: Tullis, Barré,
Lintmeijer, Caplan (follow-up after 14 days).

## 20. Lake Sammamish fog: free data sources *(added 2026-12-03; all four sent 2026-12-03 from Gmail after the user's approval)*

The fog model's weakest point is fog truth at the north end, especially when the fog lifts: on 2026-12-02 the river station stayed saturated until 10:00 while the fog cleared by 8:30. The plan, with the sign-ups only the user can do (WSDOT access code, Synoptic open access, MADIS application, Netatmo developer app, optionally PurpleAir) and a crew fog log, is in `data/local/reports/Free fog data around Lake Sammamish.md`.

| § | To | Ask | Status |
|---|---|---|---|
| 20a | King County lakes team (lake-buoy program; program address) | Machine-readable 15-min buoy met feed; time zone of the stamps (PDT all year?); QC'd met archive; winter deployment | sent 2026-12-03; **answered 2026-12-04**: no machine-readable feed (Data.aspx is the route); stamps PDT all year, confirmed (the relay already assumes it; they may fix it upstream and will say); the supplemental data is the QC'd archive (monthly, against UW and the airport); the buoy's wind can disagree with conditions ashore, cause unknown, so cross-check regional stations; out year-round, buoy replaced Jan/Feb 2027 (same parameters, no long outage expected) |
| 20b | Marymoor RC Club, website and IT role | OK for the field camera use already made (numbers only); older time-lapses; field station (WU KWAREDMO390) to CWOP, or its history | sent 2026-12-03; **answered 2026-12-09**: camera use OK; nightly time-lapse is overwritten, about a week of 2-minute JPEGs on the club's Pi offered as a zip (accepted 2026-12-11, asked whether 03:00-11:00 frames could be kept a month or two); the field station is already on CWOP/MADIS as GW8062, the station the fog forecast already uses; the club would like the forecast in return |
| 20c | Lake Sammamish State Park | OK to sample the boat-launch camera (numbers only); refresh rate; archive | sent 2026-12-03 |
| 20d | UW Atmospheric Sciences real-time WRF (the contacts on its information page) | Archived 1⅓ km output over the lake, fog seasons: 2 m T/RH, 10 m wind, PBL height, near-surface cloud water, lake temperature | sent 2026-12-03 |
| 20e | MADIS Support (NOAA NCEP), after the online application failed at its CAPTCHA | Account by email: real-time and archive; METAR, Integrated Mesonet, 1-min ASOS, Profiles at Airports, Hydrological Surface; password access from cloud jobs with changing addresses | sent 2026-12-05; **answered 2026-12-07**: public anonymous access only (no account); FTP ended April 2026; HTTPS files at madis-data.ncep.noaa.gov/madisPublic1/data/ (archive by date, 2001 on: LDAD mesonet/rwis/hfmetar hourly netCDF, ~25 MB per hour nationwide; point/acarsProfiles for aircraft profiles); public Text/XML viewer (madisPublic1/cgi-bin/madisXmlPublicDir) answers archive times for a lat/lon box (3 h per query, ~40 KB, ~30 s server time); 1-min ASOS restricted (5-min public). The public mesonet carries all the lakes' CWOP stations (incl. D3422, the Whatcom lake stations) and WSDOT road stations via MesoWest (TSAMI Lake Samish, TSUNS). `research/lakes/madis_archive.py` pulls a lake's box slowly (kill switch data/local/madis/STOP); Sammamish fog seasons started 2026-12-07 |

## 21. A. H. Day, I. Campbell, D. Clelland & J. Cichowicz — University of Strathclyde *(added 2026-12-07; sent 2026-12-07)*

**What.** The full text of Day, Campbell, Clelland & Cichowicz (2011), *An experimental study of unsteady
hydrodynamics of a single scull*, Proc. IMechE Part M (J. Engineering for the Maritime Environment) 225(3):282–294,
doi:10.1177/1475090211406775 (journal checked against Crossref 2026-12-07; earlier pages and SOURCES §291 say "Part P"). In particular the full-scale single's **steady** towing-tank resistance curve (absolute
N against speed, with displacement and water temperature), and what the abstract's "unsteady effects add around 3
per cent to the total mean resistance" is measured against.

**Why.** The still-air audit ([chapter 1 §1.7](model/01_hull_and_water.md#17-air); SOURCES §291). The research
hull is built from water-only sources and charges no still air, so whether the model carries a single's real total
drag needs an absolute full-scale steady curve. [D11] (in hand) reports the unsteady comparisons, not a steady curve.
Also H64 (the unsteady viscous excess, a candidate).

**Record.** The paper is paywalled and open copies refused automated fetches. The 2026-09-19 request to the same
group (§5) used an address that may be dead; the current address was taken from the University of Strathclyde's
research portal. Drafted 2026-12-07 on the user's request; **sent 2026-12-07 with the user's approval** (Gmail thread
1a251ffdd92a395e). Follow-up after 2026-12-21, drafted only. Meanwhile a library copy would answer it.

## 22. A single scull's air load: a measured wind effect, and a rower's body drag area *(added 2026-12-09; no target yet, nothing drafted)*

**Update 2026-12-11 (SOURCES §306):** (b) bracketed from the literature: Hoerner's seated man, 0.57 m² (via Coppel 2010 eq. 5.3), and an upright cyclist's body measured at 0.193 m² (Blocken et al. 2013), with in-line sheltering from the same source. The single comes out at 8.4–15.4 % of its water drag, so the still-air decision no longer waits on this request. Still useful: (a), a measured wind effect on a single; a rower's own body measured in rowing posture.

**Update 2026-12-11 (SOURCES §307):** Rowing Australia halves Filter's wind corrections in its trials (Binnie et al. 2023). For (a), the target is Holt et al. (2022, Scand. J. Med. Sci. Sports 32:710, paywalled); a copy and its headwind coefficient were requested of A. Holt, **sent 2026-12-11** with the user's approval: its headwind coefficient at known power, from 45 instrumented races. Also wanted: Lazauskas (1997, Adelaide report L9702), the basis of the seated-man figure. His site refuses automated clients and no published address was found, so the user is to supply it. Bennema (2023, Princeton ORFE senior thesis; restricted): a request to the adviser, J. Klusowski (address from his Princeton CV), was **sent 2026-12-11** with the user's approval.

**What.** Any of: (a) a single's speed against a measured wind at known power (GPS, power meter, an anemometer on the
boat or the bank), so the wind's effect on a single is measured rather than inferred; (b) a wind-tunnel or CFD drag
area of a seated rower at the recovery and drive postures (bottom-up, not a share of a total); (c) the method behind
Filter's (2009) 2000 m wind table (constant power, or not).

**Why.** H67 (SOURCES §301): Filter's table asks a single for 2–3 × the 13 % class-average still-air share
`AeroModel.calibrate` gives every boat, and the oars in strips carry less than their 50 % lump. Whether still air is
charged (the user's decision, STATUS item 5) turns on the single's total air area, which no source gives by itself.

**Also wanted:** the Southampton calculation of the blade's air drag and early squaring's cost that Kleshnev reports
(RBN 2006/04, 2009/12; possibly M. Findlay's EngD work): its method and coefficients, for §303–304's comparison
(asked of Kleshnev, **sent 2026-12-10** in his thread, with the user's approval). **Answered 2026-12-11** (SOURCES §308): 2006/04 rests on Findlay's figures, probably private communication (Findlay & Turnock 2010, which he attached, has no oar air drag); 2009/12 refers to Filter's lecture, which holds no squaring calculation. Still wanted: Findlay's Southampton EngD thesis or the ISEA 2008 bumps paper (oar air drag in the model); Southampton's repository refuses automated clients, so the user would have to open it. Requested of Prof. Turnock (cc Findlay's 2010 address), **sent 2026-12-11** with the user's approval. Classical low-aspect-ratio plate
data: **Winter (1936, NACA TM 798) obtained 2026-12-10** and used as the third laboratory (§305); Flachsbart still
wanted, and any AR 1.5–2 plate data through stall (Mueller & Torres's markers for these cannot be separated, §305).
(Mueller & Torres's report: received 2026-12-09, §303.)

