# Project status

*Rewritten 2026-12-07 (SOURCES §296), replacing a version last fully reviewed 2026-10-25 whose cells had grown by
appending. This page is the one-page answer to "where are we, and what is next". Keep every cell short: detail
belongs in the document a row links to. When a row changes, rewrite the cell; do not append to it. The previous
text is in git history.*

**The project.** A rowing-shell simulator with full 6-DOF rigid-body dynamics, a released trainer, and an offline
physics programme. It is written toward a **stochastic** optimal-control problem on the Charles: uncertain stream,
crew, friction and temperature, with the deterministic path as the prerequisite. A second line of work studies
coxing itself: what a coxswain's calls do to the boat. A third, the race-day product, turns the model and the river
data into pages for the club's crews.

**Finding things.** [docs/README.md](README.md) is the map of all documents. The research model's equations,
parameters and figures are in [docs/model/](model/README.md). Finished work is in TRACKING's **Done** list: check it
before starting anything.

---

## 1. At a glance

| workstream | state | last change | next |
|---|---|---|---|
| **Released trainer** | v0.13 (2026-09-11) on the frozen `shipped` profile. No research change reaches it without a scorecard that justifies promotion | 2026-09-26 (leg-mass placement, research only) | nothing scheduled |
| **Research model** | Rung 2: a rower whose stroke its own body generates, a dynamic flexible oar and a cross-flow blade. **Validation ladder 27 criteria, 0 fail, 0 expected fail**, baseline recorded ([chapter 5](model/05_validation.md)) | 2026-12-07: recovery handover located inside its step (§291) | the muscle layer below; stage B |
| **Muscle layer** (diagnostic) | The muscle check and the EMG timing gate run on the ladder's own stroke. [CR06] feasible; [BR24]'s hip needs 1.33× his group's mean strength. Shoulder timing passes; trunk ~100 ms late; knee early ([chapter 4](model/04_muscles.md)) | 2026-12-07: elbow end range sourced (§294); trunk serial-or-hybrid answered (§296) | a self-consistent trunk (pelvis segment), once a lumbar strength is sourced |
| **Charles trajectory optimisation** | The deterministic receding-horizon leg is stalled near 409 m (since 2026-09-13). The race-day line work carries it: a Radau-collocation racing line (`line_ocp.py`) | 2026-10-22 | the Cambridge-side corridor (decided 2026-10-21, not built); then the stochastic problem |
| **Race-day product** | HOCR 2026 raced 17 Oct; post-race analysis done. Cards, reviews and site run on the research depth term | 2026-10-25 | retro actions in [RACEDAY](RACEDAY.md) |
| **Lake pages** (Whatcom, Sammamish) | Live stations via the Cloudflare relay. North-end fog nowcast, field camera, wind correction refitted (S22) | 2026-12-07 | in progress in a separate session ([TRACKING](TRACKING.md), lake rows) |
| **Coxing research** | Review "What makes a call work?" and paper "What the boat answers": 13 coded sessions, two coxswains. Power calls raise rate (+0.11 spm, p 0.005); a push's build-up is the boat's inertia | 2026-10-31 (§197) | more synchronised audio and boat logs ([coxswain_performance](coxswain_performance.md)) |
| **Outreach** | Open: Perreault (girdle stiffness, sent 12-06), Day et al. (towing-tank paper, sent 12-07), Barré (11-05) | 2026-12-07 | follow-ups drafted after 14 days, sent only with approval ([DATA_REQUESTS](DATA_REQUESTS.md)) |

**Tests.** Fast lane (`pytest -m "not slow"`): see §6 for the latest run.

---

## 2. The research model against the two athletes

Rung 2 rows freely. Nothing is fitted to either athlete. The ladder's own numbers (§291):

| | [CR06], single sculler | [BR24], stronger athlete | band |
|---|---|---|---|
| mean speed, model vs measured | 4.155 vs 4.191 m/s (−0.9 %) | 4.753 vs 4.641 m/s (+2.4 %) | ±3 % |
| IVV, model vs measured | 52.2 vs 49.4 % | 48.4 vs 49.1 % | ±7.5 / ±6.7 pt |
| handle power, model vs measured | 258 vs 261 W | 413 vs 432 W | ±10 % |
| peak force on BioRow's lever | — | 455 vs 424 N | ±15 % |

![Each criterion's share of its band](figures/validation_ladder_bands.png)

---

## 3. Open problems, in priority order

| # | problem | why it matters | where it stands | document |
|---|---|---|---|---|
| 1 | **The trunk's muscles are not self-consistent.** Hip and lumbar joint are lumped; the lumbar passive moment is credited at the hip | The user's direction: keep the physics self-consistent. The credit carries the trunk's EMG timing | Answered in principle (serial skeleton, loaded pelvis, hybrid muscles). Needs a lumbar extension strength and the L5/S1 offset | [ch. 4 §4.8.1](model/04_muscles.md); DATA_REQUESTS #13.5 |
| 2 | **[BR24]'s hip strength** (1.33× mean) at catch angles past Anderson's tested range | Decides whether the generated stroke is humanly feasible for the stronger athlete | Strength measured at deep hip flexion is wanted | DATA_REQUESTS #13 |
| 3 | **Stage B: the arm draw as an output** (the elbow as the coordinate joining trunk clock and oar angle) | The elbow muscles follow a prescribed draw, so their timing is not yet a test | Elbow end range sourced (§294). Shoulder-extension strength has no source | [MULTI_CLOCK_BODY_PLAN](MULTI_CLOCK_BODY_PLAN.md); DATA_REQUESTS #13.4 |
| 4 | **The knee loads at the catch**, before the vasti fire | The legs' time course is still an input | Next joint to become an output after the trunk and arms | ch. 4 §4.7 |
| 5 | **The still-air audit**: the hull is built without air and the simulator charges only the air beyond still air | Whether the model carries a single's real water drag needs an absolute towing-tank curve (still air is ~13 % of total in [K13], "a few %" elsewhere) | Waiting on Day et al. 2011's full-scale steady towing data | DATA_REQUESTS #20; SOURCES §291 |
| 6 | **Crew boats are validated only by inference** | The Head of the Charles is raced in eights; every on-water criterion is a single | No like-for-like crew recording | ch. 5 §5.5 |
| 7 | **Promotion to the shipped trainer** | None of the research model's accuracy reaches players | Needs a scorecard case per change; `mean_handle_power` reads ~1.46× handle power and is a promotion decision | [PHYSICS_PROGRAMME](PHYSICS_PROGRAMME.md) |
| 8 | **The Charles optimisation** (receding horizon stalled; Route C does not converge) | The project's end goal | Unchanged since mid-September; the corridor is next | §1 row |

**Resolved since the 2026-10-25 review** (the old priorities 3.1–3.3):

- **IVV too large.** It was 61 % against 49 %. Now D2 passes on both athletes, at +2.7 / −0.7 pt (§228–291).
- **The crew driven by ergometer kinematics.** Replaced by the on-water population and then by the body-generated
  stroke (R2, §287).
- **The finish.** Blade extraction over BioRow's release slip (§235); recovery handed over at the release (§291).

Still carried, not re-checked since October: drive time is boat-dependent (singles 1.00 s at 32 spm against pairs'
0.75 s; five strict xfails).

---

## 4. Waiting on other people

| what | from | sent | blocks |
|---|---|---|---|
| shoulder-girdle stiffness under a 400–500 N pull | E. J. Perreault (Northwestern) | 2026-12-06; follow-up after 12-20 | the girdle compliance (B3) |
| the 2011 paper's full text: full-scale steady towing resistance | Day, Campbell, Clelland & Cichowicz | 2026-12-07; follow-up after 12-21 | the still-air audit (#5) |
| their 2010 paper | Barré & Kobus | 2026-11-05 | the blade-law paper's prior work |
| the rest (sent 2026-09-19, mostly unanswered) | see DATA_REQUESTS | | |

---

## 5. Decisions with the user

| decision | state |
|---|---|
| Build the self-consistent trunk (pelvis segment, muscles by the joints they cross) | direction given 2026-12-07; waits on a lumbar strength source |
| Tier 3 (the learned rower) | open: the user's call |
| The surrogate paper | on hold |

---

## 6. Housekeeping

- **Tests.** Fast lane (`pytest -m "not slow"`), 2026-12-07: **2240 passed**, 185 deselected (slow), 0 failed, in 12 min.
- **Wanted, not a priority.** Bridge approach clearance between control points; a stream field (discharge loaded,
  current uniform); crew fatigue over 4.8 km; a measured rudder-step heading trace from a coxed eight (25° buys
  3.8–4.8× what 5° does, against a coxswain's ~3×); visualising a whole leg.
