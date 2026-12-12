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
| **Muscle layer** (diagnostic) | The muscle check and the EMG timing gate run on the ladder's own stroke. Legs need little (knee 0.16 / 0.26). The upper body reads above untrained population means: shoulder 2.19 / 1.76 (Bober), lumbar 1.74 / 1.54 (Graves, in series), hip 0.95 / 1.33 held, 1.15 / 1.61 with Bober's knee-flexed fall-off. Shoulder timing passes; trunk ~100 ms late; knee early ([chapter 4](model/04_muscles.md)) | 2026-12-08: shoulder, lumbar, L5/S1 and the hip past 75° sourced from open copies (§297) | rowers' own strength norms (DATA_REQUESTS #13); the pelvis segment in the trunk simulator |
| **Charles trajectory optimisation** | The deterministic receding-horizon leg is stalled near 409 m (since 2026-09-13). The race-day line work carries it: a Radau-collocation racing line (`line_ocp.py`) | 2026-10-22 | the Cambridge-side corridor (decided 2026-10-21, not built); then the stochastic problem |
| **Race-day product** | HOCR 2026 raced 17 Oct; post-race analysis done. Cards, reviews and site run on the research depth term | 2026-10-25 | retro actions in [RACEDAY](RACEDAY.md) |
| **Lake pages** (Whatcom, Sammamish) | Live stations via the Cloudflare relay. North-end fog nowcast, field camera, wind correction refitted (S22) | 2026-12-07 | in progress in a separate session ([TRACKING](TRACKING.md), lake rows) |
| **Coxing research** | Review "What makes a call work?" and paper "What the boat answers": 13 coded sessions, two coxswains. Power calls raise rate (+0.11 spm, p 0.005); a push's build-up is the boat's inertia | 2026-10-31 (§197) | more synchronised audio and boat logs ([coxswain_performance](coxswain_performance.md)) |
| **Outreach** | Open: Perreault (girdle stiffness, sent 12-06), Barré (11-05). Day et al.'s paper obtained from the open copy (12-08), so no follow-up is due | 2026-12-08 | follow-ups drafted after 14 days, sent only with approval ([DATA_REQUESTS](DATA_REQUESTS.md)) |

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
| 1 | **The trunk's muscles are not self-consistent.** Hip and lumbar joint are lumped; the lumbar passive moment is credited at the hip | The user's direction: keep the physics self-consistent. The credit carries the trunk's EMG timing | Inputs sourced (§297: Dumas's L5/S1, Graves's lumbar strength). In series L5/S1 carries nearly the whole trunk moment and reads 1.74 / 1.54 × Graves's means. **Split on the ladder's stroke (§309):** each joint's excitation follows its own EMG, 150–180 ms late at both joints, so the lag is not lumping; L5/S1 is met only with rowers' 1.40 × strength. Next: the pelvis segment in the forward trunk simulator | [ch. 4 §4.8.1](model/04_muscles.md) |
| 2 | **The upper body's strength** (hip 1.15 / 1.61 with Bober's fall-off, lumbar 1.74 / 1.54, shoulder 2.19 / 1.76 × untrained means) | Decides whether the generated stroke is humanly feasible; no fit to two athletes | Rowers' own trunk, lumbar and shoulder extension norms are wanted | DATA_REQUESTS #13 |
| 3 | **Stage B: the arm draw as an output** (the elbow as the coordinate joining trunk clock and oar angle) | The elbow muscles follow a prescribed draw, so their timing is not yet a test | Elbow end range (§294) and shoulder strength (Bober, §297; women's ratio and speed shape assumed) sourced | [MULTI_CLOCK_BODY_PLAN](MULTI_CLOCK_BODY_PLAN.md) |
| 4 | **The knee loads at the catch**, before the vasti fire | The legs' time course is still an input | Next joint to become an output after the trunk and arms | ch. 4 §4.7 |
| 5 | **Still air: the user's decision.** The hull is built without air and the simulator charges only the air beyond still air | Day et al.'s tank (no rower, no air) matches the research hull's water drag within 3 % at racing speed (§297), so still air is genuinely missing: about 4–5 % of speed. **On the ladder (§298, what-if): 27 / 2 / 0**, [CR06]'s D1 −5.6 % and D5 0.054 fail; [BR24] +2.4 → −2.6 %. **The oars now in strips (§301, `oar_air`, off):** 0.47 of the lump's share, a recovery load (§304); with still air [CR06] −5.2 %, still 2 fail. **A single's own air area, sourced from its parts (§306):** 8.4–15.4 % of its water drag (an upright cyclist's body to Hoerner's seated man), so not Filter's table's 2–3 × (H67 not supported); the what-if's 9.3 % sits inside it. [CR06] fails at every sourced value (D1 ≈ −4.8 % at the lower bound); it passes only below ≈ 4.5 %, less than the hull and oars alone | **For the user:** charge still air with a new expected failure on [CR06] (D1, D5), or leave it uncharged. The user (2026-12-11), tentatively: the lower bound (an upright cyclist's body) looks close; Lazauskas's (1997) report, supplied by the user, is to be read for the seated-man figure's basis | ch. 1 §1.7; SOURCES §297, §298, §301, §302, §304, §305, §306 |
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
| ~~the 2011 paper's full text~~ | Day, Campbell, Clelland & Cichowicz | obtained from the open copy 2026-12-08; no follow-up | — |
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
