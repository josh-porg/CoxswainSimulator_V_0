> **Archived 2026-12-07.** This is the coxing study's running log as it stood from 2026-09-21 to 2026-10-24, kept verbatim except for one personal name, redacted: the literature notes, the first paper's analyses (races 1–3), its production notes, the freeze on 2026-09-23 and the joint-process reframing, and OKID/ERA. The current reference is [coxswain_performance](../coxswain_performance.md); later work is in SOURCES §194–197. Links in this file are relative to docs/ and may need `../`.

# The coxswain as the performer

Notes on the literature about what a coxswain actually *does*, and what
this project could build to train it.

Everything else in this repository answers "what is true about the boat".
This file is about the gap between that and the job, because the job is a
real-time verbal performance and the physics is only its raw material.

---

## Nugent, De Toledo, Myers & Kearney (2025)
### *What do elite rowing coxswains say during races?*
International Journal of Sports Science & Coaching 20(5), 2109–2117

Thematic analysis of eight elite cox recordings (World Championships,
U23s, World Cup, Henley semis and finals, 2011–2022). Six crews won,
two came second. Five male coxes, three female. Races 5:31–7:36.

### The numbers worth memorising

| | |
|---|---|
| **Call rate** | **32 per minute — one every 1.9 s** |
| Technical calls | 40.4% |
| Motivational calls | 38.6% |
| Tactical calls | 21% |
| Directed at the whole crew | 94% |

The call rate is the striking one. Nugent compares it directly: boxing
coaches manage **8 statements per minute** in the break between rounds;
basketball coaches **2.54 per possession**. A coxswain talks at four
times a boxing corner and does it for six minutes without stopping.
There is essentially **no silence in an elite race**.

That reframes the coxswain's problem. It is not "what should I say", it
is **"I have ~190 slots in a six-minute race and a hard limit on how much
a working crew can absorb"** — Nugent explicitly raises overload as the
tension: enough direction without saturating the athletes.

### Attentional focus — where practice departs from the evidence

This is the finding with the most leverage, and it is a *criticism* of
elite practice rather than an endorsement.

| focus type | definition | examples from the tapes |
|---|---|---|
| **Internal (IF)** | the body movement itself | 'legs down', 'hands up', 'on the heels', 'through the toes' |
| **External (EF)** | the effect of the movement on the environment | 'blades in', 'footplate', 'in and on through the front' |
| **Holistic (HF)** | the general feel | 'stay loose', 'rhythm', 'squeeze', 'long', 'stay clean' |

**Every cox in the study used IF cues heavily. EF cues had limited use.**

And the motor-learning literature (Wulf) is consistent that **EF and HF
outperform IF** across tasks, skill levels and ages. Neumann's rowing
study found the best 2000 m ergometer performance in a group *switching*
between IF and EF every 250 m — better than either alone. Schücker found
IF cues *raised* VO₂ at the same work, i.e. worse movement economy.

Nugent's own words: the coxes' heavy IF use "appears to conflict with
guidance from research."

**This is a directly actionable gap.** Elite coxes are not necessarily
optimal — they are elite at everything else. A cox who deliberately
shifted the IF/EF/HF mix, or who switched systematically the way
Neumann's best group did, would be doing something the tapes show elite
coxes are not doing.

Two honest caveats. Rowing is cyclic and continuous, unlike the discrete
tasks (putting, darts, jumping) most attentional-focus research uses, and
Nugent flags that the evidence may not transfer cleanly. And the IF calls
cluster on the legs — which is where 45% of propulsive force is generated
(32% trunk, 23% arms), so the cox's attention is at least aimed at the
right part of the stroke.

### Delivery — the part that is craft

**Calls are timed to the phase of the stroke.** 'Sharp' at the catch.
'Legs, hips' during the drive. Some calls deliberately span two phases —
'legs' spoken on the drive, 'there' on the finish. This is not decoration;
it is how eight people are made to change something simultaneously.

**Tone is an instrument.** Quiet → loud, elongation, repetition. C5,
transcribed:

> *Coming up on the ¼ mile, stay loose, stay relaxed [quiet], stay
> relaxed, stay relaxed, yeah boys [loud], coming up on the rhythm call
> [quiet], loose [quiet and elongated], there [loud], there, there, there
> [increasing in tone and elongated].*

**Tactical changes are always prepared, never sprung.** The pattern is
consistent across every cox: `'ready?'` → `'in two, in one'` → `'go'` /
`'now'`. Eight people cannot change together off an unannounced call.

**Position is given constantly**, and followed by its trend: 'we're
coming back with the Americans', 'moving out to 2 lengths clear', 'still
sitting on that bow ball'. Raw position without the trend is not what
elite coxes give.

**Boat metrics are quoted directly**: '36 and a half', 'you're on 1:18',
'still on 1:30's'. Rate and split, spoken as numbers.

**Chiding exists but is a minority.** Mostly positive; a few coxes used
'everyone the rate has dropped', 'heads in the boat', 'bow pair you need
to empty it right here'.

---

## What this project can build from it

The physics side of this repository now knows a great deal that a
coxswain could act on. The gap is that **none of it is delivered in the
form the job actually takes**: a call, timed to a stroke phase, chosen
against a 32-per-minute budget.

### 1. Call-value ranking — the one nothing else can do

Every lever in `scripts/time_budget.py` is priced in seconds. Nugent
shows the cox has ~190 slots per race. Nobody has ever asked **which
call is worth the most seconds**, because until now nobody had both
halves.

A first cut, straight from the measured levers:

| what a call could change | worth |
|---|---|
| blade depth (90 mm → optimum) | **57 s** |
| the racing line | 14 s |
| running the boat smoothly | ~18 s |
| taking the Cambridge arch | 1.8 s |
| rate, at constant power | unresolved — see `muscle.py` |
| seat order, rig | **0.03–0.5 s — never worth a call** |

This is not a script to read out. It is a *training* tool: it says which
technical calls have physical consequences worth the airtime, and which
are habits.

### 2. Cue-mix analysis from real recordings

`coxbox_gps manual.pdf` is in the corpus, so recordings exist. Nugent's
coding framework (their Table 1) is directly implementable: classify
calls as IF / EF / HF, technical / motivational / tactical, crew /
individual / section.

Feed in a recording, get back the mix against the elite baseline
(40/39/21) and, more usefully, **the IF:EF ratio against what the motor
learning literature recommends**. That is a measurable, trainable number
that no coxswain currently has.

### 3. Phase-timed call rehearsal

The simulator already produces the stroke cycle and `render3d.py` already
puts the camera at the coxswain's eye. Combining them gives a drill:
the boat runs, and the trainee places calls against the actual catch,
drive and finish. Scored on phase accuracy — which Nugent shows is what
elite coxes do and nobody is taught explicitly.

### 4. Race-day decision rehearsal

Already half-built. `scripts/powerhouse.py`, `scripts/wind_maps.py`,
`scripts/water_level.py` and `coxswain/river/stations.py` between them can
pose a real question — *"KBOS reads 250° at 6 m/s, the river is 0.3 m
low, which arch at Western Avenue?"* — and score the answer against the
optimiser. The scenarios exist; what is missing is the quiz around them.

### 5. The steering-cost feedback loop

`scripts/mpc_tune.py` established that **tighter tracking is slower** —
holding the line to the last centimetre costs more helm than the
centimetres are worth. That is a genuinely counter-intuitive coaching
point and it is measurable per-race from a GPS trace: how much did this
coxswain's steering actually cost, in seconds?

---

## Research gaps worth the project's attention

**Nobody has measured what a call is worth.** Nugent counts and classifies
calls; no study connects a call to a change in boat speed. With
instrumented boats and a physics model this is answerable and would be
genuinely new.

**Attentional focus has not been studied in coxed boats.** Nugent says so
explicitly. Every IF/EF study cited is on ergometers or solo athletes. The
cox is delivering cues to eight people simultaneously who cannot see the
direction of travel — a condition none of the underlying research covers.

**The overload threshold is unquantified.** 32 calls/minute is what elite
coxes do; nobody knows whether it is optimal, or where the crew stops
processing. This is the single most useful thing that could be measured
for coxswain education.

**Steering cost is unmeasured in the field.** This project can now compute
it. No published work quantifies how many seconds a coxswain's line
actually costs against the optimum.

## Still missing from the corpus

**"Coxswains Are Performers Too: Mental Skills Training"** is not in the
rowing directory — `Coaching-the-Coxswain-EXTRACT.pdf` is Dommert's
coach-facing guide and `Coxswain-Evaluations-2.0.pdf` is an evaluation
form. The mental-skills paper needs adding before it can be read.

## What a call is worth — measured, and bounded

The gap above ("nobody has measured what a call is worth") is now partly
closed. One masters head race, 4050 m and 576 strokes, with the coxswain's
speech synchronised to stroke-by-stroke GPS through their own spoken split
callouts. Crews are referred to generically throughout; no raw recording or
sheet data lives in this repository.

**The headline is an upper bound, not an effect.** With theme measures that
pass cross-validation, peak responses are under 0.6 mm/s per unit of theme
intensity, and the model explains 6.0% of stroke-scale speed variance.
Motivational and tactical peak at one stroke with intervals excluding zero;
technical is negative throughout with an interval spanning zero.

**Dropping the three-theme taxonomy changes nothing.** The buckets are
inherited from thematic work and may not be the axis along which calls
differ in effect. An unconstrained elastic net over all 55 unigrams and
bigrams occurring six or more times selected **0 phrases**, out-of-sample
R2 = -0.010. A first run without controls selected "we" (+100 mm/s) and
"at" (+68 mm/s); both are proxies for how much the coxswain is talking at
all, and partialling out speech density removes them. So the finer-grained
question — which specific calls work — is not answerable from one race by
either a theme model or a phrase model.

**Why, and what it would take.** Stroke-scale speed noise is 57.7 mm/s after
detrending, against a theme intensity of 1.35 per stroke: a per-stroke
signal-to-noise ratio of order 1e-2. Power by injection into the observed
design matrix, with the false-positive rate verified at 2.0-4.5% against a
nominal 5%:

| true effect | 1 race | 3 | 6 | 12 | 24 |
|---|---|---|---|---|---|
| 0.5 mm/s | 6% | 6% | 12% | 18% | 32% |
| 1.0 mm/s | 8% | 16% | 27% | 44% | 77% |
| 2.0 mm/s | 18% | 46% | 71% | 98% | 100% |
| 4.0 mm/s | 62% | 98% | 100% | 100% | 100% |
| 8.0 mm/s | 100% | 100% | 100% | 100% | 100% |

One race excludes per-unit effects of 8 mm/s and larger. It says almost
nothing about effects the size actually observed: 24 races still reach only
32% power at 0.5 mm/s. **Eighty per cent power needs roughly 2 mm/s at 6-12
races, or 1 mm/s at 24** — and that is optimistic, because the simulation
replicates one design matrix and so carries no between-race heterogeneity.

This is the concrete data ask: 6-24 races with audio synchronised to speed,
rate and position. Cox-box and CoxOrb class devices already log all of it
simultaneously, so a corpus is a retention-policy question rather than a
hardware one. No public dataset pairs the two; it has to come from a squad.

**Four methods that looked fine and were not.** Each produced a confident
wrong answer and none was visible without validation: rolling automatic
captions duplicate 12-39% of words; caption punctuation differs so severely
between corpora (26.2 sentence marks per 100 words versus 0.0-0.6) that
sentence segmentation is not comparable; fixed windows attribute each call
its neighbours' effect, inflating estimates about sixfold; and single-label
coding of overlapping speech is ill-posed, giving a classifier at 0.506
accuracy against a 0.388 majority baseline. Replacing the classifier with
continuous per-theme intensity passed (technical AUC 0.920 by lexicon,
motivational 0.798 and tactical 0.790 learned).

Written up as `paper.tex` for *Int J Sports Sci Coach* (SAGE), six pages.

### Functional categories beat the themes — catch calls

The three themes pool calls that do different jobs; a catch call and a ratio
call are both "technical". Re-cutting the transcript into eight functional
categories a coach distinguishes (power, catch, finish, length, ratio,
rate, motivational, tactical), with terms taken from the race's own
vocabulary, changes the answer.

As an ensemble it still fails: in-sample R2 0.240 against the themes' 0.060,
but blocked out-of-sample R2 **-0.059**, worse than a shifted control at
-0.020. Five categories had pointwise intervals excluding zero and none
survived a family-wise threshold. That in-sample number is the same trap the
unvalidated classifier set.

**One category is real.** Fitted alone, catch calls score out-of-sample
R2 **+0.084**, the only positive of the eight (next best is 0.000). Matched
null of 500 circular shifts maxes at +0.039; corrected for picking the best
of eight, **p = 0.040**. Peak **-9.7 mm/s at lag 21 strokes**, and it is not
a detrending artifact:

| detrend | OOS R2 | null 95th | peak |
|---|---|---|---|
| 31-stroke MA | -0.002 | +0.012 | -7.4 |
| 61-stroke MA | +0.084 | +0.028 | -9.7 |
| 101-stroke MA | +0.103 | +0.019 | -10.9 |
| 151-stroke MA | +0.094 | +0.017 | -11.0 |
| linear | +0.058 | +0.005 | -11.1 |

The 31-stroke window is the only one that removes it, which is what should
happen — that filter attenuates the timescale the effect lives on. The 21
calls fall at 17 strokes in 12 groups across all four quarters of the race,
so it is not one coincidence; but leave-one-out shows a single call carrying
47.5% of the score.

**Do not read the sign causally.** The likelier account is that the coxswain
calls the catch when they can see it going, and what they saw continues for
the next twenty strokes. A marker of trouble, not necessarily a cause.

The methodological point is independent of that: -10 mm/s is an order of
magnitude above the theme peaks and, per the power table above, comfortably
inside what one race resolves. It was invisible at theme level because
averaging it with ratio, rate, length and finish diluted it to the -1.6 mm/s
the technical theme reported with an interval spanning zero. **Where an
effect lives at a finer grain than the coding scheme, the coding scheme
destroys it.**

### Elite n>1: World Rowing broadcast telemetry, partially usable

World Rowing cox recordings are dubbed over broadcast footage carrying a
live overlay: race clock, leader distance, and per-crew speed in km/h to
0.1 (0.028 m/s, whose quantisation noise is 7x below the stroke-scale noise,
so not a limiting factor). The crew being coxed is highlighted. This is real
synchronised speed-plus-audio data.

The limit is coverage. On the 2022 World Cup III women's eight A-final the
SPEED table is present for **18% of the race**, in three runs of 26, 23 and
18 s. Too fragmentary for impulse responses on that video. Other recordings
have not yet been scanned, and the scan is cheap.

Official World Rowing race data (speed and rate every 50 m, rounded to
0.1 m/s) is not a substitute: the rounding is tolerable but 50 m is about
8-10 strokes, which destroys the short lags entirely.

### Unsupervised clustering: null, and the reason is sample size

Hand-built categories risk finding what was put in, so the transcript was
asked to group its own calls: TF-IDF over 8-word windows, k-means at
k = 4, 6, 8, 10, speed playing no part in forming the clusters. Each
cluster's impulse response was then fitted and scored by blocked
out-of-sample R2 against a matched circular-shift null, with the best
cluster compared to the best-of-k null distribution.

**Nothing at any k.** Strongest was k=8, cluster of 203 windows, OOS R2
+0.019 against a best-of-k null 95th of +0.044, p = 0.267.

The diagnostic is the useful part. Catch terms appear in only 24 of 453
windows; at k=8 they scatter across seven clusters and are at most 13% of
any one. **No cluster is a catch cluster.** Clustering groups by dominant
vocabulary, so a call type too rare to form its own cluster is diluted
below detection — which is exactly what happened to the one effect that a
pure hand-built series did find. This is a statement about how much speech
one race contains, not about clustering.

### Elite recordings surveyed — telemetry does not exist at the needed resolution

All six identified elite cox recordings checked:

| recording | footage | telemetry |
|---|---|---|
| 2022 World Cup III W8+ (CAN) | broadcast | speed km/h + clock + distance, **18% of race** |
| U23 2021 GB M8+ | broadcast | race clock only |
| 2011 Worlds LM8+ AUS | broadcast | none |
| Henley Thames v Barge | onboard bow cam | none (course boom visible) |
| Henley 2022 Leander v Yale | onboard + broadcast | none |
| Henley Women's Varsity 8+ | onboard | none |

Only one carries speed, and only in runs of 26, 23 and 18 s. **A fragment
shorter than the impulse response cannot estimate one, however many are
pooled** — so broadcast telemetry cannot supply n>1 for this analysis at
any collection effort. Official 50 m race data averages 8–10 strokes and
removes the short lags. The corpus has to be recorded, not found.

### Can boat speed be recovered from cox-POV video? Tested against GPS: no

If speed could be extracted from onboard video, every cox-POV recording
becomes an n>1 datapoint. The case race is the ideal test bed because it
has **both** the video and CoxBox GPS for the same 576 strokes, so any
optical estimate can be scored against truth rather than assumed.

**Important:** the camera is head-mounted, not boat-mounted. The IMU and
the image therefore describe the coxswain's head, not the hull.

Four approaches, all scored against per-stroke GPS:

| method | best r2 vs GPS | configs tried |
|---|---|---|
| optical flow magnitude, water patches | 0.061 | 15 |
| head IMU surge, rotated to world + integrated | 0.039 | 9 |
| flow de-rotated by IMU angular velocity | 0.000 | 9 |
| flow divergence (rotation-invariant) + low-pass | 0.051 | 20 |

Every figure is the best of many configurations and so is inflated; the
honest expectation is lower. Speed is the *dependent variable* in the
impulse-response analysis, so measurement noise enters directly. Against
effects of 0.5-10 mm/s on a stroke-scale sd of 58 mm/s, an r2 of 0.05
is not usable — it would swamp everything the analysis is looking for.

The DJI Osmo Action files do carry a per-frame telemetry track
(`DJI meta`, protobuf `dvtm_ac203`, 29.97 Hz): unit orientation quaternion
and 3-axis accelerometer, verified by gravity landing on world -Z at
-1.006 g. **No GPS** — the camera was not paired to a GPS source. The IMU
is real and clean; it simply measures the wrong body.

The "reference a position from a frame and integrate" route (tracking a
fixed part of the hull to separate head motion from boat motion) remains
untried and is the one optical avenue not yet closed. It is a harder
computer-vision problem than anything above, and it would still need
ground truth to validate.

**Conclusion: video alone cannot supply n>1.** More cox-POV footage,
however much of it exists, does not help without paired boat data.

### Head IMU: stroke detection works, rate and speed do not

The Osmo telemetry is head motion, but the whole boat surges each stroke,
so the rhythm survives. Scored against the CoxBox for all 576 strokes:

| quantity | result | usable? |
|---|---|---|
| stroke **events** | 577 detected vs 576 true, 97% matched, median timing error **0.127 s** | **yes** |
| stroke **rate**, per stroke | r2 0.040, error sd 2.31 spm | no |
| stroke rate, 11-stroke smoothed | r2 0.337, error sd 0.95 spm vs signal sd 0.87 | no |
| surge **speed** | r2 0.039 (best of 9) | no |

Stroke detection is the one thing that transfers: any cox-POV recording
with this telemetry can be segmented into strokes and its speech aligned
to them, which solves synchronisation for free. But rate carries ±0.13 s
of timing jitter, which on a 2.0 s interval is ±2 spm — larger than the
1.70 spm of real rate variation. Smoothing plateaus with error still above
signal, so rate cannot serve as a response variable either.

Also tried and failed: **OCR of the CoxBox LCD**, which is visible in frame
throughout. The display is washed out by glare at an oblique angle; no
digits are recoverable at 1080p.

**Every route from video to a response variable is now closed**, each
tested against ground truth rather than assumed:

| route | verdict |
|---|---|
| broadcast telemetry overlay | 18% coverage, fragments shorter than the IRF |
| official 50 m race data | averages 8-10 strokes, kills short lags |
| optical flow (5 variants) | r2 <= 0.061 vs GPS |
| head IMU surge | r2 0.039 |
| head IMU stroke rate | r2 0.337, error > signal |
| CoxBox LCD OCR | illegible |
| hull-referenced flow subtraction | r2 0.007 |

On fusing a physics model with optical data via a Kalman filter: a filter
cannot create information the measurements lack. With observations at
r2 ~ 0.05 the posterior is dominated by the prior, and the prior knows
nothing about call-driven deviations — that being the unknown. The output
would be the model's own prediction, and regressing calls against it
recovers our assumptions, not the crew's behaviour.

**n>1 requires instrumented boat data logged at the time.** The audio,
the synchronisation method and the analysis pipeline are all built and
validated; only the boat channel is missing.

## n>1 SOLVED: the CoxBox display is readable in the coxswain's own footage

Every route from video to a *derived* response variable failed. The route
that works reads the instrument directly.

The coxswain's own channel holds ~40 race recordings. In the **stern-loaded**
boats the CoxBox sits facing the coxswain, so the camera sees the display
close to face-on rather than at the oblique, glare-washed angle of the
bow-loaded case race. At 1080p the LCD is legible.

Verified on `Masters National Championship 2025 SRA Womens Club F8+`:

| video t | rate | split | DPS | speed from split |
|---|---|---|---|---|
| 114 s | 39½ | 1:50 | 6.69 | 4.545 m/s |
| 119 s | 39½ | 1:44 | 7.32 | 4.808 |
| 124 s | 39½ | 1:43 | 7.21 | 4.854 |
| 129 s | 39 | 1:46 | 7.18 | 4.717 |
| 134 s | 38½ | 1:45 | 7.44 | 4.762 |

Display layout (confirmed by the coxswain): top-left stroke rate, top-right
split, lower fields distance-per-stroke and distance.

**The reads validate internally.** The three fields must satisfy
DPS = speed x 60 / rate. They do, to a mean error of +1.2% and a maximum of
3.2%. That confirms the digit reads *and* the field semantics without any
external ground truth — which matters, because the one race that has GPS
truth is the bow-loader whose display is illegible.

**Resolution is adequate.** Split at 1 s gives 44 mm/s quantisation, so
13 mm/s of noise against a stroke-scale speed sd of 58 mm/s. Rate reads to
half a stroke per minute — far better than the r2 0.337 the head IMU
managed. Both are usable response variables.

### What remains

Engineering, not discovery:

1. **Tracking.** The camera is head-mounted so the CoxBox moves in frame
   (y range 398-972 px). A rigid template finds it in 28% of samples with
   one clean 22 s run; a scale-invariant or CSRT tracker should do far
   better, and coverage per video is the figure that decides how many
   recordings are usable.
2. **Digit OCR.** Clean fixed-segment LCD, consistent font. Digit templates
   suffice; the DPS identity above gives a per-frame self-check that
   rejects bad reads automatically.
3. **Synchronisation.** Free — the speech and the display share one video
   clock, so the split-callout method is not even needed.

**This is the n>1 route.** It needs no new recording, no instrumentation
and no third party: the corpus already exists and is the coxswain's own.
The power table says 6-24 races; the channel holds roughly 40, of which the
stern-loaded subset is the candidate pool.

## Literature the paper was missing

### Gabana et al. (2015) — the only controlled test of a coxswain

*J Appl Sport Psychol* 27(3): 288–300. 26 female intercollegiate rowers, four
maximal 1000 m ergometer sprints under **music / live coxswain / both /
control**, measuring time to completion, RPE, attentional focus and
motivation. Nugent cites it.

The design is the point: an ergometer has no steering, no boat to balance
and no crew to synchronise, so it strips a coxswain down to the voice
alone. Cleanest available evidence on whether the voice does anything.

**Verified from the publisher's abstract and the paper's own table notes:**
the design above, and that the reported findings concern attentional focus
(external attention to music can coexist with task-relevant thought) and
motivation (no significant difference across conditions). **No performance
benefit of the coxswain condition is reported.**

**Not verified:** several secondary sources state "no significant
difference in performance time between conditions", but that claim does not
appear in the abstract, the key-takeaways, or the table notes that are
publicly accessible. The full text is paywalled. The paper is cited in
PAPER.tex for what was checked, not for the stronger claim.

### Zach & Furman (2022) — the nearest prior art, and it agrees with us

*Int J Sports Sci Coach* 17(6): 1306–1316. Related basketball coaches'
feedback to the outcome of the possession it was given during: 3 coaches,
5 games, **1931 feedbacks over 761 possessions, 2.54 per possession**.

Two things matter for us:

1. They used **multi-label** coding — one utterance could sit in several of
   six categories rather than being forced into one. We reached the same
   conclusion from the other direction: single-label coding cross-validated
   at 0.506 accuracy and had to be replaced with continuous intensity.
2. Of six categories, **only valence (positive/negative) related to
   outcomes; the content categories did not.** That is the same shape as
   our result — the three themes explain almost nothing, and the one thing
   that predicts held-out strokes is a functional category cutting across
   the technical theme.

So "a taxonomy built to describe what is said need not align with what
works" is now supported in two sports by two independent designs, not just
asserted by us.

### What Nugent cites (50 refs, via Semantic Scholar)

The reference list is dominated by four clusters:

- **Attentional focus** — Wulf 2013; Chua et al. 2021 (meta-analysis,
  external focus superior); Neumann & Brown 2022 (rowing-specific:
  *switching* internal/external beats either); Becker 2019; Zhuravleva 2023.
  This is where the technical/motivational split comes from, and Nugent
  flags that elite coxswains use internally focused language the evidence
  base would discourage.
- **Coach speech in competition** — Halperin et al. 2016 (boxing ringside);
  Mason et al. 2020 (AFL in-game, two papers); Zach & Furman 2022; Smith &
  Cushion 2006 (soccer); Havira et al. 2024 (football pregame speeches).
  Almost all descriptive; Zach is the exception.
- **Rowing** — Baudouin & Hawkins 2002 (biomechanics review); Wing &
  Woodburn 1995 (crew coordination); Kleshnev 2000 (power); Nugent 2021
  (low back pain).
- **Qualitative method** — Nowell 2017 (thematic analysis); Smith &
  McGannon 2018 (generalizability); Sui et al. 2022 (**YouTube as a
  research source** — the methodological warrant for both Nugent's corpus
  and ours).

Nugent's corpus is also now pinned down: **16 recordings found, 8 included**
— 2011 World Senior Championships, 2021 World U23, a 2022 World Cup, and
Henley semi-finals and finals 2014–2022. That is the same set our elite
comparison corpus was drawn from, which is worth stating explicitly in the
paper rather than leaving as coincidence.

## The inverse problem: what makes a coxswain call?

### First: the other cox-box channels are not independent

Speed is an identity, v = dps × sr / 60, so a call that raises rate and
shortens the stroke leaves speed flat while really changing the crew. Worth
checking the other channels — except three of them cannot help:

| channel | relation to speed | independent? |
|---|---|---|
| drag | ∝ v² to 1.3% | no |
| power | ∝ v³ to 1.3% | no |
| crew_power | r = 1.000 with power | no |
| stroke rate | — | **yes** |
| distance per stroke | ≈ 60v/sr, deviates up to 29% | partly |

Running the validated machinery against drag/power/crew_power just
reproduces the catch speed result three times. Against **stroke rate**:
nothing (largest +0.001, for finish). Against **dps**: nothing. So whatever
catch calls are associated with is a change in speed, not a redistribution
between rate and length.

### The inverse analysis

Calls are frequent and boat state is precisely measured, so predicting the
call is better posed than predicting the boat. The coxswain speaks on 41%
of strokes, so "does a call occur" is base-rate dominated — the question
was restricted to speaking strokes and asked **which category**.

Predictor blocks, added in the order the coxswain receives them:
- **POSITION** — race progress (the scripted component)
- **BOX** — split, rate, dps, distance and recent changes (what they see)
- **FELT** — vestibular input: surge/sway/heave in boat coordinates plus
  angular rates, from rotating the head-cam's 30 Hz accelerometer into
  world axes by its quaternion, then into boat axes by GPS heading

**Positive control passes.** Race position predicts tactical calls at
AUC 0.609, with 0 of 200 circular shifts reaching it (p = 0.000). This is
the load-bearing result: without it the nulls below would indict the
pipeline rather than the hypothesis.

**Everything else is null.**

| test | result |
|---|---|
| BOX over POSITION | nothing for any category |
| FELT over POSITION+BOX | catch +0.212 AUC — but family-wise p = **0.167** |
| call history (n-grams lag 1–2, skip-grams 3 & 5, 8-call running rate) | nothing; largest +0.076 vs null 95th +0.303 |
| inverse clustering (cluster 12-stroke response shapes, then look for calls) | 3 marginal hits in 24 tests (1.2 expected), none persists across k |

**The one lead worth keeping.** The entire catch/FELT gain comes from
**lateral motion** — sway alone contributes +0.221 of the +0.212 — and a
ragged catch in a four is felt precisely as a sideways lurch. Physically
coherent, and it fails the multiplicity correction at n=17 positives. It is
a hypothesis for the multi-race dataset, not a finding.

**The null is symmetric.** Neither direction of the call↔boat relationship
is detectable at n=1, and the positive control shows that is a statement
about the data available, not about the method.

## n=2 achieved: race 2 extracted from the CoxBox display

**Masters National Championship 2025, SRA Women's Club F8+** (347 s video,
1000 m race occupying video 108–330 s).

Pipeline that worked: multi-scale template tracking of the CoxBox with
temporal continuity and global re-acquisition on loss (**79% of frames
matched, 60% coverage in runs ≥10 s**, up from 28% with a rigid template),
normalise each hit to a canonical 360×220 display, cut into four fields.

Automatic digit OCR **failed** — the LCD is too blurry, segmentation
produced 15.7 glyphs/frame against an expected ~10 and cluster centroids
were unreadable blobs. Readings were instead transcribed directly from the
sharpest frame in each 4-second bin: **56 readings, 108–330 s**.

**Validation (no external ground truth needed).** The three fields are
physically linked by dps = v × 60 / rate:

| check | result |
|---|---|
| DPS identity, 42 complete readings | median abs error **1.08%**, 90th pct 2.55% |
| readings off by >5% | 3 of 42 (the start, plus two likely misreads) |
| distance monotonic | **true**, all 26 readings, 18 → 1025 m |
| speed | 4.528 ± 0.189 m/s |
| rate | 34.7 ± 2.07 spm |

Synchronisation is free: display and speech share the video clock.

### But race 2 cannot replicate the catch finding

Two hard limits, both worth stating plainly:

1. **Catch calls in race 2: one.** By keyword the coxswain made 1 catch call
   (vs 21 in race 1). The targeted replication is impossible.
2. **50 speed readings against 11 lag bins overfits.** Every category scores
   *worse* than its circular-shift null (OOS R2 −0.11 to −0.62). The design
   is too small for any impulse response.

**The deeper problem: the lexicon does not transfer.** Only 85 of 405 race-2
words matched the functional categories, against 395 of 1816 in race 1. The
word lists were built from race 1's own vocabulary. Keyword coding is
race-specific, which is why LLM labelling in context is the right next step.

## The family-wise null needs enough draws — a caution

The catch/FELT trigger result was corrected for multiplicity three times
with different draw counts, on identical data:

| draws | corrected p |
|---|---|
| 60 | 0.167 |
| 50 | **0.020** |
| 400 | **0.158 ± 0.036** |

An 8× swing in the reported p, entirely from the number of null draws used
to estimate a tail. The settled answer at 400 draws is **p = 0.158** — the
null's 95th percentile (+0.257) sits above the observed gain (+0.212), so
the catch/FELT result does **not** survive correction. Any max-statistic
correction reported anywhere in this work needs its draw count stated.

## Wavelet sensory features add nothing

Per the suggestion to use multi-resolution representations: octave-band
energies (db4) for surge/sway/heave and the three angular rates at 30 Hz,
4 levels plus loudness (36 features), and acoustic bands from the 16 kHz
audio (16 features).

The acoustic side needs a circularity guard — **the coxswain's own voice
dominates the recording**, so predicting their calls from sound is circular.
Two precautions: the speech band (100–4000 Hz) is dropped entirely, keeping
only sub-100 Hz hull rumble and >4 kHz splash; and every acoustic feature
comes from a window ending one stroke *before* the call it predicts.

Result: adding all 52 wavelet features over the simple sd/peak-to-peak
summaries changes nothing. Every gain is near zero or negative except a
marginal +0.043 for tactical. Frequency content carries no more than
amplitude here.

## LLM labelling changes the picture

An agent labelled all 435 utterances from both races on four axes — theme,
functional target, pragmatic function, and **information source** — from
context rather than word lists. It validated its own output byte-for-byte
against the source and flagged real problems (captions are cut on ~2 s
boundaries, not call boundaries, so `multi` is partly a captioning artefact;
`target: none` dominates because the scheme has no split/speed target;
~8–10 race-1 lines are marshalling chatter addressed outside the boat).

### 1. The catch effect replicates under independent labelling

| labelling method | catch OOS R2 | p |
|---|---|---|
| keyword lexicon | +0.079 | corrected 0.040 (best-of-8) |
| LLM, from context | **+0.048** | **0.00033, 0 of 3000 shifts** |

Passes Bonferroni across all 23 LLM categories tested (threshold 0.0022).
Two labelling methods with nothing in common find the same effect. Still one
race, so this replicates the *measurement*, not the phenomenon.

`theme=technical` also came up positive (+0.024) but **fails** correction
(p = 0.012) — the technical-theme effect is carried by catch, not general.

### 2. Technical calls run on feel; tactical calls run on the instrument

The coxswain asserted this from experience. It holds, and replicates:

| | technical from boat_feel+coxbox | baseline | odds ratio | Fisher p |
|---|---|---|---|---|
| race 1 | 91/134 = 68% | 46% | 4.29 | 1.5e-10 |
| race 2 | 9/13 = 69% | 25% | 12.15 | 2.3e-4 |

The dissociation is near-total. Race 1 sources by theme:

| theme | boat_feel | coxbox | race_position | crew_visual | plan |
|---|---|---|---|---|---|
| technical | **81** | 10 | 1 | 18 | 24 |
| tactical | **1** | 46 | 59 | 0 | 14 |
| motivational | 27 | 0 | 5 | 7 | 25 |

Tactical calls have *one* boat_feel attribution out of 120.

**Caveat that matters:** `source` is the LLM's inference from text, not a
measurement of the coxswain's cognition, and an LLM may hold the prior that
technical calls come from feel. The corroboration is that the coxswain
independently asserted the same thing before seeing these labels.

### 3. The pragmatic cycle is the structure the themes miss

The coxswain describes their method as inform → request → reinforce →
feedback. The **theme** sequence is memoryless (n-grams added nothing). The
**pragmatic** sequence is strongly predictable:

| lag | race 1 held-out loglik vs shuffled | z | p |
|---|---|---|---|
| 1 | −462.7 vs −514.0 ± 4.7 | **+10.92** | <0.0001 |
| 2 | −496.7 vs −513.0 ± 4.8 | +3.41 | <0.0001 |
| 3 | −492.1 vs −510.9 ± 4.8 | +3.90 | <0.0001 |

Race 2 is weaker and same-signed (lag 1 z = +1.87, p = 0.035, n = 76).

The transition matrix reproduces the described mechanic:
`count → reinforce 0.43` (the countdown lands, then you drive it),
`feedback → request 0.34` (report the result, ask for the next thing),
`inform → request 0.43`.

**Circularity risk, being checked:** the labelling prompt described the
cycle and gave the coxswain's own example, so the agent knew to look for it.
A blind relabel using neutral speech-act categories, with an explicit
instruction not to assume any cyclical structure, is running to test whether
the sequence structure survives.

### Validation of the two LLM findings: one holds, one does not

**The source dissociation FAILS a test against measurement.** If the
attributions tracked what the coxswain actually sensed, boat_feel calls
should be better predicted by the vestibular signal than by the display,
and coxbox calls the reverse. A crossed design gives a double dissociation
that would be hard to fake:

| call source | n | by FELT (null) | by BOX (null) |
|---|---|---|---|
| boat_feel | 109 | 0.529 (0.561) | 0.533 (0.558) |
| coxbox | 54 | 0.577 (0.578) | 0.525 (0.578) |
| race_position | 70 | 0.650 (0.697) | 0.654 (0.695) |
| plan | 88 | 0.583 (0.527)* | 0.477 (0.528) |

Nothing reaches its null except `plan` by FELT, which has no mechanism and
is most likely one hit in eight. The interaction that a real dissociation
would produce is **−0.056 — the wrong sign**.

So the technical↔boat_feel association is **semantic, not sensory**, and
close to tautological: a technical call describes what the boat is doing,
so a model reading the words attributes it to feeling the boat. It records
how calls are phrased, not what the coxswain attended to. The coxswain
asserting the same division independently is worth noting but is not
independent evidence — the same intuition may be what the model reproduces.

**The pragmatic sequence SURVIVES a blind relabelling.** The first prompt
described the cycle and gave the coxswain's own example, so the labeller
knew what to look for. A second agent relabelled both races with neutral
speech-act categories (assertive/directive/intensifier/commissive/
expressive/enumerative), no mention of a cycle, and an explicit instruction
not to assume repeating structure.

| | primed z (lag 1) | blind z (lag 1) |
|---|---|---|
| race 1 | +10.92 | **+4.02** (p<0.0001) |
| race 2 | +1.87 | **+3.38** (p=0.0025) |

Blind lags 2 and 3 in race 1: z = +1.81 and +2.28, both p<0.05. Race 2 is
*stronger* blind than primed. The two labellings agree on **76%** of
utterances under the natural mapping (inform→assertive, request→directive,
reinforce→intensifier, count→enumerative).

Read both numbers together: the structure is real, because it survives a
labeller steered away from it — but the primed estimate overstated it by
about 2.7× in race 1. That factor is a useful measure of how much a
suggestive coding scheme adds to a sequence that is genuinely present.

## Corpus triage: why n>2 needs exports, not more OCR

A third legible display was found — **Nats Women's Club C4+ Heat** — with
the same four-field layout, confirmed by the DPS identity (at 240 s: rate
30, split 2:22 → 3.52 m/s, predicted DPS 7.04 vs displayed 7.07; distance
561→703 over 40 s gives 3.55 m/s). **Head of the Oklahoma** (1324 s head
race, 8 catch calls) has a large deck-mounted CoxBox but the display sits at
~45° to the camera under glare and water — not readable.

Triaging the corpus by what actually limits the analysis:

| race | words | catch calls | display |
|---|---|---|---|
| **race 1 (head race, 4050 m)** | 1816 | **21** | n/a (device export) |
| Nats Open D4+ | 496 | 9 | unchecked |
| Rowfest practice Jun 6 | 1405 | 9 | unchecked |
| Head of the Oklahoma | 2091 | 8 | **illegible** |
| Nats Open E4+ Heat | 398 | 5 | unchecked |
| Nats C4+ Heat | 386 | 2 | **legible** |
| race 2 (Nats F8+) | 545 | 1 | legible (extracted) |

No other single race approaches race 1's 21 catch calls. Pooling five would
reach ~27, which is feasible — but each race costs roughly 56 manual display
readings, because automatic OCR fails at this resolution.

### The better route was available all along

`race.npz` is a **per-stroke device export**: 576 strokes with time,
distance, speed, rate, distance-per-stroke and lat/lon to 6 decimal places,
with rate quantised to 0.5 spm. That is an NK/CoxBox CSV export, not
anything read off a display.

So the data that took ten image-reads per race to recover by OCR already
exists in exportable form for every race the coxswain has filmed. The video
supplies the synchronised audio; the export supplies the boat channel at
full per-stroke resolution, without OCR, tracking, or manual reading.

**The ask is therefore narrow and concrete:** CoxBox/SpeedCoach exports for
the races already on the channel. Six to twenty-four of those, paired with
the audio that already exists, is exactly the corpus the power analysis
specifies — and the pipeline to consume them is built and validated.

## n=3, and the replication attempt FAILS

### Race 3 extracted: Masters Nationals 2025 Women's Open D4+

Display mounted facing the coxswain, so the camera sees it inverted;
rotated 180° before reading. More legible than race 2 — the field labels
(RATE, SPLIT, DIST) are themselves readable. **40 readings, 102–312 s.**

Speed taken as rate × dps / 60 rather than from the split, because the
three fields are redundant and the split is the one most often clipped at
the crop edge. Three independent checks:

| check | result |
|---|---|
| rate×dps vs the split field (18 readings) | mean −0.01%, median abs 1.42% |
| distance strictly increasing | **true**, all 40 readings, 12 → 870 m |
| steady-phase speed: distance integration vs instantaneous | **4.000 vs 3.975 m/s** (0.6%) |

Catch calls: **9** (vs 1 in race 2, 21 in race 1).

### The pooled test

Races 2 and 3 pooled — the first data in this project independent of race 1.
Lags in 8 s bins to 40 s, spanning race 1's peak at 21 strokes (~42 s).
Rows stacked with race-specific centring; the null shifts each race's call
times independently, preserving within-race spacing.

| category | calls | rows | OOS R2 | null 95th | p |
|---|---|---|---|---|---|
| catch | 10 | 89 | **−0.218** | −0.007 | 0.795 |
| all technical | 69 | 89 | −0.034 | −0.026 | 0.070 |

**The catch effect does not replicate.** Race 1 found it twice — keyword
labelling (p corrected 0.040) and LLM labelling (p = 0.00033, Bonferroni
across 23 categories) — but those are two analyses of one race, not two
races. Given independent data, nothing.

### How much weight this failure carries

Not as much as a clean refutation, and the reasons should be stated:

- **10 catch calls** across both races against 21 in race 1. Underpowered.
- **89 rows at 4–5 s spacing** against race 1's 576 per-stroke rows.
- **Different event type.** Races 2 and 3 are 1000 m sprints; race 1 is a
  4050 m head race. Race 1's technical density is what made it findable.
- 8 s lag bins only coarsely resolve a response peaking near 42 s.

So the correct reading is: **the race 1 catch effect is provisional.** It is
robust to how it is labelled and to how the boat data is detrended, and it
is not robust to being asked of a different race. That is exactly the
distinction the power table predicted would need 6–24 races to settle, and
it is why replication rather than more within-race analysis was the
right next step.

## Between-race heterogeneity: plausible, untestable at n=3

The three races are not replicates. They differ in piece length (4050 m vs
1000 m), boat class (4+, 8+, 4+), crew, and season — and therefore in the
coxswain's own experience. Mechanism gives reason to expect different
responses: an eight and a four differ in inertia, in how many people must
come into time, and in run between strokes.

Mean response over the first 48 s after a catch call, per race:

| race | catch calls | effect mm/s | SE | weight |
|---|---|---|---|---|
| 1 — 4050 m W4+, 2026 | 21 | −2.28 | 0.78 | **98.8%** |
| 2 — 1000 m W8+, 2025 | 1 | −7.31 | 8.15 | 0.9% |
| 3 — 1000 m W4+, 2025 | 9 | −18.80 | 14.96 | 0.3% |

**Cochran Q = 1.59 on 2 df, p = 0.45; I² = 0%.** No dispersion beyond
sampling error. But that is close to uninformative:

| true between-race sd | 3 races | 6 | 12 | 24 |
|---|---|---|---|---|
| 5 mm/s | 29% | 60% | 86% | 99% |
| 10 mm/s | 46% | 75% | 97% | 100% |
| 20 mm/s | 72% | 96% | 100% | 100% |
| 40 mm/s | 86% | 99% | 100% | 100% |

Heterogeneity large enough to matter for coaching is undetectable at n=3
and becomes reliably detectable at around twelve races.

**Two cautions against over-reading this.** The fixed-effect pooled
estimate carries **98.8% race-1 weight** — it is race 1 restated, not
independent evidence, and must not be reported as a pooled result. And all
three point estimates sharing a negative sign would occur one time in four
under a true null.

**The design implication stands regardless of the test.** Pooling races and
reporting one effect per call type assumes homogeneity that this study
cannot test and that mechanism gives reason to doubt. Work at the sample
sizes in the power table should fit boat class and crew as random effects,
and treat the between-race component as a result rather than a nuisance.

### Call profiles differ sharply between the three races

Calls per minute of race, by functional category:

| race | power | catch | finish | length | ratio | rate | motiv. | tact. |
|---|---|---|---|---|---|---|---|---|
| 1 — 4050 m W4+ | 3.0 | 1.1 | 1.9 | 0.9 | 1.6 | 1.8 | 3.8 | 5.5 |
| 2 — 1000 m W8+ | 1.9 | 0.3 | 2.4 | 2.4 | 0.8 | 2.7 | 4.6 | 6.5 |
| 3 — 1000 m W4+ | 6.6 | 2.3 | 3.1 | 3.1 | 2.6 | 0.3 | 3.4 | 4.0 |

Technical share of coded calls: race 1 **43%**, race 2 **36%**, race 3
**70%**. Race 3 calls power at 6.6/min against race 1's 3.0; race 2 calls
rate at 2.7/min against race 3's 0.3. These are not the same task performed
three times, which is direct support for treating between-race variation as
a parameter rather than noise.

### Two proposed additions checked and not made

**"down" / "tap down" into the finish category.** `tap down` occurs **zero
times** across all three races (`tap` alone: 0, 0, 2). Every bigram ending
in "down" is tactical or idiomatic — *it down* (4), *split down* (2),
*double down*, *you down*, *them down*, *race down*, *legs down*, *we're
down*, *place down*, *barely down*. Only *"through legs down hold them"*
(race 2) reads as a finish call. Adding bare "down" to `finish` would
misclassify 8 of 9 instances in race 1. "Down and away" is a real finish
call; this coxswain is not using it in this corpus.

**Power tens / focus tens as a burst category.** Too rare to test:
`power 10` ×1 and `big 10` ×1 in race 2, `take 10` ×1 in race 1, none in
race 3. Recorded in the paper as a one-line note rather than an analysis.

### Ridge responses per race per category

Frequency showed the coxswain's input differs between races; this is the
boat's response. Mean coefficient over the first 48 s after a call, mm/s
per call (bootstrap se, call count):

| category | race 1 | race 2 | race 3 | Cochran Q (p) | race-1 weight |
|---|---|---|---|---|---|
| power | +0.2 (1.4) 60 | −6.5 (11.8) 7 | −8.5 (13.9) 23 | 0.70 (0.70) | 97.5% |
| catch | **−2.3 (0.8) 21** | — (n=1) | −18.8 (14.0) 9 | 1.39 (0.24) | 99.7% |
| finish | +1.0 (1.2) 38 | −23.5 (11.8) 13 | −4.7 (13.9) 12 | 4.44 (0.11) | 98.2% |
| length | +0.2 (0.9) 19 | +3.9 (9.1) 12 | +4.4 (10.2) 12 | 0.33 (0.85) | 98.4% |
| ratio | −2.0 (0.8) 31 | — (n=3) | −8.0 (9.6) 10 | 0.38 (0.54) | 99.3% |
| rate | +0.2 (0.9) 36 | −0.2 (8.0) 11 | — (n=1) | 0.00 (0.96) | 98.8% |
| motivational | +0.3 (1.1) 75 | −2.9 (6.5) 20 | −8.6 (14.5) 14 | 0.60 (0.74) | 96.9% |
| tactical | +1.4 (1.0) 110 | −8.6 (9.1) 28 | −8.8 (16.7) 16 | 1.57 (0.46) | 98.4% |

**No category shows detectable heterogeneity** — smallest p is 0.11
(finish); catch is Q = 1.39, p = 0.24, I² = 0.

**Race 1 carries 96.9–99.7% of the inverse-variance weight in every
category.** Sprint standard errors are 6.5–16.7 mm/s against race 1's
0.8–1.4. So no pooled estimate anywhere in this study is more than race 1
restated — worth stating once, generally, rather than per category.

**Internal check:** within race 1, only catch clears a Bonferroni threshold
across the eight categories (z = −2.87; ratio borderline at −2.50). That
reproduces the category selection found earlier by out-of-sample R² and
circular-shift nulls, from a different direction.

**A pattern not to over-read:** 11 of 13 estimable sprint coefficients are
negative (binomial p = 0.02 if treated as independent). They are not
independent — within a race every category is regressed on the same
detrended speed series, so residual trend biases them together. Recorded as
a caution, not a finding.

## Journal-standards pass on the paper

Brought to submission standard for *Int J Sports Sci Coach* (SAGE).

**Added:** theme impulse-response figure with pointwise bootstrap
intervals, captioned with the fact that makes it safe to publish — **3 of
78 coefficients have intervals excluding zero against 3.9 expected by
chance**, so the apparent peaks at 2 s are not effects. Largest coefficient
anywhere is 1.59 mm/s against a 57.7 mm/s stroke-scale sd.

**Fixed:**

| issue | resolution |
|---|---|
| YouTube URL broke the right margin | moved to its own centred line |
| abstract 312 words (IJSSC limit 250) | trimmed to **250** |
| no SAGE back-matter | added Declaration of Conflicting Interests, Funding, Ethical Approval, Data Availability |
| Tables 2/3 numbered against reading order | profile table moved ahead of heterogeneity table |
| duplicated weighting prose (98.8% stated twice) | subsection rewritten, 998 → 923 words |
| appendix tables continued main numbering | now A1–A8, figures A-series |

**Ethical approval statement** notes that the coxswain is the author and
consented to use of their own speech and boat data, that crews are
identified only by boat class and event, and that the comparison corpus is
publicly posted material analysed only in aggregate. The institutional
review reference is left as an explicit placeholder — it is the one item
that cannot be supplied from the analysis side.

**Final state:** 11 pages, ~6,000 words, 3 main tables + 8 appendix tables
+ 2 figures, zero overfull boxes, no undefined references or citations.

## Paper now builds on SAGE's own class file

**`sagej.cls` obtained and working.** The paper exists in two builds:

| file | class | pages | use |
|---|---|---|---|
| `paper.tex` | stock `article` + manual SAGE-like layout | 11 | readable draft, compiles anywhere |
| `paper_sage.tex` | **official `sagej.cls`** (`sagev,times`) | 15 | submission format |

The `sagev` option gives superscript Vancouver citations, which is IJSSC
house style. Both compile with zero overfull boxes and no undefined
references.

Two class-specific requirements caught in the switch: the abstract and
`\keywords{}` must be declared **before** `\maketitle` (the class boxes the
abstract and typesets it from the title block), and the class ships
configured for a different SAGE title. `\journalname` is overridable and is
set to IJSSC; one hardcoded URL in the page furniture is not overridable
without editing the class, which its licence forbids — the journal's own
copy of the template carries the correct value.

### Fixes in this pass

- **Broken footnote.** `\footnote` had been written through a shell heredoc
  where Python read `\f` as a form feed, leaving a literal `0x0C` byte and
  the text "ootnote" in the output. Swept the whole file for `\a \b \f \n
  \r \t \v` mangling; this was the only instance.
- **Author name** added with its accent in LaTeX form *(name redacted in this archive copy, 2026-12-07)*, rendering it
  correctly under T1 encoding.
- **Citation spacing** checked: `al.\cite{x}` produces "al.[2]" with no
  space, which is correct Vancouver style; under `sagej` it becomes a
  superscript.
- A blank `SAGE_Logo.pdf` placeholder is supplied so the class compiles;
  the real asset ships with SAGE's bundle.

### Correction: the "zero overfull boxes" checks were wrong

Earlier passes reported zero overfull boxes. The check was
`grep -c "Overfull \\hbox"`, which bash turns into a literal double
backslash, matching nothing. **Every "zero overfull" claim in the preceding
sections was false.** The real counts were 1 in the article build and 4 in
the SAGE build, the worst 53.6 pt over.

Causes and fixes:

| table | over by | cause | fix |
|---|---|---|---|
| A6 response variables | 53.6 pt | 10 numeric columns | `\footnotesize` + `\tabcolsep` 3 pt |
| 3 heterogeneity | 38.8 pt | 9 columns | `\tabcolsep` 3.5 pt |
| A1 category definitions | 28.9 pt | fixed `p{9.8cm}` wider than SAGE's text block | `tabularx` with a ragged-right `X` column |
| A8 source recordings | 1.6 pt | column separation | `\tabcolsep` 3.5 pt |
| A1 first column | 2.4 pt | the word *motivational* exceeded `p{1.5cm}` | widened to 2.05 cm |
| prose | 2.2 pt | "non-alphanumeric characters" | reworded to "punctuation" |

Verified independently of the log by rasterising the page carrying the
widest table and measuring ink extent: **left margin 186 px, right margin
188 px** on an 850 px page, i.e. symmetric with nothing at the edge.

Final: `paper.pdf` 10 pages, `paper_sage.pdf` 15 pages, both with zero
errors, zero overfull boxes and no undefined references.

## Reframed: the data exists, the sharing does not

The paper previously said the required corpus "does not exist". That was
wrong, and the corrected claim is stronger. Synchronised recordings are
made routinely — cox-boxes log speed, rate and distance per stroke; crews
already wear cameras. **The constraint is convention, not equipment.** Logs
are overwritten by the next session, or sit in club and squad archives no
one has had reason to open.

The paper now makes three concrete asks instead of one abstract one:

1. Crews holding synchronised archives deposit them, with consent, in an
   analysable form.
2. Those unable to share run the pipeline on their **own** material and
   publish the coefficients rather than the recordings — which raises no
   confidentiality question at all.
3. Crews recording future races retain the cox-box export beside the video.
   Costs nothing; the only step that cannot be taken retrospectively.

### Sample sizes in this literature

| study | n | synchronised boat data? |
|---|---|---|
| Nugent et al. 2025 | 8 recordings (16 found, 8 included) | **no** — speech only |
| Zach & Furman 2022 | 3 coaches, 5 games | possession outcomes only |
| Gabana et al. 2015 | 26 rowers | laboratory ergometer |
| **this study** | **3 races** | **yes** |

Small n is the norm here, not a failing peculiar to this work. On the
specific combination at issue — coxswain speech synchronised to a boat
response — **the published sample size is zero**, because the question had
not been asked. Three races is not adequate; what it establishes is what
the measurement costs and what a sufficient corpus must contain.

(Note: the count for Nugent is **8**, verified from the published abstract,
not 6.)

### The framing goal, stated in the paper

Coxing knowledge is currently transmitted through apprenticeship and
inference — coxswains learn which calls work by being told, by imitation,
and by their impression of what the boat did next. That impression is
precisely the quantity this study shows to be hard to measure: theme-level
effects sit an order of magnitude below stroke-to-stroke noise. A practice
calibrated on unaided impressions of differences that small is unlikely to
be well calibrated, and experience does not substitute for a measurement
the practitioner cannot make.

Final: abstract 250 words, main text 5,785, both builds clean.

## Structural fix: implications were in the wrong sections

Two faults, both from adding material where it was written rather than
where it belonged.

**Duplication.** The Conclusion restated the three data-sharing
recommendations and the calibration argument that the analysis section
already made in full.

**Misplacement, both directions.** The section "What it would take" sits
before the Discussion but its last four paragraphs were pure implication —
data-sharing convention, the three recommendations, the wider aim about how
coxing knowledge is held, and the comparative sample sizes. That is
Discussion work inside a results section. Meanwhile the Conclusion was
making new arguments, which a conclusion should not.

Resolved:

| section | now contains |
|---|---|
| What it would take | power simulation, size check, the table, and the race counts it implies — analysis only |
| Discussion (opening) | methodological findings, convergence with Gabana and Zach, **the general claim** |
| Discussion → The races are not replicates | heterogeneity |
| Discussion → **What would move the field** | 521 words of implications moved here |
| Conclusion | **127 words** — what was done, what was found, no recommendations, no new argument |

A third fault surfaced while checking: the paragraph beginning "These
results do not indicate that coxing is without effect" — the Discussion's
central interpretive claim — had been trapped inside the heterogeneity
subsection, where a reader would take it as a claim about between-race
variation. Moved ahead of both subsections.

Discussion now runs: what the validation showed → how it relates to prior
work → what we claim → a caveat about the design → what to do next.

## Register pass: process narration removed

The paper was describing how the analysis was produced rather than what the
method is. Worst case:

> "Because our first labelling prompt described that cycle, both races were
> relabelled blind with neutral speech-act categories and an explicit
> instruction not to assume repeating structure."

A reader does not care what a coder was told. The property that matters is
that the second scheme **did not assume** a cycle. Rewritten as:

> "A scheme that names a cycle cannot on its own demonstrate one, so each
> race was coded twice under schemes sharing no categories. The first used
> the cycle itself: inform, request, reinforce, feedback, or bare counting.
> The second used neutral speech-act categories (assertive, directive,
> intensifier, commissive, expressive, enumerative) which make no reference
> to any cycle and carry no assumption that the sequence repeats."

Thirteen passages fixed in total:

| pattern | instances | example |
|---|---|---|
| process narration | 4 | "blind relabelling designed to suppress it"; "a labeller steered away from it"; "Relabelling from context" |
| self-commentary | 6 | "worth recording"; "better stated than left implicit"; "deserves examination"; "invite over-reading"; "was abandoned" |
| informal openers | 2 | sentence-initial "And" |
| em-dash cluster | 1 | three in one paragraph, recast with a colon and parentheses |

Checked and clean: no AI-tell vocabulary (*crucially, notably, delve,
leverage, underscore, holistic, in essence*), no "In other words", no "That
is,", one legitimate embedded question, 16 em-dashes across ~5,800 prose
words with no paragraph carrying three.

**The rule for this paper:** state the property of the method, in the
author's voice. Never narrate how the analysis was carried out, and never
tell the reader how to weigh what they are reading.

---

# Paper frozen 2026-09-23; problem re-set as a coupled joint process

The paper is frozen read-only in `scratchpad/race/frozen_2026-09-23/` with
SHA-256 checksums (`paper.tex` 07dedcda…, `paper_sage.tex` 90ef7d13…).

## The reframing

The paper ran three separate one-directional analyses — calls→speed,
boat→calls, calls→calls. The actual object is one coupled process in which
each stream predicts itself and shifts the other's conditional distribution:

    p(C, B) = Π_t  p(C_t | C_<t, B_<t) · p(B_t | B_<t, C_<t)

The first factor is "what makes a coxswain call"; the second is "what a
call does". Coupling in each direction is a Granger test scored by held-out
log-likelihood against a null that shifts the *other* stream only.

**The flaw this exposes:** the paper's forward analysis never gave speed its
own past as a predictor, so it could not separate "the call changed the
boat" from "the boat was already changing and the coxswain saw it".

## Results, race 1

Compact representation (exponentially decayed history at τ = 2, 8, 30
strokes — the linear form of a multivariate Hawkes process), regularisation
tuned inside each fold. A first version with raw lags overfit below base
rates and was discarded.

| term | held-out gain | null 95th | p |
|---|---|---|---|
| boat, own past | **+0.524** nats/stroke | — | — |
| calls, own past (8 keyword categories) | −0.085 | — | — |
| calls → boat, given boat's own past | −0.074 | −0.040 | 0.31 |
| boat → calls, given calls' own past | +0.014 | +0.060 | 0.33 |

**No detectable coupling in either direction.**

## The paper's catch finding does not survive

| model | held-out R² |
|---|---|
| catch alone (paper's model) | +0.012 to +0.027 |
| boat's own past | **+0.647** |
| boat's own past + catch | +0.624 to +0.645 |

Catch adds nothing once the boat's own history is present (p = 0.36, 0.97).
Robust to speed treatment, because the paper's detrend is *centred* and
leaks future speed into a Granger test:

| speed treatment | own past | + catch | p |
|---|---|---|---|
| raw speed | 0.740 | 0.733 | 0.37 |
| trailing 61-stroke detrend (causal) | 0.708 | 0.697 | 0.57 |
| first difference | 0.234 | 0.190 | 0.68 |

The rival account the paper's own Limitations raised is sufficient: the
coxswain calls the catch when they see it going, and the boat's subsequent
slowing is its own dynamics, not the call's effect.

**Consequence for the frozen paper:** it describes the catch effect as
"unreplicated rather than refuted" and "robust to how it is labelled and
how the boat data are detrended". Both remain true as stated, but the
stronger test now shows it is explained by the boat's self-dynamics. The
paper should not be submitted without revising that section.

## Power is essentially unchanged

Hypothesis tested and rejected: that modelling the boat's own past would
shrink the noise floor and sharpen coupling tests.

| noise a call effect must beat | sd, held out |
|---|---|
| paper (centred detrend) | 56.3 mm/s |
| joint model (residual after own past) | 53.3 mm/s |

Ratio 1.06, so races needed scale by ~0.90: about 5–11 races for
2 mm/s and ~22 for 1 mm/s. The own-past model mostly recovers the slow
trend that detrending already removed; stroke-scale fluctuation stays
largely unpredictable.

## Transformer: right architecture, wrong data

A causal transformer over strokes with two heads (boat Gaussian, calls
multilabel) is the natural nonlinear form of this model, and coupling
becomes an ablation. But at 551 synchronised strokes a linear model with
80 features per channel already memorised; the linear coupled model finds
no coupling to learn; a transformer can only overfit harder.

Where a sequence model *could* be trained now: the self-term
p(C_t | C_<t) needs only transcripts, not boat data. The channel holds ~40
captioned recordings, and the pragmatic coding showed real sequence
structure (blind z = +4.0). That is the one factor with enough data.

## OKID/ERA: the response to each kind of call as an identified system (2026-10-24)

`research/callmodel/okid.py`: Observer/Kalman filter IDentification (Juang, Phan, Horta & Longman
1993) with the Eigensystem Realization Algorithm (Juang & Pappa 1985), per stroke. Outputs: speed
and stroke rate minus their 41-stroke trends. Inputs: call onsets by target (CODEBOOK.md) in six
channels: power; rhythm (rate, length, together); technique (catch, finish, body, set); morale;
information and tactics; steering. The observer form conditions on the boat's own past, so a call
made *because of* what the boat just did is handled; something unrecorded that drove both is not.

**All twelve coded sessions** (3,981 strokes, 1,512 call onsets):
- *Prediction:* leaving one session out at a time, the call history does not improve the one-step
  speed prediction beyond the boat's own past (0.0289 against 0.0288 m/s at the chosen order;
  calls help in 3–6 of 12 sessions across orders).
- *Responses, strokes 3–5 after one call* (against a shifted-call null): power +4 mm/s (p 0.31),
  technique +6 (p 0.16), information/tactics +6 (p 0.08), rhythm −2, morale −2; **steering −34 mm/s
  (p < 0.001)**, which is the turn, not the call: steering calls come at bends and bridges.
- *ERA:* order 6 by Hankel energy; the realisation reproduces the impulse responses only to 36%,
  so its modes (time constants about 4–6 strokes, plus a near-unit mode) are indicative only. The
  observer-form impulse responses are the result; the state-space model adds little here.

**The Charles race alone** (HOCR 2026, 724 strokes, 249 onsets): calls make held-out prediction
slightly worse (all three folds), no response is distinguishable from the null (all p > 0.2),
and the realisation error is 74%. One race is too short to identify six input channels.

So OKID agrees with the event study and the transformer: with these data, the calls' effect on
speed within eight strokes is below what can be identified, and the one large "response" is the
course. What would change it is more synchronised races (the coupling needs boat and audio on one
clock), or fewer, better-defined input channels (e.g. power calls alone, with their wording).
