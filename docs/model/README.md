# The model reference

**What the research model is today**, one chapter per subsystem: its equations, parameters with their sources,
figures, results, limits and open questions. It is the place to read the mathematics. Chapters are rewritten when the
model changes; they are not appended to. The chronological record of how each part was found, tested and replaced
stays in [SOURCES](../SOURCES.md). Each chapter ends with a history table pointing into it, marking which sections
are current and which are superseded.

**Shipped game vs research model.** The frozen shipped trainer uses the `shipped` physics profile. Everything here is
the `research` profile unless a chapter says otherwise (`coxswain/physics.py`, `PhysicsProfile`; accuracy fixes go
to the research profile).

| chapter | covers | state |
|---|---|---|
| [0 · Overview and notation](00_overview.md) | the coupled system and its diagram; the state vector and the integrator; frames and sign conventions; the physics profiles; notation used throughout; parameter classes; reading order | **written, 2026-12-07** |
| [1 · Hull and water](01_hull_and_water.md) | the 6-DOF rigid hull and its equations; hydrostatics; resistance by term (viscous, shape, Sretenskii's finite-depth wave); added mass and the Munk moment; damping (summarising DAMPING); air and the still-air audit; the fins; the oars on the hull | **written, 2026-12-07** |
| [2 · Oar and blade](02_oar_and_blade.md) | the oar as a state; the blade's velocity; the cross-flow normal law; entry, blade water, release; the dynamic flexible shaft; parameters; validation | **written, 2026-12-07** |
| [3 · Rower body and stroke](03_body_and_stroke.md) | the rungs; segments, segment clocks and the Lanczos taper; the held-arm catch and the hand chain; the stroke clock's virtual-work equation; muscles, force–velocity, takeover and handover; the cross-check | **written, 2026-12-07** |
| [4 · Muscles, passive tissues and the muscle check](04_muscles.md) | strength surfaces; passive hip, lumbar and elbow moments; the anatomical hip; the muscle check; excitation optimisation; the EMG timing gate | **written (pilot), 2026-12-07** |
| [5 · Validation](05_validation.md) | the ladder's layers, model under test, rules, criteria with current values and band use, its history, what it does not test | **written, 2026-12-07** |
| [6 · Water, weather and courses](06_water_weather_courses.md) | the three fields; the Charles survey, water body and depth; continuity current; wind at the boat's height and the sheltered bank; chop; bridges and the arch rules; the racing line as an optimal-control problem; what the stochastic problem samples | **written, 2026-12-07** |

**Conventions for every chapter.**

- **Opening box.** State date and the last SOURCES section folded in; code, data and tests.
- **Equations in display maths.** Use `$$ … $$`, which GitHub renders. Every symbol goes in the chapter's notation
  table or chapter 0's.
- **Parameter tables.** Columns: value · source · SOURCES § · class (sourced / derived / fitted / chosen; the classes
  of [PROVENANCE](../PROVENANCE.md)).
- **Figures.** Each one is drawn by `research/docs/model_figures.py` from the code's own functions or a regenerable
  result, never by hand, and is regenerated when the model changes. Athletes appear as [CR06] (single sculler) and
  [BR24] (stronger athlete). Plotted curves are model outputs or published data, never a private recording.
- **Results tables.** They quote the SOURCES section they come from.
- **Open questions.** Point to OPEN_ITEMS_REVIEW, DATA_REQUESTS or the user's pending decisions.
- **History table.** Lists the SOURCES sections behind the chapter, each marked current, superseded or context.
