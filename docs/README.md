# Documentation map

The project's documents sit in **five layers**. Each layer answers a different question and is kept in a different
way. Read a layer for what it is for. When two documents disagree, the higher layer in this list wins for *what the
model is*, and SOURCES wins for *what was found*.

| layer | question it answers | how it is kept |
|---|---|---|
| **1 · Model reference** | What is the model, mathematically, today? | rewritten when the model changes |
| **2 · Evidence** | What was found, measured or decided, and from which source? | append-only, numbered |
| **3 · Registers** | Which values were fitted, which assumptions made, which hypotheses tested, which defect classes found? | one row per item, kept current |
| **4 · Plans and state** | Where is the work, what is blocked, what is next? | rewritten as work moves |
| **5 · Product and operations** | How is the trainer built, run, released; what does the race-day product do? | per subsystem |

**Reading paths.**
- *New to the physics:* [model/](model/README.md) chapter 0, then the chapter you need. Then [VALIDATION_LADDER](VALIDATION_LADDER.md) for how it is tested.
- *Checking a number:* the chapter's parameter table → the SOURCES section it cites → [PROVENANCE](PROVENANCE.md) or [CALIBRATION_REGISTER](CALIBRATION_REGISTER.md).
- *What to work on:* [STATUS](STATUS.md) → [OPEN_ITEMS_REVIEW](OPEN_ITEMS_REVIEW.md) → [TRACKING](TRACKING.md) (Done first, so nothing is redone).
- *Keeping records:* [PROJECT_MANAGEMENT](PROJECT_MANAGEMENT.md) lists what to update for each kind of change.

## 1 · Model reference

| document | contents |
|---|---|
| [model/](model/README.md) | **the current research model, by subsystem**: equations, parameter tables, figures, results, limits, open questions, and a history table into SOURCES. Chapters 4 (muscles) and 5 (validation) written; 0–3, 6 planned |
| [figures/](figures/) | figures for the reference, drawn by `research/docs/model_figures.py` |
| [DAMPING](DAMPING.md) | hull damping in six degrees of freedom (to be folded into chapter 1) |
| [VALIDATION_LADDER](VALIDATION_LADDER.md) | the ladder: model under test, rules (rule 5: every state change recorded), rungs and criteria, history |

## 2 · Evidence

| document | contents |
|---|---|
| [SOURCES](SOURCES.md) | **the lab notebook**: every source, derivation and result in numbered sections (§1–§295). New work appends; nothing is rewritten silently. The model reference's history tables index it by topic |
| [BLADE_HYDRODYNAMICS_REVIEW](BLADE_HYDRODYNAMICS_REVIEW.md) | literature review: the rowing blade's load, and what it says about our blade laws |
| [NEUROMUSCULAR_CONTROL_REVIEW](NEUROMUSCULAR_CONTROL_REVIEW.md) | literature review: sensing, control and actuation of the body |
| [coxswain_performance](coxswain_performance.md) | literature and research log: what a coxswain does, calls and boat response |
| [DATA_REQUESTS](DATA_REQUESTS.md) | outreach to authors and labs: what was asked, of whom, replies |
| [`data/literature/`](../data/literature/README.md) | numbers digitised from papers, each file's header giving its provenance |

## 3 · Registers

| document | one row per |
|---|---|
| [PROVENANCE](PROVENANCE.md) | number in the model, by class (sourced, derived, fitted, chosen) and data file origin |
| [CALIBRATION_REGISTER](CALIBRATION_REGISTER.md) | fitted value: the model state it was fitted under, and its re-check triggers |
| [MODELLING_ASSUMPTIONS](MODELLING_ASSUMPTIONS.md) | assumption class, every instance searched model-wide |
| [HYPOTHESIS_REGISTER](HYPOTHESIS_REGISTER.md) | physical hypothesis tested: source, test, outcome, decision |
| [STRUCTURAL_ISSUES](STRUCTURAL_ISSUES.md) | class of code defect, its instances and the structural fix |
| [REPRODUCIBILITY](REPRODUCIBILITY.md) | result, with the command that regenerates it |

## 4 · Plans and state

| document | contents |
|---|---|
| [STATUS](STATUS.md) | one page: each workstream's state, open problems by priority, waiting on others |
| [OPEN_ITEMS_REVIEW](OPEN_ITEMS_REVIEW.md) | open modelling items with their reviews, tests, answers and pending decisions |
| [PHYSICS_PROGRAMME](PHYSICS_PROGRAMME.md) | the offline physics programme: tiers, phases and gates, blocked items, decisions |
| [MULTI_CLOCK_BODY_PLAN](MULTI_CLOCK_BODY_PLAN.md) | the multi-clock body's build plan: steps, gates, blockers, placeholders |
| [TRACKING](TRACKING.md) | defects (Open), finished work and where it lives (Done), fixed bugs (Fixed) |
| [SPRINT](SPRINT.md) | the current sprint board |
| [PLAN_SYNCHRONISATION_AND_BLADES](PLAN_SYNCHRONISATION_AND_BLADES.md) | the August plan for synchronisation and blades (superseded as master plan; kept for its design) |
| [PROJECT_MANAGEMENT](PROJECT_MANAGEMENT.md) | record-keeping rules: which document to update for each kind of change; where code and data live |
| Published plan *Blade and Body*, ledger, Model Compatibility Map | the staged plan, every applied force with its status, and which options run together (links in PROJECT_MANAGEMENT) |

## 5 · Product and operations

| document | contents |
|---|---|
| [TRAINER](TRAINER.md) | the trainer: what it is and how it is used |
| [REALTIME](REALTIME.md) | the real-time loop and its performance |
| [SCENERY](SCENERY.md) | what the 3-D renderer draws and where each piece comes from |
| [RACEDAY](RACEDAY.md) | the Charles race-day insight product |
| [RELEASING](RELEASING.md), [SIGNING](SIGNING.md) | building, signing and publishing releases |
