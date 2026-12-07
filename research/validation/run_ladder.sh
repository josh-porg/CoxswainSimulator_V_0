#!/usr/bin/env bash
# The validation ladder on a rung-2 result, with the standing inputs of every other rung (docs/VALIDATION_LADDER.md).
#
#   research/validation/run_ladder.sh RUNG2.json RUNG2_HALF_STEP.json "label" OUT.log
#
# Run from the repository root. ladder.py overwrites data/local/validation/ladder.json: after a what-if, run it again
# on the adopted configuration so that file holds the adopted ladder.
set -euo pipefail
V=data/local/validation
PYTHONPATH=. PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe research/validation/ladder.py \
  --rung2 "$1" --rung2-half "$2" \
  --bench data/local/blade/bench_dynamic_shaft_faceon1.3.json --bench-case "dynamic, Patton x0.1 2.1 kg" \
  --c1 $V/c1_handle_force_s290.json --scorecard $V/scorecard_research_2026-12-06_s290.log \
  --population $V/population_kinematics_medium_rbn2023.json $V/population_kinematics_rigid_rbn2023.json \
  --population-scull $V/population_rung2_generated_l14_scull_rbn2023-scull.json $V/population_rung2_generated_rigid_rbn2023-scull.json \
  --open-loop $V/open_loop_shaft.json --label "$3" > "$4" 2>&1
