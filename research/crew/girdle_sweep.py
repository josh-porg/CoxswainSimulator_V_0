"""The shoulder girdle's series yield swept over its physiological range (SOURCES §283; B3's stiffness).

    .venv/Scripts/python.exe research/crew/girdle_sweep.py [--yields 0 0.004 0.008 0.0113 0.02 0.03]

Reads the straight-arm muscle checks and limb optimisations already run with the sourced thoracic and scapular terms
plus ``girdle@<yield>`` (``muscle_capacity.py --rung2 --catch-posture straight-arms --hand-terms thoracic scapular
girdle@y``, then ``limb_excitation_optimisation.py`` on its output; yield 0 is the §282 run without the girdle) and
tabulates, per athlete and yield: the stretcher's peak (the catch spike), speed and power against measured, and the
elbow and knee groups' solved timing against their EMG. Nothing is chosen: the range is the short-range-stiffness
estimate (4-11 mm, ``coxswain.crew.hand_chain.GIRDLE_SRS_YIELD``) widened to the athletes' unsourced remainder (~24 mm)
and beyond. Writes data/local/crew/girdle_sweep.json.
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "data", "local", "crew")
BASE = "straightarms_thoracic_scapular"


def _stem(y):
    return BASE + ("" if not y else "_girdle@%g" % y) + "_rung2_footseat"


def row(name, y):
    stem = _stem(y)
    m = json.load(open(os.path.join(OUT, "muscle_capacity_%s.json" % stem)))[name]
    lim = json.load(open(os.path.join(OUT, "limb_excitation_optimisation_muscle_capacity_%s.json" % stem)))[name]
    el, kn = lim["elbow"], lim["knee"]
    return dict(yield_m=y, stretcher_peak=m["stretcher_peak"], speed=m["model"]["speed"], power=m["model"]["power"],
                measured_speed=m["measured"]["speed"], measured_power=m["measured"]["power"],
                flexor_centroid=el["flexors"]["centroid"], flexor_peak=el["flexors"]["peak"],
                flexor_r0=el["flexors"]["r_zero"], emg_flexor_centroid=el["flexors"]["emg_centroid"],
                triceps_centroid=el["extensors"]["centroid"], emg_triceps_centroid=el["extensors"]["emg_centroid"],
                knee_centroid=kn["extensors"]["centroid"], emg_knee_centroid=kn["extensors"]["emg_centroid"],
                knee_r2=kn["r2"], elbow_r2=el["r2"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yields", nargs="+", type=float, default=[0.0, 0.004, 0.008, 0.0113, 0.02, 0.03])
    a = ap.parse_args()
    out = {}
    for name in ("cr06", "br24"):
        out[name] = [row(name, y) for y in a.yields]
        print("\n%s  yield mm | stretcher N | speed m/s (meas) | power W (meas) | flexors centroid/peak/r0 (EMG c) | "
              "triceps c (EMG) | knee c (EMG), r2" % name)
        for r in out[name]:
            print("  %5.1f | %6.0f | %.3f (%.3f) | %4.0f (%4.0f) | %3.0f %% / %3.0f %% / %+.2f (%2.0f %%) | %3.0f %% (%2.0f %%) "
                  "| %3.0f %% (%2.0f %%), %.2f" % (
                      1000 * r["yield_m"], r["stretcher_peak"], r["speed"], r["measured_speed"], r["power"],
                      r["measured_power"], 100 * r["flexor_centroid"], 100 * r["flexor_peak"], r["flexor_r0"],
                      100 * r["emg_flexor_centroid"], 100 * r["triceps_centroid"], 100 * r["emg_triceps_centroid"],
                      100 * r["knee_centroid"], 100 * r["emg_knee_centroid"], r["knee_r2"]))
    path = os.path.join(OUT, "girdle_sweep.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
