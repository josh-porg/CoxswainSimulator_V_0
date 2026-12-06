"""Rung 2's force curve against the sculling averages B2s uses (SOURCES §287, part 9).

B2s scores the *population* rowed on imposed sculling hands (rung 1) against the data author's sculling averages at
rate 32. Rung 2's athletes are not in it, so a change to their stroke cannot move it. This puts rung 2's own force
curves beside the same reference, at the six drive-time fractions a rung-2 result records (10, 20, 30, 50, 70, 90 %),
and reads B2s's two population runs at the same six points from their logs. A diagnostic: the athletes row at their
own rates, six points are not B2s's eleven, and no band is attached.

    python research/validation/force_curve_vs_sculling.py RUNG2.json [...] [--population-logs FLEX.log RIGID.log]
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sculling_averages                                         # noqa: E402

POINTS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def reference_at_points(rate=32):
    ref = sculling_averages.reference(rate)
    return np.interp(100.0 * np.array(POINTS), ref["time"], ref["force"])


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rung2", nargs="*")
    ap.add_argument("--population-logs", nargs="*", default=[],
                    help="population_kinematics.py logs (their rate-32 sculling table is read at the same points)")
    a = ap.parse_args()
    ref = reference_at_points()
    print("sculling averages, rate 32, force %% of peak at 10/20/30/50/70/90 %% of the drive: %s"
          % np.round(ref).astype(int).tolist())
    for path in a.rung2:
        d = json.load(open(path))
        for name in ("cr06", "br24"):
            if name not in d:
                continue
            fs = d[name]["rung2"]["force_shape"]
            m = np.array([100.0 * fs["at"][str(p)] / fs["peak"] for p in POINTS])
            print("%s %s: %s  rms %.1f pt; peak at %.0f %% of the drive, centre %.2f"
                  % (os.path.basename(path), name, np.round(m).astype(int).tolist(), rms(m, ref), 100 * fs["peak_at"],
                     fs["centre"]))
    for path in a.population_logs:
        text = open(path, encoding="utf-8", errors="replace").read()
        block = text[text.index("sculling averages at rate 32"):]
        rows = re.findall(r"^\s*(\d+)%\s*\|\s*(-?\d+)\s+(-?\d+)\s*\|", block, flags=re.M)
        t, r, m = (np.array([float(x[i]) for x in rows]) for i in range(3))
        six = np.interp(100.0 * np.array(POINTS), t, m)
        print("%s (population, imposed hands): %s  rms %.1f pt at the six points; %.1f over its %d"
              % (os.path.basename(path), np.round(six).astype(int).tolist(), rms(six, ref), rms(m, r), len(rows)))


if __name__ == "__main__":
    main()
