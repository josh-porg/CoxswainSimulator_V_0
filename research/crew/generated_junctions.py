"""Where the body-generated oar law is not smooth (SOURCES §286 part 8, items a and b).

The generated stroke (handle_rung1._straight_arm_boat) is two tables, catch to finish and finish to catch, each
splined on its own. This prints, per athlete, what the simulator is handed at the two junctions and inside each table:

* the oar's rate just before and just after the catch and the finish (a jump is an impulse at the hands);
* the tables' largest second differences and where they sit (a snapped end point, or a kink in a term);
* the peak angular acceleration through the drive and the recovery.

    python research/crew/generated_junctions.py [--hand-terms thoracic scapular]
    python research/crew/generated_junctions.py --runs data/local/crew/muscle_capacity_..._entry.json [...]

``--runs``: what those junctions do to the hands in a simulated stroke (muscle_capacity.py's saved series): the handle
force on the catch sample against the next one, and its swing through the recovery (blade out, 0.1 s clear of the
release and of the next catch).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rung2_clock as C2                                         # noqa: E402
import validate_blade as V                                       # noqa: E402


def junctions(name, terms):
    C2.R.CATCH_POSTURE, C2.R.HAND_TERMS = "straight-arms", tuple(terms)
    boat = C2.R.boat_for(name, V.ATHLETES[name][0](), "on-water", drive_law=True)
    sw, tm = boat.oar_sweep, boat.timing
    P, df = float(tm.period), float(tm.drive_fraction)
    D = df * P
    eps = 1e-6
    out = dict(period=P, drive_time=D)
    for label, t0 in (("catch", 0.0), ("finish", D)):
        before = float(sw.rate(np.array([(t0 - eps) % P]), tm)[0])
        after = float(sw.rate(np.array([t0 + eps]), tm)[0])
        out[label] = dict(rate_before=np.degrees(before), rate_after=np.degrees(after),
                          jump=np.degrees(after - before))
    for which, span in (("drive", D), ("recovery", P - D)):
        x, a = (np.asarray(v, float) for v in getattr(sw, which))
        h = (x[1] - x[0]) * span
        acc = np.degrees(np.diff(a, 2)) / h**2                   # deg/s^2 at the interior points
        k = np.argsort(-np.abs(acc))[:4]
        end_first = np.degrees((a[1] - a[0]) - (a[2] - a[1]))    # the end intervals against their neighbours, deg
        end_last = np.degrees((a[-1] - a[-2]) - (a[-2] - a[-3]))
        body = np.abs(acc[3:-3])
        out[which] = dict(step=h, largest=[(float(x[i + 1]), float(acc[i])) for i in sorted(k)],
                          interior_peak=float(body.max()), interior_at=float(x[4 + int(np.argmax(body))]),
                          end_first_deg=float(end_first), end_last_deg=float(end_last))
    return out


def forces(path):
    import json
    from drive_window import drive_window
    for name, r in json.load(open(path)).items():
        if not (isinstance(r, dict) and "series" in r):
            continue
        t, F = np.asarray(r["series"]["t"], float), np.asarray(r["series"]["F"], float)
        end = t[drive_window(F)[1]]
        rec = (t > end + 0.1) & (t < t[-1] - 0.1)
        print("  %s: catch sample %.0f N, next %.0f N (excess %+.0f); recovery %.2f-%.2f s: %.0f to %.0f N "
              "(swing %.0f, rms about its mean %.0f)" % (name, F[0], F[1], F[0] - F[1], t[rec][0], t[rec][-1],
                                                         F[rec].min(), F[rec].max(), np.ptp(F[rec]), np.std(F[rec])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="muscle_capacity.py result files to read instead")
    ap.add_argument("--athletes", nargs="+", default=["cr06", "br24"])
    ap.add_argument("--hand-terms", nargs="*", default=["thoracic", "scapular"])
    a = ap.parse_args()
    for path in a.runs:
        print(os.path.basename(path))
        forces(path)
    if a.runs:
        return
    for name in a.athletes:
        r = junctions(name, a.hand_terms)
        print("\n%s: period %.3f s, drive %.3f s; hand terms %s" % (name, r["period"], r["drive_time"], a.hand_terms))
        for label in ("catch", "finish"):
            j = r[label]
            print("  %-6s rate %+8.2f -> %+8.2f deg/s (jump %+7.2f)" % (label, j["rate_before"], j["rate_after"],
                                                                       j["jump"]))
        for which in ("drive", "recovery"):
            w = r[which]
            print("  %-8s table step %.2f ms; interior peak %.0f deg/s^2 at %.3f; end steps off their neighbours "
                  "by %+.4f (first) and %+.4f deg (last)" % (which, 1e3 * w["step"], w["interior_peak"],
                                                             w["interior_at"], w["end_first_deg"], w["end_last_deg"]))
            print("           largest second differences: " + ", ".join("%.3f: %+.0f" % p for p in w["largest"]))


if __name__ == "__main__":
    main()
