"""Is the triceps long head's early EMG its shoulder-extension role? (SOURCES §284)

Pitto et al. 2024's ``arm_extensors`` module is the triceps brachii *long head*: biarticular, it extends the elbow and
the shoulder. Its on-water EMG peaks at 34 % of the drive, while the elbow optimisation (§275-283) solves the elbow
extensors late (centroid 62-71 %): a straight arm in tension carries almost no elbow moment, so an elbow-only optimiser
has nothing early for the extensors to do. The shoulder does: the handle's pull on hands below the shoulder flexes
the arm forward, and the shoulder extensors resist it.

This compares the *timing* of the joint demands logged by ``muscle_capacity.py`` (no strength needed, so the
unsourced shoulder strength, B3, does not enter) with the individual EMG envelopes, using the same drive mapping and
score as ``limb_excitation_optimisation.compare`` (peak, centroid over the drive, correlation at zero and best lag):

* shoulder-extension demand (the side-view shoulder moment, signed positive over the drive) against the triceps long
  head and the posterior deltoid (the other on-water shoulder extensor in Pitto's set);
* elbow-extension demand (the negative part of the elbow-flexion moment) against the triceps long head.

    python research/crew/triceps_long_head.py data/local/crew/muscle_capacity_..._rung2_footseat.json [...]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT]
import limb_excitation_optimisation as LEO                         # noqa: E402

from coxswain.crew.excitation import PITTO2024_FINISH, _read       # noqa: E402

PAIRS = (("shoulder_ext", "triceps_brachii_longus"), ("shoulder_ext", "deltoideus_posterior"),
         ("elbow_ext", "triceps_brachii_longus"), ("elbow_flex", "biceps_brachii"))


def demands(series):
    """The drive's demands on a uniform cycle grid (``LEO.N`` points), with the cycle scaled to Pitto's drive."""
    s = {k: np.asarray(v, float) for k, v in series.items()}
    t, F = s["t"], s["F"]
    D = float(t[np.flatnonzero(F > 0.05 * F.max())[-1]])
    P = D / PITTO2024_FINISH
    tau = np.linspace(0.0, P, LEO.N, endpoint=False)
    on = (t >= 0.0) & (t <= D)
    sh = s["shoulder"]
    sgn = np.sign(np.nanmedian(sh[on]))                            # extension positive over the drive
    raw = dict(shoulder_ext=sgn * sh, elbow_ext=-s["elbow"], elbow_flex=s["elbow"])
    out = {}
    for k, y in raw.items():
        y = np.where(np.isfinite(y), y, 0.0)
        g = np.interp(tau, t[on], np.maximum(y[on], 0.0), left=0.0, right=0.0)
        out[k] = g
    return tau, out, D, P, float(sgn)


def main(paths):
    cyc, env = _read()
    res = {}
    for path in paths:
        d = json.load(open(path))
        name = os.path.basename(path)
        print("demands from", name)
        res[name] = {}
        for a in ("cr06", "br24"):
            if a not in d or "shoulder" not in d[a]["series"]:
                print("  %s: no shoulder series (re-run muscle_capacity.py)" % a)
                continue
            tau, dem, D, P, sgn = demands(d[a]["series"])
            res[name][a] = dict(drive=D, shoulder_sign=sgn,
                                peak=dict(shoulder_ext=float(dem["shoulder_ext"].max()),
                                          elbow_ext=float(dem["elbow_ext"].max()),
                                          elbow_flex=float(dem["elbow_flex"].max())))
            print("  %s: drive %.2f s; peak demands shoulder extension %.0f, elbow extension %.0f, elbow flexion %.0f N.m"
                  % (a, D, *res[name][a]["peak"].values()))
            for dk, mk in PAIRS:
                emg = np.interp(np.mod(tau / P, 1.0), cyc, env[mk] / env[mk].max(), period=1.0)
                if dem[dk].max() <= 1e-9:
                    print("    %-12s vs %-24s: no demand" % (dk, mk))
                    continue
                v = LEO.compare(tau, dem[dk], emg, D, P)
                res[name][a]["%s~%s" % (dk, mk)] = v
                print("    %-12s vs %-24s: demand peak %3.0f %% / centroid %3.0f %%; EMG peak %3.0f %% / centroid %3.0f %%;"
                      " r %.2f at zero lag, %.2f at %+.0f ms" % (dk, mk, 100 * v["peak"], 100 * v["centroid"],
                                                                100 * v["emg_peak"], 100 * v["emg_centroid"],
                                                                v["r_zero"], v["r_best"], v["lag_ms"]))
    out = os.path.join(ROOT, "data", "local", "crew", "triceps_long_head.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
