"""What crediting the lumbar spine's passive moment at the hip does, on the ladder's own stroke (for the user's decision;
OPEN_ITEMS_REVIEW §293, SOURCES §295).

With the trunk one rigid segment, the trunk-thigh moment M passes through the hip and the lumbar joint in series: each
joint carries M whole (less the pelvis's own small terms). The hip carries it with the hip extensors and the hip's
passive tissues (Silder et al. 2007); the lumbar joint with the back extensors and the lumbar passive tissues (Dolan,
Mannion & Adams 1994). §271's trunk modules subtract both passive moments from one M, i.e. treat the joints as if in
parallel. This reads the muscle check's ladder stroke (``muscle_capacity.py --ladder``) three ways:

  lumped (§271)   a = (M - P_hip - P_lumbar) / C_hip
  hip, in series  a = (M - P_hip) / C_hip            (what the muscle check reports, §292)
  lumbar          M - P_lumbar, the back extensors' share, against a lumbar extension strength (no source in the repo)

C_hip is Anderson's hip-extension capacity on the stroke's anatomical angle and speed, recovered from the check's own
activation. Nothing is changed in any model.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import rung2_trunk_modules as TM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT = os.path.join(ROOT, "data", "local", "crew", "muscle_capacity_ladder_footseat.json")
SEX = {"cr06": "F", "br24": "M"}


def dolan(th, sex, catch=TM.LUMBAR_FRACTION_CATCH, finish=TM.LUMBAR_FRACTION_FINISH):
    """rung2_trunk_modules.TrunkMuscles.passive_lumbar on a stroke's angle array (the same formula, vectorised)."""
    lo, hi = float(np.min(th)), float(np.max(th))
    s = np.clip((th - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    f = finish + s * (catch - finish)
    full = TM.DOLAN1994_FULL_FLEXION_NM[sex]
    return 25.0 + (full - 25.0) * (np.exp(TM.DOLAN_K * f) - 1.0) / (np.exp(TM.DOLAN_K) - 1.0)


def read(path, name, catch):
    s = json.load(open(path, encoding="utf-8"))[name]["series"]
    t, c = np.asarray(s["t"], float), np.asarray(s["c"], float)
    M, Ph, a = (np.asarray(s[k], float) for k in ("hip_ext", "hip_passive", "a_hip"))
    th = np.asarray(s["th_hip"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.where(np.abs(a) > 1e-6, (M - Ph) / a, np.nan)
    C = np.interp(np.arange(len(C)), np.flatnonzero(np.isfinite(C)), C[np.isfinite(C)])
    Pl = dolan(th, SEX[name], catch=catch)
    drive = np.asarray(s["F"], float) > 0.05 * float(np.max(s["F"]))
    return dict(t=t, M=M, Ph=Ph, Pl=Pl, C=C, drive=drive)


def summary(r):
    a_series = (r["M"] - r["Ph"]) / r["C"]
    a_lumped = (r["M"] - r["Ph"] - r["Pl"]) / r["C"]
    d = r["drive"]
    i0 = int(np.argmax(r["M"]))
    return dict(
        M_peak=float(r["M"].max()), P_hip_at_peak=float(r["Ph"][i0]), P_lumbar_at_peak=float(r["Pl"][i0]),
        P_hip_catch=float(r["Ph"][d][0]), P_lumbar_catch=float(r["Pl"][d][0]),
        P_lumbar_drive_mean=float(r["Pl"][d].mean()), P_hip_drive_mean=float(r["Ph"][d].mean()),
        hip_series_peak=float(a_series.max()), hip_series_over1=float(np.mean(a_series[d] > 1.0)),
        hip_lumped_peak=float(a_lumped.max()), hip_lumped_over1=float(np.mean(a_lumped[d] > 1.0)),
        lumbar_active_peak=float((r["M"] - r["Pl"]).max()),
        P_lumbar_recovery_mean=float(r["Pl"][~d].mean()), M_recovery_min=float(r["M"][~d].min()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("demands", nargs="?", default=DEFAULT)
    a = ap.parse_args()
    out = {}
    for name in ("cr06", "br24"):
        out[name] = {}
        for catch in (0.8, 0.9, 1.0):
            out[name][str(catch)] = s = summary(read(a.demands, name, catch))
            print("%s lumbar catch %.1f: M peak %.0f N m; at the peak P_hip %.0f, P_lumbar %.0f; at the catch P_hip %.0f,"
                  " P_lumbar %.0f; drive mean P_hip %.0f, P_lumbar %.0f" % (
                      name, catch, s["M_peak"], s["P_hip_at_peak"], s["P_lumbar_at_peak"], s["P_hip_catch"],
                      s["P_lumbar_catch"], s["P_hip_drive_mean"], s["P_lumbar_drive_mean"]))
            print("    hip activation: series peak %.2f (%.0f %% of drive > 1); lumped peak %.2f (%.0f %% > 1);"
                  " back extensors' active share peak %.0f N m; recovery: P_lumbar mean %.0f, M min %.0f" % (
                      s["hip_series_peak"], 100 * s["hip_series_over1"], s["hip_lumped_peak"],
                      100 * s["hip_lumped_over1"], s["lumbar_active_peak"], s["P_lumbar_recovery_mean"],
                      s["M_recovery_min"]))
    path = os.path.join(os.path.dirname(a.demands), "trunk_series_lumbar.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
