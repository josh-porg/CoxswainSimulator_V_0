"""Filter's wind table for the single against the lump and against the oars in strips (SOURCES §301).

Filter (2009, p. 19; ``data/literature/filter2009_wind_2000m.csv``) tabulates the change of a single's 2000 m time in
head, tail and cross winds of 1-6 m/s, from his tunnel's aerodynamic shares (13 % of the hydrodynamic resistance at
boat speed, oars 50 %). Here the same question is put to three air models at the same power, by the cycle-mean force
balance

    P = v * ( R_w(v) + R_a(v, W) ),     R_w = R_w0 (v / v0)^2,

``v0`` Filter's calm single (4.71 m/s), ``R_a`` cycle-mean, ``R_w0`` such that the still-air ``R_a`` is 13 % of it in
the lump (Filter's premise), the same ``R_w0`` for every model:

* **lump**: :class:`coxswain.hydro.wind.AeroModel`'s three components (log profile on), charged in full;
* **lump, no profile**: the same with the wind felt at full strength (Filter's wind height is not stated);
* **strips**: the hull and crew from the lump, the oars from :class:`coxswain.hydro.oar_air.OarAirModel` on [BR24]'s
  measured stroke (``oar_air_strips.py``), its speed scaled to ``v`` and the oar's swing unchanged.

The 2000 m time is ``2000 / v``. Filter's cross wind (90 deg) is the same for head and tail, which a fore-aft balance
gives; it carries no steering cost.

    python -I research/aero/filter_wind_check.py
"""
import csv
import dataclasses
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]

from oar_air_strips import (BLADE_AREA, INBOARD, L_OAR, PIN_Y, PIN_Z, ddt, load,  # noqa: E402
                            recovery_clock)
from coxswain.hydro.oar_air import OarAirModel, feather_angle  # noqa: E402
from coxswain.hydro.wind import AeroModel  # noqa: E402

V0 = 4.71
TABLE = os.path.join(ROOT, "data", "literature", "filter2009_wind_2000m.csv")
OUT = os.path.join(ROOT, "data", "local", "aero")


class Stroke:
    """[BR24]'s measured stroke, sampled once; the oars' cycle-mean fore-aft air force at boat speed v and wind."""

    def __init__(self, model):
        t, c, T = load()
        H = 0.5 * (c["H1"] + c["H2"])
        self.drive = H > 0.05 * H.max()
        self.s = recovery_clock(self.drive)
        self.rate = 60.0 / T
        self.T, self.c, self.model = T, c, model
        self.vbar = float(c["Vs"].mean())
        self.trec = T * (1.0 - self.drive.mean())
        self.kin = []
        for A, V, side in (("A1", "V1", 1), ("A2", "V2", -1)):
            phi = -np.radians(c[A]); psi = np.radians(c[V])
            self.kin.append((side, phi, ddt(phi, T), psi, ddt(psi, T)))

    def mean_force(self, v, wind_hull):
        scale = v / self.vbar
        total = 0.0
        for side, phi, phid, psi, psid in self.kin:
            for i in range(phi.size):
                th, dth = feather_angle(self.s[i], self.rate)
                f, _m, _p = self.model.loads([0.0, side * PIN_Y, PIN_Z], side, phi[i], phid[i], psi[i], psid[i], th,
                                             dth / self.trec, self.s[i] >= 0.0,
                                             [self.c["Vs"][i] * scale, 0.0, 0.0], np.zeros(3), wind_hull)
                total += f[0]
        return total / self.kin[0][1].size


def lump_force(aero, v, wind_hull):
    f, _m = aero.loads(np.asarray(wind_hull, dtype=float), np.array([v, 0.0, 0.0]), np.eye(3), symmetric=True)
    return float(f[0])


def solve_speed(power, r_w0, air):
    """v with P = v (R_w0 (v/v0)^2 - F_air(v)); F_air the (negative) fore-aft air force."""
    lo, hi = 2.0, 8.0
    for _ in range(32):
        v = 0.5 * (lo + hi)
        if v * (r_w0 * (v / V0) ** 2 - air(v)) > power:
            hi = v
        else:
            lo = v
    return 0.5 * (lo + hi)


def main():
    from coxswain.boats.catalog import single_scull
    rows = list(csv.DictReader(l for l in open(TABLE) if not l.startswith("#")))
    filt = {(r["flow"], float(r["wind_m_s"])): [float(r["dt_%ddeg_s" % a]) for a in (0, 30, 60, 90)]
            for r in rows if r["boat"] == "1x"}
    aero = AeroModel.calibrate(single_scull(), reference_speed=V0)
    aero_flat = dataclasses.replace(aero, use_log_profile=False)
    aero_no_oars = dataclasses.replace(aero, oar_area=0.0)
    stroke = Stroke(OarAirModel(tip=L_OAR - INBOARD, inboard=INBOARD, blade_area=BLADE_AREA, blade_length=0.45))
    still_lump = -lump_force(aero, V0, np.zeros(3))
    r_w0 = still_lump / 0.13
    models = {
        "lump": lambda v, w: lump_force(aero, v, w),
        "lump_no_profile": lambda v, w: lump_force(aero_flat, v, w),
        "strips": lambda v, w: lump_force(aero_no_oars, v, w) + stroke.mean_force(v, w),
    }
    still = {k: -m(V0, np.zeros(3)) for k, m in models.items()}
    print("1x at %.2f m/s: R_w0 %.1f N; still air: lump %.2f N (13.0 %%), strips %.2f N (%.1f %%; oars %.2f N "
          "against the lump's %.2f)" % (V0, r_w0, still["lump"], still["strips"], 100 * still["strips"] / r_w0,
                                        -stroke.mean_force(V0, np.zeros(3)),
                                        0.5 * aero.density * aero.oar_area * V0 ** 2))
    power = V0 * (r_w0 + still_lump)
    res = {"r_w0": r_w0, "still": still, "cases": []}
    print("  2000 m time change, s (headwind +); Filter | lump | lump, no profile | strips")
    for flow in ("head", "tail"):
        for W in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            for k_ang, ang in enumerate((0.0, 30.0, 60.0, 90.0)):
                a = np.radians(ang)
                sign = -1.0 if flow == "head" else 1.0
                wind = np.array([sign * W * np.cos(a), W * np.sin(a), 0.0])
                out = {}
                for name, m in models.items():
                    v_calm = solve_speed(power, r_w0, lambda v: m(v, np.zeros(3)))
                    v_w = solve_speed(power, r_w0, lambda v: m(v, wind))
                    out[name] = 2000.0 / v_w - 2000.0 / v_calm
                f = filt[(flow, W)][k_ang]
                res["cases"].append(dict(flow=flow, wind=W, angle=ang, filter=f, **out))
                if ang in (0.0, 90.0):
                    print("  %s %.0f m/s %2.0f deg: %+6.1f | %+6.1f | %+6.1f | %+6.1f"
                          % (flow, W, ang, f, out["lump"], out["lump_no_profile"], out["strips"]))
    # summary: rms against Filter over the head/tail rows at 0 deg
    for name in models:
        e = [c[name] - c["filter"] for c in res["cases"] if c["angle"] == 0.0]
        res["rms_0deg_" + name] = float(np.sqrt(np.mean(np.square(e))))
        print("  rms against Filter, along the course: %-16s %.1f s" % (name, res["rms_0deg_" + name]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "filter_wind_check_1x.json"), "w"), indent=1)
    print("-> data/local/aero/filter_wind_check_1x.json")


if __name__ == "__main__":
    main()
