"""Early squaring's air cost, the oar strip model against Kleshnev's chart (SOURCES §303).

Kleshnev (RBN 2009/12, after Southampton engineers' calculations reported in RBN 2006/04) gives the boat-speed loss
against the share of the recovery rowed with the blade square: 0 % feathered throughout, 3.8 % (about 15 s over
2000 m) squared throughout, about 1.9 % squared from mid-recovery, in calm air; "up to 30 s" from mid-recovery in a
5 m/s headwind. His blade speed (~15 m/s relative to the air) is an eight's at 40 spm.

Here: [BR24]'s measured single stroke (as ``oar_air_strips.py``), the blade feathered flat from the release and
squared over the last ``q`` of the recovery (no turning time: the chart's idealisation), q = 0..1. The extra mean
oar force over q = 0 is turned into a speed loss at constant power with the total resistance proportional to v^2:
``loss = 1 - (F0 / (F0 + dF))^(1/3)``, ``F0`` the single's water drag at the measured speed (scaled from
``filter_wind_check``'s 84.1 N at 4.71 m/s) plus the still-air lump's hull and crew shares plus the oars' own load.

    python -I research/aero/squaring_loss_check.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]

import oar_air_strips as S  # noqa: E402
from coxswain.hydro.oar_air import OarAirModel  # noqa: E402
from coxswain.hydro.wind import AIR_DENSITY  # noqa: E402

#: Kleshnev's chart (RBN 2009/12), read off at 20 % steps to +-0.1 point: share of the recovery square -> speed loss %.
KLESHNEV = ((0.0, 0.0), (0.2, 0.5), (0.4, 1.4), (0.6, 2.4), (0.8, 3.3), (1.0, 3.8))


def mean_force(model, t, c, T, drive, s_rec, q, wind):
    v = c["Vs"]
    total = 0.0
    for A, V, side in (("A1", "V1", 1), ("A2", "V2", -1)):
        phi = -np.radians(c[A])
        psi = np.radians(c[V])
        phid, psid = S.ddt(phi, T), S.ddt(psi, T)
        for i in range(t.size):
            s = s_rec[i]
            out = s >= 0.0
            th = 0.5 * np.pi if (out and s < 1.0 - q) else 0.0
            f, _m, _pm = model.loads([0.0, side * S.PIN_Y, S.PIN_Z], side, phi[i], phid[i], psi[i], psid[i], th, 0.0,
                                     out, [v[i], 0.0, 0.0], np.zeros(3), [-wind, 0.0, 0.0])
            total += f[0]
    return total / t.size


def main():
    t, c, T = S.load()
    H = 0.5 * (c["H1"] + c["H2"])
    drive = H > 0.05 * H.max()
    s_rec = S.recovery_clock(drive)
    model = OarAirModel(tip=S.L_OAR - S.INBOARD, inboard=S.INBOARD, blade_area=S.BLADE_AREA, blade_length=0.45)
    v = float(c["Vs"].mean())
    water = 84.06 * (v / 4.71) ** 2
    lump_area = 10.93 / (0.5 * AIR_DENSITY * 4.71 ** 2)       # filter_wind_check's calibrated lump, m^2
    hull_crew = 0.5 * 0.5 * AIR_DENSITY * lump_area * np.mean(c["Vs"] ** 2)
    out = {"speed": v, "water": water, "hull_crew_still": hull_crew, "kleshnev": KLESHNEV, "cases": {}}
    print("[BR24] %.3f m/s: water %.1f N, hull and crew still air %.1f N" % (v, water, hull_crew))
    for wind in (0.0, 5.0):
        f0 = mean_force(model, t, c, T, drive, s_rec, 0.0, wind)
        rows = []
        for q in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
            f = mean_force(model, t, c, T, drive, s_rec, q, wind)
            hc = hull_crew * (1.0 if wind == 0.0 else np.mean((c["Vs"] + wind) ** 2) / np.mean(c["Vs"] ** 2))
            F0 = water + hc - f0
            loss = 1.0 - (F0 / (F0 - (f - f0))) ** (1.0 / 3.0)
            rows.append(dict(q=q, oars=-f, extra=-(f - f0), loss_pct=100 * loss, seconds=loss * 2000.0 / v))
            k = dict(KLESHNEV).get(q)
            print("  wind %+.0f m/s, square over the last %3.0f %% of the recovery: oars %.2f N (+%.2f), speed loss "
                  "%.2f %% (%.1f s / 2 km)%s" % (wind, 100 * q, -f, -(f - f0), 100 * loss, loss * 2000 / v,
                                                  "" if (k is None or wind) else "; Kleshnev %.1f %%" % k))
        out["cases"]["wind_%g" % wind] = rows
    path = os.path.join(S.OUT, "squaring_loss_br24.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
