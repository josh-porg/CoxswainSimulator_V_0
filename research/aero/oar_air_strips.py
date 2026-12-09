"""The oars' air load on a measured stroke, with the strip model the simulator will use (SOURCES §301).

Replaces the sizing in ``oar_air_estimate.py`` (SOURCES §300) with :class:`coxswain.hydro.oar_air.OarAirModel`: shaft
strips in cross-flow, the blade's spanwise strips each with its own velocity (boat + swing about the pin + wind at
its height), Ortiz et al.'s measured plate normal coefficient at the aspect ratio the in-plane flow sees, the feather
on Sabatini & Genovese's measured timing and -- here -- [BR24]'s own measured vertical oar angle (BioRow file
M1x_R32.csv, ~20-stroke average at 27 Hz) for the blade's height. Open loop: the boat's measured speed, nothing
fed back.

Reported: the cycle-mean fore-aft force of both oars (shaft and blade), the recovery's share, the spanwise centre of
pressure of the blade's load against its centre, and the brackets -- the blade near the water (``near_wall`` 0.6),
the pitching plate's rotational term (feathering axis at 0.25 and 0.8 chord), square or feathered throughout --
against the lump's oar share. Then headwind and tailwind at 5 m/s, the oars' share of the change.

    python -I research/aero/oar_air_strips.py
"""
import csv
import dataclasses
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT]
DATA = os.path.join(ROOT, "data", "local", "biorow", "M1x_R32.csv")
OUT = os.path.join(ROOT, "data", "local", "aero")

from coxswain.hydro.oar_air import OarAirModel, feather_angle, recovery_fractions  # noqa: E402

PIN_Z = 0.32            # m, the catalogue single's oarlock height above the waterline
PIN_Y = 0.80            # m, half the span
L_OAR, INBOARD = 2.885, 0.875     # [BR24]'s sculls (BioRow header)
BLADE_AREA = 0.0779               # Big Blade scull, assumed for [BR24] (chapter 2)


def load():
    rows = list(csv.DictReader(open(DATA)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t = col("Ti")
    return t[:-1], {k: col(k)[:-1] for k in ("Vs", "A1", "A2", "V1", "V2", "H1", "H2")}, t[-1] - t[0]


def ddt(y, T):
    return (np.roll(y, -1) - np.roll(y, 1)) / (2 * T / y.size)


def recovery_clock(drive):
    """Per sample: recovery fraction s in [0, 1] (time since the release over the recovery), or -1 in the drive."""
    n = drive.size
    start = next(i for i in range(n) if not drive[i] and drive[i - 1])
    m = int((~drive).sum())
    s = np.full(n, -1.0)
    for k in range(m):
        s[(start + k) % n] = k / max(m - 1, 1)
    return s


def oar_clocks(c):
    """Each oar's recovery clock (:func:`recovery_clock`) from its own blade height: the blade is in the water while
    its vertical angle is at or below 0 (BioRow: 0 puts the blade's centre at the waterline; +-3 deg its edges).

    Not the handle force: the force channel rises ~0.2 s before the blade reaches the water, as the sensor turns with
    the squaring blade (Kleshnev, personal communication 2026-11-22), so a force threshold ends the recovery ~12 deg of
    oar travel before the catch (SOURCES §304)."""
    return {A: recovery_clock(c[V] <= 0.0) for A, V in (("A1", "V1"), ("A2", "V2"))}


def run(model, t, c, T, clocks, rate, wind=0.0, mode="schedule"):
    v = c["Vs"]
    Fx = np.zeros(t.size); Fs = np.zeros(t.size); Fb = np.zeros(t.size)
    r_cp = []
    shaft_only = dataclasses.replace(model)
    for A, V, side in (("A1", "V1", 1), ("A2", "V2", -1)):
        phi = -np.radians(c[A])                      # BioRow: catch negative; the model: catch positive
        psi = np.radians(c[V])
        phid, psid = ddt(phi, T), ddt(psi, T)
        Trec = T * float((clocks[A] >= 0).mean())
        for i in range(t.size):
            s = clocks[A][i]
            if mode == "square":
                th, thd = 0.0, 0.0
            elif mode == "feathered":
                th, thd = (0.5 * np.pi, 0.0) if s >= 0 else (0.0, 0.0)
            else:
                th, dth = feather_angle(s, rate)
                thd = dth / Trec
            out = s >= 0.0
            f, _m, _pm = model.loads([0.0, side * PIN_Y, PIN_Z], side, phi[i], phid[i], psi[i], psid[i], th, thd, out,
                                     [v[i], 0.0, 0.0], np.zeros(3), [-wind, 0.0, 0.0])
            fs, _m2, _ = shaft_only.loads([0.0, side * PIN_Y, PIN_Z], side, phi[i], phid[i], psi[i], psid[i], th, thd,
                                          False, [v[i], 0.0, 0.0], np.zeros(3), [-wind, 0.0, 0.0])
            Fx[i] += f[0]; Fs[i] += fs[0]; Fb[i] += f[0] - fs[0]
    return Fx, Fs, Fb


def blade_cop(model, phi, phid, psi, psid, v, th):
    """The blade's spanwise centre of pressure, from its strips, at one instant."""
    m1 = dataclasses.replace(model)
    # moment about the pin from the blade only, over its force normal to the shaft
    f_all, _m, pm_all = m1.loads([0, PIN_Y, PIN_Z], 1, phi, phid, psi, psid, th, 0.0, True, [v, 0, 0], np.zeros(3),
                                 np.zeros(3))
    f_sh, _m, pm_sh = m1.loads([0, PIN_Y, PIN_Z], 1, phi, phid, psi, psid, th, 0.0, False, [v, 0, 0], np.zeros(3),
                               np.zeros(3))
    ce = np.cos(psi - np.arcsin(PIN_Z / model.blade_centre))       # the oar's elevation (oar_air.OarAirModel.loads)
    c, s = np.cos(phi), np.sin(phi)
    d_phi = np.array([c * ce, -s * ce, 0.0])
    fn = float((np.asarray(f_all) - np.asarray(f_sh)) @ d_phi)
    return (pm_all - pm_sh) / fn if abs(fn) > 1e-9 else float("nan")


def main():
    t, c, T = load()
    os.makedirs(OUT, exist_ok=True)
    clocks = oar_clocks(c)
    s_rec = clocks["A1"]
    rate = 60.0 / T
    f_f, f_c = recovery_fractions(rate)
    base = OarAirModel(tip=L_OAR - INBOARD, inboard=INBOARD, blade_area=BLADE_AREA, blade_length=0.45)
    print("[BR24] %.1f spm, mean speed %.3f m/s; feather over %.2f and squaring over %.2f of the recovery "
          "(Sabatini & Genovese at this rate); blade %.4f m^2, chord %.3f m, centre %.3f m from the pin, "
          "Rossby r/c %.1f" % (rate, c["Vs"].mean(), f_f, f_c, BLADE_AREA, base.chord, base.blade_centre,
                               base.blade_centre / base.chord))
    # the 45-degree fraction, against Gravenhorst's 0.599
    ss = np.linspace(0, 1, 2001)
    frac45 = np.mean([feather_angle(x, rate)[0] > np.pi / 4 for x in ss])
    print("  blade past 45 deg for %.3f of the recovery (Gravenhorst 2015, 29-36 spm: 0.599)" % frac45)
    res = {"rate": rate, "f_feather": f_f, "f_square": f_c, "frac45": frac45}
    cases = [("central", base, "schedule"),
             ("near_wall_0.6", dataclasses.replace(base, near_wall=0.6), "schedule"),
             ("pitch_axis_0.25", dataclasses.replace(base, pitch_axis=0.25), "schedule"),
             ("pitch_axis_0.80", dataclasses.replace(base, pitch_axis=0.80), "schedule"),
             ("square_throughout", base, "square"),
             ("feathered_throughout", base, "feathered")]
    for name, model, mode in cases:
        Fx, Fs, Fb = run(model, t, c, T, clocks, rate, mode=mode)
        rec = (clocks["A1"] >= 0) | (clocks["A2"] >= 0)
        r = dict(mean=float(Fx.mean()), shaft=float(Fs.mean()), blade=float(Fb.mean()),
                 recovery_share=float(Fx[rec].sum() / Fx.sum()), peak=float(Fx.min()))
        res[name] = r
        print("  %-22s mean %.2f N (shaft %.2f, blade %.2f); %.0f %% on the recovery; peak %.2f N"
              % (name, r["mean"], r["shaft"], r["blade"], 100 * r["recovery_share"], r["peak"]))
    # spanwise centre of pressure of the square blade at mid-recovery and early recovery
    i_mid = int(np.argmin(np.abs(s_rec - 0.5)))
    phi = -np.radians(c["A1"]); psi = np.radians(c["V1"])
    for label, i in (("mid-recovery", i_mid), ("early recovery", int(np.argmin(np.abs(s_rec - 0.1)))),
                     ("late recovery", int(np.argmin(np.abs(s_rec - 0.9))))):
        cp = blade_cop(base, phi[i], ddt(phi, T)[i], psi[i], ddt(psi, T)[i], c["Vs"][i], 0.0)
        print("  square blade's centre of pressure, %s (swing %.2f rad/s): %.3f m from the pin (centre %.3f)"
              % (label, ddt(phi, T)[i], cp, base.blade_centre))
        res["cop_" + label.replace(" ", "_")] = cp
    # wind: 5 m/s head and tail at 10 m, the oars' change against still air
    for wind in (5.0, -5.0):
        Fx, _, _ = run(base, t, c, T, clocks, rate, wind=wind)
        res["wind_%+.0f" % wind] = float(Fx.mean())
        print("  wind %+.0f m/s (headwind +): oars %.2f N, change %+.2f N"
              % (wind, Fx.mean(), Fx.mean() - res["central"]["mean"]))
    try:
        from coxswain.boats.catalog import single_scull
        from coxswain.hydro.wind import AeroModel, AIR_DENSITY
        aero = AeroModel.calibrate(single_scull())
        v = c["Vs"]
        lump = -0.5 * AIR_DENSITY * aero.oar_area * float(np.mean(v * v))
        res["lump_oars"] = lump
        print("  the lump's oar share at <v^2>: %.2f N (strips/lump %.2f)" % (lump, res["central"]["mean"] / lump))
    except Exception as e:  # pragma: no cover
        print("  (lump not computed: %s)" % e)
    json.dump(res, open(os.path.join(OUT, "oar_air_strips_br24.json"), "w"), indent=1)
    print("-> data/local/aero/oar_air_strips_br24.json")


if __name__ == "__main__":
    main()
