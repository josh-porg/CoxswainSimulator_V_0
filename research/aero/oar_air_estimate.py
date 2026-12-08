"""How large is the oars' own air load, stroke by stroke, square against feathered? (SOURCES §300)

A sizing study, not a model change. The simulator lumps the oars' air area (half of [K13]'s calibrated total) at one
point 0.85 m to one side and charges it only beyond still air (MODELLING_ASSUMPTIONS A6). Here each oar carries its
own load from [BR24]'s measured stroke (BioRow file M1x_R32.csv: boat speed, horizontal and vertical oar angles, a
~20-stroke average at 27 Hz), quasi-steady, in still air:

* **the shaft**, as cylinder elements in cross-flow, Kuyt, Greidanus & Westerweel (2016, Procedia Eng. 147:110):
  the flow perpendicular to the shaft from the boat's speed and the oar's swing, the force along it
  (the "independence principle", which they verified at 30 and 60 degrees of yaw), C_D of a smooth cylinder in the
  subcritical range they measured (Re 1e4 to 4e4 on a race stroke): 1.2 (White, Fluid Mechanics), bracketed 1.0-1.25;
  outboard diameter 40 mm at the pin to 35 mm at the blade (their measured sculls), the inboard 30 mm;
* **the blade**, as a thin flat plate: pressure-dominated, so the force acts along the blade's normal (drag/lift ~
  tan(alpha), Ortiz, Rival & Wood 2015, Energies 8:2438), with the normal plate's C_D = 1.11 + 0.02 (a/b + b/a)
  (ESDU 70015, their Eq. 3) and the centre of pressure at the plate's centre at every incidence (their conclusion for
  small aspect ratios). C_N(alpha) between C_N90 sin(alpha) and C_N90 min(1, 2 sin(alpha)) (a bracket: their Fig. 4c
  is not digitised). Square: the face normal is horizontal and perpendicular to the shaft. Feathered: the face is
  horizontal, so the normal force is vertical (it carries no fore-aft load); the fore-aft load is skin friction
  (laminar, 1.328 / sqrt(Re) per side) plus the edge (5 mm thick, C_D 1);
* **the blade in the water** through the drive (the handle force above 5 % of its peak): no air load on the blade
  then; the shaft outboard of the pin is in the air throughout (its wetted end ignored).

**The feathering timing** (the renderer's SQUARE_UP_AT = 0.55 and FEATHER_SPAN are drawings, not sources) comes from
Gravenhorst (2015, ETH Zurich doctoral thesis, doi 10.3929/ethz-a-010406961), Table 12: oar-mounted IMUs on 18
scullers in singles; racing, world-class R1-R8 (29-36 spm): recovery/drive 0.974 and feathered/squared 0.419 by time
(45-degree threshold on the rotation; phases from the horizontal oar angle's extremes). So the blade is past 45
degrees for 0.599 of the recovery. The feather is a flick just after the finish ("feathering usually happens just
after the" finish, their finish detector); the squaring's own duration is not tabulated, so it is bracketed at 15 and
40 % of the recovery, its 45-degree crossing placed to give the 0.599. Brackets kept: square through the whole
recovery, and feathered through the whole of it.

Outputs the cycle-mean fore-aft air force of both oars (shaft and blade separately), its peak, the recovery's share,
and the moment about each pin; against the model's lumped oar share at the same mean speed.

    python -I research/aero/oar_air_estimate.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data", "local", "biorow", "M1x_R32.csv")
OUT = os.path.join(ROOT, "data", "local", "aero")
sys.path[:0] = [ROOT]

RHO, NU = 1.204, 1.516e-5           # air at 20 C
L_OAR, INBOARD = 2.885, 0.875       # [BR24]'s sculls (BioRow file header)
OUTBOARD = L_OAR - INBOARD          # pin to tip
BLADE_AREA = 0.0779                 # m^2, Concept2 Big Blade scull (assumed for [BR24], chapter 2)
BLADE_SPAN = 0.45                   # m, blade length along the shaft (assumption: Concept2 scull blades ~0.44-0.47)
BLADE_CHORD = BLADE_AREA / BLADE_SPAN
EDGE = 0.005                        # m, blade edge thickness (assumption)
R_BLADE = OUTBOARD - BLADE_SPAN / 2 # pin to the blade's centre (its centre of pressure, Ortiz et al.)
D_PIN, D_ROOT, D_IN = 0.040, 0.035, 0.030
N_EL = 60
PHI_REF = None
CN90 = 1.11 + 0.02 * (BLADE_SPAN / BLADE_CHORD + BLADE_CHORD / BLADE_SPAN)   # ESDU 70015


def load():
    rows = list(csv.DictReader(open(DATA)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t = col("Ti")
    return t[:-1], {k: col(k)[:-1] for k in ("Vs", "A1", "A2", "V1", "V2", "H1", "H2")}, t[-1] - t[0]


def ddt(y, T):
    n = y.size
    return (np.roll(y, -1) - np.roll(y, 1)) / (2 * T / n)


def feather_state(t, drive_mask, T, mode):
    """0 square, 1 feathered, through the cycle."""
    f = np.zeros_like(t)
    if mode == "square":
        return f
    rec = ~drive_mask
    if mode == "feathered":
        f[rec] = 1.0
        return f
    if mode.startswith("gravenhorst"):
        # the recovery from the oar angle's maximum (finish) to its minimum (catch); 45-degree crossings set by 0.599
        ramp = float(mode.split("_")[1])                 # the squaring's duration, fraction of the recovery
        n = t.size
        i_fin, i_cat = int(np.argmax(PHI_REF)), int(np.argmin(PHI_REF))
        m = (i_cat - i_fin) % n
        dt = T / n
        flick = 0.05                                     # s, the feather (assumption: a flick, as Gravenhorst)
        Trec = m * dt
        x45_sq = (flick / 2 + 0.599 * Trec) / Trec       # where the squaring crosses 45 degrees, fraction of recovery
        for k in range(m + 1):
            i = (i_fin + k) % n
            tt = k * dt
            s_ = tt / Trec
            if tt < flick:
                val = tt / flick
            else:
                val = float(np.clip(0.5 - (s_ - x45_sq) / ramp, 0.0, 1.0))
            f[i] = val
        return f
    # mid: feathered 0.10 s after the release, squaring from 60 % of the recovery to the catch
    n = t.size
    idx = np.where(rec)[0]
    # the recovery as a contiguous run (wrapping)
    start = next(i for i in idx if drive_mask[(i - 1) % n])
    order = [(start + k) % n for k in range(int(rec.sum()))]
    dt = T / n
    for k, i in enumerate(order):
        s = k / max(len(order) - 1, 1)
        tt = k * dt
        if tt < 0.10:
            f[i] = tt / 0.10
        elif s < 0.60:
            f[i] = 1.0
        else:
            f[i] = max(0.0, 1.0 - (s - 0.60) / 0.40)
    return f


def oar_loads(v, phi, phid, psi, psid, blade_in_water, feather, cd_cyl, cn_law):
    """Fore-aft air force on one oar (x positive bowward; drag negative) and its moment about the pin.

    phi from the perpendicular, positive toward the stern (BioRow's sign: catch negative), psi the vertical angle."""
    ex = np.array([-np.sin(phi) * np.cos(psi), np.cos(phi) * np.cos(psi), np.sin(psi)])        # along the shaft, out
    Fx_shaft = 0.0
    Mz = 0.0
    for r, dr, D in elements():
        u_rel_boat = r * phid * np.array([-np.cos(phi), -np.sin(phi), 0.0]) + r * psid * np.array([0, 0, 1.0])
        Va = np.array([-v, 0.0, 0.0]) - u_rel_boat                       # air relative to the element (still air)
        Vp = Va - np.dot(Va, ex) * ex
        q = np.linalg.norm(Vp)
        dF = 0.5 * RHO * cd_cyl * D * q * Vp * dr
        Fx_shaft += dF[0]
        rv = r * np.array([-np.sin(phi), np.cos(phi), 0.0])
        Mz += rv[0] * dF[1] - rv[1] * dF[0]
    Fx_blade = 0.0
    if not blade_in_water:
        r = R_BLADE
        u = r * phid * np.array([-np.cos(phi), -np.sin(phi), 0.0]) + r * psid * np.array([0, 0, 1.0])
        Va = np.array([-v, 0.0, 0.0]) - u
        V = np.linalg.norm(Va)
        # the face normal turns from horizontal (square) to vertical (feathered) about the shaft
        n_sq = np.cross(ex, [0.0, 0.0, 1.0]); n_sq /= np.linalg.norm(n_sq)
        n_fe = np.cross(n_sq, ex); n_fe /= np.linalg.norm(n_fe)
        th = feather * np.pi / 2
        n = np.cos(th) * n_sq + np.sin(th) * n_fe
        vn = np.dot(Va, n)
        sa = abs(vn) / max(V, 1e-9)
        cn = CN90 * (sa if cn_law == "sin" else min(1.0, 2.0 * sa))
        F = 0.5 * RHO * BLADE_AREA * cn * V * V * np.sign(vn) * n
        vt = Va - vn * n
        qt = np.linalg.norm(vt)
        re = max(qt * BLADE_CHORD / NU, 1.0)
        F = F + 0.5 * RHO * (2 * BLADE_AREA) * (1.328 / np.sqrt(re)) * qt * vt
        F = F + 0.5 * RHO * 1.0 * EDGE * BLADE_SPAN * qt * vt * np.sin(th)     # the edge, when feathered
        Fx_blade = F[0]
        rv = r * np.array([-np.sin(phi), np.cos(phi), 0.0])
        Mz += rv[0] * F[1] - rv[1] * F[0]
    return Fx_shaft, Fx_blade, Mz


_EL = None


def elements():
    global _EL
    if _EL is None:
        out = []
        r_root = OUTBOARD - BLADE_SPAN
        edges = np.linspace(0.0, r_root, N_EL + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            r = 0.5 * (a + b)
            out.append((r, b - a, D_PIN + (D_ROOT - D_PIN) * r / r_root))
        edges = np.linspace(-INBOARD, 0.0, N_EL // 3 + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            out.append((0.5 * (a + b), b - a, D_IN))
        _EL = out
    return _EL


def main():
    t, c, T = load()
    v = c["Vs"]
    os.makedirs(OUT, exist_ok=True)
    results = {}
    H = 0.5 * (c["H1"] + c["H2"])
    drive = H > 0.05 * H.max()
    print("[BR24] cycle %.3f s, mean speed %.3f m/s, drive %.0f %% of the cycle; blade %.4f m^2 (%.2f x %.3f m), "
          "C_N90 %.3f; centre of pressure %.2f m from the pin" % (T, v.mean(), 100 * drive.mean(), BLADE_AREA,
                                                                   BLADE_SPAN, BLADE_CHORD, CN90, R_BLADE))
    global PHI_REF
    PHI_REF = c["A1"]
    for mode in ("square", "gravenhorst_0.15", "gravenhorst_0.40", "feathered"):
        f = feather_state(t, drive, T, mode)
        for cd_cyl in (1.0, 1.2, 1.25):
            for law in ("sin", "2sin"):
                tot_s = np.zeros_like(t); tot_b = np.zeros_like(t); M = np.zeros((2, t.size))
                for k, (A, Vv) in enumerate((("A1", "V1"), ("A2", "V2"))):
                    phi = np.radians(c[A]); psi = np.radians(c[Vv])
                    phid, psid = ddt(phi, T), ddt(psi, T)
                    for i in range(t.size):
                        fs, fb, mz = oar_loads(v[i], phi[i], phid[i], psi[i], psid[i], bool(drive[i]), f[i],
                                               cd_cyl, law)
                        tot_s[i] += fs; tot_b[i] += fb; M[k, i] = mz
                key = "%s_cd%.2f_%s" % (mode, cd_cyl, law)
                results[key] = dict(shaft_mean=float(tot_s.mean()), blade_mean=float(tot_b.mean()),
                                    total_mean=float((tot_s + tot_b).mean()),
                                    total_peak=float((tot_s + tot_b).min()),
                                    recovery_share=float((tot_s + tot_b)[~drive].sum() / (tot_s + tot_b).sum()),
                                    pin_moment_rms=float(np.sqrt((M ** 2).mean())))
                if cd_cyl == 1.2 and law == "sin" or (cd_cyl == 1.2 and mode == "square"):
                    r = results[key]
                    print("  %-9s C_D %.2f C_N %-4s: mean %.2f N (shaft %.2f, blade %.2f); peak %.2f N; recovery %.0f %% "
                          "of it; pin moment rms %.2f N m" % (mode, cd_cyl, law, r["total_mean"], r["shaft_mean"],
                                                             r["blade_mean"], r["total_peak"],
                                                             100 * r["recovery_share"], r["pin_moment_rms"]))
    # the flow regime: is quasi-steady defensible? (reduced frequency k = omega c / 2U; Reynolds numbers)
    phi = np.radians(c["A1"]); phid = ddt(phi, T)
    u_blade = np.hypot(-v + R_BLADE * phid * np.cos(phi), R_BLADE * phid * np.sin(phi))
    u_mid = np.hypot(-v + 0.7 * phid * np.cos(phi), 0.7 * phid * np.sin(phi))
    rec = ~drive
    omega = 2 * np.pi / T
    k_blade = omega * BLADE_CHORD / (2 * u_blade[rec])
    print("  regime: blade airspeed on the recovery %.1f-%.1f m/s (Re %.1e-%.1e on its chord); reduced frequency "
          "omega c / 2U %.3f-%.3f; a 90-degree feather in 0.10 s: pitch rate c theta' / 2U %.2f; shaft Re at 0.7 m "
          "%.1e-%.1e (D 37 mm), vortex shedding at St 0.2 about %.0f Hz against the stroke's %.2f Hz"
          % (u_blade[rec].min(), u_blade[rec].max(), u_blade[rec].min() * BLADE_CHORD / NU,
             u_blade[rec].max() * BLADE_CHORD / NU, k_blade.min(), k_blade.max(),
             (np.pi / 2 / 0.10) * BLADE_CHORD / (2 * u_blade[rec].mean()), u_mid.min() * 0.037 / NU,
             u_mid.max() * 0.037 / NU, 0.2 * u_mid.mean() / 0.037, 1 / T))
    results["regime"] = dict(blade_u=[float(u_blade[rec].min()), float(u_blade[rec].max())],
                             k_blade=[float(k_blade.min()), float(k_blade.max())])
    # the model's lumped oar share at this mean speed, on the research single's calibrated areas
    try:
        from coxswain.hydro.wind import AeroModel
        import research.crew.rung2_population as _  # noqa: F401 (path check only)
    except Exception:
        AeroModel = None
    lump = None
    if AeroModel is not None:
        from coxswain.boats.catalog import single_scull  # type: ignore
        try:
            aero = AeroModel.calibrate(single_scull())
            vbar2 = float(np.mean(v ** 2))
            lump = 0.5 * RHO * aero.oar_area * vbar2
        except Exception as e:                      # the catalogue name may differ; report and go on
            print("  (model lump not computed: %s)" % e)
    if lump is not None:
        print("  the model's lumped oar share (half the calibrated area, at <v^2>): %.2f N" % lump)
    results["model_lump_oars"] = lump
    json.dump(results, open(os.path.join(OUT, "oar_air_estimate_br24.json"), "w"), indent=1)
    print("-> data/local/aero/oar_air_estimate_br24.json")


if __name__ == "__main__":
    main()
