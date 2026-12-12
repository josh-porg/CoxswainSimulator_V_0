"""The trunk as two joints in series, hip and L5/S1, each with its own muscles, on the ladder's own stroke (open
problem 1; docs/model/04_muscles.md §4.8.1; SOURCES §296-297, §309).

§293 solved the trunk's excitations at one joint: the hip moment of everything above the hip, met by Anderson et al.
(2007)'s hip extensors and flexors, against Pitto et al. (2024)'s *mixed* trunk-extensor module (thoracic and lumbar
erector spinae with gluteus maximus). The skeleton is serial (§296): thigh - pelvis - lumbar spine - thorax. Here each
joint carries its own moment, from the muscle check's inverse dynamics (``muscle_capacity.py --ladder``):

    hip    M_H  the body above the hip, about the hip centre (the check's ``hip_ext``)
    L5/S1  M_L  the body above L5/S1, about L5/S1 (Dumas et al. 2007's offset; the check's ``lumbar_ext``)

and each joint's own muscles meet it, excitations free at every instant (the §274 optimisation, activation dynamics
25 ms, periodic):

    hip    a_HE T_HE(theta, -w) - a_HF T_HF(theta, w) + P_Silder          (gluteus maximus, hamstrings / hip flexors)
    L5/S1  a_LE G(lam) v(w_l) - a_LF r_FE G(lam) v(-w_l) [+ P_Dolan]      (erector spinae / abdominals)

* theta: the anatomical hip (§268, Telfer et al. 2023), Silder et al. (2007)'s passive hip, as the check defines them.
* lam: lumbar flexion, Telfer et al. 2023 at rate 32 (13.6 deg at the finish to 30.2 at the catch), linear in the hip
  angle, as ``trunk_series_lumbar``. G: Graves et al. (1990)'s isometric lumbar extension (seated, pelvis restrained).
* r_FE: trunk flexion / extension, concentric at 60 deg/s, Bernardelli, Moser & Bichinho (2017), Motricidade 13(2):49,
  Table 3, 50 men and 50 women: 168.7 / 210.3 = 0.80 (men), 110.4 / 123.1 = 0.90 (women). Applied at Graves's angle
  dependence (an assumption: flexion strength's own angle law is not sourced).
* v: Anderson's hip-extension velocity factor at the lumbar speed (assumed, as ``trunk_series_lumbar``), or 1.
* Graves's machine measures a net moment, so ``--lumbar-passive`` (Dolan et al. 1994 added, G read as active) is the
  bracket's other side.
* ``--strength`` scales both lumbar capacities: 1 (untrained means), 1.40 (rowers' trunk strength against controls,
  §298, abstract level).

The seat pushes on the pelvis at the ischial tuberosities, which the check's hip moment leaves out (the seat force
acts on the body below the hip in its free body). The tuberosities lie about 70 mm from the hip centre (Brodeur, Cui &
Reynolds 1995, ERL-TR-95-003: the hip centre on the ASIS-tuberosity line, 0.56 / 0.59 of the way from the ASIS for men
/ women); their fore-aft offset from the hip turns with the pelvis's tilt. Bracketed: ``--seat-arm`` (m, + the
tuberosities behind the hip) with the seat's measured drive load ([BWBM16], the check's ``seat_load``) and body weight
on the recovery.

Validation, nothing fitted to EMG: each joint's solved excitation against its own muscles' on-water envelopes
(Pitto et al. 2024; hamstrings Vieira et al. 2020, ergometer): peak and centroid in the drive, correlation at zero lag
and at the best lag.

    python research/crew/trunk_two_joint.py [demands.json] [--lumbar-passive] [--speed] [--strength 1.4]
                                            [--seat-arm 0.04]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "research", "biorow"), os.path.join(ROOT, "research", "blade")]
import trunk_excitation_optimisation as TE                      # noqa: E402
import trunk_series_lumbar as TSL                                # noqa: E402

from coxswain.crew import joint_muscles as J                     # noqa: E402
from coxswain.crew.excitation import PITTO2024_FINISH, _read     # noqa: E402

TM = TE.TM
DEFAULT = os.path.join(ROOT, "data", "local", "crew", "muscle_capacity_ladder_footseat_bober.json")
#: Bernardelli, Moser & Bichinho (2017) Table 3: concentric peak moments at 60 deg/s, flexion / extension
FLEX_EXT_RATIO = {"M": 168.72 / 210.26, "F": 110.38 / 123.06}
#: the muscles each joint's excitation is checked against (Pitto et al. 2024 columns; "hamstrings": Vieira et al.)
EMG = {
    "hip_extensors": ("gluteus_maximus",),
    "hip_extensors_with_hamstrings": ("gluteus_maximus", "hamstrings"),
    "hip_flexors": ("tensor_fasciae_latae",),
    "lumbar_extensors": ("thoracic_erector_spinae", "lumbar_erector_spinae"),
    "lumbar_flexors": ("rectus_abdominis", "external_obliquus", "internal_obliquus"),
    "mixed_trunk_extensors": ("thoracic_erector_spinae", "lumbar_erector_spinae", "gluteus_maximus"),
}


def envelope(muscles, phase):
    cyc, env = _read()
    ws = []
    for m in muscles:
        if m == "hamstrings":
            ws.append(np.array([TM.hamstrings(p) for p in phase]))
        else:
            ws.append(np.interp(np.mod(phase, 1.0), cyc, env[m], period=1.0))
    w = np.mean(ws, axis=0)
    return w / max(w.max(), 1e-12)


def solve_joint(Y, TEXT, TFLX, PAS, P):
    """Excitations e_E, e_F in [0, 1] meeting Y = a_E TEXT - a_F TFLX + PAS (a = L e), least squares with a small
    excitation penalty (the §274 form)."""
    n = Y.size
    L = TE.activation_matrix(n, P / n, TE.TAU_ACT)
    sc = max(np.std(Y), 1.0)
    eps = 1e-3
    A = np.vstack([np.hstack([TEXT[:, None] * L, -TFLX[:, None] * L]) / sc, np.sqrt(eps) * np.eye(2 * n)])
    b = np.concatenate([(Y - PAS) / sc, np.zeros(2 * n)])
    res = lsq_linear(A, b, bounds=(0.0, 1.0), method="trf", lsmr_tol="auto", max_iter=3000)
    eE, eF = res.x[:n], res.x[n:]
    aE, aF = L @ eE, L @ eF
    fit = aE * TEXT - aF * TFLX + PAS
    r2 = 1.0 - np.sum((Y - fit) ** 2) / np.sum((Y - Y.mean()) ** 2)
    shortfall = float(np.max(np.abs(Y - fit)))
    return dict(eE=eE, eF=eF, aE=aE, aF=aF, fit=fit, r2=float(r2), max_error=shortfall,
                saturated=float(np.mean(eE > 0.99)))


def compare(e, emg, taus, P, D):
    on = taus <= D
    x = taus[on] / D
    k, ke = int(np.argmax(e[on])), int(np.argmax(emg[on]))
    cen = float(np.sum(x * e[on]) / max(np.sum(e[on]), 1e-9))
    cene = float(np.sum(x * emg[on]) / max(np.sum(emg[on]), 1e-9))
    n = taus.size
    best = (-2.0, 0)
    for lag in range(-n // 4, n // 4 + 1):
        c = np.corrcoef(np.roll(emg, lag), e)[0, 1]
        if np.isfinite(c) and c > best[0]:
            best = (float(c), lag)
    return dict(peak=float(x[k]), centroid=cen, emg_peak=float(x[ke]), emg_centroid=cene,
                r_zero=float(np.corrcoef(emg, e)[0, 1]), r_best=best[0], lag_ms=1000.0 * best[1] * P / n,
                drive_share=float(np.sum(e[on]) / max(np.sum(e), 1e-9)),
                emg_drive_share=float(np.sum(emg[on]) / max(np.sum(emg), 1e-9)))


def athlete(name, d, lumbar_passive=False, speed=False, strength=1.0, seat_arm=0.0):
    from drive_window import drive_window
    import muscle_capacity as MC
    s = {k: np.asarray(v, float) for k, v in d["series"].items()}
    ok = np.isfinite(s["hip_ext"]) & np.isfinite(s["lumbar_ext"])
    s = {k: v[ok] for k, v in s.items()}
    t = s["t"]
    i0, i1 = drive_window(s["F"])[:2]
    D = float(t[i1])
    P = D / PITTO2024_FINISH
    N = TE.N
    taus = np.linspace(0.0, P, N, endpoint=False)
    sex, g = TSL.SEX[name], TM.RM.MC.GROUP[name]
    mass = float(d["mass"])

    # -- the hip: Anderson's extensors and flexors on the anatomical hip, Silder's passive moment ------------------
    HE = J.anderson("HE", g, mass, d["stature"], passive=False)
    HF = J.anderson("HF", g, mass, d["stature"], passive=False)
    th = np.clip(np.interp(taus, t, s["th_hip"], period=P), *TM.RM.TESTED["hip"])
    w = -np.interp(taus, t, s["w_hip"], period=P)                 # d(flexion)/dt
    T_HE = np.array([float(np.ravel(HE.max_active(a, -b))[0]) for a, b in zip(th, w)])
    T_HF = np.array([float(np.ravel(HF.max_active(a, b))[0]) for a, b in zip(th, w)])
    P_H = np.interp(taus, t, s["hip_passive"], period=P)
    Y_H = np.interp(taus, t, s["hip_ext"], period=P)
    # the seat's force on the pelvis at the tuberosities, ``seat_arm`` behind the hip: an upward push behind the hip
    # tilts the pelvis forward (flexes the hip), so the extensors' requirement grows by F_seat * arm
    F_seat = np.full(N, mass * MC.G)
    on = taus <= D
    F = np.interp(taus, t, s["F"], period=P)
    p_mhf = float(np.argmax(F[on])) / max(int(np.sum(on)) - 1, 1)
    F_seat[on] = np.array([MC.seat_load(x, p_mhf) for x in taus[on] / D]) * mass
    Y_H = Y_H + F_seat * float(seat_arm)

    # -- L5/S1: Graves's lumbar extension, the flexors at Bernardelli's ratio, Dolan's passive moment (bracket) -------
    hip_th = np.interp(taus, t, s["th_hip"], period=P)
    lo, hi = float(np.min(hip_th)), float(np.max(hip_th))
    lam = TSL.TELFER_LUMBAR_DEG[0] + (hip_th - lo) / max(hi - lo, 1e-9) * (TSL.TELFER_LUMBAR_DEG[1] - TSL.TELFER_LUMBAR_DEG[0])
    w_l = np.gradient(np.radians(lam), taus)                      # d(lumbar flexion)/dt
    G = strength * TSL.graves(lam, sex)
    if speed:
        HEu = J.anderson("HE", g, 1.0, 1.0)
        vE = np.array([float(np.ravel(HEu.velocity_factor(-x))[0]) for x in w_l])
        vF = np.array([float(np.ravel(HEu.velocity_factor(x))[0]) for x in w_l])
    else:
        vE = vF = np.ones(N)
    T_LE = G * vE
    T_LF = FLEX_EXT_RATIO[sex] * G * vF
    P_L = TSL.dolan(hip_th, sex) if lumbar_passive else np.zeros(N)
    Y_L = np.interp(taus, t, s["lumbar_ext"], period=P)

    hip = solve_joint(Y_H, T_HE, T_HF, P_H, P)
    lum = solve_joint(Y_L, T_LE, T_LF, P_L, P)
    phase = taus / P
    val = {
        "hip_extensors": compare(hip["eE"], envelope(EMG["hip_extensors"], phase), taus, P, D),
        "hip_extensors_with_hamstrings": compare(hip["eE"], envelope(EMG["hip_extensors_with_hamstrings"], phase),
                                                 taus, P, D),
        "hip_flexors": compare(hip["eF"], envelope(EMG["hip_flexors"], phase), taus, P, D),
        "lumbar_extensors": compare(lum["eE"], envelope(EMG["lumbar_extensors"], phase), taus, P, D),
        "lumbar_flexors": compare(lum["eF"], envelope(EMG["lumbar_flexors"], phase), taus, P, D),
    }
    return dict(
        P=P, D=D, seat_arm=seat_arm, lumbar_passive=lumbar_passive, speed=speed, strength=strength,
        hip=dict(r2=hip["r2"], max_error=hip["max_error"], peak_aE=float(hip["aE"].max()),
                 peak_aF=float(hip["aF"].max()), saturated=hip["saturated"]),
        lumbar=dict(r2=lum["r2"], max_error=lum["max_error"], peak_aE=float(lum["aE"].max()),
                    peak_aF=float(lum["aF"].max()), saturated=lum["saturated"]),
        demands=dict(hip_peak=float(Y_H.max()), lumbar_peak=float(Y_L.max()), hip_min=float(Y_H.min()),
                     lumbar_min=float(Y_L.min()), seat_moment_peak=float(np.max(np.abs(F_seat * seat_arm))),
                     G_at_lumbar_peak=float(G[int(np.argmax(Y_L))])),
        validation=val,
        series=dict(taus=taus.tolist(), hip_eE=hip["eE"].tolist(), hip_eF=hip["eF"].tolist(),
                    lumbar_eE=lum["eE"].tolist(), lumbar_eF=lum["eF"].tolist(), Y_H=Y_H.tolist(), Y_L=Y_L.tolist(),
                    fit_H=hip["fit"].tolist(), fit_L=lum["fit"].tolist()))


def report(name, r):
    print("%s  (lumbar passive %s, speed %s, lumbar strength x%.2f, seat arm %+.3f m)" % (
        name, r["lumbar_passive"], r["speed"], r["strength"], r["seat_arm"]))
    for j in ("hip", "lumbar"):
        x = r[j]
        print("   %-6s r^2 %.3f, worst error %4.0f N m, peak activation ext %.2f / flex %.2f, ext saturated %2.0f %%"
              % (j, x["r2"], x["max_error"], x["peak_aE"], x["peak_aF"], 100 * x["saturated"]))
    for k, v in r["validation"].items():
        print("   %-30s solved peak %3.0f %% / centroid %3.0f %% of drive (drive share %3.0f %%); EMG %3.0f %% / %3.0f %% "
              "(%3.0f %%); r %+.2f at 0, %.2f at %+4.0f ms" % (
                  k, 100 * v["peak"], 100 * v["centroid"], 100 * v["drive_share"], 100 * v["emg_peak"],
                  100 * v["emg_centroid"], 100 * v["emg_drive_share"], v["r_zero"], v["r_best"], v["lag_ms"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("demands", nargs="?", default=DEFAULT)
    ap.add_argument("--athletes", nargs="+", default=["cr06", "br24"])
    ap.add_argument("--lumbar-passive", action="store_true")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seat-arm", type=float, default=0.0)
    ap.add_argument("--sweep", action="store_true", help="the bracket: passive, speed, strength 1/1.4, seat arm -/0/+")
    a = ap.parse_args()
    d = json.load(open(a.demands, encoding="utf-8"))
    out = {}
    if a.sweep:
        cases = []
        for lp in (False, True):
            for sp in (False, True):
                for st in (1.0, 1.4):
                    cases.append((lp, sp, st, 0.0))
        cases += [(False, False, 1.0, -0.04), (False, False, 1.0, 0.04)]
    else:
        cases = [(a.lumbar_passive, a.speed, a.strength, a.seat_arm)]
    for n in a.athletes:
        out[n] = []
        for lp, sp, st, arm in cases:
            r = athlete(n, d[n], lumbar_passive=lp, speed=sp, strength=st, seat_arm=arm)
            report(n, r)
            if len(cases) > 1:
                r.pop("series")
            out[n].append(r)
    tag = "_sweep" if a.sweep else ""
    path = os.path.join(os.path.dirname(a.demands), "trunk_two_joint%s.json" % tag)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, default=float)
    print("->", path)


if __name__ == "__main__":
    main()
