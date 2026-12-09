"""Early squaring's air cost, the oar strip model against Kleshnev's chart, for a single and an eight (SOURCES §303-304).

Kleshnev (RBN 2009/12, after Southampton engineers' calculations reported in RBN 2006/04) gives the boat-speed loss
against the share of the recovery rowed with the blade square: 0 % feathered throughout, 3.8 % (about 15 s over
2000 m) squared throughout, about 1.9 % squared from mid-recovery, in calm air; "up to 30 s" from mid-recovery in a
5 m/s headwind. His example blade speed (~15 m/s relative to the air) is an eight's at 40 spm.

The blade is feathered flat from the release and square over the last ``q`` of the recovery (instant turns, the
chart's idealisation), q = 0..1. The extra mean oar force over q = 0 becomes a speed loss at constant power with the
total resistance proportional to v^2: ``loss = 1 - (F0 / (F0 + dF))^(1/3)``, ``F0`` the hull's water drag from the
simulator's own resistance model (:func:`coxswain.sim.oarloop.drag_curve`, cycle mean over the speed curve) plus the
hull and crew in still air (Filter's shares: half of his 13 %, i.e. 6.5 % of the water drag) plus the oars' own air
load.

* **single**: [BR24]'s measured stroke (BioRow M1x_R32, as ``oar_air_strips.py``), his sculls.
* **eight** (approximate; no eight's stroke is held): the same measured stroke rescaled to an eight -- 40 spm (Kleshnev's
  example rate), the horizontal angle mapped linearly onto a sweep arc of -55..+35 deg, the speed curve's shape scaled
  about a 6.1 m/s mean so its peak is Kleshnev's 7.03 m/s (RBN 2006/04) -- with the catalogue eight's rig (sweep oar
  3.70 m, 1.14 m inboard, 0.110 m^2 blade; pins 0.85 m out, 0.38 m up), four oars a side in step, no shielding
  between them, the scull shaft's diameters.

The recovery is each oar's time with its blade out of the water, from the blade's height
(:func:`oar_air_strips.oar_clocks`), not from the handle force.

Each case with the stall-region join measured (Mueller & Torres's data, the default) and the bracket ``ortiz``.

    python -I research/aero/squaring_loss_check.py
"""
import dataclasses
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]

import oar_air_strips as S  # noqa: E402
from coxswain.boats import catalog  # noqa: E402
from coxswain.boats.rig import SWEEP_OAR  # noqa: E402
from coxswain.hydro.oar_air import OarAirModel  # noqa: E402
from coxswain.sim.oarloop import drag_curve  # noqa: E402

#: Kleshnev's chart (RBN 2009/12), read off at 20 % steps to +-0.1 point: share of the recovery square -> speed loss %.
KLESHNEV = ((0.0, 0.0), (0.2, 0.5), (0.4, 1.4), (0.6, 2.4), (0.8, 3.3), (1.0, 3.8))
QS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
#: Filter (2009): hull and riggers 15 % and rowers 35 % of the air's 13 % of the water resistance.
HULL_CREW_SHARE = 0.5 * 0.13
#: The eight (Kleshnev RBN 2006/04: 40 spm, boat speed up to 7.03 m/s on the recovery) and a sweep arc.
EIGHT_RATE, EIGHT_MEAN, EIGHT_PEAK, SWEEP_ARC_DEG = 40.0, 6.1, 7.03, (-55.0, 35.0)


def single():
    t, c, T = S.load()
    model = OarAirModel(tip=S.L_OAR - S.INBOARD, inboard=S.INBOARD, blade_area=S.BLADE_AREA, blade_length=0.45)
    oars = [(-np.radians(c[A]), np.radians(c[V]), side, [0.0, side * S.PIN_Y, S.PIN_Z])
            for A, V, side in (("A1", "V1", 1), ("A2", "V2", -1))]
    return dict(name="single", t=t, T=T, v=c["Vs"], c=c, oars=oars, model=model, count=1,
                drag=drag_curve(catalog.single_scull()), rate=60.0 / T, handle_offset=0.06)


def eight():
    t, c, T = S.load()
    T8 = 60.0 / EIGHT_RATE
    v = c["Vs"]
    k = (EIGHT_PEAK / EIGHT_MEAN - 1.0) / (v.max() / v.mean() - 1.0)
    v8 = EIGHT_MEAN * (1.0 + k * (v / v.mean() - 1.0))
    lo, hi = SWEEP_ARC_DEG
    model = OarAirModel.for_oar(SWEEP_OAR)
    oars = []
    for A, V, side in (("A1", "V1", 1), ("A2", "V2", -1)):
        a = c[A]
        a8 = lo + (a - a.min()) * (hi - lo) / (a.max() - a.min())
        oars.append((-np.radians(a8), np.radians(c[V]), side, [0.0, side * 0.85, 0.38]))
    return dict(name="eight", t=t * T8 / T, T=T8, v=v8, c=c, oars=oars, model=model, count=4,
                drag=drag_curve(catalog.eight()), rate=EIGHT_RATE, handle_offset=0.15)


def per_sample(case, model, wind):
    """Per oar: the fore-aft force (all the boat's oars on that side) at each sample with the blade square and with
    it feathered (equal while the blade is in the water), N, and the oar's recovery clock (from its blade height,
    :func:`oar_air_strips.oar_clocks`)."""
    T, v = case["T"], case["v"]
    clocks = S.oar_clocks(case["c"])
    out = []
    for (phi, psi, side, pin), A in zip(case["oars"], ("A1", "A2")):
        s_rec = clocks[A]
        sq, ft = np.zeros(v.size), np.zeros(v.size)
        phid, psid = S.ddt(phi, T), S.ddt(psi, T)
        for i in range(v.size):
            air = s_rec[i] >= 0.0
            args = (side, phi[i], phid[i], psi[i], psid[i])
            rest = (air, [v[i], 0.0, 0.0], np.zeros(3), [-wind, 0.0, 0.0])
            sq[i] = model.loads(pin, *args, 0.0, 0.0, *rest)[0][0]
            ft[i] = model.loads(pin, *args, 0.5 * np.pi, 0.0, *rest)[0][0] if air else sq[i]
        out.append((case["count"] * sq, case["count"] * ft, s_rec, phi))
    return out


def losses(case, stall, wind):
    model = dataclasses.replace(case["model"], stall=stall)
    oars = per_sample(case, model, wind)
    v = case["v"]
    water = float(np.mean([case["drag"](x) for x in v]))
    hull_crew = HULL_CREW_SHARE * water * (np.mean((v + wind) ** 2) / np.mean(v ** 2))
    f0 = sum(float(ft.mean()) for _sq, ft, _s, _p in oars)
    F0 = water + hull_crew - f0

    def cost(mask):
        f = sum(float(np.where(mask(s, phi), sq, ft).mean()) for sq, ft, s, phi in oars)
        loss = 1.0 - (F0 / (F0 - (f - f0))) ** (1.0 / 3.0)
        return f, loss

    rows = []
    for q in QS:
        f, loss = cost(lambda s, phi: (s >= 1.0 - q) if q > 0 else np.zeros(v.size, bool))
        rows.append(dict(q=q, oars=-f, extra=-(f - f0), loss_pct=100 * loss, seconds=loss * 2000.0 / v.mean()))
    # Kleshnev RBN 2006/04: per 10 degrees of oar travel squared early before the catch (his catch: the oar's extreme
    # angle; the blade enters the water a few degrees after it)
    early = []
    for d in (10.0, 20.0, 30.0):
        def mask(s, phi, d=d):
            return (s >= 0.5) & (phi > phi.max() - np.radians(d))
        f, loss = cost(mask)
        share = float(np.mean([mask(s, phi).sum() / (s >= 0).sum() for _sq, _ft, s, phi in oars]))
        early.append(dict(degrees=d, recovery_share=share, loss_pct=100 * loss, seconds=loss * 2000.0 / v.mean()))
    return dict(water=water, hull_crew=float(hull_crew), rows=rows, early=early)


def blade_speed(case):
    """Peak swing speed on the recovery of the blade's centre and of the handle's force point, m/s (Kleshnev's 6.88
    and 2.92 for an eight at 40 spm)."""
    om = np.abs(S.ddt(case["oars"][0][0], case["T"]))[S.oar_clocks(case["c"])["A1"] >= 0].max()
    m = case["model"]
    return float(om * m.blade_centre), float(om * (m.inboard - case["handle_offset"]))


def main():
    out = {"kleshnev": KLESHNEV, "hull_crew_share": HULL_CREW_SHARE}
    for build in (single, eight):
        case = build()
        vb, vh = blade_speed(case)
        v = case["v"]
        print("%s: %.1f spm, mean %.2f m/s (peak %.2f, SD/mean %.3f); recovery swing peak: blade centre %.2f m/s, "
              "handle %.2f m/s" % (case["name"], case["rate"], v.mean(), v.max(), v.std() / v.mean(), vb, vh))
        res = dict(rate=case["rate"], speed=float(v.mean()), blade_swing_peak=vb, handle_peak=vh)
        for stall in ("measured", "ortiz"):
            for wind in (0.0, 5.0):
                r = losses(case, stall, wind)
                res["%s_wind_%g" % (stall, wind)] = r
                print("  %-8s wind %+.0f m/s: water %.1f N, hull and crew %.1f N, oars feathered %.2f N" %
                      (stall, wind, r["water"], r["hull_crew"], r["rows"][0]["oars"]))
                kl = dict(KLESHNEV)
                print("    " + "  ".join("q=%.1f: +%.2f N %.2f%% (%.1f s)%s" % (
                    x["q"], x["extra"], x["loss_pct"], x["seconds"],
                    "" if (wind or x["q"] not in kl) else " [K %.1f%%]" % kl[x["q"]]) for x in r["rows"][1:]))
                print("    squared early by " + "  ".join("%.0f deg (%.0f %% of the recovery): %.1f s" % (
                    e["degrees"], 100 * e["recovery_share"], e["seconds"]) for e in r["early"])
                      + ("  [Kleshnev 2006/04: 1.5 s per 10 deg]" if not wind else "  [3 s per 10 deg]"))
        out[case["name"]] = res
    path = os.path.join(S.OUT, "squaring_loss.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
