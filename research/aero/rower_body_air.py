"""Still air from the bottom up: a seated man's drag per rower, the hull's share, and the oars in strips, for a single
and an eight, against the 13 % lump and Filter's single (SOURCES §306, H67, DATA_REQUESTS #22b).

The rower's body: Coppel's model (thesis, 2010, eq. 5.3; [CO10]) charges each rower ``0.348 v^2`` N of air drag,
"from experimental work by Hoerner" on a seated man (Hoerner 1965, *Fluid-Dynamic Drag*), multiplied by the number of
rowers, after Lazauskas (1997, Adelaide tech. report) and Millward (1987). That is C_D A = 2 x 0.348 / rho = 0.57 m^2
per rower, one isolated body, no posture or sheltering -- the upper bound. The lower bound is an upright cyclist's
body without the bicycle, 0.193 m^2 measured in the wind tunnel (Blocken, Defraeye, Koninckx, Carmeliet & Hespel 2013,
Computers & Fluids, "CFD simulations of the aerodynamic drag of two drafting cyclists", Table 1; CFD 0.213).

In an eight the bodies sit in line about 1.4 m apart. Blocken et al.'s trailing cyclist, upright, has 27.1 % less drag
at 0.01 m wheel gap and 26.5 % at 0.25 m (Table 2), the leader 0.7-0.8 % less: each body behind the first is taken at
0.73 of an isolated one (two riders only; a longer line is not in the source).

The rest as in ``squaring_loss_check.py``: water drag from the catalogue boat's curve on the stroke's speed; boat and
riggers Filter's 15 % of 13 %; the oars feathered, in strips (``oar_air``, measured plate data). The speed is the boat's
on every sample (the body's own swing relative to the boat is left out: it raises the body's mean square speed by about
the boat's own fluctuation, a few per cent).

    python -I research/aero/rower_body_air.py
"""
import dataclasses
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]

from squaring_loss_check import eight, per_sample, single  # noqa: E402
from coxswain.hydro.wind import AIR_DENSITY  # noqa: E402

#: Coppel (2010) eq. 5.3, N per (m/s)^2 per rower: Hoerner's seated man (upper bound).
SEATED_MAN = 0.348
#: Blocken et al. (2013) Table 1: an upright cyclist's body, measured, m^2 (lower bound).
UPRIGHT_BODY = 0.193
#: Blocken et al. (2013) Table 2: an upright trailing body's drag over an isolated one's, 0.01-0.25 m gap.
TRAILING = 1.0 - 0.27
LUMP, HULL_SHARE, CREW_SHARE = 0.13, 0.15, 0.35
#: Filter (2009) p. 19's 2000 m table asks a single for about 32 % of its water drag (H67, SOURCES §301).
FILTER_SINGLE = 0.32
OUT = os.path.join(ROOT, "data", "local", "aero", "rower_body_air.json")


def case_result(case, rowers):
    v = case["v"]
    water = float(np.mean([case["drag"](x) for x in v]))
    v2 = float(np.mean(v ** 2))
    oars = -sum(float(ft.mean()) for _sq, ft, _s, _p in
                per_sample(case, dataclasses.replace(case["model"], stall="measured"), 0.0))
    hull = HULL_SHARE * LUMP * water
    lump_crew = CREW_SHARE * LUMP * water
    bodies = {"isolated": float(rowers), "in line": 1.0 + TRAILING * (rowers - 1)}
    out = dict(boat=case["name"], speed=float(v.mean()), water=water, rowers=rowers, hull=hull, oars=oars,
               lump_crew=lump_crew, lump=LUMP * water, cases={})
    for body_name, cda in (("seated man", 2.0 * SEATED_MAN / AIR_DENSITY), ("upright cyclist", UPRIGHT_BODY)):
        per = 0.5 * AIR_DENSITY * cda * v2
        for line, n in bodies.items():
            if rowers == 1 and line == "in line":
                continue
            crew = n * per
            total = hull + crew + oars
            out["cases"]["%s, %s" % (body_name, line)] = dict(cda=cda, per_body=per, bodies=n, crew=crew,
                                                              total=total, share=total / water)
    # the body area that makes the crew the lump's 35 % (in line)
    out["cda_for_lump_crew"] = lump_crew / (0.5 * AIR_DENSITY * v2 * bodies["in line"])
    return out


def main():
    res = [case_result(single(), 1), case_result(eight(), 8)]
    for r in res:
        print("%s %.2f m/s: water %.1f N; hull %.1f N, oars in strips %.1f N; the lump %.1f N (crew %.1f N)"
              % (r["boat"], r["speed"], r["water"], r["hull"], r["oars"], r["lump"], r["lump_crew"]))
        for name, c in r["cases"].items():
            print("   %-28s C_D A %.3f m^2 x %.2f bodies: crew %5.1f N, still air %5.1f N = %4.1f %% of the water drag"
                  % (name, c["cda"], c["bodies"], c["crew"], c["total"], 100 * c["share"]))
        print("   body C_D A that gives the lump's crew share: %.3f m^2" % r["cda_for_lump_crew"])
    print("Filter's table asks the single for %.0f %%; the lump gives every boat %.0f %%" % (100 * FILTER_SINGLE,
                                                                                         100 * LUMP))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
