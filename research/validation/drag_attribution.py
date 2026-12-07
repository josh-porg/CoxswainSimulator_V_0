"""Is [BR24]'s missing drag the model's or his recording's? (SOURCES §289)

§288 read both athletes' drag per speed squared from their own thrust: the model's hull matches the single sculler's
(k x 1.021) but takes about 10 % too little for the stronger athlete (x 0.905). Every term of the model's drag is
the same physics for both, scaled by each one's mass and speed. So a term that is wrong *in the model* must move
both athletes, by its own share of each one's drag; a term that belongs to *one recording* (its water, its hull,
its current, its speed sensor) moves only that one.

This takes the model's steady drag at each athlete's measured speed apart (viscous, wave, shape; still air from the
aero model's calibrated area) and asks each model-wide term: what factor closes the stronger athlete's gap, and
where does that same factor put the single sculler? Then it sizes what each recording-only cause would need.
A diagnostic: nothing is fitted or adopted.

    python research/validation/drag_attribution.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "research", "crew"), os.path.join(ROOT, "research", "biorow"),
                os.path.join(ROOT, "research", "blade")]

#: model k / measured k after §288 (data/local/validation/thrust_balance.json, research profile)
K_RATIO = {"br24": 0.905, "cr06": 1.021}
#: rung 2's speed error, ladder D1 on the research profile since §290 (tapered trunk clock), fraction
D1 = {"br24": 0.025, "cr06": -0.009}
BAND = 0.03
#: water, (density, kinematic viscosity) at temperature (ITTC 2011 fresh water)
NU = {0: (999.84, 1.787e-6), 5: (999.97, 1.519e-6), 10: (999.70, 1.307e-6), 15: (999.10, 1.139e-6),
      20: (998.21, 1.004e-6), 25: (997.05, 0.893e-6)}


def parts(name):
    import rung2_population as RP
    from coxswain.sim.performance import SpeedResponse
    from coxswain.hydro.wind import AeroModel, AIR_DENSITY
    from coxswain.hydro.resistance import WaterProperties
    m = RP.V.ATHLETES[name][0]()
    boat = RP.athlete_boat(name, m)
    v = float(m["speed"])
    d = SpeedResponse(boat).breakdown(v)
    water = float(d["total_longitudinal"])
    aero = AeroModel.calibrate(boat)
    out = dict(speed=v, total_mass=float(boat.total_mass), water=water,
               viscous=float(d["viscous"]), wave=float(d["wave"]), shape=float(d["shape"]),
               still_air=float(0.5 * AIR_DENSITY * aero.total_area * v ** 2), aero_area=float(aero.total_area),
               froude=v / np.sqrt(9.81 * float(boat.length)), length=float(boat.length))
    temps = {}
    for T, (rho, nu) in NU.items():
        boat.water = WaterProperties(density=rho, kinematic_viscosity=nu, name="%d C" % T)
        temps[T] = SpeedResponse(boat).resistance(v) / water
    out["water_temperature_factor"] = temps
    out["model_water"] = str(getattr(RP.athlete_boat(name, m), "water", ""))
    return out


#: plausible ranges of the recording's unknown conditions (SOURCES §290). Sourced where a source exists; otherwise an
#: assumption, stated as such, and kept modest: the point is whether ordinary conditions span the deviation.
GNSS_SPEED = 0.05        # m/s, a typical GNSS receiver's velocity specification (assumed: the sensor is not known)
CURRENT = 0.10           # m/s along the course, still-water venue, runs not known to be averaged both ways (assumed)
WIND = 1.5               # m/s along the course: Beaufort force 1, "light air", 0.3-1.5 m/s (the Beaufort scale)
WETTED = 0.05            # fraction of wetted area between hull makes and sizes at one displacement (assumed)
LEVER_K = 0.028          # k per 0.05 m of the lever to the blade's centre (SOURCES §288)


def budget(p):
    """The fractional range of a measured k that each unknown condition allows, and their root sum of squares."""
    v, water, air = p["speed"], p["water"], p["still_air"]
    temps = p["water_temperature_factor"]
    # a measured k reads D / v_measured^2; a condition that changes the true drag, or the speed read, moves it
    terms = [
        dict(what="water temperature 0-25 C (model: 15 C)", low=temps[25] - 1, high=temps[0] - 1,
             basis="ITTC fresh-water properties; season and place not known"),
        dict(what="lever to the blade's centre +/-0.05 m", low=-LEVER_K, high=LEVER_K, basis="SOURCES §288"),
        dict(what="speed read +/-%.2f m/s" % GNSS_SPEED, low=(1 + GNSS_SPEED / v) ** -2 - 1,
             high=(1 - GNSS_SPEED / v) ** -2 - 1, basis="typical GNSS velocity specification (assumed)"),
        dict(what="current along the course +/-%.2f m/s, speed over ground" % CURRENT,
             low=(1 - CURRENT / v) ** 2 - 1, high=(1 + CURRENT / v) ** 2 - 1, basis="assumed still-water venue"),
        dict(what="wind along the course +/-%.1f m/s" % WIND, low=air * (((v - WIND) / v) ** 2 - 1) / water,
             high=air * (((v + WIND) / v) ** 2 - 1) / water, basis="Beaufort 1 (light air); still air share [K13]"),
        dict(what="hull wetted area +/-%.0f %% at his displacement" % (100 * WETTED),
             low=-WETTED * p["viscous"] / water, high=WETTED * p["viscous"] / water,
             basis="assumed spread between makes; his boat 18 kg"),
    ]
    rss = lambda key, skip=None: float(np.sqrt(sum(t[key] ** 2 for t in terms if t is not skip)))   # noqa: E731
    wind = terms[4]
    return dict(terms=terms, rss_low=-rss("low"), rss_high=rss("high"),
                rss_low_nowind=-rss("low", wind), rss_high_nowind=rss("high", wind))


def d1_after(name, delta):
    """Rung 2's speed error once the athlete's steady drag changes by ``delta`` (speed ~ drag^-1/2)."""
    return (1.0 + D1[name]) * (1.0 + delta) ** -0.5 - 1.0


def main():
    import rung2_population as RP
    RP.research_configuration()
    P = {n: parts(n) for n in ("br24", "cr06")}
    print("model's steady drag at each athlete's measured speed (research profile):")
    for n, p in P.items():
        print("  [%s] %.3f m/s, Fn %.3f, %.1f kg: water %.1f N = viscous %.1f (%.0f %%) + wave %.1f (%.0f %%) + "
              "shape %.1f (%.0f %%); still air %.1f N (%.0f %% of water)"
              % (n.upper(), p["speed"], p["froude"], p["total_mass"], p["water"], p["viscous"],
                 100 * p["viscous"] / p["water"], p["wave"], 100 * p["wave"] / p["water"], p["shape"],
                 100 * p["shape"] / p["water"], p["still_air"], 100 * p["still_air"] / p["water"]))
    need = 1.0 / K_RATIO["br24"] - 1.0
    print("\nthe stronger athlete needs +%.1f %% drag to close; the single sculler sits at %+.1f %% (k x %.3f); "
          "D1 now %+.1f / %+.1f %%" % (100 * need, 100 * (K_RATIO["cr06"] - 1), K_RATIO["cr06"], 100 * D1["cr06"],
                                        100 * D1["br24"]))
    print("\nA. a model-wide term, the same physics for both (factor that closes [BR24] -> what it does to [CR06]):")
    res = {}
    for term in ("viscous", "wave", "shape", "still_air"):
        sb = P["br24"][term] / P["br24"]["water"]
        sc = P["cr06"][term] / P["cr06"]["water"]
        f = 1.0 + need / sb
        dc = (f - 1.0) * sc
        # the largest factor that keeps the single sculler inside the band
        fmax = 1.0 + (((1.0 + D1["cr06"]) / (1.0 - BAND)) ** 2 - 1.0) / sc
        db = (fmax - 1.0) * sb
        label = "add still air (x f of the aero model's still-air drag)" if term == "still_air" else "x f on " + term
        print("  %-52s share %4.1f / %4.1f %%: f = %5.2f closes him -> [CR06] drag %+5.1f %%, k x %.3f, D1 %+5.1f %% "
              "(%s); largest f with [CR06] in band %.2f -> [BR24] D1 %+.1f %%"
              % (label, 100 * sb, 100 * sc, f, 100 * dc, K_RATIO["cr06"] * (1 + dc), 100 * d1_after("cr06", dc),
                 "in band" if abs(d1_after("cr06", dc)) <= BAND else "FAILS", fmax, 100 * d1_after("br24", db)))
        res[term] = dict(share_br24=sb, share_cr06=sc, factor_closing=f, cr06_drag_change=dc,
                         cr06_d1=d1_after("cr06", dc), factor_max_in_band=fmax, br24_d1_at_max=d1_after("br24", db))
    # the athletes' own ratio against the model's
    k_meas = {"br24": 4.059, "cr06": 3.309}
    print("\n  the athletes' own k ratio [BR24]/[CR06] %.3f; the model's %.3f: a model-wide term must make the model's "
          "ratio grow by %.1f %%" % (k_meas["br24"] / k_meas["cr06"], 3.673 / 3.380,
                                     100 * (k_meas["br24"] / k_meas["cr06"] / (3.673 / 3.380) - 1)))
    print("\nB. a cause in one recording (what it would need, alone, to close +%.1f %%):" % (100 * need))
    pb = P["br24"]
    temps = pb["water_temperature_factor"]
    Ts = sorted(temps)
    fac = [temps[T] for T in Ts]
    print("  water temperature: drag x %s at %s C (model water: %s)"
          % (" / ".join("%.3f" % x for x in fac), "/".join(map(str, Ts)), pb["model_water"]))
    t_need = float(np.interp(-(1 + need), [-x for x in fac], Ts)) if max(fac) >= 1 + need else None
    print("    -> colder water alone %s" % ("would need %.0f C" % t_need if t_need is not None else
                                            "cannot close it (0 C gives x %.3f)" % max(fac)))
    v = pb["speed"]
    c = v * ((1 + need) ** 0.5 - 1)
    print("  a current against him on a GPS speed (speed over ground, not through water): %.2f m/s (%.1f %% of his "
          "speed); or the speed sensor reading %.1f %% low" % (c, 100 * c / v, 100 * (1 - (1 + need) ** -0.5)))
    print("  a head wind on top of still air: drag of the relative air at %.1f N needs %.1f N more, i.e. a head "
          "wind of %.1f m/s on the aero model's area"
          % (pb["still_air"], need * pb["water"],
             np.sqrt(pb["still_air"] * (1 + need * pb["water"] / pb["still_air"]) / pb["still_air"]) * v - v))
    share = pb["viscous"] / pb["water"]
    print("  a hull with more wetted area than the model's for his displacement: +%.0f %% wetted area (viscous share "
          "%.0f %%); his boat weighs 18 kg against the class's 14 kg minimum" % (100 * need / share, 100 * share))
    bud = budget(pb)
    print("\nC. the recording's plausible uncertainty on his k, conditions unknown (each bound's basis stated):")
    for b in bud["terms"]:
        print("  %-58s %+5.1f / %+5.1f %%   %s" % (b["what"], 100 * b["low"], 100 * b["high"], b["basis"]))
    print("  combined (root sum of squares): %+.1f / %+.1f %%; without the wind %+.1f / %+.1f %%; the deviation "
          "+%.1f %% is %s" % (100 * bud["rss_low"], 100 * bud["rss_high"], 100 * bud["rss_low_nowind"],
                              100 * bud["rss_high_nowind"], 100 * need,
                              "inside" if need <= bud["rss_high"] else "OUTSIDE"))
    out = dict(parts=P, need=need, model_wide=res, current_mps=c, sensor_low=1 - (1 + need) ** -0.5,
               wetted_area_more=need / share, colder_water_C=t_need, budget=bud)
    path = os.path.join(ROOT, "data", "local", "validation", "drag_attribution.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
