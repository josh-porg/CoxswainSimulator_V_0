"""Where [BR24]'s extra speed comes from: the blade or the hull (SOURCES §288).

Rung 2 runs him about 3 % fast on about 4 % less than his measured power. Two numbers separate the two sides of that,
and both can be read from his measured cycle with no model beyond the lever to the blade's centre:

* **the blade's energy efficiency**, Kleshnev's definition (the one ``DynamicOarSimulator`` reports as ``k07``): with
  the blade force normal to the shaft at the blade's centre ``r`` from the pin, the handle's work is ``T w`` and the
  propulsive part ``(T / r) cos(A) v``, so over the drive ``e = sum(T v cos A) / (r sum(T w))``: the oar's torque
  ``T``, its angle ``A`` and rate ``w``, the boat's speed ``v``;
* **the mean drag**: over a periodic cycle the whole system's momentum returns, so the mean thrust is the mean drag,
  ``D = sum_oars mean(T cos A) / r``, and ``k = D / mean(v^2)`` is the drag per speed squared.

The same two numbers are read off the model's last stroke (its gate angle and rate, its handle torque, its speed, its
own lever). A blade efficiency above his says the model's blade slips too little; a ``k`` below his says the hull (or
the air) takes too little. Measured torque: BioRow's handle force is the inboard bending torque expressed 0.06 m from
the handle's top (the data's author; STRUCTURAL_ISSUES S12), so ``T = H (inboard - 0.06)``.

A diagnostic, not a ladder criterion. Only derived numbers are printed.

    python research/validation/thrust_balance.py [--athletes br24 cr06] [--model] [--crew own-body]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "research", "crew"), os.path.join(ROOT, "research", "biorow"),
                os.path.join(ROOT, "research", "blade")]

FORCE_POINT = 0.06                 # m from the handle's top (ladder.BIOROW_FORCE_POINT)
INBOARD, LENGTH, BLADE_LENGTH = 0.875, 2.885, 0.43
RATE = 32.4093                     # research/biorow/like_for_like.py


def numbers(t, torque, angle, omega, v, wet, lever, period):
    """The two numbers from one cycle. ``torque``, ``angle``, ``omega``: per oar, ``(oars, samples)``; ``wet`` the
    samples the blades are loaded on; angles from square-off, the torque and rate positive through the drive."""
    w = np.asarray(wet, bool)
    tr = lambda y: float(np.trapezoid(np.where(w, y, 0.0), t))            # noqa: E731
    work = sum(tr(T * om) for T, om in zip(torque, omega))
    thrust_work = sum(tr(T * np.cos(a) * v) for T, a in zip(torque, angle)) / lever
    impulse = sum(tr(T * np.cos(a)) for T, a in zip(torque, angle)) / lever
    drag = impulse / period
    return dict(handle_power=work / period, propulsive_power=thrust_work / period, blade_efficiency=thrust_work / work,
                mean_thrust=drag, speed=float(np.trapezoid(v, t) / (t[-1] - t[0])),
                mean_v2=float(np.trapezoid(v ** 2, t) / (t[-1] - t[0])),
                mean_v3=float(np.trapezoid(v ** 3, t) / (t[-1] - t[0])),
                k=drag / float(np.trapezoid(v ** 2, t) / (t[-1] - t[0])), lever=lever,
                drive_time=float(np.sum(w[:-1] * np.diff(t))))


def measured_br24(lever):
    D = np.genfromtxt(os.path.join(ROOT, "data", "local", "biorow", "M1x_R32.csv"), delimiter=",", names=True)[:-1]
    n = len(D)
    period = 60.0 / RATE
    k0 = int(np.argmin(0.5 * (D["A1"] + D["A2"])))
    order = np.roll(np.arange(n), -k0)
    t = np.arange(n + 1) * period / n                                    # the cycle closed
    close = lambda y: np.concatenate([y[order], y[order][:1]])           # noqa: E731
    freq = np.fft.rfftfreq(n, d=period / n) * 2 * np.pi
    deriv = lambda y: np.fft.irfft(np.fft.rfft(y) * 1j * freq, n=n)      # noqa: E731
    A = [np.radians(D[c]) for c in ("A1", "A2")]
    om = [close(deriv(a)) for a in A]
    T = [close(D[c] * (INBOARD - FORCE_POINT)) for c in ("H1", "H2")]
    force = 0.5 * (D["H1"] + D["H2"])[order]
    peak = int(np.argmax(force))
    after = np.flatnonzero(force[peak:] <= 0.0)
    end = peak + (int(after[0]) - 1 if after.size else n - 1 - peak)
    wet = np.arange(n + 1) <= end
    out = numbers(t, T, [close(a) for a in A], om, close(D["Vs"]), wet, lever, period)
    out["handle_power_channels"] = float(np.mean(D["H1"] * D["Vh1"] + D["H2"] * D["Vh2"]))
    return out


def measured_cr06(lever):
    """[CR06]'s Fig. 3 (51 digitised points a channel, one stroke): the handle force is both hands together, at the
    force point 0.83 m from the lock; the angle's rate is the periodic spline's."""
    import validate_blade as VB
    period, n = VB.CR06_T, 2000
    g = np.arange(n) * period / n
    ang = np.radians(VB._cr06_series("oar_angle_deg")(g))
    rate = np.radians(VB._cr06_series("oar_angle_deg")(g, 1))
    force = VB._cr06_series("handle_force_N")(g)
    v = VB._cr06_series("boat_velocity_mps")(g)
    peak = int(np.argmax(force))
    rate = rate * np.sign(rate[peak])                                    # positive through the drive
    back = np.flatnonzero(np.roll(force, -peak)[::-1] <= 0.0)            # samples before the peak, going back
    k0 = (peak - (int(back[0]) if back.size else 0)) % n                 # the first loaded sample
    order = np.roll(np.arange(n), -k0)
    close = lambda y: np.concatenate([y[order], y[order][:1]])           # noqa: E731
    f = force[order]
    stop = np.flatnonzero(f <= 0.0)
    end = int(stop[0]) - 1 if stop.size else n - 1
    wet = np.arange(n + 1) <= end
    t = np.arange(n + 1) * period / n
    return numbers(t, [close(force * VB.CR06_FORCE_POINT)], [close(ang)], [close(rate)], close(v), wet, lever, period)


MEASURED = {"br24": (measured_br24, LENGTH - INBOARD - BLADE_LENGTH / 2.0), "cr06": (measured_cr06, 1.805)}


def model(name, strokes, crew):
    import rung2_population as RP
    from coxswain.core.state import STATE_SIZE
    from coxswain.crew.forward_crew import ForwardCrew
    fc = RP.research_configuration(crew=ForwardCrew.own_body() if crew == "own-body" else None)
    print("forward crew:", fc, flush=True)
    s_p, (s_pop, q_drive, ph, q) = RP.population_tables(strokes)
    res = RP.athlete(name, strokes, s_pop, q_drive, ph, q, s_p["power"])
    sim, run = RP.LAST_RUN[name]
    t, y = run.last_time, run.last_states
    n = sim.n_oar_states
    period = float(sim.boat.timing.period)
    air = np.asarray(sim._air_mask, dtype=bool)
    tq = np.array([-np.asarray(sim.handle_torques(t[k], y[:, k], sim._air_mask[:, k]), float).ravel()
                   for k in range(t.size)])                              # (samples, oars or 1)
    lever = float(sim._oars[0].outboard)
    locks = len(sim.boat.rig.seats[sim._seats[0]].oarlocks)
    angle, omega = y[STATE_SIZE], -y[STATE_SIZE + n]
    wet = ~air[0] & (angle > float(sim._oars[0].finish_angle))
    per_oar = tq[:, 0]
    out = numbers(t - t[0], [per_oar] * locks, [angle] * locks, [omega] * locks, y[6], wet, lever, period)
    last = run.strokes[-1]
    out.update(rung2=dict(speed=res["rung2"]["speed"], power=res["rung2"]["power"], ivv=res["rung2"]["ivv"]),
               measured=res["measured"], k07=last.blade_efficiency_k07, k07_blade=last.blade_efficiency_k07_blade,
               slip_efficiency=last.blade_efficiency, peak_torque=float(per_oar.max()),
               total_mass=float(sim.boat.total_mass))
    return out


def show(label, d):
    print("%-34s %6.3f m/s | handle %5.0f W, propulsive %5.0f W, blade efficiency %.3f | mean thrust %5.1f N, "
          "k = D / <v^2> %.3f | drive %.3f s" % (label, d["speed"], d["handle_power"], d["propulsive_power"],
                                                 d["blade_efficiency"], d["mean_thrust"], d["k"], d["drive_time"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--athletes", nargs="+", default=["br24", "cr06"])
    ap.add_argument("--model", action="store_true", help="run rung 2 as well (about ten minutes an athlete)")
    ap.add_argument("--crew", default="profile", choices=["profile", "own-body"])
    ap.add_argument("--strokes", type=int, default=10)
    a = ap.parse_args()
    out = {}
    for name in a.athletes:
        read, geometric = MEASURED[name]
        mod = model(name, a.strokes, a.crew) if a.model else None
        lever = mod["lever"] if mod else geometric
        meas = read(lever)
        out[name] = dict(measured=meas, model=mod)
        print()
        print("[%s] lever, pin to the blade's centre: %.3f m (from the rig's dimensions %.3f)"
              % (name.upper(), lever, geometric))
        if "handle_power_channels" in meas:
            print("measured handle power: torque x rate over the drive %.0f W; force x handle speed over the cycle "
                  "%.0f W (the file's 432 W)" % (meas["handle_power"], meas["handle_power_channels"]))
        show("measured", meas)
        for dl in (-0.05, 0.05):
            m2 = read(lever + dl)
            print("   lever %+.2f m: measured blade efficiency %.3f, k %.3f" % (dl, m2["blade_efficiency"], m2["k"]))
        if not mod:
            continue
        show("model, rung 2 (%s)" % a.crew, mod)
        print("   the simulator's own figures: k07 %.3f, on the bent blade's track %.3f, slip ratio %.3f; total mass "
              "%.1f kg" % (mod["k07"], mod["k07_blade"], mod["slip_efficiency"], mod["total_mass"]))
        e, k = mod["blade_efficiency"] / meas["blade_efficiency"], mod["k"] / meas["k"]
        p = mod["handle_power"] / meas["handle_power"]
        print("model / measured: blade efficiency x %.3f, drag per speed squared x %.3f, handle power x %.3f"
              % (e, k, p))
        th = mod["mean_thrust"] / meas["mean_thrust"]
        print("speed these imply, sqrt(thrust / k): x %.3f (thrust x %.3f, drag per speed squared x %.3f); the run "
              "x %.3f" % ((th / k) ** 0.5, th, k, mod["speed"] / meas["speed"]))
    tag = "".join(["" if a.model else "_measured", "_ownbody" if a.model and a.crew != "profile" else "",
                   "" if len(a.athletes) > 1 else "_" + a.athletes[0]])
    path = os.path.join(ROOT, "data", "local", "validation", "thrust_balance%s.json" % tag)
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
