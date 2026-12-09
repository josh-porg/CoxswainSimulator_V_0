"""Diagnostic: the oars' air load inside rung 2 (SOURCES §301), against the lump it replaces.

Builds an athlete's research boat as ``rung2_population.py --research --still-air --oar-air`` does, runs the reference
clock for a few strokes, and records at every load evaluation the oars' added fore-aft force, the recovery clock's
fraction, the feather and whether the blade is out. Reports the last stroke's mean added force (binned in time, so the
integrator's repeated stages do not weigh it), the feather's history over the recovery, and the lump's oar share at
the same mean speed.

    python -I research/aero/oar_air_in_sim_check.py [cr06|br24] [strokes]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "research", "crew"), os.path.join(ROOT, "research", "cr06"),
                os.path.join(ROOT, "research", "validation")]

import rung2_population as RP  # noqa: E402
from coxswain.sim.dynamic_oar import DynamicOarSimulator  # noqa: E402


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "cr06"
    strokes = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    RP.research_configuration()
    RP.STILL_AIR, RP.OAR_AIR = True, True
    m = RP.V.ATHLETES[name][0]()
    boat = RP.athlete_boat(name, m)
    log_pose, log_force = [], []
    pose0, with0 = DynamicOarSimulator._oar_air_pose, DynamicOarSimulator._with_oar_air

    def pose(self, slot, angle, rate, out):
        r = pose0(self, slot, angle, rate, out)
        log_pose.append((self._last_t, float(angle), bool(out), r[2]))
        return r

    def with_air(self, t, state, angles, rates, force, moment):
        self._last_t = float(t)
        f, mo = with0(self, t, state, angles, rates, force, moment)
        log_force.append((float(t), float(f[0] - force[0]), float(state.velocity_hull[0])))
        return f, mo

    DynamicOarSimulator._oar_air_pose, DynamicOarSimulator._with_oar_air = pose, with_air
    sim = RP.make(boat, "reference")
    sim._last_t = 0.0
    assert sim._oar_air is not None and sim.aero.oar_area == 0.0
    run = sim.run_strokes(strokes, surge_speed=4.0)
    T = float(boat.timing.period)
    t_end = max(t for t, _f, _v in log_force)
    t0 = t_end - T
    F = np.array([(t, f, v) for t, f, v in log_force if t >= t0])
    bins = np.linspace(t0, t_end, 201)
    idx = np.digitize(F[:, 0], bins)
    fb = np.array([F[idx == k, 1].mean() for k in range(1, bins.size) if np.any(idx == k)])
    vb = np.array([F[idx == k, 2].mean() for k in range(1, bins.size) if np.any(idx == k)])
    from coxswain.hydro.wind import AeroModel, AIR_DENSITY
    lump = AeroModel.calibrate(boat)
    print("%s, last stroke: oars' air (both, still air charged) mean %.2f N, peak %.2f N; mean speed %.3f m/s"
          % (name, fb.mean(), fb.min(), vb.mean()))
    print("  the lump's oar share it replaces: %.2f N at <v^2> (area %.4f m^2)"
          % (0.5 * AIR_DENSITY * lump.oar_area * np.mean(vb ** 2), lump.oar_area))
    P = np.array([(t, a, o, th) for t, a, o, th in log_pose if t >= t0])
    out = P[:, 2] > 0.5
    print("  blade out for %.0f %% of the evaluations; feather > 45 deg for %.0f %% of those; sweep catch %.3f, "
          "finish %.3f rad; angles seen %.3f to %.3f"
          % (100 * out.mean(), 100 * np.mean(P[out, 3] > np.pi / 4), boat.oar_sweep.catch_angle,
             boat.oar_sweep.finish_angle, P[:, 1].min(), P[:, 1].max()))
    order = np.argsort(P[out, 0])
    sel = P[out][order]
    for q in np.linspace(0, len(sel) - 1, 11).astype(int):
        print("    t %.3f angle %+.3f feather %.0f deg" % (sel[q, 0] - t0, sel[q, 1], np.degrees(sel[q, 3])))
    del run


if __name__ == "__main__":
    main()
