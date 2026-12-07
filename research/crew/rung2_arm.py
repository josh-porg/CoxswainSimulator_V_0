"""Releasing the clocks, stage A: the oar angle as rung 2's second coordinate through the drive (SOURCES §285).

Rung 2 (rung2_clock.ClockSim) has one coordinate, the stroke clock tau: the body (legs, trunk, shoulders) and the oar
angle phi(tau) both move on it, so the arms' elbow is whatever closes the chain from the shoulders S(tau) to the handle
H(phi(tau)). Releasing the arm makes phi its own coordinate: the elbow then closes |H(phi) - S(tau)| = r(theta_e), and
the elbow muscles' torque enters both equations as tau_e d(theta_e)/dq. The base simulator already carries the oar
angle as a state (``crew="handle"`` only supplies its acceleration from the sweep), so no state is added: through the
free drive ``_sweep_pose`` / ``_sweep_motion`` return the oar's own (phi, phi', a_phi), and a_phi is solved with tau''.

Virtual work along each coordinate, the hull free (both are affine in the two accelerations, so each integrator stage
evaluates the derivative at (tau'', phi'') = (0, 0), (1, 0), (0, 1) and solves the 2 x 2 system exactly):

    Q_tau = sum_i m_i (a_hull + a_i,rel - g) . dx_i/dtau          (the body on tau)
    Q_phi = sum_oars T_handle(phi'')                               (the oars' own balance, handle_torques)

**Stage A (this script): the round trip.** A reference run (tau = c, phi = phi(c)) logs Q_tau and Q_phi on its last
stroke; driven by them as functions of tau, the free two-coordinate run must return tau' = 1 and phi = phi(tau). This
tests the machinery only: the two coordinates are uncoupled here (each driven by its own logged force). Stage B couples
them through the elbow (its muscles, Frey-Law et al. 2012, on Pitto et al.'s excitation modules, and the joint's
extension limit) and puts the legs and trunk on their muscles.

Simplifications, named: the arm segments' masses stay on the body's clock (tau), not on the closed chain (forearm and
hand ~2 % of body mass each side); the recovery is rung 2's prescribed curve, entered with phi back on phi(tau).

    python research/crew/rung2_arm.py [--athlete cr06] [--strokes 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "research", "biorow")]
import rung2_population as RP                                    # noqa: E402

C2 = RP.C2
from coxswain.core.state import STATE_SIZE                       # noqa: E402
from coxswain.sim.control import Coxswain                        # noqa: E402
from coxswain.sim.dynamic_oar import DynamicOarSimulator         # noqa: E402

G = C2.G


class ArmClockSim(C2.ClockSim):
    """Rung 2 with the oar angle a second coordinate through the free drive (mode 'free'); mode 'reference' logs the
    oar torque as well as the body's generalised force."""

    def setup_arm(self, Qphi=None):
        self.Qphi = Qphi
        self._arm = None                                         # (phi, phi', phi'') while the oar is free
        self.olog = []                                           # reference: (t, c, body part, oar torque)
        self.alog = []                                           # free: (t, tau, tau', phi, phi', a_tau, a_phi)

    # the oar's own coordinate while it is free -----------------------------------------------------------
    def _sweep_pose(self, c):
        arm = getattr(self, "_arm", None)
        if arm is not None:
            return float(arm[0]), float(arm[1])
        return super()._sweep_pose(c)

    def _sweep_motion(self, c):
        arm = getattr(self, "_arm", None)
        if arm is not None:
            return float(arm[1]), float(arm[2])
        return super()._sweep_motion(c)

    def _phi(self, y):
        n = self.n_oar_states
        return float(y[STATE_SIZE]), float(y[STATE_SIZE + n])

    def _parts(self, t, base, d, tau, td, a):
        """(body part along tau, sum of the oars' handle torques) at the current clock and arm settings."""
        m, _p, vf, af = self._body(self._stroke_start + tau)
        m = np.asarray(m, float); vf = np.asarray(vf, float); af = np.asarray(af, float)
        a_abs = af * td * td + vf * a + np.array([d[6], d[7], d[8]]) + np.array([0.0, 0.0, G])
        body = float(np.sum(m[:, None] * a_abs * vf))
        n = self.n_oar_states
        air = self._in_air if self._in_air is not None else np.zeros(n, dtype=bool)
        return body, float(np.sum(self.handle_torques(t, base, air)))

    def derivative(self, t, y):
        y = np.asarray(y, float)
        if self.mode != "free":
            d = super().derivative(t, y)
            if not self.olog or t > self.olog[-1][0]:
                c = t - self._stroke_start
                self._clock = (c, 1.0, 0.0)
                try:
                    body, torque = self._parts(t, y, d, c, 1.0, 0.0)
                finally:
                    self._clock = None
                self.olog.append((t, c, body, torque))
            return d
        if self._placing or self._rec is not None:              # placement and recovery: rung 2's own clock
            self._arm = None
            return super().derivative(t, y)
        base, tau, td = y[:-2], float(y[-2]), float(y[-1])
        phi, phid = self._phi(base)
        D, R = [], []
        for a, b in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
            self._clock = (tau, td, a)
            self._arm = (phi, phid, b)
            try:
                d = DynamicOarSimulator.derivative(self, t, base)
                R.append(self._parts(t, base, d, tau, td, a))
            finally:
                self._clock = None
                self._arm = None
            D.append(d)
        R0, R1, R2 = (np.array(r) for r in R)
        A = np.column_stack([R1 - R0, R2 - R0])
        target = np.array([self._muscle(tau, td), float(self.Qphi(tau))])
        a_tau, a_phi = np.linalg.solve(A, target - R0)
        if not self.alog or t > self.alog[-1][0]:
            self.alog.append((t, tau, td, phi, phid, a_tau, a_phi))
        return np.concatenate([D[0] + a_tau * (D[1] - D[0]) + a_phi * (D[2] - D[0]), [td, a_tau]])

    def _integrate_sweep_catch(self, t_span, y0, dt):
        """rung2_clock's step hook, with the oar's own state through the free drive: the base resets every oar onto
        the sweep after each step through ``_sweep_pose``, which here returns the oar's own state (a no-op), and the
        hand-over to the recovery reads the drive's progress from phi, not from phi(tau)."""
        if self.mode != "free":
            return super()._integrate_sweep_catch(t_span, y0, dt)
        import coxswain.core.integrators as I
        orig = I.rk4_step

        def step(f, t, y, h):
            self._handover_at_release(t, y)                     # one path with rung2_clock (§291, S20)
            y2 = orig(f, t, y, h)
            c = t + h - self._stroke_start
            sw, tm = self.boat.oar_sweep, self.boat.timing
            free = not self._placing and self._rec is None
            phi = self._phi(y2[:-2])[0] if free else float(sw(float(y2[-2]), tm))
            progress = (sw.catch_angle - phi) / (sw.catch_angle - sw.finish_angle)
            if self._placing:
                entered = (sw.catch_angle - float(sw(float(y2[-2]), tm))) >= np.radians(C2.TAKEOVER_DEG)
                if entered:
                    self._placing = False
            done = getattr(self, "_handle_done", None)
            if self._rec is None and not self._placing and (done is not None and np.all(done) or
                                                             progress >= C2.HANDOVER):
                self._start_recovery(c, float(y2[-2]), float(y2[-1]))
            if self._rec is not None:
                y2[-2], y2[-1] = self._recovery_clock(c)[:2]
                self._arm = None                                 # the recovery: back on phi(tau)
            elif not self._placing:
                self._arm = (*self._phi(y2[:-2]), 0.0)           # the reset that follows keeps the oar's own state
            self._clock = (float(y2[-2]), float(y2[-1]), 0.0)
            return y2
        I.rk4_step = step
        try:
            return super(C2.ClockSim, self)._integrate_sweep_catch(t_span, y0, dt)
        finally:
            I.rk4_step = orig
            self._clock = None
            self._arm = None

    def _handle_power(self, times, states):
        """Handle power: the oar torque times the oar's own rate (its state) through the drive."""
        if self.mode != "free":
            return super()._handle_power(times, states)
        n = self.n_oar_states
        power = np.zeros_like(times)
        air = self._air_mask
        try:
            for k in range(times.size):
                base = states[:-2, k]
                phi, phid = self._phi(base)
                self._clock = (float(states[-2, k]), float(states[-1, k]), 0.0)
                self._arm = (phi, phid, 0.0)
                mask = air[:, k] if air is not None else np.zeros(n, dtype=bool)
                power[k] = float(np.sum(self.handle_torques(times[k], base, mask))) * phid
        finally:
            self._clock = None
            self._arm = None
        return power


def make(boat, mode, Q=None, Qphi=None, body=None):
    boat.power_scales = np.ones(boat.n_seats)
    sim = ArmClockSim(boat, peak_torque=0.0, catch="sweep", crew="handle",
                      coxswain=Coxswain(rudder_override=lambda t, s: 0.0), fast=True, **RP.blade_options(boat))
    sim.setup_clock(mode, Q, body=body, fv=None, hold=0.0)
    sim.setup_arm(Qphi)
    return sim


def tables(sim, run):
    """The reference's last stroke: (c, body part, oar torque) sorted on the clock."""
    start = float(run.last_time[0])
    lg = np.array([(c, b, q) for t, c, b, q in sim.olog if t >= start])
    lg = lg[np.argsort(lg[:, 0])]
    keep = np.concatenate([[True], np.diff(lg[:, 0]) > 1e-9])
    return lg[keep].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--athlete", default="cr06")
    ap.add_argument("--strokes", type=int, default=6)
    a = ap.parse_args()
    # stage A was built and checked on R1's configuration (the athlete's own body under the population's handle law),
    # the cross-check since R2; moving it to the generated stroke is stage B's first step (SOURCES §287)
    from coxswain.crew.forward_crew import ForwardCrew
    RP.research_configuration(crew=ForwardCrew.own_body())
    name = a.athlete
    m = RP.V.ATHLETES[name][0]()
    boat = RP.athlete_boat(name, m)
    ref = make(boat, "reference", body=RP.own_body(name, boat))
    run_r = ref.run_strokes(a.strokes, surge_speed=4.3)
    s_r = C2.summary(run_r)
    c, body, torque = tables(ref, run_r)
    P = float(boat.timing.period)
    print("%s reference: %.3f m/s, IVV %.1f %%, %.0f W" % (name, s_r["speed"], 100 * s_r["ivv"], s_r["power"]), flush=True)

    def Qtau(tau):
        return float(np.interp(float(tau) % P, c, body, period=P))

    def Qphi(tau):
        return float(np.interp(float(tau) % P, c, torque, period=P))

    fboat = RP.athlete_boat(name, m)
    free = make(fboat, "free", Q=Qtau, Qphi=Qphi, body=RP.own_body(name, fboat))
    free.start_state = np.concatenate([run_r.last_states[:, -1], [P, 1.0]])
    run_f = free.run_strokes(a.strokes, surge_speed=4.3)
    s_f = C2.summary(run_f)
    al = np.array(free.alog)
    last = al[al[:, 0] >= float(run_f.last_time[0])]
    sw, tm = fboat.oar_sweep, fboat.timing
    dphi = np.degrees(last[:, 3] - np.array([float(sw(x, tm)) for x in last[:, 1]]))
    out = dict(athlete=name, reference=s_r, free=s_f, tau_dot=[float(last[:, 2].min()), float(last[:, 2].max())],
               phi_minus_sweep_deg=[float(dphi.min()), float(dphi.max())],
               overruns=sum(1 for r in free.rlog if r[4] != "ok"))
    print("%s free (tau, phi): %.3f m/s, IVV %.1f %%, %.0f W; drive tau' %.4f to %.4f; phi - phi(tau) %.3f to %.3f deg;"
          " overruns %d" % (name, s_f["speed"], 100 * s_f["ivv"], s_f["power"], *out["tau_dot"],
                           *out["phi_minus_sweep_deg"], out["overruns"]), flush=True)
    path = os.path.join(C2.OUT, "rung2_arm_stageA_%s.json" % name)
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
