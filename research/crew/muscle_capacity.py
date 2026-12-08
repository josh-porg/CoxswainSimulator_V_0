"""Multi-clock body, step 1 (review §12): can sourced population muscles row the athletes' strokes?

    .venv/Scripts/python.exe research/crew/muscle_capacity.py [--strokes 8] [--athletes cr06 br24]

For each athlete, the model's reference stroke is run on the research blade (rung 2's boat: hands on the handle,
the clock = time, the blade placed by burial). The script then reads off, along the last stroke:

* the **hip extensor** moment the upper body needs (rung2_trunk's top-down free body);
* the **knee extensor** moment, from below. The stretcher's horizontal force comes from the whole body's momentum,
  with a frictionless seat. The vertical force uses [BU15]'s women's direction, RF 0.81, held through the drive
  (knee_ankle_cr06's assumption). The force acts at [VI17]'s measured centre of pressure, 0.73 of the foot;
* the **elbow flexor** moment, from the handle force at the hands (horizontal, as in rung 2), with the forearms'
  weight and inertia;
* the **shoulder** extensor moment, against Bober et al. (2002)'s measured shoulder extension (SOURCES §297).

Each moment is divided by the sourced maximum voluntary torque at the joint's angle and speed. The hip and knee use
Anderson et al. (2007) for adults aged 18-25 of the athlete's sex, scaled by weight x height; the hip's passive term
is dropped (coxswain/crew/joint_muscles.py). The elbow uses Frey-Law et al. (2012). The result is the activation each
group needs.

The gate (review §12, step 1): every group's required activation stays at or below 1 through the drive, with no
fit. Reported with it:

* how far outside the strength data's tested angles the stroke goes (the catch is extrapolated);
* the order in which the groups load, against rowing's legs -> trunk -> arms.

Outputs: data/local/crew/muscle_capacity.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT]
import rung2_clock as C2                                         # noqa: E402
import rung2_population as RP                                    # noqa: E402
import rung2_trunk as RT                                         # noqa: E402
from drive_window import drive_mask                              # noqa: E402

from coxswain.crew import joint_muscles as J                     # noqa: E402
from coxswain.sim.dynamic_oar import DynamicOarSimulator         # noqa: E402

OUT = C2.OUT
G = 9.81
RF = 0.81                    # [BU15] horizontal / resultant foot force at maximum handle force
#: the foot force's direction through the drive (SOURCES §224): "bu15" holds RF; "hase2002" follows [HKY02]'s Fig. 2
#: (5 men, Concept2, 26 spm; fore-aft and vertical foot force per leg read off the plot at the same instants, drive =
#: 0-33 % of the cycle): horizontal / resultant against drive progress
FOOT_DIRECTION = "seat"
HASE2002_RF = (np.array([0.00, 0.15, 0.30, 0.40, 0.45, 0.60, 0.75, 0.90, 1.00]),
               np.array([0.63, 0.70, 0.80, 0.83, 0.85, 0.86, 0.86, 0.70, 0.70]))
#: "bu13": [BU13] Fig. 5.7(c) (Buckeridge 2013 thesis, data/local/literature/buckeridge2013_thesis/, p. 146), rate 28,
#: bilaterally summed horizontal and vertical foot force read at the same instants: GB heavyweight women scullers
#: (green; drive ~0-42 % of the cycle) and lightweight men (blue; ~0-45 %), the same group whose [BU15] gives RF 0.81
#: at maximum handle force (0.845 here, within its SD). Panels (b) and (d) are not used: their vertical exceeds the
#: resultant, which cannot be. Women for "F", men for "M".
BU13_RF = {"F": (np.array([0.00, 0.12, 0.24, 0.36, 0.48, 0.60, 0.71, 0.83, 0.95]),
                 np.array([0.97, 0.93, 0.91, 0.885, 0.845, 0.77, 0.73, 0.78, 0.71])),
           "M": (np.array([0.00, 0.22, 0.44, 0.56, 0.67, 0.78, 0.89]),
                 np.array([0.94, 0.90, 0.87, 0.85, 0.80, 0.79, 0.86]))}


#: "seat": the foot force's vertical from vertical momentum, with the seat's measured load (N per kg body mass):
#: Buckeridge et al. (2016) [BWBM16] Table 3, own stretcher height: catch 1.55, maximum handle force 2.99, finish
#: 12.56 (10 men, Concept2, ~31 spm), linear between, maximum handle force at the stroke's own instant. It settles the
#: catch, where [BU13]'s footplate "vertical" (~2 N/kg at rate 28) is not compatible with a seat carrying 1.55 N/kg of
#: a 9.81 N/kg body; its axes are probably the footplate's own.
SEAT_BWBM16 = (1.55, 2.99, 12.56)


def seat_load(progress, p_mhf):
    """The seat's vertical load, N/kg, at drive progress 0..1 with maximum handle force at ``p_mhf``."""
    catch, mhf, finish = SEAT_BWBM16
    return float(np.interp(float(progress), [0.0, max(float(p_mhf), 1e-3), 1.0], [catch, mhf, finish]))


def foot_ratio(progress, sex="F"):
    """Horizontal / resultant foot force at drive progress 0 (catch) .. 1 (release); the recovery keeps RF."""
    if 0.0 <= float(progress) <= 1.0:
        if FOOT_DIRECTION == "hase2002":
            return float(np.interp(float(progress), *HASE2002_RF))
        if FOOT_DIRECTION == "bu13":
            return float(np.interp(float(progress), *BU13_RF[sex]))
    return RF
PHI = np.radians(42.0)       # [BU15] footplate incline
SOLE = 0.07                  # ankle above the sole, m (knee_ankle_cr06)
COP_FOOT = 0.73              # [VI17] centre of pressure as a fraction of foot length
HEEL_TO_ANKLE = 0.05
GROUP = {"cr06": "F18-25", "br24": "M18-25"}
SEX = {"cr06": "F", "br24": "M"}
TESTED = {"hip": (-0.5, 1.3), "knee": (0.0, 1.8), "elbow": (np.radians(15), np.radians(110)),
          "shoulder": (np.radians(-45), np.radians(120))}


class CapSim(RT.TrunkClockSim):
    """The stroke under test, logging the handle force, the hull's acceleration, the clock and the hip moment at
    accepted times. Reference mode: rung 1 (the clock is time, the hands imposed). Free mode (``--rung2``): rung 2,
    the clock solved from the population muscles scaled to the athlete's power, with the trunk's internal model
    perfect so the trunk stays on its path (§206: that reproduces rung 2 exactly); the hands are an output (§216)."""

    def derivative(self, t, y):
        out = super().derivative(t, y)
        log = self.__dict__.setdefault("caplog", [])
        if not log or t > log[-1][0]:
            c = t - self._stroke_start
            if self.mode != "free":
                clock, trunk, base = (c, 1.0, 0.0), (0.0, 0.0, 0.0), y
            else:
                yy = np.asarray(y, float)
                base, dl, dld, tau, td = yy[:-4], float(yy[-4]), float(yy[-3]), float(yy[-2]), float(yy[-1])
                if self._rec is not None:
                    tau, td, _ = self._recovery_clock(c)
                clock, trunk = (tau, td, float(out[-1])), (dl, dld, float(out[-3]))
            self._clock, self._trunk = clock, trunk
            try:
                d = DynamicOarSimulator.derivative(self, t, base)
                F = self._handle_force(t, base)
                if self.mode == "free":
                    self.mlog.append((t, clock[0], self._equations(t, base, d, *clock)[1]))
            finally:
                self._clock, self._trunk = None, None
            log.append((t, clock[0], F, d[6], d[8], clock[1], clock[2]))
        return out


def make(boat):
    boat.power_scales = np.ones(boat.n_seats)
    from coxswain.sim.control import Coxswain
    sim = CapSim(boat, peak_torque=0.0, catch="sweep", crew="handle",
                 coxswain=Coxswain(rudder_override=lambda t, s: 0.0), fast=True, **RP.blade_options(boat))
    sim.setup_trunk("reference")
    return sim


def _angle(u, v):
    return np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))


def _cross(r, f):
    return r[0] * f[1] - r[1] * f[0]


UPPER_ARM_COM = 0.5772           # de Leva: upper-arm centre of mass from the shoulder, fraction of its length


def _vec(track, c):
    return np.array([float(getattr(q, "value", q)) for q in np.atleast_1d(track(float(c)))])


def arm3d(rower, c, side=1):
    """One arm in 3-D at clock ``c``: shoulder, elbow, hand, and the rows of its upper arm and forearm. A sculler's
    hands sit ~0.4 m out from the centreline at the catch, so the side view's elbow angle is wrong (it read the arms
    as bent ~100 deg at a straight-arm catch)."""
    sh, h = _vec(rower._shoulder_tracks[side], c), _vec(rower._hand_tracks[side], c)
    pos = np.asarray(rower.segment_state(float(c))[0], float)
    # the arm on the shoulder's side: a sculler's hands cross the centreline mid-drive, the shoulders never do
    # (keying on the hand's side picked the other arm there; found 2026-11-02, SOURCES §215)
    ua = 4 if np.sign(pos[4, 1]) == np.sign(sh[1]) else 5
    fa = 6 if np.sign(pos[6, 1]) == np.sign(sh[1]) else 7
    el = sh + (pos[ua] - sh) / UPPER_ARM_COM
    return sh, el, h, ua, fa


def elbow_flexion(rower, c):
    sh, el, h, _ua, _fa = arm3d(rower, c)
    return np.pi - _angle(sh - el, h - el)


def shoulder_flexion(rower, c, j=None):
    """The shoulder's flexion in the side view, Bober et al. (2002)'s convention: 0 = the upper arm along the trunk
    (shoulder to hip), positive raised toward the knees. The upper arm is the 3-D one (arm3d), projected; a
    sculler's abduction is not counted (the moment it is compared with is the side view's too). The trunk's anterior
    is the trunk axis turned toward the rower's facing direction (-x), not toward the knees: at the catch chest and
    thighs meet and that direction is lost."""
    if j is None:
        j = {k: v[[0, 2]] for k, v in rower.joint_positions(float(c)).items()}
    sh, el = arm3d(rower, c)[:2]
    u = (el - sh)[[0, 2]]
    d = j["hip"] - j["shoulder"]
    d = d / np.linalg.norm(d)
    f = np.array([d[1], -d[0]])                                  # d turned -90 deg: (0, -1) -> (-1, 0)
    return np.arctan2(np.dot(u, f), np.dot(u, d))


def geometry(rower, P, n=1200):
    """Joint angles (flexion, rad) and their clock-rates on a periodic grid."""
    grid = np.linspace(0.0, P, n, endpoint=False)
    th = {"hip": [], "knee": [], "elbow": [], "shoulder": []}
    for c in grid:
        j = {k: v[[0, 2]] for k, v in rower.joint_positions(float(c)).items()}
        th["hip"].append(np.pi - _angle(j["knee"] - j["hip"], j["shoulder"] - j["hip"]))
        th["knee"].append(np.pi - _angle(j["hip"] - j["knee"], j["ankle"] - j["knee"]))
        th["elbow"].append(elbow_flexion(rower, c))
        th["shoulder"].append(shoulder_flexion(rower, c, j))
    dt = grid[1] - grid[0]
    rates = {k: (np.roll(np.unwrap(v), -1) - np.roll(np.unwrap(v), 1)) / (2 * dt) for k, v in th.items()}
    return grid, {k: np.array(v) for k, v in th.items()}, rates


RUNG2 = False
#: the oar under the stroke (S17: the muscle check had stayed on the oar it was first built with): False -- the rigid
#: shaft and the rigs' as-built blades (every muscle result up to SOURCES §285); True -- the research profile's forward
#: crew (rung2_population.research_configuration: [L14]'s shaft as a dynamic bend, the blade's water, the buried catch,
#: the release rules) with the athletes' corrected oars (rung2_population.OAR_OVERRIDES)
RESEARCH_OAR = False
#: with RESEARCH_OAR, the forward crew's on-water handle force-velocity on rung 2's muscles (as the ladder's rung 2)
HANDLE_FV = False
CHECK_HIP = False
#: the angle the hip's strength (Anderson 2007) is read on (§292, one definition with rung2_trunk_modules, §268 / H47):
#: "anatomical" -- the trunk-thigh angle mapped onto Telfer et al. 2023's anatomical hip, Silder et al. 2007's passive
#: hip credited (extensor-positive), as the trunk's muscle model reads it; "lumped" -- the trunk-thigh angle itself,
#: lumbar spine and pelvis included, no passive hip (every muscle-check result up to SOURCES §291)
HIP_ANGLE = "anatomical"
#: beyond the strength data's tested angles: "held" -- each Anderson curve held at its last tested angle (placeholder
#: B1, as the trunk modules hold the hip); "cosine" -- the fitted cosine carried on (it reaches zero, so "inf")
BEYOND_TESTED = "held"
#: the frame the stretcher is fixed in: "water" -- the hull, accelerating, as rowed (default); "ergometer" -- a fixed
#: stretcher, the same stroke with the hull's accelerations set to zero (SOURCES §299: [HKY02]'s knee is a fixed
#: Concept2's, where the whole body's deceleration at the catch is taken by the stretcher alone)
FRAME = "water"
_TABLES = {}

#: Bober, Kulig, Burnfield & Pietraszewski (2002) Acta Bioeng Biomech 4(2):49-61 (SOURCES §297): 22 men, 1.79 m,
#: 78.8 kg, isokinetic 1 rad/s, one limb; Fig. 1's measured means and Fig. 2's normalised curves, digitised by
#: research/crew/digitise_bober2002.py
BOBER_MEASURED = os.path.join(ROOT, "data", "literature", "bober2002_measured_torque.csv")
BOBER_SHAPE = os.path.join(ROOT, "data", "literature", "bober2002_torque_angle.csv")
BOBER_BODY = (78.8, 1.79)
BOBER_SPEED = 1.0                                                # rad/s


def _bober(path, motion, col):
    import csv
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(ln for ln in f if not ln.lstrip('"').startswith("#"))
                if r["motion"] == motion]
    return np.radians([float(r["angle_deg"]) for r in rows]), np.array([float(r[col]) for r in rows])


def female_upper_ratio():
    """Women's / men's strength per unit weight x height for a pulling upper-limb group: Frey-Law et al. (2012)'s
    elbow flexion at 60 deg/s (Bober's speed), the peak over angles, each sex scaled by its own weight x height. An
    assumption (Bober tested men only), flagged in SOURCES §297."""
    rows = {r["sex"]: r for r in J._rows(J.FREYLAW_FILE) if r["direction"] == "flexion" and r["velocity_dps"] == "60"}
    pk = {s: max(float(rows[s][k]) for k in ("a15", "a40", "a65", "a90", "a110")) for s in "MF"}
    return (pk["F"] / (67.3 * G * 1.661)) / (pk["M"] / (81.5 * G * 1.801))


class ShoulderExtension:
    """Both arms' maximum voluntary shoulder extension (N.m): Bober's measured means at the shoulder's angle (held at
    the tested -45..120 deg), scaled by weight x height to the body (as Anderson's are), by the women's ratio for a
    woman, and by a velocity factor Bober does not give (tested at 1 rad/s only): Frey-Law's elbow flexion for the
    same sex at 65 deg, relative to its value at 1 rad/s (eccentric held at isometric, as the elbow's). Assumed."""

    def __init__(self, sex, mass, stature):
        self.ang, self.tq = _bober(BOBER_MEASURED, "shoulder_extension", "mean_Nm")
        self.scale = mass * stature / (BOBER_BODY[0] * BOBER_BODY[1]) * (female_upper_ratio() if sex == "F" else 1.0)
        self.elbow = J.elbow("flexion", sex, sides=1)

    def velocity_factor(self, omega):
        ref = float(self.elbow.max_active(np.radians(65.0), BOBER_SPEED))
        return np.asarray(self.elbow.max_active(np.full(np.shape(omega), np.radians(65.0)), omega), float) / ref

    def max_active(self, theta, omega):
        th = np.clip(np.asarray(theta, float), *TESTED["shoulder"])
        return 2.0 * self.scale * np.interp(th, self.ang, self.tq) * self.velocity_factor(omega)

    def activation_needed(self, torque, theta, omega):
        cap = self.max_active(theta, omega)
        return np.where(cap > 1e-9, np.asarray(torque, float) / np.maximum(cap, 1e-9), np.inf)


def bober_hip_factor(theta):
    """Beyond Anderson's last tested hip flexion (1.3 rad, 74.5 deg), the knee-flexed hip's own fall-off: Bober's
    normalised hip extension (knee at 80 deg, to 90 deg of flexion) relative to its value at 74.5 deg, held past 90.
    1 within the tested range."""
    ang, pct = _bober(BOBER_SHAPE, "hip_extension_knee80", "torque_pct_of_peak")
    hi = TESTED["hip"][1]
    th = np.asarray(theta, float)
    return np.where(th > hi, np.interp(np.minimum(th, ang[-1]), ang, pct) / np.interp(hi, ang, pct), 1.0)


def rung2_sim(name, boat, strokes):
    """Rung 2 on ``boat`` (§216): the population muscles, scaled to the athlete's measured power, drive the clock
    from a settled rung-1 run; the trunk's internal model is perfect, so the trunk stays on its path."""
    if "pop" not in _TABLES:
        _TABLES["pop"] = RP.population_tables(strokes)
    s_p, (s_pop, q_drive, ph, q) = _TABLES["pop"]
    m = C2.R.V.ATHLETES[name][0]()
    ref = make(boat)
    run_r = ref.run_strokes(strokes, surge_speed=4.3)
    P = float(boat.timing.period)
    D = float(boat.timing.drive_fraction) * P
    k = m["power"] / s_p["power"]

    def Q(tau):
        if tau <= D:
            return k * float(np.interp(float(RP.progress_of(boat, tau)[0]), s_pop, q_drive))
        return k * float(np.interp(np.mod(tau / P, 1.0), ph, q, period=1.0))
    boat.power_scales = np.ones(boat.n_seats)
    from coxswain.sim.control import Coxswain
    sim = CapSim(boat, peak_torque=0.0, catch="sweep", crew="handle",
                 coxswain=Coxswain(rudder_override=lambda t, s: 0.0), fast=True, **RP.blade_options(boat))
    sim.setup_trunk("free", Q=Q, tau_ff="internal", ff_delay=0.0, delay=0.0, spin=True, efference=True)
    if HANDLE_FV:
        sim.fv, sim.hold_own = RP.FV, RP.HOLD_OWN
    sim.start_state = np.concatenate([run_r.last_states[:, -1], [0.0, 0.0, P, 1.0]])
    return sim, k


#: run the check on the validation ladder's own rung-2 stroke (rung2_population.athlete on the research profile's
#: forward crew), not this module's own TrunkClockSim (SOURCES §292; STRUCTURAL_ISSUES S17)
LADDER = False


class HipMoment:
    """The hip extensors' moment by inverse dynamics of the upper body, as ``rung2_trunk.TrunkClockSim._equations``
    forms it with the trunk on its path: the handle's pull ``F`` at the hands' height above the hip, the trunk
    segments' spin inertia times the trunk's angular acceleration, and the weight and inertia of the trunk and arms
    about the hip (hull accelerations included). One formula for both paths, so the trunk simulator's own moment
    checks it (``--check-hip``)."""

    def __init__(self, rower, P, n=721):
        from scipy.interpolate import CubicSpline
        from coxswain.crew.kinematics import SEGMENT_ORDER
        self.rower, self.P = rower, float(P)
        grid = np.linspace(0.0, self.P, n)
        A = []
        for c in grid:
            j = rower.joint_positions(float(c % self.P))
            sh = j["shoulder"] - j["hip"]
            A.append(np.arctan2(sh[2], sh[0]))
        A = np.unwrap(np.array(A))
        A[-1] = A[0]
        self._aref = CubicSpline(grid, A, bc_type="periodic")
        segs = rower._segments
        self.seg_I = {i: (float(segs[SEGMENT_ORDER[i]].inertia[0]) if SEGMENT_ORDER[i] in segs else 0.0)
                      for i in RT.TRUNK}
        self.spin_I = sum(self.seg_I.values())
        self.masses = np.asarray(rower.segment_masses, float)

    def __call__(self, cc, td, tdd, F, ax, az):
        cc = float(cc) % self.P
        return self.about(self.rower.joint_positions(cc)["hip"][[0, 2]], cc, td, tdd, F, ax, az)

    def about(self, point, cc, td, tdd, F, ax, az, segments=RT.TRUNK + RT.ARMS):
        """The same moment about another point (x, z) for the segments listed (the trunk's spin inertia of those in
        the trunk): about the L5/S1 joint for the body above it (SOURCES §297)."""
        cc = float(cc) % self.P
        hand = self.rower.joint_positions(cc)["hand"][[0, 2]]
        pos, vel, acc = self.rower.segment_state(cc)[:3]
        acc = np.asarray(acc, float) * td * td + np.asarray(vel, float) * tdd
        pos = np.asarray(pos, float)
        M = (hand[1] - point[1]) * F
        M -= sum(self.seg_I.get(i, 0.0) for i in segments) * (
            float(self._aref(cc, 2)) * td * td + float(self._aref(cc, 1)) * tdd)
        for i in segments:
            rx, rz = pos[i, 0] - point[0], pos[i, 2] - point[1]
            m = self.masses[i]
            M += rx * (-m * G) - (rx * m * (acc[i, 2] + az) - rz * m * (acc[i, 0] + ax))
        return float(M)


#: the lumbar joint centre (L5/S1) from the hip joint centre in the pelvis's frame (x anterior, y superior), m: Dumas,
#: Cheze & Verriest (2007) J Biomech 40:543 (OpenMA lyonwholebodymodel), 94 / 108 mm in the side view; Nemeth &
#: Ohlsen (1989) Spine 14:604 (CT, n 21) measure 122 mm in 3-D, in agreement. Not scaled to the body (SOURCES §297)
DUMAS2007_LJC_FROM_HJC = {"M": (-0.056, 0.075), "F": (-0.054, 0.093)}
#: the body above L5/S1: head, upper and mid trunk, arms. de Leva's lower trunk (omphalion to the hip centres) is
#: the pelvis's segment, carried below the joint with the seat's force
ABOVE_L5S1 = (0, 1, 2) + RT.ARMS


def l5s1(j, hip_anatomical, sex):
    """L5/S1 in the side view: the pelvis oriented from the thigh by the anatomical hip angle (§268's mapping onto
    Telfer et al. 2023), Dumas's offset in that frame. At hip flexion theta the pelvis's superior axis makes
    180 deg - theta with the thigh (hip to knee), turned from the thigh through the vertical (the pelvis sits above
    the thigh; the trunk's side is ambiguous when chest and thighs meet)."""
    hip, knee = j["hip"], j["knee"]
    v = (knee - hip) / np.linalg.norm(knee - hip)
    side = np.sign(v[0])                                         # v x (0, 1): the turn toward the vertical
    a = side * (np.pi - float(hip_anatomical))
    up = np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)])
    ant = v - np.dot(v, up) * up
    ant = ant / np.linalg.norm(ant)
    dx, dy = DUMAS2007_LJC_FROM_HJC[sex]
    return hip + dx * ant + dy * up


def ladder_stroke(name, strokes):
    """The ladder's own rung-2 stroke for ``name``: ``(boat, run, log, hipM)`` in the form the analysis reads, from
    ``rung2_population.athlete`` (the research profile's forward crew, its split force map and handover). The clock's
    rate and the hull's accelerations are differentiated from the logged last stroke (the simulator's own clock state
    after the run belongs to its last recovery)."""
    s_p, (s_pop, q_drive, ph, q) = RP.population_tables(strokes)
    RP.athlete(name, strokes, s_pop, q_drive, ph, q, s_p["power"])
    sim, run = RP.LAST_RUN[name]
    boat = sim.boat
    t, y = run.last_time, run.last_states
    tau, td = y[-2], y[-1]
    tdd = np.gradient(td, t)
    ax, az = np.gradient(y[6], t), np.gradient(y[8], t)
    if FRAME == "ergometer":                                     # a fixed stretcher: the same stroke, no hull motion
        ax, az = np.zeros_like(ax), np.zeros_like(az)
    lever = float(boat.rig.seats[sim._seats[0]].oarlocks[0].oar.inboard)
    F = np.array([-float(np.sum(sim.handle_torques(t[k], y[:, k], sim._air_mask[:, k]))) / lever
                  for k in range(t.size)])
    hip = HipMoment(boat.crew[0].rower, float(boat.timing.period))
    log = [(float(t[k]), float(tau[k]), float(F[k]), float(ax[k]), float(az[k]), float(td[k]), float(tdd[k]))
           for k in range(t.size)]
    hipM = {round(float(t[k]), 9): hip(tau[k], td[k], tdd[k], F[k], ax[k], az[k]) for k in range(t.size)}
    return boat, run, log, hipM


def athlete(name, strokes):
    m = C2.R.V.ATHLETES[name][0]()
    if LADDER:                                        # the ladder's own stroke (§292)
        boat, run, log, hipM = ladder_stroke(name, strokes)
        print("%s: the ladder's rung-2 stroke (rung2_population, research profile)" % name, flush=True)
    else:
        boat = C2.R.boat_for(name, m, "on-water", drive_law=True)
        if RESEARCH_OAR:
            boat = RP.with_oar(boat, **RP.OAR_OVERRIDES.get(name, {}))
        if RUNG2:                                     # rung 2's power-matched stroke, the hands an output
            sim, k = rung2_sim(name, boat, strokes)
            print("%s: rung 2, population muscles x %.3f" % (name, k), flush=True)
        else:
            sim = make(boat)
        run = sim.run_strokes(strokes, surge_speed=4.3)
        start = float(run.last_time[0])
        log = [r for r in sim.caplog if r[0] >= start]
        hipM = {round(t, 9): M for t, c, M in sim.mlog if t >= start}
        if CHECK_HIP and RUNG2:                       # the inverse-dynamics hip against the trunk simulator's own
            hip = HipMoment(boat.crew[0].rower, float(boat.timing.period))
            pairs = [(hipM[round(r[0], 9)], hip(r[1], r[5], r[6], r[2], r[3], r[4])) for r in log
                     if round(r[0], 9) in hipM]
            a_, b_ = np.array(pairs).T
            print("%s hip moment check: trunk simulator vs inverse dynamics, rms %.2f N.m of peak %.0f N.m (max %.2f)"
                  % (name, float(np.sqrt(np.mean((a_ - b_) ** 2))), float(np.max(np.abs(a_))),
                     float(np.max(np.abs(a_ - b_)))), flush=True)
    rower = boat.crew[0].rower
    mass, stature = float(rower.total_mass), float(rower.anthropometry.stature)
    P = float(boat.timing.period)
    D_drive = float(boat.timing.drive_fraction) * P            # drive progress for the foot direction
    start = float(run.last_time[0])
    grid, TH, W = geometry(rower, P)
    import rung2_trunk_modules as TM                             # (imports this module: not at the top)
    HM = HipMoment(rower, P)
    masses = np.asarray(rower.segment_masses, float)
    foot = 0.152 * stature if SEX[name] == "M" else 0.1484 * stature   # de Leva foot length (men / women)
    s_cop = COP_FOOT * foot - HEEL_TO_ANKLE
    ux, uz, nx, nz = -np.cos(PHI), np.sin(PHI), np.sin(PHI), np.cos(PHI)

    HE = J.anderson("HE", GROUP[name], mass, stature, passive=False)
    KE = J.anderson("KE", GROUP[name], mass, stature)
    EF = J.elbow("flexion", SEX[name])
    rows = []
    c_mhf = float(log[int(np.argmax([rec[2] for rec in log]))][1]) % P   # maximum handle force, for the seat load
    p_mhf = c_mhf / D_drive
    for rec in log:
        t, c, F, ax, az = rec[:5]
        td, tdd = (rec[5], rec[6]) if len(rec) > 5 else (1.0, 0.0)   # the clock's rate (1 on time)
        cc = float(c) % P
        pos, vel, acc = rower.segment_state(cc)[:3]
        acc = np.asarray(acc, float) * td * td + np.asarray(vel, float) * tdd   # the chain rule through the clock
        pos, acc = np.asarray(pos, float)[:, [0, 2]], acc[:, [0, 2]]
        a_abs = acc + np.array([ax, az])
        j = {k: v[[0, 2]] for k, v in rower.joint_positions(cc).items()}
        # stretcher: the whole body's horizontal momentum, the handle's reaction (-F) on the hands
        Fh = float(np.sum(masses * a_abs[:, 0])) + F
        if FOOT_DIRECTION == "seat" and 0.0 <= cc / D_drive <= 1.0:
            # the vertical from the body's own vertical momentum and the measured seat load (the handle horizontal):
            # F_feet,z = sum m (a_z + g) - F_seat (SOURCES §225)
            Fv = float(np.sum(masses * (a_abs[:, 1] + G))) - seat_load(cc / D_drive, p_mhf) * mass
        else:
            Fv = Fh * np.tan(np.arccos(foot_ratio(cc / D_drive, SEX[name])))
        p = j["ankle"] + np.array([s_cop * ux - SOLE * nx, s_cop * uz - SOLE * nz])
        knee = _cross(p - j["knee"], (Fh, Fv))
        for i in (10, 11):                                       # shank and foot: weight minus inertia
            r = pos[i] - j["knee"]
            knee += _cross(r, (0.0, -masses[i] * G)) - _cross(r, masses[i] * a_abs[i])
        # elbow flexors, in 3-D, one arm (the two are symmetric): the handle's reaction on the hand (half the total,
        # opposing the grip's motion along its path) and the forearm's weight and inertia
        sh3, el3, h3, ua, fa = arm3d(rower, cc)
        dc = 1e-3
        tang = _vec(rower._hand_tracks[1], (cc + dc) % P) - _vec(rower._hand_tracks[1], (cc - dc) % P)
        tang = tang / max(np.linalg.norm(tang), 1e-12)
        F_hand = -0.5 * F * tang
        pos3 = np.asarray(rower.segment_state(cc)[0], float)
        st3 = rower.segment_state(cc)
        acc3 = (np.asarray(st3[2], float) * td * td + np.asarray(st3[1], float) * tdd) + np.array([ax, 0.0, az])
        u3, v3 = sh3 - el3, h3 - el3
        axis = np.cross(v3, u3)
        axis = axis / max(np.linalg.norm(axis), 1e-12)          # rotating the forearm toward the upper arm
        Mext = np.cross(v3, F_hand) + np.cross(pos3[fa] - el3, masses[fa] * (np.array([0, 0, -G]) - acc3[fa]))
        elbow_flex = 2.0 * float(-np.dot(Mext, axis))             # both arms
        # the shoulder: the side-view moment of both hands' reaction and the arms
        sh_ext = _cross(j["hand"] - j["shoulder"], (-F, 0.0))
        for i in (4, 5, 6, 7):
            r = pos[i] - j["shoulder"]
            sh_ext += _cross(r, (0.0, -masses[i] * G)) - _cross(r, masses[i] * a_abs[i])
        th = {k: float(np.interp(cc, grid, TH[k], period=P)) for k in TH}
        w = {k: td * float(np.interp(cc, grid, W[k], period=P)) for k in W}
        # the lumbar joint: the body above L5/S1, about L5/S1 (SOURCES §297; the hip's own formula, HipMoment)
        lumbar = HM.about(l5s1(j, float(TM.anatomical_hip(th["hip"], TH["hip"])), SEX[name]), cc, td, tdd, F, ax, az,
                          ABOVE_L5S1)
        rows.append(dict(t=t - start, c=cc, tau_dot=td, tau_ddot=tdd, F=F, Fh=Fh, Fv=Fv, hip=hipM.get(round(t, 9), np.nan), knee=knee, elbow=elbow_flex,
                         shoulder=sh_ext, th_hip=th["hip"], th_knee=th["knee"], th_elbow=th["elbow"],
                         th_shoulder=th["shoulder"], w_hip=-w["hip"], w_knee=-w["knee"], w_elbow=w["elbow"],
                         w_shoulder=-w["shoulder"], lumbar=lumbar))
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    # the hip moment's extensor sign: the drive's dominant sign (rung2_trunk's M is the moment the trunk needs)
    drive = drive_mask(R["F"])                                   # the run containing the peak (drive_window; S18)
    sgn = np.sign(np.nanmedian(R["hip"][drive]))
    R["hip_ext"] = sgn * R["hip"]
    R["lumbar_ext"] = sgn * R["lumbar"]
    R["shoulder_ext"] = np.sign(np.nanmedian(R["shoulder"][drive])) * R["shoulder"]
    R["hip_passive"] = np.zeros_like(R["hip"])
    if HIP_ANGLE == "anatomical":                                # §268's definition, the trunk modules' own (§292)
        R["th_hip_lumped"] = R["th_hip"]
        R["th_hip"] = TM.anatomical_hip(R["th_hip_lumped"], TH["hip"])
        R["w_hip"] = R["w_hip"] * TM.anatomical_hip_slope(TH["hip"])
        R["hip_passive"] = np.asarray(TM.silder_passive_hip_extension(R["th_hip"], R["th_knee"]), float)

    def read(k):                                                 # the angle each strength curve is read at
        th = R["th_" + k]
        return np.clip(th, *TESTED[k]) if BEYOND_TESTED in ("held", "bober") and k != "elbow" else th
    SE = ShoulderExtension(SEX[name], mass, stature)
    act = dict(hip=HE.activation_needed(R["hip_ext"] - R["hip_passive"], read("hip"), R["w_hip"]),
               knee=KE.activation_needed(R["knee"], read("knee"), R["w_knee"]),
               elbow=EF.activation_needed(np.maximum(R["elbow"], 0.0), R["th_elbow"], R["w_elbow"]),
               shoulder=SE.activation_needed(np.maximum(R["shoulder_ext"], 0.0), R["th_shoulder"], R["w_shoulder"]))
    if BEYOND_TESTED == "bober":                                 # the knee-flexed hip's own fall-off past 74.5 deg
        act["hip"] = act["hip"] / bober_hip_factor(R["th_hip"])
    out = dict(mass=mass, stature=stature, strength_group=GROUP[name], hip_moment_sign=float(sgn),
               hip_angle=HIP_ANGLE, beyond_tested=BEYOND_TESTED, shoulder_strength_scale=float(SE.scale),
               hip_passive_peak=float(np.nanmax(np.abs(R["hip_passive"][drive]))),
               measured=dict(speed=m["speed"], ivv=m["ivv"], power=m["power"]), model=C2.summary(run))
    td = R["t"][drive]
    for k, a in act.items():
        ad = a[drive]
        mom = {"hip": R["hip_ext"], "knee": R["knee"], "elbow": R["elbow"], "shoulder": R["shoulder_ext"]}[k][drive]
        th = R["th_" + k][drive]
        lo, hi = TESTED[k]
        pk = int(np.nanargmax(ad))
        onset = td[np.argmax(ad >= 0.3 * np.nanmax(ad))]
        out[k] = dict(peak_activation=float(ad[pk]), t_peak=float(td[pk]), onset_30pct=float(onset),
                      mean_activation=float(np.nanmean(np.clip(ad, 0, None))), infeasible_fraction=float(np.mean(ad > 1.0)),
                      peak_moment=float(np.nanmax(mom)), angle_range_deg=[float(np.degrees(th.min())), float(np.degrees(th.max()))],
                      outside_tested_fraction=float(np.mean((th < lo) | (th > hi))),
                      peak_speed=float(np.nanmax(R["w_" + k][drive])))
        print("%s %-5s: peak activation %.2f at %.2f s (onset %.2f s), mean %.2f, infeasible %.0f%% of the drive; peak moment"
              " %.0f N.m; angle %.0f-%.0f deg (%.0f%% outside the tested range); peak concentric speed %.1f rad/s" % (
                  name, k, out[k]["peak_activation"], out[k]["t_peak"], out[k]["onset_30pct"], out[k]["mean_activation"],
                  100 * out[k]["infeasible_fraction"], out[k]["peak_moment"], *out[k]["angle_range_deg"],
                  100 * out[k]["outside_tested_fraction"], out[k]["peak_speed"]), flush=True)
    out["stretcher_peak"] = float(R["Fh"].max())
    out["series"] = {k: R[k][::4].round(4).tolist() for k in ("t", "c", "tau_dot", "tau_ddot", "F", "Fh", "Fv", "hip_ext", "knee", "elbow", "th_hip", "th_knee",
                                                              "th_elbow", "w_hip", "w_knee", "w_elbow", "shoulder", "hip_passive",
                                                              "th_shoulder", "w_shoulder", "lumbar_ext")}
    out["series"].update({"a_" + k: np.round(v[::4], 4).tolist() for k, v in act.items()})
    print("%s: model %.3f m/s at %.0f W (measured %.0f W); stretcher peak %.0f N; shoulder moment peak %.0f N.m"
          % (name, out["model"]["speed"], out["model"]["power"], m["power"], out["stretcher_peak"],
                          out["shoulder"]["peak_moment"]), flush=True)
    return out


def main():
    global RUNG2, FOOT_DIRECTION, RESEARCH_OAR, HANDLE_FV, LADDER, CHECK_HIP, HIP_ANGLE, BEYOND_TESTED, FRAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--strokes", type=int, default=None,
                    help="strokes to settle (default 8; with --ladder, rung 2's own 10, as the ladder runs it)")
    ap.add_argument("--athletes", nargs="+", default=["cr06", "br24"])
    ap.add_argument("--catch-posture", default="as-built", choices=["as-built", "straight-arms"])
    ap.add_argument("--clocks", nargs="*", default=[], help="extra segment clocks (coxswain.crew.body_options.CLOCKS)")
    ap.add_argument("--hand-terms", nargs="*", default=[], help="hand-chain reach terms, e.g. stretch")
    ap.add_argument("--rung2", action="store_true",
                    help="check rung 2's power-matched stroke (hands an output) instead of rung 1's (§216)")
    ap.add_argument("--foot-direction", default="seat", choices=["bu15", "hase2002", "bu13", "seat"],
                    help="the foot force's direction: [BU15]'s RF held, or [HKY02]'s through the drive (SOURCES §224)")
    ap.add_argument("--tag", default="", help="suffix for the output file (parallel runs)")
    ap.add_argument("--catch", default="buried", choices=["buried", "entry"],
                    help="when the drive's clock turns dynamic: once the blade is buried (6 deg; the clock keeps its "
                         "entry rate while the blade wets) or at the blade's first touch (rung2_clock.TAKEOVER_DEG)")
    ap.add_argument("--research-oar", action="store_true",
                    help="the research profile's forward-crew oar (flexible shaft, blade water, corrected blades) "
                         "instead of the rigid as-built oar the check was first run on (SOURCES §286)")
    ap.add_argument("--fv", action="store_true",
                    help="with --research-oar and --rung2: the forward crew's handle force-velocity on the muscles")
    ap.add_argument("--ladder", action="store_true",
                    help="check the validation ladder's own rung-2 stroke (rung2_population on the research profile; "
                         "SOURCES §292); the posture, catch, oar and fv flags are then the profile's and are refused")
    ap.add_argument("--hip-angle", default=HIP_ANGLE, choices=["anatomical", "lumped"],
                    help="the angle hip strength is read on: the anatomical hip with Silder's passive hip (SOURCES §268, "
                         "§292; default) or the trunk-thigh angle, spine included (results to §291)")
    ap.add_argument("--beyond-tested", default=BEYOND_TESTED, choices=["held", "cosine", "bober"],
                    help="hip and knee strength beyond the tested angles: held at the last tested angle (placeholder B1; "
                         "default), the fitted cosine carried on, or held with the hip's fall-off past 74.5 deg from Bober "
                         "et al. 2002's knee-flexed hip (SOURCES §297)")
    ap.add_argument("--frame", default=FRAME, choices=["water", "ergometer"],
                    help="with --ladder: the hull as rowed (default), or a fixed stretcher -- the same stroke with the "
                         "hull's accelerations removed, to compare with ergometer inverse dynamics (SOURCES §299)")
    ap.add_argument("--check-hip", action="store_true",
                    help="with --rung2: compare the inverse-dynamics hip moment with the trunk simulator's own")
    a = ap.parse_args()
    LADDER, CHECK_HIP = bool(a.ladder), bool(a.check_hip)
    HIP_ANGLE, BEYOND_TESTED, FRAME = a.hip_angle, a.beyond_tested, a.frame
    if FRAME != "water" and not a.ladder:
        ap.error("--frame applies to --ladder only")
    print("hip strength read on the %s hip angle; hip and knee strength beyond the tested angles: %s"
          % (HIP_ANGLE, BEYOND_TESTED), flush=True)
    if a.strokes is None:
        a.strokes = 10 if LADDER else 8
    if LADDER:
        if a.rung2 or a.research_oar or a.fv or a.clocks or a.hand_terms or a.catch_posture != "as-built" \
                or a.catch != "buried":
            ap.error("--ladder takes its stroke from the research profile: drop the posture, catch, oar and fv flags")
        FOOT_DIRECTION = a.foot_direction
        RP.research_configuration()
        out = {n: athlete(n, a.strokes) for n in a.athletes}
        json.dump(out, open(os.path.join(OUT, "muscle_capacity_ladder_foot%s%s.json" % (a.foot_direction, ("_lumped" if HIP_ANGLE == "lumped" else "") + ("_" + BEYOND_TESTED if BEYOND_TESTED in ("cosine", "bober") else "") + ("_ergometer" if FRAME == "ergometer" else "") + a.tag)),
                            "w"), indent=1, default=float)
        return
    RESEARCH_OAR, HANDLE_FV = bool(a.research_oar), bool(a.fv)
    if HANDLE_FV and not (RESEARCH_OAR and a.rung2):
        ap.error("--fv needs --research-oar and --rung2")
    RUNG2 = bool(a.rung2)
    FOOT_DIRECTION = a.foot_direction
    RP.BLADE = "crossflow_normal"
    C2.TAKEOVER_DEG = C2.BIOROW_CATCH_TO_BURIED_DEG
    if RESEARCH_OAR:
        RP.research_configuration()                              # the oar side; the body stays the model's (boat_for)
    # this check's own posture flags, after the profile's (which sets the catch posture and hand terms since R2)
    C2.R.CATCH_POSTURE = a.catch_posture
    C2.R.BODY_CLOCKS = tuple(a.clocks)
    C2.R.HAND_TERMS = tuple(a.hand_terms)
    if a.catch == "entry":
        C2.TAKEOVER_DEG = "entry"
    out = {n: athlete(n, a.strokes) for n in a.athletes}
    json.dump(out, open(os.path.join(OUT, "muscle_capacity%s.json" % (
        ("" if a.catch_posture == "as-built" else "_straightarms") + "".join("_" + c for c in a.clocks)
        + "".join("_" + t for t in a.hand_terms) + ("_rung2" if a.rung2 else "")
        + "_foot" + a.foot_direction + ("_researchoar" if a.research_oar else "") + ("_fv" if a.fv else "")
        + ("_entry" if a.catch == "entry" else "") + a.tag)), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
