"""Rower body-segment kinematics from a joint-driven serial linkage.

Formaggia et al. obtained ``x_ij``, ``x_dot_ij`` and ``x_ddot_ij`` -- the
hull-frame position, velocity and acceleration of each of the 12 body
segments -- by reconstructing motion-capture trajectories with fitted
analytic functions.  This module does the same thing with *published*
motion-capture angles (:mod:`coxswain.crew.stroke_data`) in place of the
unavailable raw trajectories: the rower is treated as an actuated serial
kinematic chain whose **joint angles** are prescribed from measurement,
and every segment's motion follows by forward kinematics.

That is also the approach taken by Serveto et al., *A three-dimensional
model of the boat-oars-rower system using ADAMS and LifeMOD*, Proc. IMechE
Part P 224(1) (2010) 75-83, which drives an articulated multibody rower
from joint coordinates.

Why forward kinematics rather than inverse
------------------------------------------
Driving the *seat position* and solving inverse kinematics for the knee
introduces a ``sqrt`` that goes singular at full leg extension -- exactly
the configuration a rower passes through at every finish, where segment
accelerations would blow up.  Driving joint angles is unconditionally well
posed: pure composition of sines and cosines, no branch anywhere in the
workspace.  The one inverse-kinematics solve that does occur, for the arm
posture, is done **once at construction** on four keyframes, never inside
a derivative evaluation.

Exact derivatives
-----------------
The whole chain is evaluated in :class:`~coxswain.core.taylor.Jet2`
arithmetic, so velocities and accelerations are differentiated
automatically rather than by hand.  Combined with the smooth
:class:`~coxswain.crew.stroke.FourierProfile` drivers, segment
accelerations are continuous everywhere -- no impulsive force at the
catch.

Frame
-----
Positions are in the **hull frame**, measured from the hull centre of mass
``G_h``.  The chain lies in the ``x``-``z`` plane; port/starboard limbs are
displaced in ``y`` by a fixed half-span.  Link angles are measured from the
``+x`` (bow) axis, positive towards ``+z`` (up): ``0`` points at the bow,
``90 deg`` straight up, ``180 deg`` at the stern.  The rower faces the
stern, so the drive sweeps the hands from about ``180 deg`` towards the
bow, and the seat travels *towards the bow* as the legs extend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, NamedTuple, Sequence, Tuple

import numpy as np

from ..core.taylor import Jet2, constant
from .anthropometry import CENTRELINE, PORT, STARBOARD, RowerAnthropometry
from .stroke import FourierProfile, FourierTrack, StrokeTiming
from .stroke_data import StrokeKinematicsDataset, default_dataset

__all__ = [
    "RowerStation",
    "JointAngles",
    "JointDrivenRower",
    "SEGMENT_ORDER",
    "SegmentSequencing",
    "SYNCHRONOUS",
    "THIGH_MODES",
    "SEGMENT_COM_MODES",
    "DEFAULT_ARM_POSTURE",
    "KEYFRAME_HARMONICS",
    "ARM_TRACK_HARMONICS",
    "MAX_SHOULDER_PROTRACTION",
    "MAX_TRUNK_ROTATION",
]

#: Order in which segment quantities are returned.  Matches
#: :attr:`RowerAnthropometry.segments`.
SEGMENT_ORDER = (
    "head", "upper_trunk", "mid_trunk", "lower_trunk",
    "upper_arm_port", "upper_arm_starboard",
    "forearm_hand_port", "forearm_hand_starboard",
    "thigh_port", "thigh_starboard",
    "shank_foot_port", "shank_foot_starboard",
)

class SegmentSequencing(NamedTuple):
    """Relative timing of the joint drivers, in fractions of a stroke.

    Caplan & Gardner Table II reports every joint at the **same** four
    instants -- catch, mid-drive, finish, mid-recovery -- so the relative
    timing between joints is simply not in the source data.  Fitting three
    harmonics through four common phases then collapses every joint onto
    a near-common phase, and §29 measured the result: 0.3% of sequencing
    cancellation where real rowing needs about 22%, inflating crew
    centre-of-mass travel by 28% and the hull speed fluctuation with it.

    These amplitudes restore what the keyframes cannot carry.  Positive
    *leads*: the joint reaches its mid-drive posture earlier.

    They are **within-phase warps, not phase shifts.**  A plain shift was
    tried first and is wrong: it moves the catch along with everything
    else, so the seat is already retreating when the blade goes in, and
    the arms -- pinned to the handle by the oar -- cannot reach.  That
    failure appears at stroke phase 0.08-0.12, just after the catch, and
    it binds at +-0.08 having closed less than a fifth of the §29 gap.

    A warp instead holds the catch, the finish and the mid-recovery
    instants fixed and redistributes the motion *between* them.  The
    keyframe postures are therefore untouched, which matters because
    crew centre-of-mass **travel is geometric** -- fixed by the catch and
    finish postures, not by timing.  What sequencing changes is the
    velocity *shape*, and the hull surge follows the velocity.

    The ordering -- legs, then trunk, then arms -- is the uncontroversial
    part of rowing technique and is asserted by :meth:`validate`; the
    magnitude is calibrated in §30 against the measured intracycle
    velocity variation.
    """

    shank: float = 0.0
    thigh: float = 0.0
    trunk: float = 0.0

    #: Monotonicity bound.  ``dw/du = 1 + a pi cos(...)`` must stay
    #: positive or the warp runs time backwards inside the drive.
    LIMIT = 1.0 / np.pi

    def validate(self) -> "SegmentSequencing":
        """Legs must not lag the trunk, and the warp must stay monotone."""
        for name, value in zip(self._fields, self):
            if abs(float(value)) >= self.LIMIT:
                raise ValueError(
                    f"sequencing warp {name}={value} exceeds {self.LIMIT:.3f}; "
                    "the phase map would stop being monotone")
        if self.shank < self.trunk:
            raise ValueError(
                f"legs must lead the trunk: shank={self.shank} lags "
                f"trunk={self.trunk}")
        return self


#: Measured sequencing is absent from the four-keyframe datasets, so the
#: default is the synchronous behaviour those datasets imply.  §30
#: calibrates the value that reproduces the measured hull fluctuation.
SYNCHRONOUS = SegmentSequencing()

#: Harmonics retained when smoothing a four-keyframe dataset.  Deliberately
#: low: with four measured instants per stroke, more harmonics would fit
#: spline artefacts rather than rower motion, and segment accelerations
#: feed straight into the hull forces.
KEYFRAME_HARMONICS = 3

#: Harmonics kept when fitting the hand and elbow position tracks.  Higher
#: than the joint-angle drivers because the handle path is a hard
#: constraint rather than an interpolation of four keyframes, and losing
#: its shape would let the hands drift off the oar.
ARM_TRACK_HARMONICS = 10

#: Shoulder-to-handle distance, as a fraction of arm length, at which the
#: elbow solve stops trying to bend the arm.
#:
#: An extension of 1.0 is simply a straight arm, which is what a rower
#: actually has through the middle of the drive -- it is not an error.  The
#: clamp exists only so the elbow has a defined position rather than
#: sitting exactly on the straight-arm singularity; the *reachability*
#: check is separate, and compares against the arm length itself.
MAX_ARM_EXTENSION = 0.9995

#: Largest trunk rotation about the vertical, in radians.
#:
#: A sweep rower turns their shoulders towards the rigger so the hands can
#: follow the handle as it sweeps across the body; a sculler barely rotates
#: at all.  Reported ranges for sweep trunk rotation are 25-40 deg, so 40
#: is taken as the anatomical limit.  Purely planar shoulders leave a sweep
#: rower's outside shoulder 0.82 m from a 0.70 m arm, i.e. unable to hold
#: their own oar.
MAX_TRUNK_ROTATION = np.radians(40.0)

#: Arm extension, as a fraction of arm length, that the trunk rotation
#: solve aims to stay under.  Below the hard :data:`MAX_ARM_EXTENSION` so
#: the elbow solve keeps a usable margin from the straight-arm singularity.
COMFORTABLE_ARM_EXTENSION = 0.95

#: How far the shoulder joint can travel forward of its skeletal position,
#: in metres, by protracting the scapula.
#:
#: Mid-drive a rower's arms are genuinely straight, so the required reach
#: sits within a percent of full arm length; at the catch they reach
#: further still by rolling the shoulder girdle forward.  Scapular
#: protraction gives 4-6 cm of that reach and is what lets a sculler hold
#: both handles through the middle of the drive.  Without it the model
#: declares a perfectly ordinary rig unreachable.
MAX_SHOULDER_PROTRACTION = 0.06

#: Height of the shoulder joint centre below the cervicale, as a fraction
#: of the hip-to-cervicale trunk length.
#:
#: de Leva's trunk segment ends at the cervicale; the shoulder joint centre
#: is the landmark his *upper arm* segment starts from, and it lies below
#: and lateral to it.  For a 1.88 m athlete the drop is 5-6 cm on a 0.65 m
#: trunk.  It matters because the trunk rotates about the hip, so the
#: shoulder's fore-aft excursion scales with this length -- and the trunk
#: carries 43% of body mass.
SHOULDER_DROP_FRACTION = 0.085

#: How the thigh link angle is obtained.
#:
#: ``"level_seat"``
#:     Derive it from the shank angle by holding the hip height above the
#:     ankle constant.  The seat physically cannot leave its rail, so this
#:     is exact for the seat itself.  Default.
#: ``"measured"``
#:     Take it from the dataset's measured knee angle.  Faithful to the
#:     source, but the implied hip-joint height then varies by about 7 cm
#:     over the stroke -- more than the pelvis really moves, and most
#:     likely an artefact of averaging angles across subjects at fixed time
#:     points.  Selectable because it is what the data literally say.
THIGH_MODES = ("level_seat", "measured")

#: Where the leg masses sit along their links.
#:
#: ``"legacy"``
#:     What ships, and frozen with it.  Measures both leg fractions from
#:     the *distal* joint: the thigh CM lands 40.95% of the way up from the
#:     knee (de Leva puts it 40.95% down from the hip), and the lumped
#:     shank+foot fraction -- a fraction of the shank+foot length -- is
#:     applied to the shank link from the ankle.  Understates crew
#:     centre-of-mass travel; see SOURCES sec. 157.
#: ``"de_leva"``
#:     Thigh CM measured from the hip, as de Leva tabulates it.  The shank
#:     CM measured from the knee, and the foot's mass held at the ankle:
#:     the foot is strapped to the stretcher and does not travel relative
#:     to the hull, so the pair's CM moves as the shank's CM scaled by the
#:     shank's share of the pair's mass.  Selected by the ``research`` and
#:     ``learned`` physics profiles only.
SEGMENT_COM_MODES = ("legacy", "de_leva")

#: Hand position relative to the shoulder joint, as
#: ``(drive_fraction, extension, elevation_deg)`` at each arm keyframe.
#:
#: ``drive_fraction`` locates the keyframe: values in ``[0, 1]`` are that
#: fraction of the way through the drive, and values above 1 continue into
#: the recovery on the same scale (so ``1.0`` is the finish).
#: ``extension`` is the shoulder-to-hand distance as a **fraction of total
#: arm length**, so it is stature-independent and can never demand a reach
#: the arm does not have.  ``elevation_deg`` is the direction of the hand
#: from the shoulder, from the bow axis towards ``+z``; values near
#: 180 deg point at the stern, which is where a rower's hands are.
#:
#: Caplan & Gardner measured only the legs and trunk, so the arms are the
#: one part of the chain not driven directly by published angles.  These
#: postures encode the standard sequencing of the stroke -- legs, then
#: back, then arms -- so the arms stay nearly straight through the first
#: half of the drive and the draw is concentrated in the last third.  A
#: uniform draw across the whole drive, which is what four evenly spaced
#: keyframes would give, understates the peak hand speed by about half.
#: The postures are converted to link angles by a one-off inverse
#: kinematics solve at construction time, never inside a derivative
#: evaluation.
DEFAULT_ARM_POSTURE: Sequence[Tuple[float, float, float]] = (
    (0.00, 0.97, 184.0),   # catch: arms straight, reaching for the stern
    (0.50, 0.96, 182.0),   # mid-drive: still straight, legs doing the work
    (0.80, 0.78, 179.0),   # late drive: arms break, draw begins
    (1.00, 0.46, 176.0),   # finish: handle in to the lower ribs
    (1.55, 0.86, 182.0),   # mid-recovery: hands away again
)


@dataclass(frozen=True)
class RowerStation:
    """Where one rower is anchored in the hull frame.

    ``x_ankle`` places the footboard longitudinally; the whole chain grows
    from there.  Half-spans are lateral (``y``) offsets applied to the
    paired limbs.  ``seat_height`` is the height of the hip joint above the
    ankle joint; when ``None`` it is calibrated from the driving dataset's
    catch and finish keyframes, where the measured shank and knee angles
    independently agree on it to about a millimetre.
    """

    x_ankle: float
    z_ankle: float = -0.05
    seat_height: float = None
    foot_half_span: float = 0.16
    hip_half_span: float = 0.10
    shoulder_half_span: float = 0.20


@dataclass
class JointAngles:
    """Fourier-smoothed joint-angle drivers for one rower.

    ``shank`` and ``trunk`` come from measured data.  ``thigh`` is present
    only in ``"measured"`` mode; otherwise it is derived at evaluation time
    from the level-seat constraint.  The two arm profiles come from the
    keyframe inverse-kinematics solve.
    """

    shank: FourierProfile
    trunk: FourierProfile
    upper_arm: FourierProfile = None
    forearm: FourierProfile = None
    thigh: FourierProfile = None

    @classmethod
    def from_dataset(cls, dataset: StrokeKinematicsDataset,
                     timing: StrokeTiming,
                     n_harmonics: int = KEYFRAME_HARMONICS,
                     phase_offset: float = 0.0,
                     include_thigh: bool = False,
                     recovery_arrival: float = 1.0,
                     phase_warp=None,
                     sequencing: "SegmentSequencing" = None,
                     flatness: float = None,
                     body=None) -> "JointAngles":
        """Build the leg and trunk drivers from a measured dataset.

        ``phase_offset`` shifts this rower's stroke in normalised phase.  It
        is zero for a perfectly synchronised crew; a small non-zero value
        models imperfect timing.  ``body``
        (:class:`~coxswain.crew.body_options.BodyOptions`) may put a joint
        on a sourced segment clock (:func:`_retime_to_course`).
        """
        phases = dataset.keyframe_phases(timing.drive_fraction)
        order = (SYNCHRONOUS if sequencing is None
                 else sequencing.validate())

        def build(values_deg, lead=0.0, joint=None):
            profile = FourierProfile.from_keyframes(
                phases, np.radians(np.asarray(values_deg, dtype=float)),
                timing, n_harmonics,
                recovery_arrival=recovery_arrival,
                phase_warp=phase_warp,
                flatness=flatness,
            )
            # ``phase_offset`` is this rower's timing against the crew --
            # a genuine shift of the whole stroke.  ``lead`` is one
            # joint's timing against the rest of the body, which is a
            # redistribution *inside* the stroke and must not move the
            # catch.  Different quantities, different operations.
            profile = _warp_within_phase(profile, timing.drive_fraction,
                                         lead)
            clock = None if body is None else body.clock_for(joint)
            if clock is not None:
                profile = _retime_to_course(profile, timing.drive_fraction,
                                            clock)
            return _shift_phase(profile, phase_offset)

        built = {"shank": build(dataset.shank, order.shank, "shank"),
                 "trunk": build(dataset.trunk_link, order.trunk, "trunk")}
        if include_thigh:
            built["thigh"] = build(dataset.thigh, order.thigh, "thigh")
        return cls(**built)


def _warp_within_phase(profile: FourierProfile, drive_fraction: float,
                       amplitude: float, n_harmonics: int = 12
                       ) -> FourierProfile:
    """Redistribute a joint's motion inside the drive and the recovery.

    The map is identity at the catch (``u = 0``), the finish
    (``u = drive_fraction``) and the next catch, and bulges in between:

    ``w(u) = u + a f sin(pi u / f)``   on the drive, and the mirror of it
    on the recovery.  Positive ``a`` samples the original profile *later*,
    so the joint reaches its mid-drive posture earlier -- it leads.

    The warped signal is no longer three-harmonic, so it is re-fitted at
    ``n_harmonics``.  That is a representation change, not a smoothing
    choice: the warp of a smooth signal is smooth, and the extra harmonics
    describe the redistribution rather than fitting noise.
    """
    if amplitude == 0.0:
        return profile

    f = float(drive_fraction)
    n = 4096
    u = np.arange(n) / n
    drive = u < f
    w = np.empty_like(u)
    w[drive] = u[drive] + amplitude * f * np.sin(np.pi * u[drive] / f)
    rest = ~drive
    span = 1.0 - f
    w[rest] = u[rest] + amplitude * span * np.sin(
        np.pi * (u[rest] - f) / span)

    sampled = profile(w * profile.period).value
    spectrum = np.fft.rfft(sampled) / n
    cos_c = np.zeros(n_harmonics + 1)
    sin_c = np.zeros(n_harmonics + 1)
    cos_c[0] = spectrum[0].real
    keep = min(n_harmonics, len(spectrum) - 1)
    cos_c[1:keep + 1] = 2.0 * spectrum[1:keep + 1].real
    sin_c[1:keep + 1] = -2.0 * spectrum[1:keep + 1].imag
    return FourierProfile(cos_c, sin_c, profile.period)


def _retime_to_course(profile: FourierProfile, drive_fraction: float, clock,
                      n_harmonics: int = 24, n: int = 4096) -> FourierProfile:
    """Redistribute a joint's motion in time so its normalised course follows a sourced clock.

    ``clock`` (:class:`coxswain.crew.body_options.SegmentClock`) gives the course on the split clock (0 the catch,
    0.5 the finish, 1 the next catch). The joint keeps its keyframe range: only *when* it moves changes. Each instant
    is mapped, by value, to the instant on the same branch (rising or falling) of the original profile where the
    original reaches the course's value, the original's branches made monotone by their running envelopes, as the
    own-body warp does (``research/biorow/measured_body.warp``). The time map is smoothed (its periodic part
    truncated at ``n_harmonics``) and the joint resampled and refitted at ``n_harmonics``: a representation change,
    as for :func:`_warp_within_phase`. A clock with ``taper`` has those harmonics weighted by Lanczos' sigma factors,
    so a corner in the sourced course does not ring through the stroke (SOURCES §287).
    """
    f = float(drive_fraction)
    u = np.arange(n) / n
    p = np.asarray(profile(u * profile.period).value, dtype=float)
    c = (p - p.min()) / np.ptp(p)
    if c[int(round(f * n)) % n] < c[0]:            # orient: 1 toward the finish
        c = 1.0 - c
    g = np.where(u < f, 0.5 * u / f, 0.5 + 0.5 * (u - f) / (1.0 - f))
    target = np.asarray(clock.target(g), dtype=float)
    phases = getattr(clock, "phases", "both")
    if phases != "both":                            # the other half keeps its own course
        keep = (u < f) if phases == "recovery" else (u >= f)
        target = np.where(keep, c, target)

    def branches(course):
        """Indices rolled to start at the minimum; the maximum's position in that roll."""
        k0 = int(np.argmin(course))
        rolled = np.roll(course, -k0)
        return k0, rolled, int(np.argmax(rolled))
    k0m, cm, j1m = branches(c)
    tm = (k0m + np.arange(n + 1)) / n                     # model time, unwrapped, closing the cycle
    cm = np.append(cm, cm[0])
    rise_c = np.maximum.accumulate(cm[: j1m + 1]) + np.arange(j1m + 1) * 1e-12
    fall_c = np.minimum.accumulate(cm[j1m:]) - np.arange(n + 1 - j1m) * 1e-12
    k0t, ct, j1t = branches(target)
    w = np.empty(n)
    w[: j1t + 1] = np.interp(ct[: j1t + 1], rise_c, tm[: j1m + 1])
    w[j1t:] = np.interp(ct[j1t:], fall_c[::-1], tm[j1m:][::-1])
    w = np.maximum.accumulate(w)
    ut = (k0t + np.arange(n)) / n                         # the target's instants, in the same roll
    order = np.argsort(ut % 1.0)
    shift = (w - ut)[order]                               # periodic: the map minus identity
    spec = np.fft.rfft(shift)
    spec[n_harmonics + 1:] = 0.0
    shift = np.fft.irfft(spec, n)
    sampled = np.asarray(profile((u + shift) * profile.period).value, dtype=float)
    spectrum = np.fft.rfft(sampled) / n
    cos_c = np.zeros(n_harmonics + 1)
    sin_c = np.zeros(n_harmonics + 1)
    cos_c[0] = spectrum[0].real
    cos_c[1:] = 2.0 * spectrum[1:n_harmonics + 1].real
    sin_c[1:] = -2.0 * spectrum[1:n_harmonics + 1].imag
    if getattr(clock, "taper", False):              # Lanczos' sigma factors: no ringing from the course's corners
        sigma = np.sinc(np.arange(n_harmonics + 1) / (n_harmonics + 1.0))
        cos_c, sin_c = cos_c * sigma, sin_c * sigma
    return FourierProfile(cos_c, sin_c, profile.period)


def _seat_clock_as_angle(rower, clock, n: int = 4096):
    """``rower.body`` with its seat-position shank clock replaced by the shank angle's course that gives it.

    Under the level seat the hip's fore-and-aft position is a function of the shank angle alone, so the two
    normalised courses are related by one monotone map, read off a bare probe of this rower (same anthropometry,
    timing, dataset and seat height; no body options, no hand targets): pairs of (angle course, seat course)
    over the cycle, sorted by angle and made monotone. The target seat course is carried through its inverse."""
    import dataclasses
    probe = JointDrivenRower(rower.anthropometry,
                             RowerStation(x_ankle=0.0, seat_height=rower.station.seat_height),
                             rower.timing, dataset=rower.dataset,
                             thigh_mode=rower.thigh_mode)
    P = float(rower.timing.period)
    u = np.arange(n) / n
    theta = np.asarray(probe.joint_angles.shank(u * P).value, dtype=float)
    hip = np.asarray(probe._chain(u * P)["hip"][0].value, dtype=float)
    f = float(rower.timing.drive_fraction)
    k_fin = int(round(f * n)) % n
    xn = (hip - hip.min()) / np.ptp(hip)
    if xn[k_fin] < xn[0]:
        xn = 1.0 - xn
    tn = (theta - theta.min()) / np.ptp(theta)
    if np.corrcoef(tn, xn)[0, 1] < 0:
        tn = 1.0 - tn
    order = np.argsort(tn)
    t_sorted = tn[order]
    x_sorted = np.maximum.accumulate(xn[order]) + np.arange(n) * 1e-12
    angle_course = np.interp(np.asarray(clock.course, float), x_sorted, t_sorted)
    angle_course = (angle_course - angle_course.min()) / np.ptp(angle_course)
    angle_clock = dataclasses.replace(clock, course=tuple(angle_course), channel="angle",
                                      source=clock.source + " (as shank angle)")
    clocks = tuple(angle_clock if c is clock else c for c in rower.body.clocks)
    return dataclasses.replace(rower.body, clocks=clocks)


_TRAVEL_CACHE = {}


def segment_travels(rower, n: int = 600):
    """``(legs, trunk)`` m: the hip's fore-and-aft travel, and the shoulder's relative to the hip."""
    t = np.linspace(0.0, float(rower.timing.period), n, endpoint=False)
    chain = rower._chain(t)
    hip = np.asarray(chain["hip"][0].value, dtype=float)
    shoulder = np.asarray(chain["shoulder"][0].value, dtype=float)
    return float(np.ptp(hip)), float(np.ptp(shoulder - hip))


def _fit_travel(anthropometry, timing, dataset, travel):
    """``dataset`` with its shank and trunk excursions scaled about their means until a rower of this stature
    travels ``travel.targets(stature)`` (legs, then trunk: each travel belongs to its own joint).  Probed on bare
    rowers (no body options, no hand targets); cached per athlete, timing, dataset and travel."""
    from .stroke_data import scale_leg_amplitude, scale_trunk_amplitude
    key = (anthropometry.mass, anthropometry.stature, anthropometry.sex,
           float(timing.period), round(float(timing.drive_fraction), 12),
           dataset.name, travel.signature())
    cached = _TRAVEL_CACHE.get(key)
    if cached is not None:
        return cached
    target_legs, target_trunk = travel.targets(anthropometry.stature)
    station = RowerStation(x_ankle=0.0)

    def solve(make, which, target):
        lo, hi = 0.3, 1.6
        for _ in range(30):
            factor = 0.5 * (lo + hi)
            try:
                probe = JointDrivenRower(anthropometry, station, timing,
                                         dataset=make(factor))
                too_far = segment_travels(probe)[which] > target
            except ValueError:
                # a range the linkage cannot reach (e.g. the level seat)
                # is beyond any reachable travel: search below it
                too_far = True
            if too_far:
                hi = factor
            else:
                lo = factor
        factor = 0.5 * (lo + hi)
        if not 0.31 < factor < 1.59:
            raise ValueError("the keyframes cannot be scaled to travel %.3f m" % target)
        return factor
    f_legs = solve(lambda f: scale_leg_amplitude(dataset, f), 0, target_legs)
    legs = scale_leg_amplitude(dataset, f_legs)
    f_trunk = solve(lambda f: scale_trunk_amplitude(legs, f), 1, target_trunk)
    fitted = scale_trunk_amplitude(legs, f_trunk)
    _TRAVEL_CACHE[key] = fitted
    return fitted


def _shift_phase(profile: FourierProfile, phase_offset: float) -> FourierProfile:
    """Rotate a Fourier profile by a fraction of a period."""
    if phase_offset == 0.0:
        return profile
    cos_c = np.array(profile.cos_coefficients, dtype=float)
    sin_c = np.array(profile.sin_coefficients, dtype=float)
    shifted_cos = np.zeros_like(cos_c)
    shifted_sin = np.zeros_like(sin_c)
    shifted_cos[0] = cos_c[0]
    for k in range(1, len(cos_c)):
        delta = 2.0 * np.pi * k * phase_offset
        c, s = np.cos(delta), np.sin(delta)
        shifted_cos[k] = cos_c[k] * c - sin_c[k] * s
        shifted_sin[k] = sin_c[k] * c + cos_c[k] * s
    return FourierProfile(shifted_cos, shifted_sin, profile.period)


class JointDrivenRower:
    """One rower, as an actuated planar linkage anchored at the footboard.

    The chain runs::

        ankle (fixed) -> knee -> hip/seat -> shoulder -> elbow -> hand

    with the trunk a single rigid link from hip to shoulder, along which
    the three de Leva trunk masses are distributed.
    """

    def __init__(self, anthropometry: RowerAnthropometry,
                 station: RowerStation, timing: StrokeTiming,
                 dataset: StrokeKinematicsDataset = None,
                 thigh_mode: str = "level_seat",
                 arm_posture=None,
                 hand_targets: Dict[int, object] = None,
                 phase_offset: float = 0.0,
                 n_harmonics: int = KEYFRAME_HARMONICS,
                 recovery_arrival: float = 1.0,
                 phase_warp=None,
                 sequencing: SegmentSequencing = None,
                 flatness: float = None,
                 segment_com: str = "legacy",
                 body=None):
        if thigh_mode not in THIGH_MODES:
            raise ValueError(
                f"thigh_mode must be one of {THIGH_MODES}, got {thigh_mode!r}"
            )

        from .body_options import DEFAULT_BODY
        #: every constructor argument as given, so :meth:`with_body` can
        #: rebuild this rower with new body options and nothing else changed
        self._init_args = dict(
            anthropometry=anthropometry, station=station, timing=timing,
            dataset=dataset, thigh_mode=thigh_mode, arm_posture=arm_posture,
            hand_targets=hand_targets, phase_offset=phase_offset,
            n_harmonics=n_harmonics, recovery_arrival=recovery_arrival,
            phase_warp=phase_warp, sequencing=sequencing, flatness=flatness,
            segment_com=segment_com, body=body)
        self.anthropometry = anthropometry
        self.timing = timing
        self.segment_com = segment_com
        #: Research options for the body's motion (segment clocks, reach
        #: allowance); the default changes nothing.  See
        #: :mod:`coxswain.crew.body_options`.
        self.body = DEFAULT_BODY if body is None else body
        #: Retiming of the recovery traverse; see
        #: :func:`coxswain.crew.stroke.recovery_warp`.  Applied to every
        #: joint driver -- legs, trunk and arms share one clock.
        self.recovery_arrival = float(recovery_arrival)
        #: Full-cycle warp table shared with the oar sweep; see
        #: :func:`coxswain.crew.stroke.uniform_traverse_warp`.
        self.phase_warp = phase_warp
        self.dataset = default_dataset() if dataset is None else dataset
        if self.body.travel is not None:
            # a population's segment travel: the keyframes' excursions scaled
            # before anything (seat height, clocks, arms) is built from them
            self.dataset = _fit_travel(anthropometry, timing, self.dataset,
                                       self.body.travel)
        self.thigh_mode = thigh_mode
        self.phase_offset = float(phase_offset)
        #: Relative timing of legs, trunk and arms within the stroke.
        #: See :class:`SegmentSequencing` and §29-30 of ``docs/SOURCES.md``.
        self.sequencing = (SYNCHRONOUS if sequencing is None
                           else sequencing.validate())
        #: Blend of the traverse towards constant rate; see
        #: :meth:`FourierProfile.from_keyframes` and SOURCES sec. 35.
        self.flatness = flatness
        self.n_harmonics = int(n_harmonics)

        self._segments = {s.name: s for s in anthropometry.segments}
        self._masses = np.array(
            [self._segments[name].mass for name in SEGMENT_ORDER]
        )

        # Link lengths straight from the anthropometry table.
        self.shank_length = anthropometry.length("shank")
        self.thigh_length = anthropometry.length("thigh")
        # de Leva's trunk runs hip (MIDH) to *cervicale*, but the link the
        # arms hang from ends at the shoulder joint centre, which sits
        # below and lateral to the cervicale.  Using the full trunk length
        # as the hip-to-shoulder arm overstates the shoulder's excursion by
        # about 8%, and the trunk is 43% of body mass, so it feeds straight
        # into the crew centre-of-mass travel that sets the hull's speed
        # fluctuation.
        self.trunk_stack_length = (anthropometry.length("lower_trunk")
                                   + anthropometry.length("mid_trunk")
                                   + anthropometry.length("upper_trunk"))
        self.trunk_length = (self.trunk_stack_length
                             * (1.0 - SHOULDER_DROP_FRACTION))
        self.upper_arm_length = anthropometry.length("upper_arm")
        self.forearm_length = (anthropometry.length("forearm")
                               + anthropometry.length("hand"))

        if station.seat_height is None:
            station = RowerStation(
                x_ankle=station.x_ankle, z_ankle=station.z_ankle,
                seat_height=self._calibrate_seat_height(),
                foot_half_span=station.foot_half_span,
                hip_half_span=station.hip_half_span,
                shoulder_half_span=station.shoulder_half_span,
            )
        self.station = station

        # a clock given on the seat's position is turned into the shank
        # angle's course through this rower's own linkage first
        angle_body = self.body
        shank_clock = self.body.clock_for("shank")
        if shank_clock is not None and shank_clock.channel == "seat":
            angle_body = _seat_clock_as_angle(self, shank_clock)
        self.joint_angles = JointAngles.from_dataset(
            self.dataset, timing, n_harmonics=n_harmonics,
            phase_offset=phase_offset,
            include_thigh=(thigh_mode == "measured"),
            recovery_arrival=self.recovery_arrival,
            phase_warp=self.phase_warp,
            sequencing=self.sequencing,
            flatness=self.flatness,
            body=angle_body,
        )

        self.hand_targets = hand_targets
        self._reference_side = (None if hand_targets is None
                                else sorted(hand_targets)[0])
        self._hand_tracks = {}
        self._elbow_tracks = {}
        self._arm_reach_margin = {}
        if hand_targets is None:
            arm_posture = (DEFAULT_ARM_POSTURE if arm_posture is None
                           else arm_posture)
            self._attach_arm_drivers(arm_posture, n_harmonics, phase_offset)
        else:
            self._attach_constrained_arms(hand_targets, phase_offset)
        self._validate_leg_reach()

    def with_body(self, body) -> "JointDrivenRower":
        """This rower rebuilt with ``body`` (BodyOptions); every other argument as first given, and the current
        ``segment_com`` (a physics profile may have switched it in place)."""
        args = dict(self._init_args, body=body, segment_com=self.segment_com)
        return JointDrivenRower(**args)

    # -- calibration ------------------------------------------------------
    def _calibrate_seat_height(self) -> float:
        """Hip height above the ankle, from the dataset's catch and finish.

        Those two keyframes are the ones where the measured shank and knee
        angles agree on a single hip height (to about 1 mm for the default
        dataset), because the legs are at the extremes of their range and
        the seat is momentarily still.
        """
        heights = self.dataset.hip_height(self.shank_length,
                                          self.thigh_length)
        return float(np.mean([heights[0], heights[2]]))

    def _attach_arm_drivers(self, arm_posture, n_harmonics, phase_offset):
        """Solve arm inverse kinematics at the keyframes, then smooth."""
        arm_length = self.upper_arm_length + self.forearm_length
        drive = self.timing.drive_fraction

        phases, upper, fore = [], [], []
        for drive_fraction, extension, elevation in arm_posture:
            phases.append(drive_fraction * drive)
            reach = extension * arm_length
            bearing = np.radians(elevation)
            label = f"drive fraction {drive_fraction:.2f}"
            upper_angle, fore_angle = self._solve_arm_angles(
                reach * np.cos(bearing), reach * np.sin(bearing), label
            )
            upper.append(upper_angle)
            fore.append(fore_angle)

        phases = np.asarray(phases)
        if np.any(phases >= 1.0):
            raise ValueError(
                "arm keyframe phases must stay within one stroke; got "
                f"{phases.max():.3f} of a period"
            )

        # One more harmonic than the leg/trunk drivers: the arm draw is
        # deliberately concentrated in the last third of the drive, and
        # three harmonics cannot resolve that without rounding it away.
        arm_harmonics = n_harmonics + 1

        def build(values_deg):
            # Unwrap before fitting.  Link angles come out of atan2 on the
            # principal branch, so a sequence that physically sweeps through
            # +-180 deg would otherwise be interpolated the long way round,
            # producing a spurious full rotation and enormous accelerations.
            radians = np.unwrap(np.radians(values_deg))
            profile = FourierProfile.from_keyframes(
                phases, radians, self.timing, arm_harmonics,
                recovery_arrival=self.recovery_arrival,
                phase_warp=self.phase_warp,
            )
            return _shift_phase(profile, phase_offset)

        self.joint_angles.upper_arm = build(upper)
        self.joint_angles.forearm = build(fore)

    def _solve_arm_angles(self, dx: float, dz: float, label: str):
        """Two-link IK for the arm, in degrees, elbow trailing downwards.

        Solved once per keyframe at construction, so the singularity at
        full extension is a construction-time error with a clear message
        rather than a ``nan`` inside an integration step.
        """
        reach = np.hypot(dx, dz)
        upper, fore = self.upper_arm_length, self.forearm_length
        if reach > 0.999 * (upper + fore):
            raise ValueError(
                f"arm posture {label!r} demands a reach of {reach:.3f} m but "
                f"the arm is only {upper + fore:.3f} m long"
            )
        if reach < abs(upper - fore) * 1.001:
            raise ValueError(
                f"arm posture {label!r} folds the arm past its inner limit"
            )

        base = np.arctan2(dz, dx)
        # law of cosines for the shoulder-side interior angle
        cos_offset = np.clip(
            (reach ** 2 + upper ** 2 - fore ** 2) / (2.0 * reach * upper),
            -1.0, 1.0,
        )
        offset = np.arccos(cos_offset)

        # Two solutions exist; take the one with the elbow trailing DOWN and
        # behind the shoulder-hand line, which is what a rower does at the
        # finish.  The hands are sternward (base near pi), so rotating
        # *further* positive swings the elbow below the shoulder.
        upper_angle = base + offset
        elbow_x = upper * np.cos(upper_angle)
        elbow_z = upper * np.sin(upper_angle)
        fore_angle = np.arctan2(dz - elbow_z, dx - elbow_x)
        return np.degrees(upper_angle), np.degrees(fore_angle)

    # -- arms constrained to the oar handle -------------------------------
    def shoulder_position(self, t, side: int = CENTRELINE,
                          rotation=0.0) -> np.ndarray:
        """Shoulder joint in the hull frame, from the legs and trunk only.

        Independent of the arms, so it can drive the arm inverse kinematics
        without circularity.
        """
        axis_x, axis_z = self.trunk_axis_point(t)
        shoulder_x, shoulder_z = axis_x, axis_z
        return self._shoulder_from_axis(shoulder_x.value, shoulder_z.value,
                                        side, rotation)

    def _shoulder_from_axis(self, axis_x, axis_z, side, rotation):
        """Place one shoulder given the trunk axis point and a trunk rotation.

        ``rotation`` turns the shoulder line about the vertical through the
        trunk axis; positive carries the port shoulder towards the bow.  At
        zero rotation this reduces to the planar model, a shoulder squarely
        abeam of the trunk axis.
        """
        offset = side * self.station.shoulder_half_span
        axis_x, axis_z, rotation = np.broadcast_arrays(
            np.asarray(axis_x, dtype=float),
            np.asarray(axis_z, dtype=float),
            np.asarray(rotation, dtype=float),
        )
        return np.stack([
            axis_x + offset * np.sin(rotation),
            offset * np.cos(rotation) * np.ones_like(axis_x),
            axis_z,
        ], axis=-1)

    def trunk_axis_point(self, t):
        """The shoulder-height point on the trunk centreline, as ``(x, z)``.

        Independent of both the arms and the trunk rotation.
        """
        t = np.asarray(t, dtype=float)
        zero = np.zeros_like(t)
        angles = self.joint_angles

        ankle_x = constant(self.station.x_ankle + zero)
        ankle_z = constant(self.station.z_ankle + zero)
        shank = angles.shank(t)
        knee_x = ankle_x + self.shank_length * shank.cos()
        knee_z = ankle_z + self.shank_length * shank.sin()
        thigh_sin, thigh_cos = self.thigh_sincos(t)
        hip_x = knee_x + self.thigh_length * thigh_cos
        hip_z = knee_z + self.thigh_length * thigh_sin
        trunk = angles.trunk(t)
        return (hip_x + self.trunk_length * trunk.cos(),
                hip_z + self.trunk_length * trunk.sin())

    def _attach_constrained_arms(self, hand_targets, phase_offset,
                                 n_samples: int = 256):
        """Put the hands ON the oar handle, and solve the body to suit.

        A rower holds the oar; the handle position is fixed by the rig and
        the oar's sweep angle, so the hands are not free to be prescribed.
        Driving them from an invented posture instead left them up to
        0.46 m off the handle for a sweep eight -- the crew were rowing
        thin air.

        Two things are solved for, once, at construction:

        1. the **trunk rotation** about the vertical at each instant, the
           smallest that brings both shoulders within arm's reach of the
           handle.  A sweep rower must turn towards the rigger to follow
           the handle across the body; without this degree of freedom the
           outside shoulder ends up 0.82 m from a 0.70 m arm.
        2. the **elbow** position, by a two-link solve from the rotated
           shoulder to the handle.

        Hands and elbows are then Fourier-fitted as *position* tracks, so
        the hands-on-handle constraint holds by construction and the
        velocities and accelerations stay exact.
        """
        period = self.timing.period
        times = np.arange(n_samples) / n_samples * period
        axis_x, axis_z = self.trunk_axis_point(times)
        axis_x, axis_z = axis_x.value, axis_z.value

        sides = sorted(hand_targets)
        handles = {side: np.asarray([np.asarray(hand_targets[side](t),
                                                dtype=float)
                                     for t in times])
                   for side in sides}

        self.trunk_rotation = self._solve_trunk_rotation(
            axis_x, axis_z, handles, sides)

        shift = int(round(phase_offset * n_samples)) if phase_offset else 0
        self._hand_tracks = {}
        self._elbow_tracks = {}
        self._arm_reach_margin = {}

        for side in sides:
            shoulders = self._shoulder_from_axis(axis_x, axis_z, side,
                                                 self.trunk_rotation)
            elbows, margin = self._solve_elbows(shoulders, handles[side], side)
            order = np.roll(np.arange(n_samples), shift)
            self._hand_tracks[side] = FourierTrack.fit_samples(
                handles[side][order], period, ARM_TRACK_HARMONICS)
            self._elbow_tracks[side] = FourierTrack.fit_samples(
                elbows[order], period, ARM_TRACK_HARMONICS)
            self._arm_reach_margin[side] = margin

        self._shoulder_tracks = {
            side: FourierTrack.fit_samples(
                self._shoulder_from_axis(axis_x, axis_z, side,
                                         self.trunk_rotation)[
                    np.roll(np.arange(n_samples), shift)],
                period, ARM_TRACK_HARMONICS)
            for side in (PORT, STARBOARD)
        }

    def _solve_trunk_rotation(self, axis_x, axis_z, handles, sides,
                              n_trial: int = 81):
        """Smallest trunk rotation bringing every hand within reach.

        Swept rather than iterated: the objective is cheap, the domain is
        one bounded angle, and a sweep cannot land on a local minimum.  The
        result is the rotation of least magnitude whose worst-case arm
        extension is acceptable; if none qualifies, the one that minimises
        that extension, leaving :meth:`_solve_elbows` to raise with a
        message naming the geometry at fault.
        """
        arm_length = self.upper_arm_length + self.forearm_length
        trials = np.linspace(-MAX_TRUNK_ROTATION, MAX_TRUNK_ROTATION, n_trial)

        n_samples = len(axis_x)
        best = np.zeros(n_samples)
        for index in range(n_samples):
            worst = np.zeros(n_trial)
            for side in sides:
                # each arm reaches its OWN grip: for a sweep rower the two
                # hands sit at different points along the same handle
                shoulder = self._shoulder_from_axis(
                    axis_x[index], axis_z[index], side, trials)
                reach = np.linalg.norm(
                    handles[side][index] - shoulder, axis=-1)
                worst = np.maximum(worst, reach / arm_length)

            acceptable = np.flatnonzero(worst <= COMFORTABLE_ARM_EXTENSION)
            if acceptable.size:
                best[index] = trials[acceptable[
                    np.argmin(np.abs(trials[acceptable]))]]
            else:
                best[index] = trials[int(np.argmin(worst))]
        return best

    def _solve_elbows(self, shoulders, hands, side):
        """Two-link elbow solve for a whole stroke at once.

        Returns ``(elbow_positions, worst_reach_fraction)``.  The elbow is
        placed below and outboard of the shoulder-to-handle line, which is
        where a rower's elbow goes.
        """
        upper, fore = self.upper_arm_length, self.forearm_length
        reach_vector = hands - shoulders
        reach = np.linalg.norm(reach_vector, axis=1)
        arm_length = upper + fore

        # Where the arm alone is not long enough, let the shoulder girdle
        # protract towards the handle -- the mechanism a real rower uses.
        # A research hand model that lengthens the chain under load sets its
        # own allowance (BodyOptions.reach_allowance; SOURCES sec. 210).
        allowance = (MAX_SHOULDER_PROTRACTION
                     if self.body.reach_allowance is None
                     else float(self.body.reach_allowance))
        unit = reach_vector / np.maximum(reach, 1e-12)[:, None]
        protraction = np.clip(
            reach - MAX_ARM_EXTENSION * arm_length, 0.0, allowance)
        shoulders = shoulders + protraction[:, None] * unit
        reach_vector = hands - shoulders
        reach = np.linalg.norm(reach_vector, axis=1)

        worst = float(reach.max() / arm_length)
        if worst > 1.0:
            index = int(np.argmax(reach))
            raise ValueError(
                f"the rower cannot reach the oar handle: at stroke phase "
                f"{index / len(reach):.2f} the shoulder is {reach[index]:.3f} m "
                f"from the handle but the arm is only {arm_length:.3f} m "
                f"long, even with {allowance * 100:.0f} cm of "
                f"shoulder protraction and up to "
                f"{np.degrees(MAX_TRUNK_ROTATION):.0f} deg of trunk rotation. "
                f"Check the rig span, the oar inboard, or the seat station "
                f"against the athlete's stature."
            )

        safe_reach = np.minimum(reach, MAX_ARM_EXTENSION * arm_length)
        unit = reach_vector / reach[:, None]

        # Angle between the reach line and the upper arm (law of cosines).
        cos_offset = np.clip(
            (safe_reach ** 2 + upper ** 2 - fore ** 2)
            / (2.0 * safe_reach * upper), -1.0, 1.0)
        offset = np.arccos(cos_offset)

        # Swing the elbow out of the reach line, downwards and outboard.
        # Build an in-plane perpendicular: the component of -z orthogonal to
        # the reach direction, nudged outboard so a straight arm still has a
        # well-defined elbow plane.
        outboard = np.zeros_like(unit)
        outboard[:, 1] = side if side != CENTRELINE else 1.0
        drop = np.array([0.0, 0.0, -1.0]) + 0.35 * outboard
        perpendicular = drop - (drop * unit).sum(axis=1)[:, None] * unit
        norm = np.linalg.norm(perpendicular, axis=1)
        perpendicular = perpendicular / np.maximum(norm, 1e-9)[:, None]

        elbows = shoulders + upper * (
            np.cos(offset)[:, None] * unit
            + np.sin(offset)[:, None] * perpendicular)
        return elbows, worst

    def _validate_leg_reach(self, n_samples: int = 256) -> None:
        """Check the level-track constraint stays solvable over a stroke."""
        if self.thigh_mode != "level_seat":
            return
        period = self.timing.period
        times = np.linspace(0.0, period, n_samples, endpoint=False)
        shank_angle = self.joint_angles.shank(times).value
        sine = ((self.station.seat_height
                 - self.shank_length * np.sin(shank_angle))
                / self.thigh_length)
        worst = int(np.argmax(np.abs(sine)))
        if np.abs(sine[worst]) > 0.97:
            raise ValueError(
                "level-seat constraint is unreachable: at shank angle "
                f"{np.degrees(shank_angle[worst]):.1f} deg the thigh would "
                f"need sin(angle) = {sine[worst]:.3f}. Reduce the shank "
                "angle range, raise seat_height, or lengthen the thigh."
            )

    # -- mass -------------------------------------------------------------
    @property
    def segment_masses(self) -> np.ndarray:
        """Shape ``(12,)``, ordered by :data:`SEGMENT_ORDER`."""
        return self._masses

    @property
    def total_mass(self) -> float:
        return float(self._masses.sum())

    # -- kinematics -------------------------------------------------------
    def thigh_sincos(self, t):
        """``(sin, cos)`` of the thigh link angle, as :class:`Jet2` pairs.

        In ``level_seat`` mode this comes from the constant-hip-height
        constraint; working with the sine and cosine directly avoids an
        ``arcsin``, and hence avoids putting a branch cut into a quantity
        that gets differentiated twice.
        """
        if self.thigh_mode == "measured":
            angle = self.joint_angles.thigh(t)
            return angle.sin(), angle.cos()

        shank = self.joint_angles.shank(t)
        sine = (constant(self.station.seat_height)
                - self.shank_length * shank.sin()) / self.thigh_length
        cosine = (1.0 - sine * sine).sqrt()  # hip is always bow-ward of knee
        return sine, cosine

    def thigh_angle(self, t) -> np.ndarray:
        """Thigh link angle in radians, for inspection and plots."""
        sine, cosine = self.thigh_sincos(t)
        return np.arctan2(sine.value, cosine.value)

    def _chain(self, t):
        """Evaluate every joint centre as a pair of ``Jet2`` (x, z)."""
        angles = self.joint_angles

        def link(base_x, base_z, length, angle_jet):
            return (base_x + length * angle_jet.cos(),
                    base_z + length * angle_jet.sin())

        t = np.asarray(t, dtype=float)
        zero = np.zeros_like(t)

        ankle_x = constant(self.station.x_ankle + zero)
        ankle_z = constant(self.station.z_ankle + zero)

        knee_x, knee_z = link(ankle_x, ankle_z, self.shank_length,
                              angles.shank(t))
        thigh_sin, thigh_cos = self.thigh_sincos(t)
        hip_x = knee_x + self.thigh_length * thigh_cos
        hip_z = knee_z + self.thigh_length * thigh_sin
        shoulder_x, shoulder_z = link(hip_x, hip_z, self.trunk_length,
                                      angles.trunk(t))

        chain = {
            "ankle": (ankle_x, ankle_z),
            "knee": (knee_x, knee_z),
            "hip": (hip_x, hip_z),
            "shoulder": (shoulder_x, shoulder_z),
        }

        if self.hand_targets is None:
            elbow_x, elbow_z = link(shoulder_x, shoulder_z,
                                    self.upper_arm_length,
                                    angles.upper_arm(t))
            hand_x, hand_z = link(elbow_x, elbow_z, self.forearm_length,
                                  angles.forearm(t))
            chain["elbow"] = (elbow_x, elbow_z)
            chain["hand"] = (hand_x, hand_z)
        else:
            # Arms constrained to the oar: the hand track IS the handle.
            # Represented in the chain by the reference side so the
            # single-plane accessors keep working; per-side tracks are
            # used directly by segment_state.
            side = self._reference_side
            hand = self._hand_tracks[side](t)
            elbow = self._elbow_tracks[side](t)
            chain["elbow"] = (elbow[0], elbow[2])
            chain["hand"] = (hand[0], hand[2])

        return chain

    def joint_positions(self, t) -> Dict[str, np.ndarray]:
        """Joint-centre positions in the hull frame, for inspection/plots."""
        chain = self._chain(t)
        return {name: np.array([x.value, 0.0, z.value])
                for name, (x, z) in chain.items()}

    def skeleton(self, t) -> Dict[str, np.ndarray]:
        """Full three-dimensional joint positions, both sides resolved.

        :meth:`joint_positions` returns the *planar* chain, which collapses
        both arms onto the centreline -- fine for the fore-aft dynamics,
        wrong for anything that looks at the rower.  This returns every
        joint with its true lateral position, including the trunk rotation
        and the two separately-solved arms, which is what a sweep rower
        actually looks like: two hands on one handle, off to one side.
        """
        t_array = np.asarray(t, dtype=float)
        chain = self._chain(t_array)
        axis_x, axis_z = chain["shoulder"]
        rotation = self._rotation_at(t_array)

        joints: Dict[str, np.ndarray] = {}
        hip_x, hip_z = chain["hip"]
        joints["hip"] = np.array([hip_x.value, 0.0, hip_z.value])

        for side, suffix in ((PORT, "port"), (STARBOARD, "starboard")):
            joints[f"ankle_{suffix}"] = np.array([
                self.station.x_ankle, side * self.station.foot_half_span,
                self.station.z_ankle])
            knee_x, knee_z = chain["knee"]
            joints[f"knee_{suffix}"] = np.array([
                knee_x.value,
                side * 0.5 * (self.station.foot_half_span
                              + self.station.hip_half_span),
                knee_z.value])

            shoulder = self._shoulder_from_axis(axis_x.value, axis_z.value,
                                                side, rotation)
            joints[f"shoulder_{suffix}"] = np.asarray(shoulder)

            if self.hand_targets is None:
                # unconstrained arms are planar; mirror them for drawing
                elbow_x, elbow_z = chain["elbow"]
                hand_x, hand_z = chain["hand"]
                lateral = side * self.station.shoulder_half_span
                joints[f"elbow_{suffix}"] = np.array(
                    [elbow_x.value, lateral, elbow_z.value])
                joints[f"hand_{suffix}"] = np.array(
                    [hand_x.value, lateral, hand_z.value])
            else:
                track_side = (side if side in self._hand_tracks
                              else self._reference_side)
                joints[f"elbow_{suffix}"] = np.asarray(
                    self._elbow_tracks[track_side].position(t_array))
                joints[f"hand_{suffix}"] = np.asarray(
                    self._hand_tracks[track_side].position(t_array))

        centre = 0.5 * (joints["shoulder_port"] + joints["shoulder_starboard"])
        joints["neck"] = centre
        head_rise = (self.trunk_stack_length - self.trunk_length
                     + self._segments["head"].length
                     * self._segments["head"].com_fraction)
        direction = centre - joints["hip"]
        norm = np.linalg.norm(direction)
        joints["head"] = centre + head_rise * direction / max(norm, 1e-9)
        return joints

    def _rotation_at(self, t):
        """Trunk rotation at time ``t``, interpolated from the solve grid."""
        rotation = getattr(self, "trunk_rotation", None)
        if rotation is None:
            return np.zeros_like(np.asarray(t, dtype=float))
        period = self.timing.period
        grid = np.arange(len(rotation)) / len(rotation) * period
        phase = np.mod(np.asarray(t, dtype=float), period)
        return np.interp(phase, grid, rotation, period=period)

    #: Bones to draw, as pairs of :meth:`skeleton` keys.
    BONES = (
        ("ankle_port", "knee_port"), ("knee_port", "hip"),
        ("ankle_starboard", "knee_starboard"), ("knee_starboard", "hip"),
        ("hip", "shoulder_port"), ("hip", "shoulder_starboard"),
        ("shoulder_port", "shoulder_starboard"),
        ("neck", "head"),
        ("shoulder_port", "elbow_port"), ("elbow_port", "hand_port"),
        ("shoulder_starboard", "elbow_starboard"),
        ("elbow_starboard", "hand_starboard"),
    )

    def hand_path(self, n_samples: int = 200) -> np.ndarray:
        """Handle path over one stroke, shape ``(n, 2)`` as ``(x, z)``."""
        times = np.linspace(0.0, self.timing.period, n_samples, endpoint=False)
        chain = self._chain(times)
        return np.column_stack([chain["hand"][0].value,
                                chain["hand"][1].value])

    @property
    def segment_com(self) -> str:
        """Where the leg masses sit on their links; see :data:`SEGMENT_COM_MODES`."""
        return self._segment_com

    @segment_com.setter
    def segment_com(self, mode: str) -> None:
        if mode not in SEGMENT_COM_MODES:
            raise ValueError(
                f"segment_com must be one of {SEGMENT_COM_MODES}, got {mode!r}")
        self._segment_com = mode
        # The shank's CM from the knee, and the foot's mass at the ankle
        # (fixed in the hull frame): the pair's CM is the shank's scaled by
        # its mass share, at this fraction of the shank link from the ankle.
        m_shank, _l, c_shank = self.anthropometry.base_segment("shank")
        m_foot, _l, _c = self.anthropometry.base_segment("foot")
        self._shank_foot_fraction = (m_shank / (m_shank + m_foot)
                                     * (1.0 - c_shank))
        # It changes the motion, so it is in the signature, and a rower
        # switched after construction must not keep its old key.
        self.__dict__.pop("_signature_cache", None)

    def kinematics_signature(self):
        """Key identifying rowers whose segment motion is identical.

        Two rowers sharing this signature move the same way relative to
        their own footboard, so the whole chain need only be evaluated
        once and the result shifted by each seat's ``x_ankle``.  A
        standard crew is homogeneous, which turns nine chain evaluations
        per derivative call into one -- the single largest cost in the
        simulation loop.

        Deliberately excludes ``station.x_ankle``: that is precisely the
        difference the sharing is designed to factor out.

        Keyed on *values* rather than object identity, so two separately
        constructed but identical athletes still share.  Any field that
        could change the motion must appear here; when in doubt, adding a
        field costs a little speed, omitting one costs correctness.
        """
        cached = self.__dict__.get("_signature_cache")
        if cached is not None:
            return cached
        station = self.station
        anthro = self.anthropometry
        # The arms.  A sweep rower's arms are placed from the handle
        # track of THEIR oar, and a port handle mirrors a starboard one
        # in y -- so two rowers identical in every field above, one each
        # side of the boat, do NOT move identically, and the first
        # version of this key said they did.  Grouped together, every
        # port seat was given the starboard leader's arms: 0.15 m out,
        # in x and y, on eight arm masses.  The track is fingerprinted
        # relative to the footboard, at a few phases, rounded -- values,
        # not identity, for the same reason as everything else here.
        arms = None
        if self.hand_targets is not None:
            period = float(self.timing.period)
            samples = []
            for side in sorted(self._hand_tracks):
                track = self._hand_tracks[side]
                for k in range(8):
                    # The track hands back Taylor jets; the value is
                    # what identifies the geometry.
                    raw = np.atleast_1d(track(period * k / 8.0))
                    point = np.array([float(getattr(c, "value", c))
                                      for c in raw.ravel()], dtype=float)
                    point[0] -= float(station.x_ankle)
                    samples.append((int(side),) + tuple(np.round(point, 6)))
            arms = tuple(samples)
        sequencing = self.sequencing
        try:
            import dataclasses as _dc
            if _dc.is_dataclass(sequencing):
                sequencing = _dc.astuple(sequencing)
        except Exception:                                # pragma: no cover
            sequencing = repr(sequencing)
        signature = (
            anthro.mass, anthro.stature, anthro.sex,
            self.dataset.name, self.timing.rate,
            # the drive fraction too: two timings at one rate move differently
            # (OnWaterTiming against StrokeTiming, sprint 1 #3)
            round(float(self.timing.drive_fraction), 12), self.thigh_mode,
            self.phase_offset, self.n_harmonics, self.recovery_arrival,
            None if self.phase_warp is None else (
                tuple(np.round(np.asarray(self.phase_warp[1]), 9))),
            station.z_ankle, station.seat_height, station.foot_half_span,
            station.hip_half_span, station.shoulder_half_span,
            arms, sequencing, self.flatness, self.segment_com,
        )
        if not self.body.is_default:
            # appended only when set, so every existing key (and cache) is unchanged
            signature = signature + (("body",) + self.body.signature(),)
        self.__dict__["_signature_cache"] = signature
        return signature

    def segment_state(self, t, x_offsets=None, with_hand: bool = False):
        """Position, velocity and acceleration of all 12 segment masses.

        ``with_hand`` appends the hand's planar position -- the same
        ``(x, 0, z)`` :meth:`joint_positions` gives -- from the SAME
        chain solve.  The stroke table needs both at every sample, and
        solving the chain twice for them doubled its build.

        Returns three ``(12, 3)`` arrays in the hull frame, ordered by
        :data:`SEGMENT_ORDER`.  Velocity and acceleration are relative to
        the hull -- the transport terms are added by
        :func:`coxswain.core.rigid_body.moving_mass_reaction`.

        If ``x_offsets`` is given, the chain is evaluated once and returned
        for every offset at once, with shapes ``(len(x_offsets) * 12, 3)``
        ordered seat-major.  The offsets are longitudinal shifts *relative
        to this rower's own* ``x_ankle``.
        """
        if x_offsets is not None:
            return self._segment_state_batched(t, x_offsets)
        chain = self._chain(t)
        if with_hand:
            hand_xz = chain["hand"]
            hand_point = np.array([hand_xz[0].value, 0.0, hand_xz[1].value])
        seg = self._segments
        anthro = self.anthropometry

        def along(start, end, fraction):
            sx, sz = start
            ex, ez = end
            return (sx + (ex - sx) * fraction, sz + (ez - sz) * fraction)

        ankle, knee = chain["ankle"], chain["knee"]
        hip, shoulder = chain["hip"], chain["shoulder"]
        elbow, hand = chain["elbow"], chain["hand"]

        lower_len = anthro.length("lower_trunk")
        mid_len = anthro.length("mid_trunk")
        upper_len = anthro.length("upper_trunk")
        lower_com = lower_len * (1.0 - seg["lower_trunk"].com_fraction)
        mid_com = lower_len + mid_len * (1.0 - seg["mid_trunk"].com_fraction)
        upper_com = (lower_len + mid_len
                     + upper_len * (1.0 - seg["upper_trunk"].com_fraction))

        # The three trunk masses are distributed along the full anatomical
        # trunk; the kinematic link is shorter (it ends at the shoulder
        # joint), so fractions are taken against the anatomical length and
        # rescaled onto the link.
        trunk_len = self.trunk_length
        stack_len = self.trunk_stack_length
        head_offset = (stack_len
                       + seg["head"].length * seg["head"].com_fraction)

        arm_places = {}
        places = {
            "head": (along(hip, shoulder, head_offset / trunk_len), CENTRELINE),
            "upper_trunk": (along(hip, shoulder, upper_com / trunk_len),
                            CENTRELINE),
            "mid_trunk": (along(hip, shoulder, mid_com / trunk_len), CENTRELINE),
            "lower_trunk": (along(hip, shoulder, lower_com / trunk_len),
                            CENTRELINE),
        }
        del stack_len
        for side, suffix in ((PORT, "port"), (STARBOARD, "starboard")):
            if self.hand_targets is not None:
                # Each arm reaches its own target: for sculling that is its
                # own handle, for sweep both arms reach the single handle.
                track_side = (side if side in self._hand_tracks
                              else self._reference_side)
                side_hand = self._hand_tracks[track_side](t)
                side_elbow = self._elbow_tracks[track_side](t)
                side_shoulder = (shoulder[0], shoulder[1])
                arm_places[suffix] = (side_shoulder, side_elbow, side_hand)
            places[f"upper_arm_{suffix}"] = (
                along(shoulder, elbow, seg[f"upper_arm_{suffix}"].com_fraction),
                side)
            places[f"forearm_hand_{suffix}"] = (
                along(elbow, hand, seg[f"forearm_hand_{suffix}"].com_fraction),
                side)
            if self._segment_com == "de_leva":
                places[f"thigh_{suffix}"] = (
                    along(hip, knee, seg[f"thigh_{suffix}"].com_fraction),
                    side)
                places[f"shank_foot_{suffix}"] = (
                    along(ankle, knee, self._shank_foot_fraction), side)
            else:
                places[f"thigh_{suffix}"] = (
                    along(knee, hip, seg[f"thigh_{suffix}"].com_fraction),
                    side)
                places[f"shank_foot_{suffix}"] = (
                    along(ankle, knee,
                          seg[f"shank_foot_{suffix}"].com_fraction),
                    side)

        n = len(SEGMENT_ORDER)
        position = np.zeros((n, 3))
        velocity = np.zeros((n, 3))
        acceleration = np.zeros((n, 3))

        for index, name in enumerate(SEGMENT_ORDER):
            (x_jet, z_jet), side = places[name]
            position[index] = (x_jet.value, self._lateral(name, side),
                               z_jet.value)
            velocity[index] = (x_jet.first, 0.0, z_jet.first)
            acceleration[index] = (x_jet.second, 0.0, z_jet.second)

        if arm_places:
            self._place_arm_segments(position, velocity, acceleration,
                                     arm_places, seg)

        if with_hand:
            return position, velocity, acceleration, hand_point
        return position, velocity, acceleration

    def _place_arm_segments(self, position, velocity, acceleration,
                            arm_places, seg):
        """Overwrite the arm rows with the true 3-D constrained tracks.

        The planar chain cannot represent an arm reaching a handle that is
        off the centreline, which is every sweep stroke.  These four
        segments therefore carry genuine lateral motion, and with it a real
        crew contribution to the roll and yaw moments.
        """
        index_of = {name: i for i, name in enumerate(SEGMENT_ORDER)}
        for suffix, (shoulder_xz, elbow, hand) in arm_places.items():
            side = PORT if suffix == "port" else STARBOARD
            shoulder = (shoulder_xz[0],
                        constant(np.zeros_like(shoulder_xz[0].value)
                                 + side * self.station.shoulder_half_span),
                        shoulder_xz[1])

            for name, start, end in (
                    (f"upper_arm_{suffix}", shoulder, elbow),
                    (f"forearm_hand_{suffix}", elbow, hand)):
                fraction = seg[name].com_fraction
                row = index_of[name]
                for axis in range(3):
                    blended = start[axis] + (end[axis] - start[axis]) * fraction
                    position[row, axis] = blended.value
                    velocity[row, axis] = blended.first
                    acceleration[row, axis] = blended.second

    def _segment_state_batched(self, t, x_offsets):
        """Share one chain evaluation across seats that move identically.

        Velocities and accelerations are identical for every seat -- only
        the constant longitudinal offset differs -- so they are broadcast
        rather than recomputed.
        """
        position, velocity, acceleration = self.segment_state(t)
        offsets = np.asarray(x_offsets, dtype=float)
        n_seats = len(offsets)

        tiled = np.tile(position, (n_seats, 1))
        tiled[:, 0] += np.repeat(offsets, position.shape[0])
        return (tiled,
                np.tile(velocity, (n_seats, 1)),
                np.tile(acceleration, (n_seats, 1)))

    def _lateral(self, name: str, side: int) -> float:
        """Fixed ``y`` offset of a segment.

        The chain is planar, so lateral motion is not modelled; roll
        moments come from asymmetric oar forces rather than from the crew
        swaying.  The offsets still matter because they set the crew's
        contribution to the roll inertia.
        """
        if side == CENTRELINE:
            return 0.0
        if name.startswith("shank_foot"):
            return side * self.station.foot_half_span
        if name.startswith("thigh"):
            return side * 0.5 * (self.station.foot_half_span
                                 + self.station.hip_half_span)
        return side * self.station.shoulder_half_span

    # -- derived quantities used for calibration and tests ----------------
    def centre_of_mass(self, t) -> np.ndarray:
        """Crew centre of mass in the hull frame at time ``t``."""
        position, _, _ = self.segment_state(t)
        return (self._masses[:, None] * position).sum(axis=0) / self.total_mass

    def _sample(self, key: str, index: int, n_samples: int) -> np.ndarray:
        times = np.linspace(0.0, self.timing.period, n_samples, endpoint=False)
        chain = self._chain(times)
        return chain[key][index].value

    def slide_travel(self, n_samples: int = 400) -> float:
        """Peak-to-peak longitudinal travel of the seat (hip joint)."""
        hip_x = self._sample("hip", 0, n_samples)
        return float(hip_x.max() - hip_x.min())

    def seat_height_variation(self, n_samples: int = 400) -> float:
        """Peak-to-peak vertical movement of the hip joint."""
        hip_z = self._sample("hip", 1, n_samples)
        return float(hip_z.max() - hip_z.min())

    def handle_travel(self, n_samples: int = 400) -> float:
        """Peak-to-peak longitudinal travel of the hands."""
        hand_x = self._sample("hand", 0, n_samples)
        return float(hand_x.max() - hand_x.min())
