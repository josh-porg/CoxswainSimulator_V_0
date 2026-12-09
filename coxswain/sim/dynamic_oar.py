r"""The full 6-DOF hull with the oar angle as a state -- research only.

What this adds to the reduced model
-----------------------------------
:mod:`coxswain.sim.oarloop` answered phase 2's gate on two equations: hull
surge and one oar.  It said, in its own docstring, what it could not show.
**The crew's mass did not move**, so there was no intracycle surge swing --
and that swing is exactly what destroyed the efficiency-only wiring, because
the hull's minimum coincides with peak oar force.

This puts the swing back.  The hull is the full simulator: six degrees of
freedom, the prescribed crew moving on its own clock with its inertial
reactions, hydrostatics, cross-flow and radiation damping, appendages.  Only
one thing is replaced -- how the oars load the hull -- through the
:meth:`~coxswain.sim.simulator.RowingSimulator._oar_loads` seam, so every
other line of the force assembly is the one ``shipped`` runs.

The augmented state
-------------------
``[12 hull states, phi_1 .. phi_n, phi_dot_1 .. phi_dot_n]``, one angle per
seat.  A sculler's two oars share their seat's angle, exactly as the
reduced model had it, so this reduces to the validated reduced model in
straight running.  With ``crew="follows"`` one more state per seat is
appended, ``d_1 .. d_n``: how long the drive has lasted, which stops at the
finish so the recovery can be retimed from it.

The blade force on each oar is normal to the shaft and opposes the slip, and
the slip is taken against the **water-relative velocity of the oarlock**, not
the boat's surge: ``u_lock = v_hull + omega x r_lock``, projected on the
blade normal.  In straight running that is ``u cos(phi)``, identical to
:meth:`~coxswain.crew.oarlock.BladeModel.slip_velocity`; under yaw or sway
the two sides differ, which is how a turning boat's blades feel it.

For the hull-plus-crew system the blade force is the only external
horizontal force the oars supply, so it is applied **at the blade** with no
gearing factor -- the lever sets how hard the rower pulls, not how much of
the load reaches the boat.  (Applying ``gearing`` here too is the bug the
reduced model's level check caught; not repeated.)

Limits, stated before they are measured
---------------------------------------
* **By default the crew is still prescribed in time** (``crew="clock"``),
  so the hands follow the old sweep while the oar follows its own dynamics:
  up to 0.19 m off the handle on the eight at 380 W, 0.74 m on the single.
  ``crew="follows"`` is phase 4.1 -- the body slaved to the oar angle through
  the drive, hands on the handle by construction; see
  :mod:`coxswain.crew.follow`.  It is a study, and **not
  momentum-consistent**: its velocity jumps at the finish and catch are
  handed to the hull as impulses, but inside the rate floor it still hands
  the hull +148 N s a stroke on the eight (TRACKING).  Do not read speeds
  from it.  That cannot be fixed kinematically; phase 4.3 enforces the
  handle by a constraint force instead.
* **Synchronised crews only.**  Oar states are reset to the catch at each
  stroke boundary, and with per-seat phase offsets those boundaries differ by
  seat.  Refused rather than approximated.
* **Recovery holds the oar.**  Once an oar reaches the finish angle its blade
  is out: no force, and the state is held until the next catch resets it.
  The switch is not smooth; RK4 steps across it with a small local error.
  A measured oar is still sweeping at about half its peak rate at release
  and turns round in the air ([CR06] Fig. 3); moving it there needs the
  rower, which is phase 4.3.
* **The release rule** is ``release="angle"`` by default: the blade is in
  until the finish angle, and the tier 1 law brakes whenever slip turns
  non-driving before then.  ``release="slip"`` is [CR06]'s rule -- load only
  while the normal velocity is driving -- as a study.  It has no memory, so
  a blade that stops driving mid-drive can grip again; [CR06] closes the
  drive at the first return to zero.  **Under the rest catch it cannot
  run:** the oar is reset to rest at the catch and the pull shape is zero
  there, so under the default rule the drive is started by the water loading
  the parked blade (-829 N on the eight at 380 W, handle torque 0.0) -- and
  under this rule nothing starts it at all; the oar sits at the catch.
* **The catch rule** is ``catch="rest"`` by default, as just described.
  ``catch="sweep"`` is [CR06]'s entry (their section 2.5, eq. 16): the oar
  follows the prescribed sweep with its blade out, as their oar follows the
  body, until the blade's normal velocity through the water is zero, and is
  a torque-driven state from there with the sweep's angle and rate.  On the
  eight at rate 28 that is about 4.7 degrees past the catch at -1.15 rad/s.
  With ``release="slip"`` both of [CR06]'s transitions run.  A study; clock
  crew only.  It runs with blade added mass (angle release only; see
  ``tests/test_blade_added_mass.py``).
* ``blade_contact`` (the lost stroke length of an unset boat) is not wired
  here, and is refused rather than silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ..core import integrators
from ..core.frames import euler_rates
from ..core.rigid_body import solve_accelerations
from ..core.state import STATE_SIZE, State
from .results import SimulationResult
from .simulator import RowingSimulator

__all__ = ["DynamicOarSimulator", "StrokeRecord", "DynamicRun",
           "simulator_for"]


def _slip_efficiency(normal_slip, blade_speed) -> float:
    """``1 - |normal slip| / |blade speed|``, clipped to [0, 1]; 0 when the
    blade is not sweeping."""
    sweep = abs(float(blade_speed))
    if sweep <= 1e-9:
        return 0.0
    return float(np.clip(1.0 - abs(float(normal_slip)) / sweep, 0.0, 1.0))


@dataclass(frozen=True)
class StrokeRecord:
    """What one stroke of the dynamic model did."""

    index: int
    mean_speed: float          # m/s, ground frame, over the whole stroke
    drive_duration: float      # s; the period if the drive never finished
    finished: bool
    handle_power: float        # W per rower, mean over the stroke
    surge_swing: float         # (max - min) / mean hull speed over the stroke
    #: Force-weighted blade efficiency over the drive, MEASURED on the run:
    #: see :meth:`DynamicOarSimulator._stroke_blade_efficiency`.  ``None``
    #: when no blade carried load in the stroke.
    blade_efficiency: Optional[float] = None
    #: Kleshnev's blade efficiency, the published band's own definition:
    #: energy over the drive on the gate-angle track (see
    #: :meth:`DynamicOarSimulator._stroke_blade_efficiencies`).
    blade_efficiency_k07: Optional[float] = None
    #: The same energy efficiency on the bent blade's own track; equal to
    #: ``blade_efficiency_k07`` on a rigid oar, and close to it on a bending
    #: one (the shaft returns what it stores).
    blade_efficiency_k07_blade: Optional[float] = None
    #: J per rower, sweep catch only: the kinetic energy the prescribed sweep
    #: handed the oars and the rower's reflected inertia by the moment each
    #: blade entered.  The rower's work, as [CR06]'s body supplies it, and
    #: already inside ``handle_power``.  Zero under the rest catch.
    entry_work: float = 0.0


@dataclass(frozen=True)
class DynamicRun:
    strokes: List[StrokeRecord]
    period: float
    #: Time and ground speed over the LAST stroke, kept so the power a surge
    #: swing costs can be measured without integrating again.
    last_time: Optional[np.ndarray] = None
    last_speed: Optional[np.ndarray] = None
    #: The full augmented state over the LAST stroke, ``(12 + 2n, samples)``:
    #: hull states, then oar angles, then oar rates.  Kept so a figure of the
    #: blade's path through the water can be drawn from what the boat
    #: actually did, not from the prescribed sweep.
    last_states: Optional[np.ndarray] = None

    def settled_speed(self, last: int = 4) -> float:
        return float(np.mean([s.mean_speed for s in self.strokes[-last:]]))

    def settled_power(self, last: int = 4) -> float:
        return float(np.mean([s.handle_power for s in self.strokes[-last:]]))

    def settled_blade_efficiency(self, last: int = 4,
                                 track: str = "blade") -> Optional[float]:
        """Mean measured blade efficiency over the last strokes, or ``None``.

        ``track``: ``"blade"`` the load-weighted slip ratio; ``"k07"``
        Kleshnev's energy efficiency on the gate-angle track, the published
        band's definition; ``"k07_blade"`` that on the bent blade's track
        (see ``StrokeRecord``).
        """
        fields = {"blade": "blade_efficiency", "k07": "blade_efficiency_k07",
                  "k07_blade": "blade_efficiency_k07_blade"}
        if track not in fields:
            raise ValueError("track is one of %s, got %r" % (", ".join(fields), track))
        field = fields[track]
        values = [getattr(s, field) for s in self.strokes[-last:]
                  if getattr(s, field) is not None]
        return float(np.mean(values)) if values else None

    def drift(self, last: int = 4) -> float:
        """Relative change in stroke speed across the last strokes."""
        tail = [s.mean_speed for s in self.strokes[-last:]]
        return abs(tail[-1] - tail[0]) / max(float(np.mean(tail)), 1e-9)

    def drag_power_ratio(self, drag) -> float:
        """Drag power averaged over the last stroke, against drag power at
        that stroke's mean speed.

        Above one because drag power is steeply nonlinear in speed: a boat
        that surges spends more on drag than one held at its mean speed.
        That excess is what a swing costs -- Hofmijster's velocity
        efficiency is its reciprocal -- and it is what separates the loss
        to the swing from the blade's own loss in ``eta(v)``.  Measured on
        the eight at rate 28 it is 1.16 at 3 m/s and 1.06 at 5.5.

        ``drag`` is a callable of speed, e.g.
        :func:`~coxswain.sim.oarloop.drag_curve`.
        """
        if self.last_time is None or self.last_speed is None:
            raise ValueError("this run did not keep its last stroke")
        span = float(self.last_time[-1] - self.last_time[0])
        mean = float(np.trapezoid(self.last_speed, self.last_time)) / span
        power = np.array([drag(float(v)) * float(v) for v in self.last_speed])
        averaged = float(np.trapezoid(power, self.last_time)) / span
        return averaged / max(drag(mean) * mean, 1e-12)


class DynamicOarSimulator(RowingSimulator):
    """:class:`RowingSimulator` with a dynamic oar angle per seat.

    ``peak_torque`` is the handle torque at the peak of the rower's
    front-loaded pull, N m about the pin, before each seat's
    ``power_scales`` entry.  It is the model's natural input; to drive at a
    stated wattage, solve for it (the reduced model's
    :func:`~coxswain.sim.oarloop.settle_at_power` gives a starting point).
    """

    #: The blade laws this simulator can run.  ``"slip"`` is tier 1 --
    #: [CR06] Model 1, a normal load from the normal slip -- and is the
    #: default, with its arithmetic untouched.  ``"liftdrag"`` is tier 2 --
    #: :class:`~coxswain.crew.liftdrag.LiftDragBlade`, lift and drag on the
    #: angle of attack, on provisional coefficients.
    BLADE_LAWS = ("slip", "liftdrag")

    #: When the blade leaves the water.  ``"angle"``: at the finish angle,
    #: as before -- and until then the tier 1 law brakes whenever the slip
    #: turns non-driving.  ``"slip"``: [CR06]'s rule, the blade carries load
    #: only while its normal velocity is driving, so it never brakes.  The oar
    #: is held at the finish angle under both.
    RELEASE_RULES = ("angle", "slip")

    #: Blade added mass.  ``"none"``: as before.  ``"patton"``: a constant
    #: added mass per blade, Patton's AR-2 plate in unbounded fluid -- an
    #: upper bound -- solved together with the hull; see
    #: :mod:`coxswain.crew.blade_added_mass`.  ``"labbe"``: [LB19]'s measured
    #: C_m on their cylinder volume, about 1.7x Patton's on a Big Blade.  The
    #: two are a sourced range.  A study.  With the hands on the handle the
    #: oar's acceleration is the hands', so only the hull row is coupled; the
    #: blade goes in and out at zero normal velocity, so no momentum is left
    #: out at either switch.  Held constant from entry it puts 550-1200 N on
    #: the handle there, where [LE26] measure 17% of peak (SOURCES sec. 171).
    ADDED_MASS_MODELS = ("none", "patton", "labbe")

    #: How the crew moves.  ``"clock"``: prescribed in time, as before --
    #: the hands follow the old sweep while the oar follows its own
    #: dynamics.  ``"follows"``: phase 4.1, the body slaved to the oar angle
    #: through the drive and retimed through the recovery; see
    #: :mod:`coxswain.crew.follow`.  ``"handle"``: phase 4.3, rung 1 -- the
    #: hands stay on the handle.  The body is prescribed (as the clock crew)
    #: and its hands ride the prescribed sweep, so the constraint fixes the
    #: oar angle to the sweep for the whole stroke, [CR06]'s architecture.
    #: The blade enters and leaves by their eq. 16 (zero normal velocity); the
    #: handle force is the constraint's reaction, I_oar phi_ddot - l F_n per
    #: oar (:meth:`handle_torques`, with the blade's entrained water when blade
    #: added mass is on), and handle power is an output, not an input.  Needs
    #: ``catch="sweep"`` (the entry rule) and the angle release.
    CREW_MODES = ("clock", "follows", "handle")

    #: How the oar enters the drive.  ``"rest"``: reset to the catch angle
    #: at rest with the blade loaded at once -- as before, which lets the
    #: water start the drive (TRACKING).  ``"sweep"``: [CR06] section 2.5 --
    #: the oar follows the prescribed sweep with its blade out, as [CR06]'s
    #: oar follows the body, until the blade's normal velocity through the
    #: water reaches zero (their eq. 16); from that step it is a
    #: torque-driven state carrying the angle and rate the sweep gave it.
    #: A study.
    CATCH_RULES = ("rest", "sweep")

    def __init__(self, boat, peak_torque: float, blade_law: str = "slip",
                 crew: str = "clock", release: str = "angle",
                 blade_added_mass: str = "none", catch: str = "rest",
                 blade_span: float = None, blade_coefficients: str = "cg07",
                 blade_depth=None, blade_immersion=None, oar_bending=None,
                 liftdrag_blade=None, handle_fv=None, bend_dynamics=None, release_after=None, **kwargs):
        if blade_law not in self.BLADE_LAWS:
            raise ValueError("unknown blade law %r; this simulator runs %s"
                             % (blade_law, ", ".join(self.BLADE_LAWS)))
        if crew not in self.CREW_MODES:
            raise ValueError("unknown crew mode %r; this simulator runs %s"
                             % (crew, ", ".join(self.CREW_MODES)))
        if release not in self.RELEASE_RULES:
            raise ValueError("unknown release rule %r; this simulator runs %s"
                             % (release, ", ".join(self.RELEASE_RULES)))
        if blade_added_mass not in self.ADDED_MASS_MODELS:
            raise ValueError("unknown blade added mass %r; this simulator runs %s"
                             % (blade_added_mass,
                                ", ".join(self.ADDED_MASS_MODELS)))
        if (blade_added_mass != "none" and blade_law == "slip"
                and getattr(boat, "scull_c2", None)):
            raise ValueError(
                "a fitted sculling C2 and the Patton blade added mass are "
                "exclusive: fitted jointly to [CR06]'s own measured blade "
                "load her stroke wants m_a = -1.5 +- 0.15 kg against Patton's "
                "13.1 and leaves C2 at 140.3, so it admits the large "
                "quasi-steady coefficient or the added mass, not both")
        if blade_added_mass != "none" and (crew not in ("clock", "handle")
                                           or release != "angle"):
            raise ValueError(
                "blade added mass is solved with the clock crew or the hands on "
                "the handle, and the finish-angle release only; crew=%r, "
                "release=%r" % (crew, release))
        if catch not in self.CATCH_RULES:
            raise ValueError("unknown catch rule %r; this simulator runs %s"
                             % (catch, ", ".join(self.CATCH_RULES)))
        if catch != "rest" and crew not in ("clock", "handle"):
            raise ValueError(
                "the sweep catch is built for the clock crew; crew=%r"
                % (crew,))
        if crew == "handle" and (catch != "sweep" or release != "angle"):
            raise ValueError(
                "hands on the handle move the oar from the catch and enter the "
                "blade by [CR06] eq. 16: catch='sweep' and release='angle' are "
                "required; catch=%r, release=%r" % (catch, release))
        self.catch = catch
        self.blade_added_mass = blade_added_mass
        self.blade_law = blade_law
        #: Strip integration across the blade's span, m (:mod:`coxswain.crew.blade_strips`).
        #: ``None``: the load read at the blade centre, as before. A study option.
        if blade_span is not None and not float(blade_span) > 0.0:
            raise ValueError("blade_span must be positive or None, got %r" % (blade_span,))
        self.blade_span = None if blade_span is None else float(blade_span)
        #: Tier 2's amplitudes: ``"cg07"``, the quarter-scale flume as before, or a
        #: full-size correction named in :attr:`LiftDragBlade.FULL_SCALE`.
        #: ``"crossflow@<face-on>"`` (e.g. ``"crossflow@2.2"``): the fins' cross-flow law on the blade
        #: (:class:`~coxswain.crew.liftdrag.CrossflowBlade`, SOURCES §190-191), its face-on coefficient
        #: in the name so every cache key that carries the coefficients carries it too.
        #: ``"crossflow-normal@<face-on>"``: the same normal load with no tangential load (SOURCES §201;
        #: the research profile's blade since 2026-10-31, §202).
        from ..crew.liftdrag import LiftDragBlade as _LD
        if (blade_coefficients != "cg07" and blade_coefficients not in _LD.FULL_SCALE
                and _crossflow_face_on(blade_coefficients) is None):
            raise ValueError("unknown blade coefficients %r; this simulator runs cg07, %s, crossflow@<face-on>, "
                             "crossflow-normal@<face-on>"
                             % (blade_coefficients, ", ".join(_LD.FULL_SCALE)))
        if blade_coefficients != "cg07" and blade_law != "liftdrag":
            raise ValueError("blade coefficients apply to the tier 2 law only; "
                             "blade_law=%r" % (blade_law,))
        self.blade_coefficients = blade_coefficients
        #: Optional :class:`~coxswain.crew.blade_immersion.EntryImmersion`: the blade goes in
        #: over a few degrees of oar travel after entry (BioRow's norm), scaling its load by
        #: the wetted fraction and its added mass by the wetted height squared. Hands on the
        #: handle only, where the entry is [CR06]'s and the oar travel since it is known.
        if blade_immersion is not None and crew != "handle":
            raise ValueError("blade immersion is built for crew='handle' only; crew=%r" % (crew,))
        self.blade_immersion = blade_immersion
        if self.blade_span is not None and self._fitted_scull_c2(boat):
            raise ValueError(
                "strip integration and the fitted sculling C2 are exclusive: the C2 was "
                "fitted to [CR06] with the load read at the blade centre, so integrating "
                "the same law across the span changes the level it was fitted at")
        self.crew = crew
        self.release = release
        #: Hands on the handle only: the fraction of the oar's arc past the catch before [CR06]'s "stopped driving"
        #: release may take the blade out (``None``: anywhere, as built; SOURCES §226)
        self.release_after = release_after
        super().__init__(boat, **kwargs)
        if blade_depth is not None:
            self.blade_depth = blade_depth              # checked against the coefficients
        offsets = np.asarray(boat.phase_offsets, dtype=float)
        if offsets.size and np.ptp(offsets) > 1e-12:
            raise ValueError(
                "the dynamic oar resets every seat at one catch, so it needs "
                "a synchronised crew; this boat has per-seat phase offsets")
        if self.blade_contact is not None:
            raise ValueError(
                "blade_contact is not wired into the dynamic oar yet; "
                "refusing rather than silently dropping it")

        from ..crew.oardynamics import InertiaProfile, OarDynamics
        from .oarloop import torque_shape

        self.peak_torque = float(peak_torque)
        self._shape = torque_shape(boat)

        # One balance per seat with oars.  The reflected inertia is the
        # expensive part (a joint-chain solve per sample), and seats whose
        # rowers move identically share it.
        self._seats, self._oars, self._followers = [], [], []
        shared = {}
        for index, seat in enumerate(boat.rig.seats):
            if not seat.oarlocks:
                continue
            rower = boat.crew[index].rower
            key = rower.kinematics_signature()
            if key not in shared:
                if crew == "follows":
                    from ..crew.follow import FollowingCrew

                    # The oar's inertia must be built from the same body
                    # velocities the hull will feel, or the two halves of
                    # the model disagree about the body's kinetic energy.
                    follower = FollowingCrew(boat, seat=index)
                    shared[key] = (follower.profile(
                        float(seat.oarlocks[0].oar.inertia_about_lock)),
                        follower)
                else:
                    shared[key] = (InertiaProfile.of(boat, seat=index), None)
            self._seats.append(index)
            self._oars.append(OarDynamics.from_boat(
                boat, inertia=shared[key][0], seat=index))
            self._followers.append(shared[key][1])
        self.n_oar_states = len(self._seats)
        #: the oar angle at which each blade entered this stroke; nan while it is out
        self._entry_angle = np.full(self.n_oar_states, np.nan)
        #: Optional :class:`~coxswain.crew.oar_bending.OarBending`: the shaft bends as a quasi-static hinge
        #: ([RLBQV19] eq. 1; SOURCES §186, §193). ``None`` (the default) is the rigid oar, exactly as before.
        #: Per oar, the blade's rotation about the hinge ``phi`` (positive lagging toward the catch while it
        #: drives) and its rate, updated after every step of the sweep catch's stepping. The loads on the oar
        #: and the hull see it; the post-run blade-efficiency tally reads the stored states and stays rigid.
        oar_bending = _resolve_bending(boat, oar_bending, catch, blade_added_mass,
                                       dynamic=bend_dynamics is not None)
        self.oar_bending = oar_bending
        #: Optional :class:`~coxswain.crew.oar_bending.BendDynamics`: the bend as two more states per oar (phi,
        #: phi_dot) with the blade's mass and added mass, solved with the hull (SOURCES §224). ``None``: the
        #: quasi-static hinge above.
        if bend_dynamics is not None:
            if oar_bending is None:
                raise ValueError("bend dynamics need a bending shaft (oar_bending)")
            if crew != "handle" or blade_added_mass == "none":
                raise ValueError("bend dynamics are solved with the hands on the handle and the blade's added mass "
                                 "(the water the blade carries is what makes the bend dynamic); crew=%r, "
                                 "blade_added_mass=%r" % (crew, blade_added_mass))
        self.bend_dynamics = bend_dynamics
        #: Steps at which the bending solve found no balance and took a bracket end (STRUCTURAL_ISSUES S13).
        self.bend_solve_failures = 0
        self._bend_history = None
        self._bend = np.zeros(self.n_oar_states)
        self._bend_rate = np.zeros(self.n_oar_states)
        self._bend_lever = np.ones(self.n_oar_states)
        self._oar_state = None
        #: Sweep catch only: which oars are still on the sweep with their
        #: blade out; the same mask for every step of the stroke just run,
        #: ``(n_oars, steps + 1)``, so the post-run tallies can skip those
        #: steps; and every entry as ``(slot, t, angle, rate)``.
        self._in_air = None
        self._air_mask = None
        self.entries = []
        # Following crew only: per oar, the angle, rate and acceleration and
        # how long the drive has lasted, set for the one hull derivative
        # that needs them; and the time the current stroke's catch fell at.
        self._crew_state = None
        self._stroke_start = 0.0
        #: Following crew only: every velocity jump handed to the hull, as
        #: ``(t, sum m dv)`` -- the crew's momentum change relative to the
        #: hull, hull frame -- so the books can be checked.
        self._crew_jumps = []
        #: Oar states per seat: angle and rate, plus the elapsed drive time
        #: when the crew follows the oar.
        self._per_oar = 3 if crew == "follows" else 2
        if self.bend_dynamics is not None:                         # plus the bend and its rate (SOURCES §224)
            self._per_oar += 2
            self._bend_lever = np.array([
                (float(oar.outboard) - self.oar_bending.hinge_radius(
                    float(oar.outboard), float(boat.rig.seats[seat].oarlocks[0].oar.blade_length)))
                / float(oar.outboard) for oar, seat in zip(self._oars, self._seats)])
        #: Added mass per blade, kg, per seat slot; zero unless studied.
        self._blade_mass = [0.0] * self.n_oar_states
        if blade_added_mass != "none":
            from ..crew.blade_added_mass import (BIG_BLADE_WIDTH,
                                                 labbe_added_mass,
                                                 patton_added_mass)
            law = (patton_added_mass if blade_added_mass == "patton"
                   else labbe_added_mass)

            kind = "sweep" if bool(boat.rig.is_sweep) else "scull"
            for slot, seat in enumerate(self._seats):
                oar = boat.rig.seats[seat].oarlocks[0].oar
                if float(oar.blade_length) <= 0.0:
                    raise ValueError(
                        "blade added mass needs the oar's blade_length; "
                        "this oar has none")
                self._blade_mass[slot] = law(
                    oar.blade_length, BIG_BLADE_WIDTH[kind],
                    boat.water.density)

        # Tier 2: one lift-drag blade per seat, sized from that seat's own
        # oar -- sweep and sculling blades differ in area, 0.110 m^2 against
        # 0.083 -- and the water it rows in.
        self._liftdrag = []
        #: Optional :class:`~coxswain.crew.liftdrag.LiftDragBlade` (or subclass) for every oar, in place of one
        #: built from ``blade_coefficients``: how a study law enters the simulator (STRUCTURAL_ISSUES S3; it used
        #: to be patched into ``_liftdrag`` after construction, outside every check and cache key).
        if liftdrag_blade is not None and (blade_law != "liftdrag" or blade_coefficients != "cg07"):
            raise ValueError("liftdrag_blade replaces the coefficients name: use it with blade_law='liftdrag' and "
                             "the default blade_coefficients")
        self.liftdrag_blade = liftdrag_blade
        #: The crew's handle force-velocity relation (:mod:`coxswain.crew.handle_fv`), clock crew only; ``None`` is the
        #: angle-only pull, as before (SOURCES sec. 218).
        if handle_fv is not None and crew != "clock":
            raise ValueError("the handle force-velocity relation scales the clock crew's pull; crew=%r" % (crew,))
        self.handle_fv = handle_fv
        self._planned = None
        if handle_fv is not None:
            from ..crew.handle_fv import PlannedSpeed
            self._planned = PlannedSpeed(boat)
        if self.blade_law == "liftdrag" and liftdrag_blade is not None:
            self._liftdrag = [liftdrag_blade for _ in self._seats]
        elif self.blade_law == "liftdrag":
            from ..crew.liftdrag import LiftDragBlade

            for slot, seat in enumerate(self._seats):
                lock = boat.rig.seats[seat].oarlocks[0]
                face_on = _crossflow_face_on(self.blade_coefficients)
                if face_on is not None:
                    length = float(lock.oar.blade_length)
                    if not length > 0.0:
                        raise ValueError("the cross-flow blade needs the oar's blade_length (its along-shaft extent)")
                    self._liftdrag.append(LiftDragBlade.crossflow(
                        outboard=float(self._oars[slot].outboard), area=float(lock.oar.blade_area),
                        length=length, face_on=face_on, density=float(boat.water.density),
                        tangential=_crossflow_tangential(self.blade_coefficients)))
                    continue
                make = (LiftDragBlade.big_blade if self.blade_coefficients == "cg07"
                        else lambda **kw: LiftDragBlade.big_blade_full_scale(
                            source=self.blade_coefficients, **kw))
                self._liftdrag.append(make(
                    outboard=float(self._oars[slot].outboard),
                    area=float(lock.oar.blade_area),
                    density=float(boat.water.density)))
        self._setup_oar_air(boat)

    # -- the oars' own air load (SOURCES sec. 301) -----------------------------------------------------------
    def _setup_oar_air(self, boat):
        """``boat.oar_air``: each oar carries its own air load in strips (:class:`~coxswain.hydro.oar_air.
        OarAirModel`), and the aero model's lumped oar share is removed so the oars are not charged twice. The
        recovery's feather and the blade's height are read on a recovery clock built from the sweep: the oar's
        progress from the finish to the catch mapped to the fraction of the recovery's time the sweep spends to get
        there. Off unless a profile or a study sets it; the shipped game never does."""
        self._oar_air = None
        self._oar_air_memo = None
        if not getattr(boat, "oar_air", False):
            return
        import dataclasses as _dc

        from ..hydro.oar_air import OarAirModel
        self._oar_air = [[OarAirModel.for_oar(lock.oar) for lock in boat.rig.seats[seat].oarlocks]
                         for seat in self._seats]
        if self.aero is not None:
            self.aero = _dc.replace(self.aero, oar_area=0.0)
        sweep, timing = boat.oar_sweep, boat.timing
        period, drive = float(timing.period), float(timing.drive_fraction)
        taus = np.linspace(drive * period, period, 401)
        catch, finish = float(sweep.catch_angle), float(sweep.finish_angle)
        progress = np.array([(float(sweep(tau, timing)) - finish) / (catch - finish) for tau in taus])
        progress = np.maximum.accumulate(np.clip(progress, 0.0, 1.0))
        self._air_clock = (progress, np.linspace(0.0, 1.0, taus.size), catch, finish,
                           60.0 / period, (1.0 - drive) * period)

    def _oar_air_pose(self, slot, angle, rate, out):
        """``(psi, psi_rate, theta, theta_rate)`` of one oar from its angle: the recovery clock when the blade is
        out, the drive's buried profile when it is in (:func:`~coxswain.hydro.oar_air.vertical_angle`)."""
        from ..hydro.oar_air import feather_angle, vertical_angle
        progress, frac, catch, finish, spm, t_rec = self._air_clock
        span = catch - finish
        if out:
            p = float(np.clip((float(angle) - finish) / span, 0.0, 1.0))
            s = float(np.interp(p, progress, frac))
            psi, dpsi = vertical_angle(s, spm)
            theta, dtheta = feather_angle(s, spm)
            return psi, dpsi / t_rec, theta, dtheta / t_rec
        x = (catch - float(angle)) / span
        psi, dpsi = vertical_angle(0.0, spm, drive_fraction_done=x)
        return psi, dpsi * (-float(rate) / span), 0.0, 0.0

    def _oar_air_loads(self, t, state, angles, rates):
        """Per oar ``(force, moment, pin_moment)`` with today's wind, and the force and moment in still air, hull
        frame; memoised on the call's arguments (the loads, the handle torques and the residual read one instant)."""
        key = (float(t), np.asarray(state.to_vector(), dtype=float).tobytes(),
               tuple(float(a) for a in angles), tuple(float(r) for r in rates),
               None if self._in_air is None else tuple(bool(x) for x in self._in_air))
        if self._oar_air_memo is not None and self._oar_air_memo[0] == key:
            return self._oar_air_memo[1]
        rot = state.rot_hull_to_abs
        wind_abs = (self.wind.at(float(state.position[0]), float(state.position[1]), t)
                    if self.wind is not None else np.zeros(3))
        wind_hull = np.asarray(rot, dtype=float).T @ np.asarray(wind_abs, dtype=float)
        v_hull = np.asarray(state.velocity_hull, dtype=float)
        om_hull = np.asarray(state.omega_hull, dtype=float)
        out_all = []
        for slot, seat in enumerate(self._seats):
            oar, angle, rate = self._oars[slot], float(angles[slot]), float(rates[slot])
            out = angle <= oar.finish_angle or (self._in_air is not None and bool(self._in_air[slot]))
            psi, dpsi, theta, dtheta = self._oar_air_pose(slot, angle, rate, out)
            row = []
            for j, lock in enumerate(self.boat.rig.seats[seat].oarlocks):
                model = self._oar_air[slot][j]
                args = (lock.position, int(lock.side), angle, rate, psi, dpsi, theta, dtheta, out, v_hull, om_hull)
                windy = model.loads(*args, wind_hull)
                still = model.loads(*args, np.zeros(3)) if np.any(wind_hull) else windy
                row.append((windy, still))
            out_all.append(row)
        self._oar_air_memo = (key, out_all)
        return out_all

    @staticmethod
    def peak_torque_for_power(boat, watts: float) -> float:
        """The peak handle torque that delivers ``watts`` per rower.

        **Closed form, not a search.**  The pull is a function of oar
        angle, so the work done over one drive is
        ``peak * integral(shape(phi) dphi)`` over the rigged arc, whatever
        the boat's speed and however long the drive takes -- the path is
        fixed even though the timing is not.  So per-rower power is that
        work, times the oars each rower drives, over the stroke period.

        Exact while the sweep is monotone through the drive, which it is:
        the handle torque always drives ``phi`` towards the finish and the
        blade resistance cannot reverse it.  ``run_strokes`` measures the
        power independently, and the test holds the two together.
        """
        from .oarloop import torque_shape

        shape = torque_shape(boat)
        catch = float(boat.oar_sweep.catch_angle)
        finish = float(boat.oar_sweep.finish_angle)
        phi = np.linspace(finish, catch, 4001)
        per_radian = float(np.trapezoid([shape(p) for p in phi], phi))
        locks = sum(len(seat.oarlocks) for seat in boat.rig.seats)
        rowers = sum(1 for seat in boat.rig.seats if seat.oarlocks)
        return (float(watts) * float(boat.timing.period) * rowers
                / (locks * per_radian))

    #: Matched torques for the sweep catch, keyed by :func:`_match_key`.
    _MATCHED = {}

    @classmethod
    def torque_for_power(cls, boat, watts: float, catch: str = "rest",
                         blade_law: str = "slip", start: float = None,
                         strokes: int = 12, iterations: int = 3,
                         blade_added_mass: str = "none",
                         blade_span: float = None,
                         blade_coefficients: str = "cg07",
                         blade_depth=None, oar_bending=None, liftdrag_blade=None,
                         handle_fv=None) -> float:
        """The peak handle torque at which each rower does ``watts``.

        Under the rest catch this is :meth:`peak_torque_for_power`, exactly:
        the pull is a function of angle over a fixed arc, so its work does
        not depend on the run.

        Under the sweep catch it cannot be closed-form.  The rower's work
        includes the kinetic energy the sweep carries into the water
        (:meth:`_entry_energy`) -- 8.9% of handle power on the eight at rate
        28 -- and that goes as the square of the speed the blade enters at,
        which the run decides.  So the torque is found by settling the boat,
        driven straight: start from the closed form, settle, rescale by
        ``watts / measured handle power``, ``iterations`` times.  The result
        is cached for the boat's configuration, because a trajectory fit
        builds many simulators on one boat.
        """
        closed = cls.peak_torque_for_power(boat, watts)
        if catch not in cls.CATCH_RULES:
            raise ValueError("unknown catch rule %r; this simulator runs %s"
                             % (catch, ", ".join(cls.CATCH_RULES)))
        if catch == "rest":
            return closed
        oar_bending = _resolve_bending(boat, oar_bending, catch, blade_added_mass)   # the boat's own, so the key sees it
        key = _match_key(boat, watts, catch, blade_law, blade_added_mass,
                         blade_span, blade_coefficients, blade_depth, oar_bending, liftdrag_blade,
                         handle_fv)
        if key in cls._MATCHED:
            return cls._MATCHED[key]
        from .control import Coxswain

        speed = 4.5 if start is None else float(start)
        torque = closed
        for _ in range(int(iterations)):
            sim = cls(boat, peak_torque=torque, catch=catch,
                      blade_law=blade_law, blade_added_mass=blade_added_mass,
                      blade_span=blade_span,
                      blade_coefficients=blade_coefficients,
                      blade_depth=blade_depth, oar_bending=oar_bending, liftdrag_blade=liftdrag_blade,
                      handle_fv=handle_fv, coxswain=Coxswain(rudder_override=lambda t, s: 0.0),
                      fast=True)
            run = sim.run_strokes(int(strokes), surge_speed=speed)
            speed = run.settled_speed()
            torque *= float(watts) / run.settled_power()
        cls._MATCHED[key] = torque
        return torque

    # -- state -----------------------------------------------------------
    def augmented_initial_state(self, surge_speed: float = 4.0) -> np.ndarray:
        hull = self.initial_state(surge_speed=surge_speed)
        return np.concatenate([hull, self._catch_angles(),
                               np.zeros((self._per_oar - 1)
                                        * self.n_oar_states)])

    def _catch_angles(self) -> np.ndarray:
        return np.array([oar.catch_angle for oar in self._oars], dtype=float)

    def _split(self, y: np.ndarray):
        n = self.n_oar_states
        return (y[:STATE_SIZE], y[STATE_SIZE:STATE_SIZE + n],
                y[STATE_SIZE + n:STATE_SIZE + 2 * n])

    def _bend_states(self, y: np.ndarray):
        """``(phi, phi_dot)`` per oar from the state, with bend dynamics (after the angles and rates)."""
        n, base = self.n_oar_states, STATE_SIZE + 2 * self.n_oar_states
        return np.asarray(y[base:base + n], float), np.asarray(y[base + n:base + 2 * n], float)

    # -- kinematics at the oarlock ------------------------------------------
    def _water_velocity_hull(self, state: State) -> np.ndarray:
        """Hull velocity through the water, hull frame -- as ``breakdown``."""
        from ..core.frames import abs_to_hull

        velocity = state.velocity_hull
        if self.course is not None:
            current = self.course.current_at(state.position[0],
                                             state.position[1])
            if np.any(current):
                velocity = abs_to_hull(state.attitude) @ (
                    state.velocity - current)
        return np.asarray(velocity, dtype=float)

    def _lock_speed_on_normal(self, state, lock, angle) -> float:
        """Water-relative oarlock velocity projected on the blade normal.

        Returned as the *equivalent surge* ``v`` such that
        ``v cos(phi)`` is that projection, so the blade model's own slip
        definition can be reused unchanged.  Drive angles lie within
        [-35, 55] degrees, so ``cos(phi) >= 0.57`` and the division is
        well conditioned.
        """
        side = int(lock.side)
        normal = np.array([np.cos(angle), -side * np.sin(angle), 0.0])
        velocity = self._water_velocity_hull(state) + np.cross(
            np.asarray(state.omega_hull, dtype=float),
            np.asarray(lock.position, dtype=float))
        return float(velocity @ normal) / max(float(np.cos(angle)), 1e-6)

    def _lock_velocity(self, state, lock) -> np.ndarray:
        """The oarlock's water-relative velocity, hull frame."""
        return self._water_velocity_hull(state) + np.cross(
            np.asarray(state.omega_hull, dtype=float),
            np.asarray(lock.position, dtype=float))

    def _blade_loads(self, slot, angle, rate, state, lock):
        """``(F_n, F_t)``: the blade's load normal to it and along the shaft.

        Tier 1 has no tangential load, by construction.  Tier 2 resolves the
        whole velocity of the blade through the water, so it has both.
        """
        return self._blade_loads_arm(slot, angle, rate, state, lock)[:2]

    def _blade_track(self, slot, angle, rate):
        """``(angle, rate)`` of the blade itself: the gate's, plus the shaft's bend ``phi`` and the hinge's rate
        ``(e / l) phi_dot`` when the oar bends. The one place the bent blade's track is formed (SOURCES §227: the
        release test and the load's direction read the gate's while the loads read the blade's)."""
        if self.oar_bending is None:
            return float(angle), float(rate)
        return (float(angle) + float(self._bend[slot]),
                float(rate) + float(self._bend_lever[slot] * self._bend_rate[slot]))

    def _blade_loads_arm(self, slot, angle, rate, state, lock):
        """``(F_n, F_t, arm)`` with the shaft's bending, if any: the blade at ``angle + phi``, its slip at the
        centre carrying the hinge's rate ``(l - h) phi_dot`` (exact at the centre; across strips, the rate is
        that of the centre's point, within ``h / l`` of each strip's own). The wetting and depth laws read the
        gate's travel, as they are defined (SOURCES §228)."""
        return self._blade_loads_arm_rigid(slot, *self._blade_track(slot, angle, rate), state, lock,
                                           gate=(angle, rate))

    def _update_bending(self, y, step):
        """After a step: per oar, the hinge rate at which the shaft's spring balances the blade's moment about the
        pin, implicitly, ``K (phi + dt phi_dot) = l F_n(angle + phi + dt phi_dot, rate + k phi_dot)``; a blade out
        of the water unbends at once."""
        from scipy.optimize import brentq

        n = self.n_oar_states
        state = State.from_vector(y[:STATE_SIZE])
        k = float(self.oar_bending.k_ang)
        for slot, seat in enumerate(self._seats):
            if self._in_air is not None and self._in_air[slot]:
                self._bend_rate[slot] = -self._bend[slot] / step
                self._bend[slot] = 0.0
                continue
            lock = self.boat.rig.seats[seat].oarlocks[0]
            oar = self._oars[slot]
            arm0 = float(oar.outboard)
            hinge = self.oar_bending.hinge_radius(arm0, float(lock.oar.blade_length))
            self._bend_lever[slot] = (arm0 - hinge) / arm0
            angle, rate, phi = float(y[STATE_SIZE + slot]), float(y[STATE_SIZE + n + slot]), float(self._bend[slot])

            def g(pd):
                f_n, _f_t, arm = self._blade_loads_arm_rigid(
                    slot, angle + phi + step * pd, rate + self._bend_lever[slot] * pd, state, lock, gate=(angle, rate))
                return k * (phi + step * pd) - arm * f_n

            lo, hi = -phi / step - 60.0, 60.0
            glo, ghi = g(lo), g(hi)
            if glo * ghi < 0.0:
                pd = brentq(g, lo, hi, xtol=1e-7)
            else:
                # no balance in the bracket: the nearer end is taken, and counted, never hidden (STRUCTURAL_ISSUES S13)
                pd = lo if abs(glo) < abs(ghi) else hi
                self.bend_solve_failures += 1
            self._bend_rate[slot] = pd
            self._bend[slot] = phi + step * pd

    def _blade_loads_arm_rigid(self, slot, angle, rate, state, lock, gate=None):
        """``(F_n, F_t, arm)``: the loads and the radius the normal load acts at.

        ``arm`` is the blade centre unless :attr:`blade_span` integrates the
        law across the span, when it is the centre of pressure. ``angle`` and
        ``rate`` are the blade's own (the hydrodynamics); ``gate``, the gate's
        ``(angle, rate)`` when they differ (a bent shaft), is what the wetting
        and depth laws read: BioRow's "4 deg of oar movement" to bury the blade
        and Grift's depth by drive progress are measured at the gate. Reading
        them on the bent blade, which lags the gate early in the drive, buried
        it too slowly (SOURCES §228; STRUCTURAL_ISSUES S12).
        """
        arm = float(self._oars[slot].outboard)
        if self.blade_span is not None:
            return self._strip_loads(slot, angle, rate, state, lock, gate)
        progress_angle = float(angle if gate is None else gate[0])
        if self.blade_law == "slip":
            speed = self._lock_speed_on_normal(state, lock, angle)
            blade = self._oars[slot].blade
            if self.release == "slip" and float(
                    blade.slip_velocity(angle, rate, speed)) >= 0.0:
                return 0.0, 0.0, arm              # not driving: out, [CR06]
            loads = (float(blade.normal_force(angle, rate, speed)), 0.0)
        else:
            velocity = self._lock_velocity(state, lock)
            blade = self._liftdrag[slot]
            if self.release == "slip":
                w_n, _w_a = blade.relative_velocity(angle, rate, velocity[:2],
                                                    int(lock.side))
                if w_n >= 0.0:
                    return 0.0, 0.0, arm          # not driving: out, [CR06]
            loads = blade.loads(angle, rate, velocity[:2], int(lock.side))
        if self.blade_depth is not None:
            loads = tuple(f * self._depth_factor(slot, progress_angle) for f in loads)
        if self.blade_immersion is not None:
            loads = tuple(f * self._wetted(slot, progress_angle) for f in loads)
        return tuple(loads) + (arm,)

    def _strip_loads(self, slot, angle, rate, state, lock, gate=None):
        """The same law integrated across :attr:`blade_span`; release and depth as above (``gate`` likewise)."""
        from ..crew.blade_strips import liftdrag_strips, slip_strips
        progress_angle = float(angle if gate is None else gate[0])

        centre = float(self._oars[slot].outboard)
        if self.blade_law == "slip":
            speed = self._lock_speed_on_normal(state, lock, angle)
            blade = self._oars[slot].blade
            if self.release == "slip" and float(
                    blade.slip_velocity(angle, rate, speed)) >= 0.0:
                return 0.0, 0.0, centre
            f_n, arm = slip_strips(blade, angle, rate, speed, self.blade_span)
            f_t = 0.0
        else:
            velocity = self._lock_velocity(state, lock)
            blade = self._liftdrag[slot]
            if self.release == "slip":
                w_n, _w_a = blade.relative_velocity(angle, rate, velocity[:2],
                                                    int(lock.side))
                if w_n >= 0.0:
                    return 0.0, 0.0, centre
            f_n, f_t, arm = liftdrag_strips(blade, angle, rate, velocity[:2],
                                            int(lock.side), self.blade_span)
        if self.blade_depth is not None:
            factor = self._depth_factor(slot, progress_angle)
            f_n, f_t = f_n * factor, f_t * factor
        if self.blade_immersion is not None:
            factor = self._wetted(slot, progress_angle)
            f_n, f_t = f_n * factor, f_t * factor
        return float(f_n), float(f_t), float(arm)

    #: Optional :class:`~coxswain.crew.blade_depth.BladeDepth`: the blade's depth through
    #: the drive, scaling its load by Grift's immersion curve. ``None`` (the default) is
    #: depth-blind, exactly as before. A study hook; no profile sets it. Checked on every
    #: assignment against the coefficient set it would multiply (see ``_check_depth``).
    _blade_depth = None

    @property
    def blade_depth(self):
        return self._blade_depth

    @blade_depth.setter
    def blade_depth(self, depth):
        if depth is not None:
            self._check_depth(depth)
        self._blade_depth = depth

    def _fitted_scull_c2(self, boat=None) -> bool:
        """Whether the slip law here runs on the sculling C2 fitted to [CR06]."""
        boat = self.boat if boat is None else boat
        return (self.blade_law == "slip" and bool(getattr(boat, "scull_c2", None))
                and not bool(boat.rig.is_sweep))

    def _check_depth(self, depth):
        """Refuse a depth level on a coefficient set that already carries a surface.

        With ``reference="deep"`` Grift's factor sets the load's level relative to a deep
        plate, which is right only for coefficients measured or computed with no free
        surface. ``"mean"`` keeps the level and changes only the shape, and is allowed.
        """
        if getattr(depth, "reference", "mean") != "deep":
            return
        if self._fitted_scull_c2():
            raise ValueError(
                "a deep-referenced depth on the fitted sculling C2 counts the surface twice: "
                "it was fitted to [CR06] at whatever depth she rowed")
        if self.blade_law == "liftdrag" and self.blade_coefficients == "cg07":
            raise ValueError(
                "a deep-referenced depth on [CG07] counts the surface twice: the flume blade "
                "had its top edge at the surface; use a rigid-lid set (coppel) or reference='mean'")
        if self.blade_law == "liftdrag" and _crossflow_face_on(self.blade_coefficients) is not None:
            raise ValueError(
                "a deep-referenced depth on the cross-flow blade counts the surface twice: its face-on "
                "coefficient carries the free-surface regime (SOURCES §191); use reference='mean'")
        if self.blade_law == "liftdrag" and self.blade_coefficients == "sliasas_tullis":
            raise ValueError(
                "a deep-referenced depth on [ST09] may count the surface twice: their CFD "
                "modelled the free surface; use coppel or reference='mean'")

    def _travel_since_entry(self, slot, angle) -> float:
        """Oar travel since this blade entered, rad (the angle falls through the drive)."""
        entry = float(self._entry_angle[slot]) if self._entry_angle is not None else np.nan
        return float(entry - angle) if np.isfinite(entry) else np.inf

    def _wetted(self, slot, angle) -> float:
        """Wetted fraction of the blade's height; 1 without an immersion law."""
        if self.blade_immersion is None:
            return 1.0
        entry = self.blade_immersion.wetted(self._travel_since_entry(slot, angle))
        if getattr(self.blade_immersion, "release_slip_deg", None) is None:
            return entry
        # and as it comes out at the finish, on the gate's progress (SOURCES §235)
        oar = self._oars[slot]
        span = float(oar.catch_angle) - float(oar.finish_angle)
        progress = (float(oar.catch_angle) - float(angle)) / span if span else 0.0
        return entry * self.blade_immersion.extraction(progress, np.degrees(span))

    def _blade_mass_now(self, slot, angle, rate):
        """``(m_a, dm_a/dt)`` of one blade's entrained water, kg and kg/s."""
        full = float(self._blade_mass[slot])
        if self.blade_immersion is None:
            return full, 0.0
        travel = self._travel_since_entry(slot, angle)
        law = self.blade_immersion
        # travel grows as the angle falls: d(travel)/dt = -rate
        return full * law.mass_fraction(travel), full * law.mass_fraction_slope(travel) * (-rate)

    def _depth_factor(self, slot, angle):
        """Depth factor at this oar's progress through the drive, catch 0 -> finish 1."""
        oar = self._oars[slot]
        span = float(oar.catch_angle) - float(oar.finish_angle)
        u = (float(oar.catch_angle) - float(angle)) / span if span else 0.0
        return float(self.blade_depth.factor(min(max(u, 0.0), 1.0)))

    def _torque(self, seat_slot: int, angle: float, state: State,
                t: float, rate: Optional[float] = None) -> float:
        """Handle torque for one seat at time ``t``.

        ``t`` is required.  It used to be absent and the coxswain's split
        was read at t = 0 -- harmless while every split was a constant,
        wrong the moment a cox changes the call mid-piece, which is what a
        steering controller does.
        """
        seat = self._seats[seat_slot]
        gain = float(np.asarray(self.boat.power_scales, dtype=float)[seat])
        split = self.coxswain.split(t, state)
        locks = self.boat.rig.seats[seat].oarlocks
        if split != 0.0:
            gain *= float(np.mean([self.coxswain.side_gain(split, int(k.side))
                                   for k in locks]))
        torque = self.peak_torque * gain * self._shape(angle)
        if self.handle_fv is not None and rate is not None:
            inboard = float(self.boat.rig.seats[seat].oarlocks[0].oar.inboard)
            torque *= self.handle_fv.factor(abs(float(rate)) * inboard,
                                            self._planned.rate(angle) * inboard)
        return torque

    # -- the seam ------------------------------------------------------------
    def _oar_loads(self, t: float, state: State):
        """Blade forces, applied at the blades, from the current oar states."""
        force = np.zeros(3)
        moment = np.zeros(3)
        if self._oar_state is None:
            return force, moment
        angles, rates = self._oar_state
        for slot, seat in enumerate(self._seats):
            oar, angle, rate = self._oars[slot], float(angles[slot]), \
                float(rates[slot])
            if angle <= oar.finish_angle:
                continue                          # blade out: recovery
            if self._in_air is not None and self._in_air[slot]:
                continue                          # on the sweep, blade out
            # the load acts on the blade where it is: with bending, at the bent angle (the loads are computed there;
            # pointing them along the straight oar's normal was SOURCES §227's bug -- the added mass already used it)
            blade_angle = self._blade_track(slot, angle, rate)[0]
            for lock in self.boat.rig.seats[seat].oarlocks:
                side = int(lock.side)
                normal = np.array([np.cos(blade_angle), -side * np.sin(blade_angle), 0.0])
                axis = np.array([np.sin(blade_angle), side * np.cos(blade_angle), 0.0])
                # One path for every blade option (SOURCES §193, STRUCTURAL_ISSUES S1): a special case for the
                # plain slip law used to skip _blade_loads_arm, so options added later (bending) were ignored.
                f_n, f_t, arm = self._blade_loads_arm(slot, angle, rate, state, lock)
                # The tangential load acts along the shaft, so it moves the boat without turning the oar.
                load = f_n * normal + f_t * axis
                point = np.asarray(lock.position, dtype=float) + arm * axis
                force += load
                moment += np.cross(point, load)
        return self._with_oar_air(t, state, angles, rates, force, moment)

    def _with_oar_air(self, t, state, angles, rates, force, moment):
        """Add the oars' air load (``boat.oar_air``): the excess over still air, as the lump was charged, or all of
        it when the boat charges still air (SOURCES sec. 297, 301)."""
        if getattr(self, "_oar_air", None) is None:
            return force, moment
        full = bool(getattr(self.boat, "charge_still_air", False))
        for row in self._oar_air_loads(t, state, angles, rates):
            for (f_w, m_w, _pm), (f_s, m_s, _pms) in row:
                force = force + (np.asarray(f_w) if full else np.asarray(f_w) - np.asarray(f_s))
                moment = moment + (np.asarray(m_w) if full else np.asarray(m_w) - np.asarray(m_s))
        return force, moment

    def _oar_air_torques(self, t, state, angles, rates, out):
        """Subtract the air's moment about each pin from the handle torques ``out``, on the same convention as the
        force: the excess over still air, or all of it when the boat charges still air. Charging the crew the whole
        moment while the hull holds still air in its coefficients would pay the oars' still air twice (the first
        what-if run did: [CR06] -0.6 % in a calm, 2026-12-08)."""
        if getattr(self, "_oar_air", None) is None:
            return out
        full = bool(getattr(self.boat, "charge_still_air", False))
        for slot, row in enumerate(self._oar_air_loads(t, state, angles, rates)):
            for j, ((_f, _m, pin_moment), (_fs, _ms, pin_still)) in enumerate(row):
                out[slot, j] -= pin_moment if full else pin_moment - pin_still
        return out

    # -- dynamics ------------------------------------------------------------
    def derivative(self, t: float, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        hull, angles, rates = self._split(y)
        if self.crew == "follows":
            return self._following_derivative(t, y, hull, angles, rates)
        if self.bend_dynamics is not None:                         # the bend is a state: the loads read it from y
            self._bend[:], self._bend_rate[:] = self._bend_states(y)
        if self.blade_added_mass != "none":
            return self._coupled_derivative(t, hull, angles, rates)
        self._oar_state = (angles, rates)
        try:
            hull_rate = super().derivative(t, hull)
        finally:
            self._oar_state = None

        angle_rate, rate_rate = self._oar_rates(t, hull, angles, rates)
        return np.concatenate([hull_rate, angle_rate, rate_rate])

    def _following_derivative(self, t, y, hull, angles, rates):
        """Phase 4.1: the oar first, then the hull, whose crew follows it.

        The other way round from the clock crew, and it has to be: the
        body's acceleration now carries ``phi_ddot``, and ``phi_ddot`` needs
        only the hull's state, never its acceleration, so there is no
        algebraic loop.  One consequence, recorded rather than hidden: the
        coxswain's split is read before the hull's own derivative instead of
        after, so a steering law that updates its call inside that
        derivative is heard one evaluation later.
        """
        n = self.n_oar_states
        elapsed = y[STATE_SIZE + 2 * n:STATE_SIZE + 3 * n]
        angle_rate, rate_rate = self._oar_rates(t, hull, angles, rates)
        self._oar_state = (angles, rates)
        self._crew_state = (angles, rates, rate_rate, elapsed, float(t))
        try:
            hull_rate = super().derivative(t, hull)
        finally:
            self._oar_state = None
            self._crew_state = None
        # The drive clock runs while the blade is in and stops at the
        # finish, so through the recovery it holds how long the drive took.
        live = np.array([float(angles[k]) > self._oars[k].finish_angle
                         for k in range(n)], dtype=float)
        return np.concatenate([hull_rate, angle_rate, rate_rate, live])

    def _oar_rates(self, t: float, hull: np.ndarray, angles, rates):
        """``(phi_dot, phi_ddot)`` for every seat, from the hull's state."""
        state = State.from_vector(hull)
        angle_rate = np.zeros(self.n_oar_states)
        rate_rate = np.zeros(self.n_oar_states)
        if self.crew == "handle":
            # Hands on the handle: the oar is wherever the hands put it.
            rate_now, accel_now = self._sweep_motion(t - self._stroke_start)
            angle_rate[:] = rate_now
            rate_rate[:] = accel_now
            return angle_rate, rate_rate
        for slot, seat in enumerate(self._seats):
            oar, angle, rate = self._oars[slot], float(angles[slot]), \
                float(rates[slot])
            if angle <= oar.finish_angle:
                continue                          # held until the catch
            if self._in_air is not None and self._in_air[slot]:
                # Sweep catch: on the prescribed sweep until the blade enters.
                angle_rate[slot], rate_rate[slot] = self._sweep_motion(
                    t - self._stroke_start)
                continue
            torque = self._torque(slot, angle, state, t, rate)
            locks = self.boat.rig.seats[seat].oarlocks
            angle_rate[slot] = rate
            if (len(locks) == 1 and self.blade_law == "slip"
                    and self.release == "angle" and self.blade_depth is None and self.blade_immersion is None
                    and self.blade_span is None):
                # A sweep seat: one rower, one oar -- exactly the balance the
                # unit was validated on, arithmetic unchanged.
                rate_rate[slot] = float(oar.acceleration(
                    angle, rate, -torque,
                    self._lock_speed_on_normal(state, locks[0], angle)))
            else:
                rate_rate[slot] = self._seat_acceleration(
                    oar, angle, rate, torque, state, locks, slot)
        return angle_rate, rate_rate

    # -- the sweep catch ----------------------------------------------------
    def _sweep_pose(self, tau: float):
        """``(angle, rate)`` of the prescribed sweep at stroke time ``tau``."""
        sweep, timing = self.boat.oar_sweep, self.boat.timing
        return (float(sweep(tau, timing)), float(sweep.rate(tau, timing)))

    def _sweep_motion(self, tau: float):
        """``(rate, acceleration)`` of the prescribed sweep at ``tau``.

        The sweep has an analytic rate but no acceleration; a central
        difference of the rate, one-sided at the catch, is what the
        integrator needs between the steps that put the oar back on the
        sweep exactly.
        """
        sweep, timing = self.boat.oar_sweep, self.boat.timing
        step = 1e-4 * float(timing.period)
        low = max(float(tau) - step, 0.0)
        high = float(tau) + step
        rate = float(sweep.rate(tau, timing))
        accel = ((float(sweep.rate(high, timing))
                  - float(sweep.rate(low, timing))) / (high - low))
        return rate, accel

    def _entry_energy(self, slot: int, angle: float, rate: float) -> float:
        """Kinetic energy a seat's oars and body carry into the water, J.

        ``(1/2) I phi_dot^2`` with the seat's own balance inertia -- the
        body's reflected inertia and every oar the rower swings.  The torque
        drive never did that work; the sweep did, and in [CR06] the body
        does.  Measured on the eight at rate 28 it is 71 J a seat, 33 W a
        rower, 8.9% of the handle power, so leaving it out of the tally
        would compare the sweep catch against the rest catch at unequal
        power.
        """
        oar = self._oars[slot]
        moment, _slope = oar.inertia_at(angle)
        locks = len(self.boat.rig.seats[self._seats[slot]].oarlocks)
        oar_inertia = float(getattr(oar.inertia, "oar_inertia", 0.0))
        return 0.5 * (moment + (locks - 1) * oar_inertia) * rate * rate

    def _normal_velocity(self, slot: int, angle: float, rate: float,
                         state: State) -> float:
        """The blade's velocity through the water along its normal.

        Negative drives.  The same quantity each blade law's release test
        uses, so entry and release are one condition read two ways.
        """
        lock = self.boat.rig.seats[self._seats[slot]].oarlocks[0]
        if self.blade_law == "slip":
            speed = self._lock_speed_on_normal(state, lock, angle)
            return float(self._oars[slot].blade.slip_velocity(angle, rate,
                                                              speed))
        w_n, _w_a = self._liftdrag[slot].relative_velocity(
            angle, rate, self._lock_velocity(state, lock)[:2],
            int(lock.side))
        return float(w_n)

    # -- the following crew's jumps -------------------------------------------
    def _following(self, t, y, stroke_start, work):
        """Run ``work()`` with the crew field following the state ``y``."""
        n = self.n_oar_states
        saved = (self._crew_state, self._stroke_start)
        self._stroke_start = float(stroke_start)
        self._crew_state = (y[STATE_SIZE:STATE_SIZE + n],
                            y[STATE_SIZE + n:STATE_SIZE + 2 * n],
                            np.zeros(n),
                            y[STATE_SIZE + 2 * n:STATE_SIZE + 3 * n],
                            float(t))
        try:
            return work()
        finally:
            self._crew_state, self._stroke_start = saved

    def _hand_jump_to_hull(self, t, before, start_before, after,
                           start_after):
        """``after`` with the hull's velocity changed by the crew's jump.

        The crew's velocity relative to the hull goes from what ``before``
        gives to what ``after`` gives, instantaneously.  Hull plus crew
        conserves momentum and angular momentum across it:
        ``M [dv; d omega] = -[sum m dv_rel; sum m r x dv_rel]``, with ``M``
        the same mass matrix the derivative solves against.  Energy is not
        conserved -- a body stopped dead is an inelastic event, and the
        energy it loses is the rower's to absorb.
        """
        from ..core.frames import hull_to_abs

        mass, position, v0, _a = self._following(
            t, before, start_before, lambda: self.crew_field(t))
        state = State.from_vector(after[:STATE_SIZE])
        _m, _p, v1, _a = self._following(
            t, after, start_after, lambda: self.crew_field(t))
        matrix = self._following(
            t, after, start_after, lambda: self.mass_matrix(t, state))

        jump_hull = v1 - v0
        rot = hull_to_abs(state.attitude)
        jump = jump_hull @ rot.T
        arm = position @ rot.T
        impulse = -(mass[:, None] * jump).sum(axis=0)
        moment = -(mass[:, None] * np.cross(arm, jump)).sum(axis=0)
        change = np.linalg.solve(matrix, np.concatenate([impulse, moment]))

        out = np.array(after, dtype=float)
        out[6:9] += change[0:3]
        out[9:12] += change[3:6]
        self._crew_jumps.append(
            (float(t), (mass[:, None] * jump_hull).sum(axis=0)))
        return out

    def _integrate_stroke(self, t_span, y0, dt):
        """One stroke, ``(times, states)`` as :func:`integrators.rk4` gives.

        The clock crew is exactly that call.  The following crew is stepped
        by hand so a finish can be caught on the step it happens: the body
        is taken as still driving at the finish angle with the rate the oar
        arrived at, against the retimed recovery the state now selects, and
        the difference is handed to the hull.
        """
        if self.catch == "sweep":
            return self._integrate_sweep_catch(t_span, y0, dt)
        self._air_mask = None
        if self.crew != "follows":
            return integrators.rk4(self.derivative, t_span, y0, dt)
        t_start, t_end = float(t_span[0]), float(t_span[1])
        n_steps = int(np.ceil((t_end - t_start) / dt))
        n = self.n_oar_states
        finishes = np.array([oar.finish_angle for oar in self._oars])
        times = np.empty(n_steps + 1)
        states = np.empty((len(y0), n_steps + 1))
        t, y = t_start, np.array(y0, dtype=float)
        times[0], states[:, 0] = t, y
        start = self._stroke_start
        for i in range(n_steps):
            step = min(dt, t_end - t)
            live = y[STATE_SIZE:STATE_SIZE + n] > finishes
            y = integrators.rk4_step(self.derivative, t, y, step)
            t += step
            crossed = live & (y[STATE_SIZE:STATE_SIZE + n] <= finishes)
            if crossed.any():
                driving = np.array(y, dtype=float)
                driving[STATE_SIZE:STATE_SIZE + n][crossed] = \
                    finishes[crossed] + 1e-9
                y = self._hand_jump_to_hull(t, driving, start, y, start)
            times[i + 1], states[:, i + 1] = t, y
        return times, states

    def _integrate_sweep_catch(self, t_span, y0, dt):
        """One stroke under the sweep catch, stepped by hand.

        The same grid :func:`~coxswain.core.integrators.rk4` builds.  After
        every step an oar still in the air is put back exactly on the
        prescribed sweep -- the integrator only carries it between steps --
        and it is handed to the torque drive on the step its blade's normal
        velocity through the water reaches zero, [CR06] eq. 16.  The oar
        then carries the sweep's angle and rate at that instant.
        """
        t_start, t_end = float(t_span[0]), float(t_span[1])
        n_steps = int(np.ceil((t_end - t_start) / dt))
        n = self.n_oar_states
        times = np.empty(n_steps + 1)
        states = np.empty((len(y0), n_steps + 1))
        air = np.zeros((n, n_steps + 1), dtype=bool)
        bend = np.zeros((2, n, n_steps + 1))                       # (phi, phi_dot) per oar per step
        t, y = t_start, np.array(y0, dtype=float)
        if self._in_air is None:
            self._in_air = np.zeros(n, dtype=bool)
        times[0], states[:, 0], air[:, 0] = t, y, self._in_air
        if self.bend_dynamics is not None:
            self._bend[:], self._bend_rate[:] = self._bend_states(y)
        bend[0, :, 0], bend[1, :, 0] = self._bend, self._bend_rate
        handle = self.crew == "handle"
        finishes = np.array([oar.finish_angle for oar in self._oars])
        for i in range(n_steps):
            step = min(dt, t_end - t)
            y = integrators.rk4_step(self.derivative, t, y, step)
            t += step
            if self.bend_dynamics is not None:                     # the release reads the bent blade (§227)
                self._bend[:], self._bend_rate[:] = self._bend_states(y)
            if handle:
                # the constraint, exactly: every oar on the sweep, every step
                angle, rate = self._sweep_pose(t - self._stroke_start)
                y[STATE_SIZE:STATE_SIZE + n] = angle
                y[STATE_SIZE + n:STATE_SIZE + 2 * n] = rate
                # With the oar prescribed, the angle release would leave the blade
                # braking while the hands slow into the finish; the consistent rule is
                # [CR06]'s, and the blade stays out for the rest of the stroke.
                state_now = State.from_vector(y[:STATE_SIZE])
                # the blade's own velocity through the water: with bending the bent blade's, which still drives while
                # the gate's track has stopped (reading the gate pulled a loaded blade out mid-drive: SOURCES §227)
                driving = np.array([self._normal_velocity(k, *self._blade_track(k, angle, rate), state_now) < 0.0
                                    for k in range(n)])
                # [CR06]'s release, eq. 16 again: once the blade stops driving it is out -- with ``release_after``,
                # only once the oar is that fraction of its arc past the catch (extraction is the finish's act; a
                # blade unloaded for a moment near the catch stays buried and brakes: SOURCES §226)
                if self.release_after is not None:
                    arc = np.array([(oar.catch_angle - angle) / max(oar.catch_angle - oar.finish_angle, 1e-9)
                                    for oar in self._oars])
                    driving = driving | (arc < float(self.release_after))
                out = (~self._in_air) & ((angle <= finishes + 1e-12) | ~driving)
                self._handle_done |= out
                self._in_air |= out
            if (self._in_air & ~self._handle_done).any() if handle else self._in_air.any():
                angle, rate = self._sweep_pose(t - self._stroke_start)
                state = State.from_vector(y[:STATE_SIZE])
                waiting = (self._in_air & ~self._handle_done) if handle else self._in_air
                for slot in np.flatnonzero(waiting):
                    y[STATE_SIZE + slot] = angle
                    y[STATE_SIZE + n + slot] = rate
                    if self._normal_velocity(slot, *self._blade_track(slot, angle, rate), state) <= 0.0:
                        self._in_air[slot] = False
                        self._entry_angle[slot] = float(angle)
                        self.entries.append((int(slot), float(t),
                                             float(angle), float(rate)))
            if self.bend_dynamics is not None:                     # integrated with everything else (SOURCES §224)
                self._bend[:], self._bend_rate[:] = self._bend_states(y)
            elif self.oar_bending is not None:
                self._update_bending(y, step)
            times[i + 1], states[:, i + 1] = t, y
            air[:, i + 1] = self._in_air
            bend[0, :, i + 1], bend[1, :, i + 1] = self._bend, self._bend_rate
        self._air_mask = air
        self._bend_history = bend if self.oar_bending is not None else None
        return times, states

    def _handle_power(self, times, states):
        """Hands on the handle: the rower's power into the oars, summed over seats, W.

        Per oar the handle torque is the constraint's reaction,
        ``I_oar phi_ddot - l F_n`` on the angle coordinate (catch positive), and the power
        is that times ``phi_dot``; the oar's own inertia is included through the whole
        stroke, the blade load only while it is in the water.
        """
        n = self.n_oar_states
        power = np.zeros_like(times)
        air = self._air_mask
        for k in range(times.size):
            rate = self._sweep_motion(float(times[k]) - self._stroke_start)[0]
            mask = air[:, k] if air is not None else np.zeros(n, dtype=bool)
            power[k] = float(np.sum(self.handle_torques(times[k], states[:, k], mask))) * rate
        return power

    def _catch(self, t0, y, index):
        """Reset every oar to the catch; hand the crew's jump to the hull."""
        n = self.n_oar_states
        before = np.array(y, dtype=float)
        after = np.array(y, dtype=float)
        after[STATE_SIZE:STATE_SIZE + n] = self._catch_angles()
        after[STATE_SIZE + n:] = 0.0
        if self.bend_dynamics is not None:
            # the shaft's bend is a physical state, not the stroke's: the hands' acceleration is continuous through
            # the catch, so the oar arrives there bent by its own inertia. Zeroing it took the oar's inertial load
            # off the handle for the first ~50 ms of every drive (SOURCES §238)
            base = STATE_SIZE + 2 * n
            after[base:base + 2 * n] = before[base:base + 2 * n]
        if index == 0:
            self.entries = []
        # The sweep is at the catch angle with zero rate at tau = 0, so the
        # reset state is already on it.
        self._in_air = (np.ones(n, dtype=bool) if self.catch == "sweep"
                        else None)
        self._handle_done = np.zeros(n, dtype=bool)
        self._entry_angle = np.full(n, np.nan)
        if self.crew == "follows" and index > 0:
            after = self._hand_jump_to_hull(t0, before, self._stroke_start,
                                            after, t0)
        return after

    # -- the crew ------------------------------------------------------------
    def crew_field(self, t: float, exact: bool = False):
        """The crew's masses and motion -- following the oar when asked.

        The clock crew, and any call made outside a derivative (a
        measurement, a plot), get the base class's prescribed field.
        """
        if self.crew != "follows" or self._crew_state is None or exact:
            return super().crew_field(t, exact=exact)
        angles, rates, accelerations, elapsed, now = self._crew_state
        boat = self.boat
        since_catch = now - self._stroke_start
        period = float(boat.timing.period)
        phases = np.asarray(boat.phase_offsets, dtype=float)
        slot_of = {seat: slot for slot, seat in enumerate(self._seats)}

        masses, positions, velocities, accels = [], [], [], []
        for member in boat.crew:
            rower = member.rower
            slot = slot_of.get(member.seat_index)
            if slot is None:
                # a rower with no oar has nothing to follow
                position, velocity, accel = boat._stroke_table(rower).at(
                    now - float(phases[member.seat_index]) * period)
                position = np.array(position, dtype=float)
            else:
                follower = self._followers[slot]
                angle = float(angles[slot])
                if angle > self._oars[slot].finish_angle:
                    position, velocity, accel = follower.drive_state(
                        angle, float(rates[slot]), float(accelerations[slot]))
                else:
                    position, velocity, accel = follower.recovery_state(
                        since_catch, float(elapsed[slot]))
            position[:, 0] += float(rower.station.x_ankle)
            masses.append(np.asarray(rower.segment_masses, dtype=float))
            positions.append(position)
            velocities.append(velocity)
            accels.append(accel)

        rig = boat.rig
        if rig.has_coxswain and rig.coxswain_mass > 0:
            masses.append(np.array([rig.coxswain_mass]))
            positions.append(np.asarray(rig.coxswain_position,
                                        dtype=float).reshape(1, 3))
            velocities.append(np.zeros((1, 3)))
            accels.append(np.zeros((1, 3)))

        return (np.concatenate(masses), np.vstack(positions),
                np.vstack(velocities), np.vstack(accels))

    def _seat_acceleration(self, oar, angle, rate, torque, state,
                           locks, slot: Optional[int] = None) -> float:
        inertia, rhs = self._seat_balance(oar, angle, rate, torque, state,
                                          locks, slot)
        return float(rhs / inertia)

    def _seat_balance(self, oar, angle, rate, torque, state,
                      locks, slot: Optional[int] = None):
        """``phi_ddot`` for a seat whose one rower swings several oars.

        One body, one balance::

            (I_crew + n I_oar) phi_ddot + (1/2)(dI/dphi) phi_dot^2
                = -n tau + sum_i l F_n,i

        It used to be the MEAN of each oar's own balance, and each of those
        carried the rower's whole reflected inertia -- so a sculler's body
        was counted once per oar.  Measured on a single over one drive, the
        per-oar form left 2.2% of the handle work unaccounted for, 16.5 J of
        760; this closes the books to 0.2 J.  It shortens the drive by about
        8%, not by half: blade resistance goes as slip squared, so a faster
        sweep brakes itself and the drive length is set by the blade, not
        the inertia.
        """
        moment, slope = oar.inertia_at(angle)
        oar_inertia = float(getattr(oar.inertia, "oar_inertia", 0.0))
        seat_inertia = moment + (len(locks) - 1) * oar_inertia
        if (self.blade_law == "slip" and self.release == "angle"
                and self.blade_depth is None and self.blade_immersion is None and self.blade_span is None):
            blade = sum(float(oar.blade_torque(
                angle, rate, self._lock_speed_on_normal(state, lock, angle)))
                for lock in locks)
        else:
            if slot is None:
                slot = self._oars.index(oar)
            # Only the normal load turns the oar; the tangential load acts
            # along the shaft, through the pin.
            blade = 0.0
            for lock in locks:
                f_n, _f_t, arm = self._blade_loads_arm(slot, angle, rate,
                                                       state, lock)
                blade += arm * f_n
        return seat_inertia, (-len(locks) * torque + blade
                              - 0.5 * slope * rate ** 2)

    # -- blade added mass: hull and oars solved together -----------------------
    def _coupled_system(self, t: float, state: State, angles, rates):
        """``(A, b)`` for ``A [G_ddot; omega_dot; phi_ddot] = b``, absolute frame.

        Per blade in the water, with normal ``n``, centre ``r`` and added mass
        ``m``, the blade's normal acceleration is ``g . X_h + l phi_ddot + c``
        with ``g = [n; r x n]``, and its added-mass force is
        ``-m (w_n_dot n + w_n n_dot)`` -- the rate of change of the entrained
        momentum ``m w_n n``.  Moving the acceleration terms to the left::

            (M + m g g^T) X_h + m l g phi_ddot          = f - m (c g + w_n h)
            m l g^T X_h + (I_seat + m l^2) phi_ddot     = rhs - m l c

        ``h = [n_dot; r x n_dot]``.  The matrix is the old diagonal plus a sum
        of ``m v v^T``, so it stays symmetric positive definite.  A held oar
        (past its finish) keeps ``phi_ddot = 0`` through an identity row.
        """
        n = self.n_oar_states
        self._oar_state = (angles, rates)
        try:
            matrix = self.mass_matrix(t, state)
            forces = self.breakdown(t, state)
        finally:
            self._oar_state = None

        size = 6 + n + (n if self.bend_dynamics is not None else 0)
        system = np.zeros((size, size))
        rhs = np.zeros(size)
        system[:6, :6] = matrix
        rhs[:6] = forces.generalised()
        rot = state.rot_hull_to_abs
        omega_abs = np.asarray(state.omega, dtype=float)
        omega_hull = np.asarray(state.omega_hull, dtype=float)

        handle = self.crew == "handle"
        for slot, seat in enumerate(self._seats):
            row = 6 + slot
            oar, angle, rate = self._oars[slot], float(angles[slot]), \
                float(rates[slot])
            if handle:
                # Hands on the handle: phi_ddot is the hands', so the oar row is an
                # identity and its known acceleration moves to the hull's right side.
                system[row, row] = 1.0
                rhs[row] = self._sweep_motion(t - self._stroke_start)[1]
                wet = not ((self._in_air is not None and self._in_air[slot]) or angle <= oar.finish_angle)
                if self.bend_dynamics is not None:
                    self._add_bend_rows(system, rhs, slot, seat, angle, rate, state, rot, omega_abs, omega_hull,
                                        known=rhs[row], wet=wet)
                    continue
                if not wet:
                    continue
                self._add_blade_mass(system, rhs, slot, seat, angle, rate, state,
                                     rot, omega_abs, omega_hull, known=rhs[row])
                continue
            if angle <= oar.finish_angle:
                system[row, row] = 1.0            # held until the catch
                continue
            if self._in_air is not None and self._in_air[slot]:
                # Sweep catch, blade out: the oar follows the prescribed
                # sweep and sets no water moving, so no balance and no added
                # mass -- only the sweep's own acceleration.
                system[row, row] = 1.0
                rhs[row] = self._sweep_motion(t - self._stroke_start)[1]
                continue
            torque = self._torque(slot, angle, state, t, rate)
            locks = self.boat.rig.seats[seat].oarlocks
            inertia, balance = self._seat_balance(oar, angle, rate, torque,
                                                  state, locks, slot)
            system[row, row] += inertia
            rhs[row] += balance
            self._add_blade_mass(system, rhs, slot, seat, angle, rate, state,
                                 rot, omega_abs, omega_hull)
        return system, rhs

    def _blade_mass_terms(self, slot, lock, angle, rate, state, rot, omega_abs,
                          omega_hull, gate=None):
        """``(m, l, g, c, w_n, h)`` for one blade: its normal acceleration is
        ``g . X_h + l phi_ddot + c`` (see :meth:`_coupled_system`). ``gate``:
        the gate's ``(angle, rate)`` for the wetted mass when the blade's own
        differs (a bent shaft; §228)."""
        mass = self._blade_mass_now(slot, *((angle, rate) if gate is None else gate))[0]
        arm = float(self._oars[slot].outboard)
        side = int(lock.side)
        normal = np.array([np.cos(angle), -side * np.sin(angle), 0.0])
        axis = np.array([np.sin(angle), side * np.cos(angle), 0.0])
        point = np.asarray(lock.position, dtype=float) + arm * axis
        normal_abs, point_abs = rot @ normal, rot @ point
        g = np.concatenate([normal_abs, np.cross(point_abs, normal_abs)])
        water = self._lock_velocity(state, lock) + arm * rate * normal
        w_n = float(water @ normal)
        normal_dot = -rate * axis + np.cross(omega_hull, normal)
        c = (float(normal_abs @ np.cross(omega_abs, np.cross(
            omega_abs, point_abs))) + float(water @ normal_dot))
        normal_dot_abs = rot @ normal_dot
        h = np.concatenate([normal_dot_abs, np.cross(point_abs, normal_dot_abs)])
        return mass, arm, g, c, w_n, h

    def _bend_constants(self, slot, wet=True):
        """``(l, e, k_h, c_h, m_dry)`` for one blade on its hinge (``BendDynamics``; SOURCES §224). ``wet``: whether the
        blade is in the water; out of it the grip's damping ratio applies if one is set (``BendDynamics.ratio``, §250)."""
        arm = float(self._oars[slot].outboard)
        e = arm * float(self._bend_lever[slot])
        k_h = float(self.oar_bending.k_ang) * float(self._bend_lever[slot])
        m_dry = float(self.bend_dynamics.blade_mass)
        c_h = 2.0 * self.bend_dynamics.ratio(bool(wet)) * np.sqrt(k_h * m_dry * e * e)
        return arm, e, k_h, c_h, m_dry

    def _add_bend_rows(self, system, rhs, slot, seat, angle, rate, state, rot, omega_abs, omega_hull, known, wet):
        """The bend's row of the coupled system, hands on the handle (``theta_ddot = known``).

        Per blade the centre's normal acceleration is ``g . X_h + l theta_ddot + e phi_ddot + c`` with the blade at
        ``theta + phi`` and its rate ``theta_dot + (e / l) phi_dot`` (the bent blade's own track). In the water the
        blade carries its added mass ``m`` and its dry mass; out of it, the dry mass only. Each of the seat's blades
        adds its share to the one bend row (a sculler's two blades bend alike)::

            [m g g^T] X_h + m e g phi_ddot            = ... - m (c g + w_n h) - m l g theta_ddot   (hull rows)
            m e g^T X_h + (m + m_dry) e^2 phi_ddot    = e F_n - k_h phi - c_h phi_dot - (m + m_dry) e (l theta_ddot)
                                                        - m e c - mdot w_n e                         (bend row)
        """
        n = self.n_oar_states
        row = 6 + n + slot
        arm, e, k_h, c_h, m_dry = self._bend_constants(slot, wet)
        phi, phid = float(self._bend[slot]), float(self._bend_rate[slot])
        angle_b, rate_b = self._blade_track(slot, angle, rate)
        for lock in self.boat.rig.seats[seat].oarlocks:
            system[row, row] += m_dry * e * e
            rhs[row] -= m_dry * e * arm * float(known) + k_h * phi + c_h * phid
            if not wet:
                continue
            # the blade's own track for the geometry and the loads, the gate's for how wet it is (§228)
            mass, _arm, g, c, w_n, h = self._blade_mass_terms(slot, lock, angle_b, rate_b, state, rot, omega_abs,
                                                              omega_hull, gate=(angle, rate))
            mdot = self._blade_mass_now(slot, angle, rate)[1]
            f_n = float(self._blade_loads_arm_rigid(slot, angle_b, rate_b, state, lock, gate=(angle, rate))[0])
            system[:6, :6] += mass * np.outer(g, g)
            rhs[:6] -= mass * (c * g + w_n * h) + mdot * w_n * g + mass * arm * g * float(known)
            system[:6, row] += mass * e * g
            system[row, :6] += mass * e * g
            system[row, row] += mass * e * e
            rhs[row] += e * f_n - mass * e * (c + arm * float(known)) - mdot * w_n * e

    def _add_blade_mass(self, system, rhs, slot, seat, angle, rate, state, rot,
                        omega_abs, omega_hull, known=None):
        """Each of a seat's blades adds its entrained water to the system.

        ``known``: the oar's acceleration when the hands prescribe it; its
        coupling then moves to the right-hand side and the oar row is left alone.
        """
        row = 6 + slot
        for lock in self.boat.rig.seats[seat].oarlocks:
            mass, arm, g, c, w_n, h = self._blade_mass_terms(
                slot, lock, angle, rate, state, rot, omega_abs, omega_hull)
            # water picked up as the blade goes in: -dm/dt w_n along the normal
            mdot = self._blade_mass_now(slot, angle, rate)[1]
            system[:6, :6] += mass * np.outer(g, g)
            rhs[:6] -= mass * (c * g + w_n * h) + mdot * w_n * g
            if known is None:
                system[:6, row] += mass * arm * g
                system[row, :6] += mass * arm * g
                system[row, row] += mass * arm * arm
                rhs[row] -= mass * arm * c + mdot * w_n * arm
            else:
                rhs[:6] -= mass * arm * g * float(known)

    def handle_torques(self, t: float, y, air) -> np.ndarray:
        """Hands on the handle: the handle torque per blade, ``(n_oars, locks)``, N m.

        The constraint's reaction on the angle coordinate (catch positive): the oar's
        own inertia, minus the blade's normal load times its arm, and with blade added
        mass minus the entrained water's normal force ``-m (g . X_h + l phi_ddot + c)``
        times the arm, ``X_h`` solved from the coupled system at this instant.
        ``air``: which oars have their blade out at ``t``.
        """
        n = self.n_oar_states
        y = np.asarray(y, dtype=float)
        state = State.from_vector(y[:STATE_SIZE])
        rate, accel = self._sweep_motion(float(t) - self._stroke_start)
        angle = float(y[STATE_SIZE])
        air = np.asarray(air, dtype=bool)
        locks_max = max(len(self.boat.rig.seats[s].oarlocks) for s in self._seats)
        out = np.zeros((n, locks_max))
        hull_accel = None
        if self.bend_dynamics is not None:
            # the crew holds the inner oar; the blade, its water and the shaft's spring and damper act through the
            # hinge: T = (I_oar - m_blade l^2) theta_ddot - K_ang phi - (l / e) c_h phi_dot (SOURCES §224)
            phi_all, phid_all = self._bend_states(y)
            for slot, seat in enumerate(self._seats):
                wet_now = not air[slot] and angle > self._oars[slot].finish_angle
                arm, e, k_h, c_h, m_dry = self._bend_constants(slot, wet_now)
                inertia = float(getattr(self._oars[slot].inertia, "oar_inertia", 0.0)) - m_dry * arm * arm
                for j, _lock in enumerate(self.boat.rig.seats[seat].oarlocks):
                    out[slot, j] = (inertia * accel - float(self.oar_bending.k_ang) * float(phi_all[slot])
                                    - c_h / float(self._bend_lever[slot]) * float(phid_all[slot]))
            return self._handle_air(t, state, y, air, out)
        if self.blade_added_mass != "none" and not np.all(air):
            saved = self._in_air
            self._in_air = air.copy()
            try:
                system, rhs = self._coupled_system(
                    float(t), state, y[STATE_SIZE:STATE_SIZE + n],
                    y[STATE_SIZE + n:STATE_SIZE + 2 * n])
            finally:
                self._in_air = saved
            hull_accel = solve_accelerations(system, rhs)[:6]
            rot = state.rot_hull_to_abs
            omega_abs = np.asarray(state.omega, dtype=float)
            omega_hull = np.asarray(state.omega_hull, dtype=float)
        for slot, seat in enumerate(self._seats):
            oar = self._oars[slot]
            inertia = float(getattr(oar.inertia, "oar_inertia", 0.0))
            wet = not air[slot] and angle > oar.finish_angle
            for j, lock in enumerate(self.boat.rig.seats[seat].oarlocks):
                torque = inertia * accel
                if wet:
                    f_n, _f_t, arm = self._blade_loads_arm(slot, angle, rate, state, lock)
                    torque -= arm * f_n
                    if hull_accel is not None:
                        mass, arm_m, g, c, w_n, _h = self._blade_mass_terms(
                            slot, lock, angle, rate, state, rot, omega_abs, omega_hull)
                        mdot = self._blade_mass_now(slot, angle, rate)[1]
                        torque += arm_m * (mass * (float(g @ hull_accel) + arm_m * accel + c)
                                           + mdot * w_n)
                out[slot, j] = torque
        return self._handle_air(t, state, y, air, out)

    def _handle_air(self, t, state, y, air, out):
        """The oars' air moment about the pins, held by the crew (``boat.oar_air``; SOURCES sec. 301)."""
        if getattr(self, "_oar_air", None) is None:
            return out
        n = self.n_oar_states
        saved = self._in_air
        self._in_air = np.asarray(air, dtype=bool).copy()
        try:
            return self._oar_air_torques(float(t), state, y[STATE_SIZE:STATE_SIZE + n],
                                         y[STATE_SIZE + n:STATE_SIZE + 2 * n], out)
        finally:
            self._in_air = saved

    def _coupled_derivative(self, t: float, hull, angles, rates):
        state = State.from_vector(hull)
        system, rhs = self._coupled_system(t, state, angles, rates)
        accel = solve_accelerations(system, rhs)
        n = self.n_oar_states
        if self.crew == "handle":
            angle_rate = np.full(n, self._sweep_motion(t - self._stroke_start)[0])
        else:
            angle_rate = np.array([float(rates[k]) if float(angles[k])
                                   > self._oars[k].finish_angle else 0.0
                                   for k in range(n)])
        out = [state.velocity, euler_rates(state.attitude, state.omega), accel[0:3], accel[3:6], angle_rate,
               accel[6:6 + n]]
        if self.bend_dynamics is not None:                         # (phi_dot, phi_ddot): SOURCES §224
            out += [self._bend_rate.copy(), accel[6 + n:6 + 2 * n]]
        return np.concatenate(out)

    # -- measurement ---------------------------------------------------------
    def _stroke_blade_efficiency(self, times, states,
                                 track: str = "blade") -> Optional[float]:
        """One figure of :meth:`_stroke_blade_efficiencies`: ``"blade"`` the
        load-weighted slip ratio (the project's own measure), ``"k07"`` the
        energy efficiency on the gate-angle track (Kleshnev's measurement),
        ``"k07_blade"`` the same energy efficiency on the bent blade's own
        track."""
        got = self._stroke_blade_efficiencies(times, states)
        if track not in got:
            raise ValueError("track is one of %s, got %r" % (", ".join(sorted(got)), track))
        return got[track]

    def _stroke_blade_efficiencies(self, times, states) -> dict:
        """Blade efficiency over one stroke, from the run, three ways.

        ``"blade"``: ``1 - |slip| / |blade speed|`` per sample, weighted by
        blade load -- :meth:`~coxswain.crew.oarlock.BladeModel.efficiency`
        fed the states the boat actually had (the oar angle and rate are the
        integrated states, the water speed is the oarlock's instantaneous
        water-relative speed on the blade normal, the weight the blade force
        the water put on the blade).  The bent blade's own angle and rate.

        ``"k07"``: Kleshnev's definition (Propulsive efficiency of rowing,
        eq. 2-3): ``e_b = (P_h - P_wb) / P_h`` in energy over the drive, with
        the blade track taken from the GATE angle and the oarlock's velocity
        (a rigid oar's track) and the blade force normal to the shaft.  Per
        sample the handle power is ``F_n u`` (``u`` the blade's sweep speed
        about the pin on that track) and the waste ``F_n w`` (``w`` its
        water-relative normal speed), so ``e = 1 - sum(F_n w) / sum(F_n u)``.
        An energy ratio, not an average of ratios: a quasi-static shaft
        stores ``int M dphi`` and returns it by the release, so a bending
        oar's gate-track figure is its blade-track one (``"k07_blade"``) to
        within what the shaft still holds at the release.  That is why the
        published figure can be measured on bending oars.

        Uniform weights in time, which is what a fixed-step run gives.  An
        oar past its finish angle has its blade out and is excluded, as it
        is from the loads.  A value is ``None`` when no blade carried load.
        """
        n = self.n_oar_states
        angles = states[STATE_SIZE:STATE_SIZE + n]
        rates = states[STATE_SIZE + n:STATE_SIZE + 2 * n]
        air = self._air_mask
        history = getattr(self, "_bend_history", None) if self.oar_bending is not None else None
        if history is not None and history.shape[2] != np.asarray(times).size:
            history = None
        saved = (self._bend.copy(), self._bend_rate.copy())
        weighted, total = 0.0, 0.0
        energy = {"k07": [0.0, 0.0], "k07_blade": [0.0, 0.0]}   # [waste, handle]
        for k in range(np.asarray(times).size):
            state = State.from_vector(states[:STATE_SIZE, k])
            if history is not None:                # the bending this sample had (STRUCTURAL_ISSUES S1)
                self._bend[:], self._bend_rate[:] = history[0, :, k], history[1, :, k]
            for slot, seat in enumerate(self._seats):
                oar = self._oars[slot]
                angle, rate = float(angles[slot, k]), float(rates[slot, k])
                if angle <= oar.finish_angle:
                    continue
                if air is not None and air[slot, k]:
                    continue                      # on the sweep, blade out
                # the blade's own angle and rate: the shaft's, plus its bending if any
                b_angle, b_rate = angle, rate
                if self.oar_bending is not None:
                    b_angle += float(self._bend[slot])
                    b_rate += float(self._bend_lever[slot] * self._bend_rate[slot])
                for lock in self.boat.rig.seats[seat].oarlocks:
                    if self.blade_law == "slip":
                        speed = self._lock_speed_on_normal(state, lock, b_angle)
                        load = abs(float(self._blade_loads_arm(slot, angle, rate, state, lock)[0]))
                        if load <= 0.0:
                            continue
                        efficiency = float(oar.blade.efficiency(
                            b_angle, b_rate, speed))
                    else:
                        # Same definition as tier 1, so the two tiers score
                        # against one band: 1 - |normal slip|/|blade speed|,
                        # weighted by the normal load.
                        blade = self._liftdrag[slot]
                        velocity = self._lock_velocity(state, lock)[:2]
                        f_n, _f_t = self._blade_loads(slot, angle, rate,
                                                      state, lock)
                        load = abs(float(f_n))
                        if load <= 0.0:
                            continue
                        w_n, _w_a = blade.relative_velocity(
                            b_angle, b_rate, velocity, int(lock.side))
                        efficiency = _slip_efficiency(w_n, oar.outboard * b_rate)
                    weighted += load * efficiency
                    total += load
                    for key, (a, r) in (("k07", (angle, rate)), ("k07_blade", (b_angle, b_rate))):
                        u = abs(float(oar.outboard) * r)
                        # the oarlock's water-relative velocity on the blade normal, positive toward the bow
                        v_n = self._lock_speed_on_normal(state, lock, a) * float(np.cos(a))
                        slip = u - v_n                      # the blade's water-relative speed on its normal
                        f = load if slip >= 0.0 else -load  # a drag law pushes along the slip
                        energy[key][0] += f * slip
                        energy[key][1] += f * u
        self._bend[:], self._bend_rate[:] = saved
        out = {"blade": weighted / total if total > 0.0 else None}
        for key, (waste, handle) in energy.items():
            out[key] = 1.0 - waste / handle if handle > 0.0 else None
        return out

    # -- running ---------------------------------------------------------------
    def run(self, duration: float, initial_state: np.ndarray = None,
            dt: float = None, method: str = "rk4",
            surge_speed: float = 4.5, on_stroke=None) -> SimulationResult:
        """Integrate for ``duration`` seconds, as the base class does.

        The contract every consumer already uses -- ``steer``,
        ``fit_reduced_model``, the report's settles -- so none of them has
        to know the oar is a state.  ``initial_state`` may be the twelve
        hull states (a boat placed on a path and pointed down it) or the
        full augmented state; the oars are reset to the catch at the start
        of every stroke either way.  Returns an ordinary
        :class:`~coxswain.sim.results.SimulationResult` of the hull states.

        Fixed-step only: the oar resets at every catch and the blade
        switches out at the finish angle, and an adaptive step would step
        across both without knowing.
        """
        if method != "rk4":
            raise ValueError(
                "the dynamic oar needs the fixed-step integrator: it resets "
                "at every catch and switches at the finish angle; got %r"
                % (method,))
        period = float(self.boat.timing.period)
        if dt is None:
            dt = integrators.estimate_step(period)
        n = self.n_oar_states

        if initial_state is None:
            hull = self.initial_state(surge_speed=surge_speed)
        else:
            given = np.asarray(initial_state, dtype=float)
            if given.shape == (STATE_SIZE,):
                hull = given
            elif given.shape == (STATE_SIZE + self._per_oar * n,):
                hull = given[:STATE_SIZE]
            else:
                raise ValueError(
                    "initial state must be the %d hull states or the %d "
                    "augmented ones, got shape %s"
                    % (STATE_SIZE, STATE_SIZE + self._per_oar * n,
                       given.shape))
        y = np.concatenate([hull, self._catch_angles(),
                            np.zeros((self._per_oar - 1) * n)])

        pieces_t, pieces_y = [], []
        t0, stroke = 0.0, 0
        self._crew_jumps = []
        while t0 < duration - 1e-9:
            if on_stroke is not None:
                on_stroke(stroke, self.boat)
            y = self._catch(t0, y, stroke)
            self._stroke_start = t0
            t1 = min(t0 + period, float(duration))
            times, states = self._integrate_stroke((t0, t1), y, dt)
            keep = slice(0, -1) if t1 < duration else slice(None)
            pieces_t.append(times[keep])
            pieces_y.append(states[:STATE_SIZE, keep])
            t0, y = float(times[-1]), states[:, -1]
            stroke += 1

        return SimulationResult(time=np.concatenate(pieces_t),
                                states=np.concatenate(pieces_y, axis=1),
                                boat=self.boat)

    def run_strokes(self, strokes: int, surge_speed: float = 4.0,
                    dt: Optional[float] = None) -> DynamicRun:
        """Integrate stroke by stroke, resetting every oar at each catch."""
        period = float(self.boat.timing.period)
        if dt is None:
            dt = integrators.estimate_step(period)
        n = self.n_oar_states
        y = self.augmented_initial_state(surge_speed)
        t0 = 0.0
        records = []
        rowers = max(len(self._seats), 1)

        self._crew_jumps = []
        for index in range(int(strokes)):
            y = self._catch(t0, y, index)
            self._stroke_start = t0
            times, states = self._integrate_stroke((t0, t0 + period), y, dt)

            speed = np.hypot(states[6], states[7])
            angles = states[STATE_SIZE:STATE_SIZE + n]
            rates = states[STATE_SIZE + n:STATE_SIZE + 2 * n]

            finishes = np.array([oar.finish_angle for oar in self._oars])
            done = np.all(angles <= finishes[:, None] + 1e-12, axis=0)
            finished = bool(done.any())
            drive = float(times[int(np.argmax(done))] - t0) if finished \
                else period

            power = np.zeros_like(times)
            if self.crew == "handle":
                power = self._handle_power(times, states)
            for slot, seat in enumerate(self._seats):
                if self.crew == "handle":
                    break
                n_locks = len(self.boat.rig.seats[seat].oarlocks)
                for k in range(times.size):
                    angle = float(angles[slot, k])
                    if angle <= finishes[slot]:
                        continue
                    if self._air_mask is not None and self._air_mask[slot, k]:
                        continue                  # the sweep, not the rower
                    torque = self._torque(slot, angle,
                                          State.from_vector(
                                              states[:STATE_SIZE, k]),
                                          float(times[k]), float(rates[slot, k]))
                    power[k] += n_locks * abs(torque * float(rates[slot, k]))
            per_rower = float(np.trapezoid(power, times)) / period / rowers
            # Sweep catch: the energy the sweep carried into the water is
            # the rower's work too, or the comparison is at unequal power.
            entry_work = 0.0 if self.crew == "handle" else sum(
                self._entry_energy(slot, angle, rate)
                for slot, when, angle, rate in self.entries
                if t0 - 1e-9 <= when < t0 + period - 1e-9) / rowers
            per_rower += entry_work / period

            mean = float(speed.mean())
            effs = self._stroke_blade_efficiencies(times, states)
            records.append(StrokeRecord(
                index=index, mean_speed=mean, drive_duration=drive,
                finished=finished, handle_power=per_rower,
                surge_swing=float(np.ptp(speed)) / max(mean, 1e-9),
                blade_efficiency=effs["blade"],
                blade_efficiency_k07=effs["k07"],
                blade_efficiency_k07_blade=effs["k07_blade"],
                entry_work=entry_work))
            t0 = float(times[-1])
            y = states[:, -1]

        if self.bend_solve_failures:
            import warnings
            warnings.warn("oar bending: %d steps found no balance and took a bracket end; the bend is not "
                          "solved there (STRUCTURAL_ISSUES S13)" % self.bend_solve_failures, RuntimeWarning)
        return DynamicRun(strokes=records, period=period,
                          last_time=np.asarray(times, dtype=float).copy(),
                          last_speed=np.asarray(speed, dtype=float).copy(),
                          last_states=np.asarray(states, dtype=float).copy())


def simulator_for(boat, **kwargs):
    """The simulator a boat's physics needs.

    A boat stamped with a profile whose oar angle is a dynamic state gets a
    :class:`DynamicOarSimulator`; anything else gets the ordinary
    :class:`~coxswain.sim.simulator.RowingSimulator`, unchanged.  ``kwargs``
    go to the constructor either way.

    A dynamic-oar boat must say how hard its crew pulls, as
    ``boat.handle_watts`` -- handle power per rower, the analogue of
    ``power_scales`` -- and is refused without it.  There is deliberately no
    default: a default wattage would be a number nobody chose, and every
    speed downstream of it would inherit that.
    """
    from .. import physics

    stamp = getattr(boat, "physics_profile", None)
    if stamp is None or not physics.resolve(stamp).uses_dynamic_oar:
        return RowingSimulator(boat, **kwargs)
    watts = getattr(boat, "handle_watts", None)
    if watts is None:
        raise ValueError(
            "boat is stamped %r, whose oar angle is a dynamic state, and "
            "states no crew power: set boat.handle_watts (W per rower) "
            "first -- there is no default" % (stamp,))
    # The profile names the catch and the blade; an explicit argument overrides either.
    profile = physics.resolve(stamp)
    catch = kwargs.pop("catch", profile.catch)
    for name, value in profile.blade_options(boat).items():
        kwargs.setdefault(name, value)
    torque = DynamicOarSimulator.torque_for_power(
        boat, float(watts), catch=catch, blade_law=kwargs["blade_law"],
        blade_span=kwargs.get("blade_span"), blade_coefficients=kwargs.get("blade_coefficients", "cg07"))
    return DynamicOarSimulator(boat, peak_torque=torque, catch=catch,
                               **kwargs)


def _crossflow_face_on(coefficients):
    """The face-on coefficient of a ``"crossflow@<value>"`` or ``"crossflow-normal@<value>"`` name, or ``None``
    for any other name."""
    if not isinstance(coefficients, str) or not coefficients.startswith(("crossflow@", "crossflow-normal@")):
        return None
    try:
        value = float(coefficients.split("@", 1)[1])
    except ValueError:
        return None
    return value if value > 0.0 else None


def _crossflow_tangential(coefficients) -> bool:
    """False for a ``"crossflow-normal@..."`` name: the cross-flow blade without its tangential load."""
    return not (isinstance(coefficients, str) and coefficients.startswith("crossflow-normal@"))


def _resolve_bending(boat, oar_bending, catch, added_mass="none", dynamic=False):
    """The shaft's bending a simulator runs with: the one passed; ``None`` -- the boat's own, if a physics profile
    gave it one (``boat.oar_bending``; SOURCES sec. 217); ``False`` -- the rigid oar. A bending passed explicitly
    under any catch but the sweep is an error; the boat's own is simply not used there (it is updated step by step
    under the sweep catch only).

    Refused with the blade's added mass: the coupled added-mass solve takes the blade's normal acceleration from the
    shaft alone, so on a bending oar it leaves out the bend's own motion (12% of the scale on the handle-mode
    derivative check, 2026-11-03). Pass ``oar_bending=False`` to run the added mass on a rigid oar. ``dynamic``: the
    bend is a dynamic state (``BendDynamics``), whose motion the coupled solve does carry, so the two combine."""
    explicit = oar_bending is not None and oar_bending is not False
    if oar_bending is None:
        oar_bending = getattr(boat, "oar_bending", None)
    if oar_bending is False or oar_bending is None:
        return None
    if catch != "sweep":
        if explicit:
            raise ValueError("oar bending is updated step by step under the sweep catch only; catch=%r" % (catch,))
        return None
    if added_mass != "none" and not dynamic:
        raise ValueError("the blade added mass (%r) is solved for a rigid oar and this one bends (%s); pass "
                         "oar_bending=False to run the added mass rigid" % (
                             added_mass, "passed" if explicit else "the boat's own, from its physics profile"))
    return oar_bending


def _match_key(boat, watts, catch, blade_law, added_mass="none",
               blade_span=None, coefficients="cg07", depth=None, bending=None, blade=None,
               handle_fv=None) -> tuple:
    """Everything a matched sweep-catch torque depends on, as a cache key.

    Two boats share a torque only if they would row the same stroke: same
    hull shape, hull and crew mass, timing, per-seat power, rig geometry,
    physics stamp, wave model and water depth.  The hull shape was missing
    until 2026-09-13, so two boats differing only in their offsets -- a hull
    study -- shared one matched torque.
    """
    # The pull's shape sets how much work a given peak torque does, so two
    # boats that differ only in it need different torques.  Missing until
    # 2026-09-13: a "cr06" study boat was handed the default shape's torque
    # and rowed 11% above its stated power.
    force = getattr(boat, "force_profile", None)
    pull = tuple(repr(getattr(force, field, None))
                 for field in ("shape", "peak_shift", "shift_per_spm",
                               "reference_rate"))
    offsets = getattr(boat, "offsets", None)
    hull = ()
    if offsets is not None:
        hull = tuple(np.asarray(getattr(offsets, field), dtype=float).tobytes()
                     for field in ("station", "beam", "depth")
                     if getattr(offsets, field, None) is not None)
    # Oar mass sets the oar's inertia about the lock, which the sweep and the
    # drive both carry, and ``total_mass`` does not include it.  Missing
    # until 2026-09-14, when the scull was found to inherit the sweep oar's
    # 2.7 kg against [CR06]'s measured 1.2 kg (TRACKING).
    rig = []
    for seat in boat.rig.seats:
        for lock in seat.oarlocks:
            oar = lock.oar
            rig.append((int(lock.side),
                        tuple(np.round(np.asarray(lock.position, float), 9)),
                        float(oar.inboard), float(oar.outboard),
                        float(getattr(oar, "blade_length", 0.0)),
                        float(getattr(oar, "mass", 0.0)),
                        # the blade's area sets its load and a measured centre of mass the oar's inertia: both
                        # were missing from the key until 2026-11-23 (STRUCTURAL_ISSUES S1; SOURCES §260)
                        float(getattr(oar, "blade_area", 0.0)),
                        float(oar.centre_of_mass_offset)))
    # How the crew moves: the sweep carries the crew's momentum in, so two
    # crews of one mass that move differently need different torques.
    # Missing until 2026-09-26, when a research boat with the corrected leg
    # placement (SOURCES sec. 157) was handed the legacy crew's torque.  The
    # same gap let crews of equal mass but different stature share one.
    crew = tuple(member.rower.kinematics_signature()
                 for member in getattr(boat, "crew", ()))
    # The fins and the Munk moment: the settle is driven straight, but the rig's
    # yaw bias still loads the fins, and their induced drag is on the speed.  The
    # roll friction form changes the roll energy lost.  All three are switched by
    # a profile and none were in the key (fin law and Munk factor 2026-09-29, and
    # roll friction, SOURCES sec. 166, had been missing since it went in).
    fins = tuple((surface.lift_model, float(surface.reflection),
                  float(surface.crossflow_coefficient), float(surface.span),
                  float(surface.chord), float(surface.taper_ratio),
                  float(surface.sweep),
                  tuple(np.round(np.asarray(surface.position, float), 9)))
                 for surface in getattr(boat, "appendages", ()))
    from ..hydro.addedmass import DEFAULT_MUNK_FACTOR
    munk = float(getattr(boat, "munk_factor", DEFAULT_MUNK_FACTOR))
    roll = str(getattr(boat, "roll_friction", "legacy"))
    shallow = getattr(boat, "shallow", None)
    return (str(boat.name), hull, pull, float(boat.timing.period),
            float(boat.timing.drive_fraction), round(float(boat.total_mass), 9),
            tuple(np.round(np.asarray(boat.power_scales, float), 12)),
            tuple(rig), getattr(boat, "physics_profile", None),
            type(getattr(boat, "wave_table", None)).__name__,
            float(getattr(shallow, "depth", float("inf"))),
            float(watts), str(catch), str(blade_law), crew, str(added_mass),
            None if blade_span is None else float(blade_span), str(coefficients),
            None if depth is None else depth.key(), fins, munk, roll,
            # the shaft's bending changes the stroke, so it changes the matched torque (2026-10-27)
            None if bending is None else (float(bending.k_ang), float(bending.hinge_inboard_of_root)),
            None if blade is None else repr(blade),
            # the crew's force-velocity changes the pull, so the matched torque (2026-11-05)
            None if handle_fv is None else handle_fv.key(),
            # still air charged in full changes the drag, so the matched torque (2026-12-08, SOURCES sec. 297)
            bool(getattr(boat, "charge_still_air", False)),
            # each oar's own air load in place of the lump's share (2026-12-08, SOURCES sec. 301)
            bool(getattr(boat, "oar_air", False)))
