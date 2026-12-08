"""The 6-DOF simulator.

Assembles Formaggia et al. eq. (14), generalised to six degrees of
freedom, and integrates it.  Every term is active: unlike the legacy
implementation, no moment is commented out.

Right-hand side
---------------
Force (absolute frame)::

    F = crew reaction (transport terms)
      + (r_h/L) sum F_o          oar thrust through the lever
      + buoyancy                  from the wetted-surface integral
      + M_t g                     gravity on hull and crew
      + hull resistance
      + appendage forces

Moment about ``G_h`` (absolute frame)::

    M = crew reaction moment
      + sum (x_o - x_h + (r_h/L) x_h) x F_o
      + hydrostatic moment
      + crew weight moment        sum m_ij r_ij x g
      + appendage moments
      - omega x (I omega)         gyroscopic

Left-hand side is the coupled mass matrix from
:func:`coxswain.core.rigid_body.assemble_mass_matrix`.

Frames
------
The dynamics are in the absolute frame, as the paper's are.  Hydrodynamic
forces are naturally hull-frame and are rotated once, on the way out.
The one thing this module must never do is add a hull-frame vector to an
absolute-frame one; every local variable therefore carries a ``_hull`` or
``_abs`` suffix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..boats.boat import Boat
from ..core import integrators
from ..core.frames import (abs_to_hull, cross3, euler_rates, hull_to_abs,
                           rotate_inertia_to_abs)
from ..core.rigid_body import (
    MovingMassField,
    assemble_mass_matrix,
    gyroscopic_moment,
    moving_mass_reaction,
    solve_accelerations,
)
from ..core.state import STATE_SIZE, State
from ..crew.balance import BalanceRig
from ..crew.oarlock import hull_load, oar_force
from ..hydro.appendages import surface_load
from ..hydro.resistance import hull_resistance
from .control import Coxswain
from .results import SimulationResult
from ..hydro.addedmass import DEFAULT_MUNK_FACTOR

__all__ = ["RowingSimulator", "ForceBreakdown", "GRAVITY"]

GRAVITY = 9.81


@dataclass
class ForceBreakdown:
    """Per-source forces and moments, for diagnosis and for the tests."""

    crew_force: np.ndarray
    crew_moment: np.ndarray
    oar_force: np.ndarray
    oar_moment: np.ndarray
    buoyancy_force: np.ndarray
    buoyancy_moment: np.ndarray
    gravity_force: np.ndarray
    gravity_moment: np.ndarray
    resistance_force: np.ndarray
    resistance_moment: np.ndarray
    appendage_force: np.ndarray
    appendage_moment: np.ndarray
    gyroscopic: np.ndarray
    resistance_detail: dict

    def total_force(self) -> np.ndarray:
        return (self.crew_force + self.oar_force + self.buoyancy_force
                + self.gravity_force + self.resistance_force
                + self.appendage_force)

    def total_moment(self) -> np.ndarray:
        return (self.crew_moment + self.oar_moment + self.buoyancy_moment
                + self.gravity_moment + self.resistance_moment
                + self.appendage_moment + self.gyroscopic)

    def generalised(self) -> np.ndarray:
        return np.concatenate([self.total_force(), self.total_moment()])


class RowingSimulator:
    """Integrates a :class:`~coxswain.boats.boat.Boat` in six degrees of
    freedom.

    Parameters
    ----------
    boat:
        The boat to simulate.
    rudder:
        Callable ``(t, state) -> deflection`` in radians, or ``None`` for a
        centred rudder.  This is the hook a steering controller -- and
        later a trajectory optimiser -- plugs into.
    water_level:
        Still-water surface height in the absolute frame.
    """

    def __init__(self, boat: Boat, coxswain: Optional[Coxswain] = None,
                 rudder: Optional[Callable[[float, State], float]] = None,
                 water_level: float = 0.0, gravity: float = GRAVITY,
                 course=None, wind=None, aero=None, blade_contact=None,
                 added_mass=True, munk_factor: Optional[float] = None,
                 fast: bool = False):
        self.boat = boat
        #: Geometry linking the crew's balance effort to the hull load.
        #: Sweep rigs make this more than a roll couple; see
        #: :mod:`coxswain.crew.balance`.
        self.balance_rig = BalanceRig.from_boat(boat)
        # Compiled wetted-surface sweep.  Off by default: it sums in a
        # different order than numpy and so is not bit-identical, and the
        # studies are held to exact reproducibility.  The real-time loop
        # turns it on, and ``tests/test_kernels.py`` holds the two paths
        # to round-off of each other so they cannot drift apart.
        if fast:
            # Only when there is actually a compiled kernel to route to.
            #
            # ``use_fast`` sends the wetted-surface sweep to
            # ``_hullkernel.submerged_kernel``, which without Numba is the
            # plain-Python reference: a loop over every panel, and far
            # slower than the vectorised NumPy path it was meant to beat.
            # So asking for speed on a machine with no Numba bought the
            # slowest of the three options.  The packaged build does ship
            # Numba, but nothing guarantees an installed copy has it, and
            # a flag called ``fast`` should never select the slow path.
            from ..hydro._hullkernel import HAVE_NUMBA

            boat.mesh.use_fast = bool(HAVE_NUMBA)
        self.coxswain = Coxswain() if coxswain is None else coxswain
        if rudder is not None:
            self.coxswain.rudder_override = rudder
        self.water_level = float(water_level)
        self.gravity = float(gravity)
        #: Hull added mass.  Entrained water, by strip theory; in sway and
        #: yaw it is comparable to the boat itself, so leaving it out makes
        #: the boat several times too easy to turn.  Pass
        #: ``added_mass=False`` to recover the old behaviour, or an
        #: :class:`~coxswain.hydro.addedmass.AddedMass` to override it.
        #: Strength of the added-mass Munk moment, 0 to 1.  Off by
        #: default and deliberately so; see
        #: :meth:`coxswain.hydro.addedmass.AddedMass.coriolis`.
        # ``None``: the boat's own, which a physics profile may set, else the default.
        if munk_factor is None:
            munk_factor = getattr(boat, "munk_factor", DEFAULT_MUNK_FACTOR)
        self.munk_factor = float(munk_factor)
        from ..hydro.crossflow import CrossFlowHull
        from ..hydro.heaveflow import HeaveFlowHull
        from ..hydro.radiation import StripDamping
        #: Station table for the distributed cross-flow integral.
        self._cross_flow = CrossFlowHull(boat.offsets)
        self._heave_flow = HeaveFlowHull(boat.offsets)
        self._strip_damping = StripDamping(
            boat.offsets, roll_friction=getattr(boat, "roll_friction", "legacy"))
        self._heave_frequency = None
        self._damping_matrix = None
        if added_mass is True:
            from ..hydro.addedmass import AddedMass
            self._added_mass = AddedMass.from_offsets(
                boat.offsets, rho=boat.water.density)
        elif added_mass in (False, None):
            self._added_mass = None
        else:
            self._added_mass = added_mass
        #: Optional :class:`~coxswain.river.course.Course`.  When set, the
        #: water depth and current are looked up at the boat's position
        #: every step instead of being uniform, which is what makes a river
        #: different from a buoyed course.
        self.course = course
        #: True wind field, absolute frame, or ``None`` for still air.
        self.wind = wind
        #: Aerodynamic force model.  Calibrated from the boat when a wind
        #: field is supplied, so that aero drag is the published fraction
        #: of total resistance in still air (see coxswain.hydro.wind).
        # Aero always runs -- still air is not zero drag, it is drag at the
        # boat's own speed, about 5% of the total for an eight.  It used to
        # be built only when a wind field was attached, which meant the
        # calibration silently absorbed still-air aero into the water
        # resistance; the oarlock forces have been re-bisected with this
        # on.  Pass ``aero=False`` to disable it, which the recalibration
        # script does to measure the baseline.
        if aero is False:
            aero = None
        elif aero is None:
            from ..hydro.wind import AeroModel
            aero = AeroModel.calibrate(boat)
        self.aero = aero
        #: Blades touching the water on the recovery.  ``None`` keeps the
        #: old assumption that they are always clear -- which is the intent
        #: of good rowing, but not what always happens, and the difference
        #: is what gives roll error a cost in seconds.
        self.blade_contact = blade_contact
        self._shallow_cache = (None, None)
        self._crew_cache = (None, None)
        self._hand_cache = (None, None)
        #: ``"rk4"`` (default, and the studies' method) or ``"heun"``,
        #: which the trainer's low tiers use; see
        #: :func:`coxswain.core.integrators.heun_step`.
        self.scheme = "rk4"
        #: True when the boat carries a dynamic-oar profile stamp and this is
        #: the ordinary simulator: its prescribed oar block must then refuse
        #: to run, or it would simulate the shipped oar under a research
        #: label.  A subclass that replaces ``_oar_loads`` is not refused.
        #: See :meth:`_oar_loads`.
        self._refuse_prescribed_oar = False
        stamp = getattr(self.boat, "physics_profile", None)
        if (stamp is not None
                and type(self)._oar_loads is RowingSimulator._oar_loads):
            from .. import physics as _physics
            self._refuse_prescribed_oar = bool(
                _physics.resolve(stamp).uses_dynamic_oar)

    def _blade_efficiency(self, t: float, state: State, blade) -> float:
        """Instantaneous blade efficiency, from slip and water depth.

        Replaces the fixed ``blade_efficiency`` factor with the value
        implied by [CR06]'s slip model at this oar angle, oar rate and boat
        speed, scaled by the depth of water around the blade.

        Off the drive the blade is out of the water and the oarlock force
        is zero anyway, so the value there is immaterial; it is clamped to
        keep the product well behaved.
        """
        boat = self.boat
        angle = float(boat.oar_sweep(t, boat.timing))
        rate = float(boat.oar_sweep.rate(t, boat.timing))
        speed = float(state.velocity_hull[0])

        efficiency = float(blade.efficiency(angle, rate, speed))

        depth = None
        if self.course is not None:
            depth = float(self.course.depth_at(state.position[0],
                                               state.position[1]))
        elif np.isfinite(boat.shallow.depth):
            depth = float(boat.shallow.depth)

        # Blockage only -- deliberately *not* ``depth_factor``, which also
        # carries ``immersion_factor``.  The constant this replaces is a
        # measured *total* blade efficiency at nominal cover, so it already
        # absorbs the immersion loss; multiplying it back in charges for it
        # twice.  That double count is what cost 14% of boat speed in the
        # first attempt (SOURCES section 7).  A caller who wants to study
        # blade depth passes ``blade_cover`` explicitly and then owns the
        # bookkeeping.
        if depth is not None and depth > blade.blade_width:
            efficiency *= blade.blockage_factor(depth)
        cover = getattr(self.boat, "blade_cover", None)
        if cover is not None:
            efficiency *= blade.immersion_factor(cover)

        return float(np.clip(efficiency, 0.0, 1.0))

    def _shallow_at(self, position: np.ndarray):
        """Shallow-water model for the depth under the boat right now.

        Cached on depth quantised to 1 cm: the correction varies smoothly
        with depth, a shell moves a few metres per step, and rebuilding the
        model every evaluation would dominate the derivative cost for no
        change in the answer.
        """
        from ..hydro.shallow import ShallowWaterModel

        depth = float(self.course.depth_at(position[0], position[1]))
        key = round(depth, 2)
        cached_key, cached_model = self._shallow_cache
        if cached_key == key:
            return cached_model

        template = self.boat.shallow
        model = ShallowWaterModel(
            depth=key,
            max_amplification=template.max_amplification,
            subcritical_limit=template.subcritical_limit,
            supercritical_relax=template.supercritical_relax,
            gravity=template.gravity,
        )
        self._shallow_cache = (key, model)
        return model

    def _rig_arrays(self, boat):
        """The rig as arrays, built once per boat and kept."""
        cached = self.__dict__.get("_rig_cache")
        if cached is not None and cached[0] is boat.rig:
            return cached[1]
        seat, side, position, gearing, effective = [], [], [], [], []
        for seat_index, s_ in enumerate(boat.rig.seats):
            for lock in s_.oarlocks:
                seat.append(seat_index)
                side.append(int(lock.side))
                position.append(np.asarray(lock.position, dtype=float))
                gearing.append(float(lock.oar.gearing))
                effective.append(float(lock.oar.effective_gearing))
        arrays = {"seat": np.asarray(seat, dtype=int),
                  "side": np.asarray(side, dtype=int),
                  "position": np.asarray(position, dtype=float).reshape(-1, 3),
                  "gearing": np.asarray(gearing, dtype=float),
                  "effective_gearing": np.asarray(effective, dtype=float)}
        self.__dict__["_rig_cache"] = (boat.rig, arrays)
        return arrays

    def crew_field(self, t: float, exact: bool = False):
        """Cached crew evaluation.

        ``exact`` bypasses both the stroke table and this cache: the
        research paths that fit spectral series to the crew field want
        the analytic chain, not an interpolation of it.

        The derivative needs the crew field twice -- once to build the
        mass matrix and once for the reaction forces -- and evaluating 97
        segment jets is the second most expensive thing per step after the
        hull integral.  Both calls are at the same ``t``, so a
        single-entry cache halves the cost.
        """
        if exact:
            return self.boat.crew_field(t, exact=True)
        key, value = self._crew_cache
        if key is not None and key == t:
            return value
        value = self.boat.crew_field(t)
        self._crew_cache = (t, value)
        return value

    def hand_positions(self, t: float, exact: bool = False) -> np.ndarray:
        """Cached per-seat hand positions, for the oar moment arms."""
        if exact:
            return self.boat.hand_positions(t, exact=True)
        key, value = self._hand_cache
        if key is not None and key == t:
            return value
        value = self.boat.hand_positions(t)
        self._hand_cache = (t, value)
        return value

    def _oar_loads(self, t: float, state: State):
        """Force and moment the oars put on the hull, both in the hull frame.

        A seam, not a change.  This is the prescribed-force block that used
        to sit inline in :meth:`breakdown`, moved verbatim so that a research
        simulator can replace how the oars load the hull without copying
        the other four hundred lines of the force assembly.  The shipped
        path must be bit-identical across the move, and
        ``tests/test_stepwise.py`` holds it to the golden trajectory.

        Refuses a boat stamped with a dynamic-oar profile.  Every consumer
        that builds a boat through a profile and then simulates it -- the
        scorecard, the report -- reaches the oars through here, so one
        check covers them all, and it fires only when the prescribed force
        is actually about to be applied: building the simulator to read a
        trim state or a drag table is still allowed.
        """
        if getattr(self, "_refuse_prescribed_oar", False):
            raise RuntimeError(
                "this boat is stamped with physics profile %r, whose oar "
                "angle is a dynamic state, but it is being run through the "
                "PRESCRIBED oar block -- which would silently simulate the "
                "shipped oar under a research label. Use "
                "coxswain.sim.dynamic_oar.DynamicOarSimulator."
                % getattr(self.boat, "physics_profile", None))
        boat = self.boat
        oar_force_hull = np.zeros(3)
        oar_moment_hull = np.zeros(3)
        hands = self.hand_positions(t)
        blade = getattr(boat, "blade_model", None)
        gearing_scale = 1.0
        if blade is not None:
            # The rower pulls what they pull; how much of it moves the boat
            # depends on how much the blade slips.  Replacing the fixed
            # blade_efficiency with the instantaneous value makes that
            # depend on boat speed and on the depth of water around the
            # blade, which is the whole point of carrying a depth field.
            gearing_scale = self._blade_efficiency(t, state, blade)

        # The coxswain's second control: pressure on one side.  Applied
        # symmetrically so it is a pure yaw couple and adds no net thrust.
        split = self.coxswain.split(t, state)

        # What an unset boat costs before anybody catches a crab.
        #
        # A blade already under water when the catch arrives went in
        # early, and the oar swept angle in that time which the drive
        # never gets back -- so the stroke starts short.  In the
        # coxswain's own words: once the blade is in the water they have
        # to go with it and drive, so an unset boat gives earlier drives
        # and not full extension.
        #
        # This is the half of the blade-contact model that had no
        # consumer at all.  The skim DRAG was already wired below; the
        # lost length was computed by nothing.  It is the more important
        # of the two, because feathering makes the drag nearly free and
        # makes no difference at all to this: the length is set by the
        # heel, and it is why an unset boat is slow on a clean stroke.
        length_fraction = 1.0
        if self.blade_contact is not None:
            oar_rate = float(boat.oar_rate_at(t))
            length_fraction = float(self.blade_contact.length_fraction(
                float(state.roll), oar_rate, boat.oar_sweep.total_sweep,
                timing=boat.timing))

        # Every oar at once.  The rig's geometry -- which seat each lock
        # belongs to, its side, position and gearing -- does not change
        # during a run, so it is gathered into arrays the first time and
        # kept on the simulator; per evaluation what remains is one
        # table gather, a few array products and one batched cross.
        rig = self._rig_arrays(boat)
        phases = boat.phase_offsets
        period = boat.timing.period
        times = t - np.asarray(phases, dtype=float)[rig["seat"]] * period
        applied = boat.oar_forces_at(times, rig["side"])           # (n, 3)
        gain = np.asarray(boat.power_scales, dtype=float)[rig["seat"]]
        if split != 0.0:
            gain = gain * np.array([self.coxswain.side_gain(split, int(sd))
                                    for sd in rig["side"]])
        applied = applied * (gain * length_fraction)[:, None]
        gearing = (rig["gearing"] * gearing_scale if blade is not None
                   else rig["effective_gearing"])
        hand = hands[rig["seat"]]                                   # (n, 3)
        lever = rig["position"] - hand + gearing[:, None] * hand
        oar_force_hull = oar_force_hull + (gearing[:, None] * applied).sum(axis=0)
        oar_moment_hull = oar_moment_hull + np.cross(lever, applied).sum(axis=0)
        return oar_force_hull, oar_moment_hull

    # -- force assembly ---------------------------------------------------
    def breakdown(self, t: float, state: State) -> ForceBreakdown:
        """Every force and moment acting, in the absolute frame."""
        boat = self.boat
        rot = hull_to_abs(state.attitude)
        gravity_abs = np.array([0.0, 0.0, -self.gravity])

        # -- crew: prescribed motion in the hull frame -------------------
        mass, position_hull, velocity_hull, acceleration_hull = \
            self.crew_field(t)
        field_abs = MovingMassField(
            mass=mass, position=position_hull, velocity=velocity_hull,
            acceleration=acceleration_hull,
        ).to_abs(rot)
        crew_force, crew_moment = moving_mass_reaction(field_abs, state.omega)

        # -- gravity: on the whole system, moment from the crew offsets --
        gravity_force = boat.total_mass * gravity_abs
        gravity_moment = cross3(field_abs.position,
                                mass[:, None] * gravity_abs).sum(axis=0)

        # -- oars ---------------------------------------------------------
        oar_force_hull, oar_moment_hull = self._oar_loads(t, state)

        # -- hydrostatics -------------------------------------------------
        submerged = boat.mesh.submerged(
            state.position, state.attitude, rho=boat.water.density,
            gravity=self.gravity, water_level=self.water_level,
        )

        # -- water-relative motion ----------------------------------------
        # Hydrodynamic forces depend on motion through the *water*; the
        # crew's inertial reactions and the trajectory are in the ground
        # frame.  With a current those are different vectors, and mixing
        # them is the same class of error as mixing hull and absolute
        # frames.
        shallow = boat.shallow
        velocity_hull = state.velocity_hull
        if self.course is not None:
            current_abs = self.course.current_at(state.position[0],
                                                 state.position[1])
            if np.any(current_abs):
                velocity_hull = abs_to_hull(state.attitude) @ (
                    state.velocity - current_abs)
            shallow = self._shallow_at(state.position)

        # -- resistance and appendages (hull frame) -----------------------
        resistance_hull, detail = hull_resistance(
            velocity_hull, submerged, boat.length, boat.water,
            boat.resistance, shallow,
            # Michell's integral, tabulated once, if the boat carries one.
            # Without this the flag reached the bookkeeping and not the
            # boat: a validation could match a Michell-computed power
            # against a constant-coefficient simulation and report the
            # comparison as though both halves had used the same physics.
            wave_table=getattr(boat, "wave_table", None),
        )
        # Distributed cross-flow drag.
        #
        # The lateral force above is computed from the uniform sideslip,
        # and the hull's yaw moment used to be set to zero outright -- all
        # yaw damping came from the skeg and rudder.  That is survivable
        # only while the hull has no Munk moment either; with the Munk
        # moment present and nothing opposing it, an eight yawed 3 degrees
        # off course reaches 285 degrees within ten strokes.
        #
        # Charging each strip the drag of its *local* lateral velocity
        # ``v + x r`` recovers both the sway force -- identically, at zero
        # yaw rate -- and the yaw damping, which is what actually holds a
        # hull straight.  See :mod:`coxswain.hydro.crossflow`.
        resistance_moment_hull = np.zeros(3)
        immersion = 1.0
        design_area = self._cross_flow.lateral_area
        if design_area > 0.0:
            immersion = float(submerged.lateral_area) / design_area
        sway_force, yaw_moment = self._cross_flow.load(
            velocity_hull[1], float(state.omega_hull[2]),
            boat.water.density, boat.resistance.cross_flow_lateral,
            immersion,
        )
        # replace the lumped lateral term rather than adding to it
        resistance_hull[1] = sway_force
        resistance_moment_hull[2] = yaw_moment

        # The same thing again, in the vertical plane, where it had never
        # been done.  The heave force was lumped at the origin, and a
        # force at the origin exerts no moment about it, so the hull had
        # **no pitch damping at all**.
        #
        # A coxed four at rate 30 went unstable on that: the response was
        # at 0.867 Hz, no harmonic of the 0.5 Hz stroke, so it was the
        # boat's own heave/pitch mode growing unopposed -- 25 degrees of
        # pitch and 1.5 m of heave over a race leg.  Rates 30 and 32
        # diverged and 18, 22, 26, 28, 36 did not, and a resonance that
        # narrow is itself the symptom: a real hull's pitch response is
        # broad because it is well damped.
        #
        # The linear radiation term matters as much as the moment does.
        # Quadratic damping goes as ``w|w|`` and so dies faster than the
        # energy going in as the amplitude falls, leaving small motions
        # effectively undamped.  See :mod:`coxswain.hydro.heaveflow`.
        plan_design = self._heave_flow.plan_area
        vertical_immersion = 1.0
        if plan_design > 0.0:
            vertical_immersion = float(submerged.plan_area) / plan_design
        heave_force, pitch_moment = self._heave_flow.load(
            velocity_hull[2], float(state.omega_hull[1]),
            boat.water.density, boat.resistance.cross_flow_vertical,
            vertical_immersion,
        )
        resistance_hull[2] = heave_force
        resistance_moment_hull[1] = pitch_moment

        # Linear damping, from potential flow in all six degrees of
        # freedom at once.  The quadratic terms above are viscous and
        # dominate at large amplitude; this is what actually damps small
        # motions, and without it a mode with any energy going into it
        # grows unopposed.  See :mod:`coxswain.hydro.radiation`.
        linear = self.damping_matrix.copy()
        # Ikeda's roll lift is linear in forward speed and independent of
        # roll frequency, so it belongs here against the speed the boat
        # actually has, not frozen into the cached matrix.  At 4 m/s it
        # is the largest roll damping term there is; at rest it is zero
        # and only Kato friction remains, which is why a stationary shell
        # is so much harder to balance than a moving one.
        linear[3, 3] = linear[3, 3] + self._strip_damping.roll_lift(
            float(velocity_hull[0]), boat.water.density)
        if self._strip_damping.roll_friction_form == "kato":
            # Schmitke's forward-speed factor on Kato's friction, per step like the lift;
            # the cached matrix holds the zero-speed part at the same frequency.
            strip, omega = self._strip_damping, self._roll_frequency
            linear[3, 3] = linear[3, 3] + (
                strip.roll_friction(omega, np.radians(2.0), boat.water.density,
                                    speed=float(velocity_hull[0]))
                - strip.roll_friction(omega, np.radians(2.0), boat.water.density))
        rates = np.concatenate([velocity_hull, np.asarray(state.omega_hull)])
        # Surge is deliberately zero in the matrix: the longitudinal wave
        # making is already Michell's integral above, and adding a
        # radiation term here would count it twice.
        load = -linear @ rates
        resistance_hull = resistance_hull + load[:3]
        resistance_moment_hull = resistance_moment_hull + load[3:]

        deflection = float(self.coxswain.rudder(t, state))
        appendage_force_hull = np.zeros(3)
        appendage_moment_hull = np.zeros(3)
        yaw_rate_hull = float(state.omega_hull[2])
        for surface in boat.appendages:
            force, moment = surface_load(
                surface, velocity_hull, yaw_rate_hull, deflection,
                boat.water,
            )
            appendage_force_hull += force
            appendage_moment_hull += moment

        # -- wind ----------------------------------------------------------
        # Five-sixths of aerodynamic drag is crew and oars, not hull, so it
        # acts above the waterline and outboard: a crosswind is a roll and
        # yaw moment as well as a drag.  See coxswain.hydro.wind.
        if self.aero is not None:
            if self.wind is not None:
                true_wind = self.wind.at(float(state.position[0]),
                                         float(state.position[1]), t)
            else:
                true_wind = np.zeros(3)
            # The EXCESS over still air, not the whole aerodynamic load.
            #
            # The resistance coefficients were fitted to measured totals
            # from real boats with real crews in real air, so the
            # still-air share is already inside them.  Adding the whole
            # aero load on top charges it twice: it put an eight 9%
            # above the reference it was fitted to, while against Holt's
            # measured races the model is already too slow.
            #
            # What is genuinely missing is the difference the weather
            # makes.  In a calm this contributes exactly nothing.
            #
            # ``boat.charge_still_air`` (a research what-if, SOURCES sec.
            # 297): a hull built from water-only terms (ITTC friction,
            # Michell's wave) has no still air inside it, so the still-air
            # load is charged as well, symmetric (oars on both sides: no
            # yaw moment in a calm).  Off unless a profile or study sets
            # it; the shipped game never does.
            wind_force, wind_moment = self.aero.excess_loads(
                true_wind, state.velocity, rot)
            if getattr(boat, "charge_still_air", False):
                still_force, still_moment = self.aero.loads(
                    np.zeros(3), state.velocity, rot, symmetric=True)
                wind_force = wind_force + still_force
                wind_moment = wind_moment + still_moment
            appendage_force_hull = appendage_force_hull + wind_force
            appendage_moment_hull = appendage_moment_hull + wind_moment

        # -- blades touching the water, on the recovery only ---------------
        # During the drive the blade is meant to be in the water and the oar
        # model already accounts for it.  On the recovery it is a fault, and
        # an expensive one: at two degrees of heel eight blades drag more
        # than the hull does.  The same contact is a powerful stabiliser --
        # about twenty-five times the crew's own recovery authority -- which
        # is the trade a crew makes when the boat is unset.
        if self.blade_contact is not None:
            phase = boat.timing.phase(t)
            if phase >= boat.timing.drive_fraction:
                contact_drag, contact_roll = self.blade_contact.loads(
                    float(state.roll), float(state.velocity_hull[0]))
                appendage_force_hull = appendage_force_hull + np.array(
                    [contact_drag, 0.0, 0.0])
                appendage_moment_hull = appendage_moment_hull + np.array(
                    [contact_roll, 0.0, 0.0])

        # -- crew balance, applied through the riggers --------------------
        # Not a pure couple.  The crew balance by changing handle height,
        # which loads each oar as a lever and puts a vertical force at its
        # rigger.  Handle-height trim is equal and opposite across the
        # boat, so the net *force* does cancel -- but in a conventionally
        # rigged sweep boat the two sides' riggers sit a seat apart
        # longitudinally, so the same forces carry a pitch couple of about
        # 0.72 of the roll couple.  See coxswain.crew.balance.
        balance_force, balance_moment = self.balance_rig.loads(
            self.coxswain.roll_moment(state, t))
        appendage_force_hull = appendage_force_hull + np.array(balance_force)
        appendage_moment_hull = appendage_moment_hull + np.array(
            balance_moment)

        # -- gyroscopic ---------------------------------------------------
        inertia_abs = rotate_inertia_to_abs(boat.hull_inertia, state.attitude)
        gyro = gyroscopic_moment(inertia_abs, state.omega)

        # Added-mass Coriolis, the Munk moment among it.  Grouped with the
        # appendages because both are hull-frame hydrodynamic loads and
        # because they are the two things that decide whether the boat
        # holds a line: the Munk moment pushes it broadside, the skeg and
        # rudder push back.
        munk_force = np.zeros(3)
        munk_moment = np.zeros(3)
        if self._added_mass is not None:
            load = self._added_mass.coriolis(rot.T @ state.velocity,
                                             rot.T @ state.omega,
                                             munk_factor=self.munk_factor)
            munk_force, munk_moment = load[0:3], load[3:6]

        return ForceBreakdown(
            crew_force=crew_force,
            crew_moment=crew_moment,
            oar_force=rot @ oar_force_hull,
            oar_moment=rot @ oar_moment_hull,
            buoyancy_force=submerged.buoyancy_force,
            buoyancy_moment=submerged.buoyancy_moment,
            gravity_force=gravity_force,
            gravity_moment=gravity_moment,
            resistance_force=rot @ resistance_hull,
            resistance_moment=rot @ resistance_moment_hull,
            appendage_force=rot @ (appendage_force_hull + munk_force),
            appendage_moment=rot @ (appendage_moment_hull + munk_moment),
            gyroscopic=gyro,
            resistance_detail=detail,
        )

    def mass_matrix(self, t: float, state: State) -> np.ndarray:
        boat = self.boat
        rot = hull_to_abs(state.attitude)
        mass, position_hull, _, _ = self.crew_field(t)
        return assemble_mass_matrix(
            total_mass=boat.total_mass,
            inertia_abs=rotate_inertia_to_abs(boat.hull_inertia,
                                              state.attitude),
            mass=mass,
            position=position_hull @ rot.T,
            added_mass_abs=self._added_mass_abs(rot),
        )

    def _added_mass_abs(self, rot: np.ndarray) -> np.ndarray:
        """Hull added mass, rotated from the hull frame to the absolute one.

        The matrix is body-fixed -- it is a property of the hull's shape --
        so each 3x3 block transforms as ``R A R^T``.
        """
        if self._added_mass is None:
            return None
        a = self._added_mass.matrix
        out = np.zeros((6, 6))
        out[0:3, 0:3] = rot @ a[0:3, 0:3] @ rot.T
        out[3:6, 3:6] = rot @ a[3:6, 3:6] @ rot.T
        block = rot @ a[0:3, 3:6] @ rot.T
        out[0:3, 3:6] = block
        out[3:6, 0:3] = block.T
        return out

    # -- dynamics ---------------------------------------------------------
    @property
    def heave_frequency(self) -> float:
        """Undamped heave natural frequency of the hull, rad/s.

        Wanted because wave-radiation damping is frequency dependent and
        a time-domain model cannot carry that without a convolution.
        Evaluating it once at the natural frequency is the standard
        constant-coefficient simplification, and it is the right
        frequency here because that mode is the one that was going
        unstable.

        Computed from the project's own numbers rather than assumed:
        restoring stiffness is :math:`\rho g A_{wp}` with the waterplane
        area the integral of waterline beam, and the mass is the boat
        plus the strip-theory heave added mass from
        :mod:`coxswain.hydro.addedmass`.  Both are already used
        elsewhere, so this introduces no new coefficient.
        """
        if self._heave_frequency is None:
            import numpy as _np

            from ..hydro.addedmass import sectional_heave
            boat = self.boat
            rho = boat.water.density
            table = self._heave_flow
            waterplane = table.plan_area
            added = float(_np.trapezoid(
                sectional_heave(table.beam, rho), table.station))
            mass = float(boat.total_mass) + added
            stiffness = rho * 9.80665 * waterplane
            self._heave_frequency = (
                float(_np.sqrt(stiffness / mass)) if mass > 0.0
                and stiffness > 0.0 else 0.0)
        return self._heave_frequency

    @property
    def damping_matrix(self) -> np.ndarray:
        r"""Linear 6x6 hull damping, built once per boat.

        Each mode is evaluated at **its own** natural frequency, because
        radiation damping goes as :math:`\omega^{-3}` and using one
        frequency for all of them is a large error, not a small one.
        Roll has no restoring force this model can derive -- a shell's
        metacentric height is set by the crew, not the hull -- so its
        radiation term is evaluated at the heave frequency and its real
        damping comes from Ikeda's lift and friction components, which
        do not depend on frequency anyway.
        """
        if self._damping_matrix is None:
            from ..hydro.radiation import natural_frequencies
            boat = self.boat
            rho = boat.water.density
            modes = natural_frequencies(
                boat.offsets, boat.total_mass, self.pitch_inertia, rho)
            heave = modes["heave"] or 0.0
            pitch = modes["pitch"] or heave
            # Assemble mode by mode so each is evaluated at its own
            # frequency, then take the terms that belong to it.  Speed is
            # left at zero here: the only speed-dependent term is Ikeda's
            # roll lift, which is linear in U and therefore has to be
            # added per step against the instantaneous speed rather than
            # frozen into a cached matrix.
            matrix = np.zeros((6, 6))
            at_heave = self._strip_damping.matrix(heave, rho, speed=0.0)
            at_pitch = self._strip_damping.matrix(pitch, rho, speed=0.0)
            matrix[1, 1] = at_heave[1, 1]
            matrix[2, 2] = at_heave[2, 2]
            matrix[5, 5] = at_heave[5, 5]
            matrix[3, 3] = at_heave[3, 3]
            # The frequency the roll entry was evaluated at (the heave one, as it has
            # always been), kept for the per-step speed term.
            self._roll_frequency = heave
            matrix[4, 4] = at_pitch[4, 4]
            # Coupling at the mean of the two, which is the honest
            # compromise for a term that belongs to both modes.
            mean = 0.5 * (heave + pitch)
            at_mean = self._strip_damping.matrix(mean, rho, speed=0.0)
            matrix[2, 4] = matrix[4, 2] = at_mean[2, 4]
            matrix[1, 5] = matrix[5, 1] = at_mean[1, 5]
            self._damping_matrix = matrix
        return self._damping_matrix

    @property
    def pitch_inertia(self) -> np.ndarray:
        """Boat inertia including the crew as point masses at their seats.

        The hull of a four is 51 kg and its own pitch inertia is 611
        kg m^2; four rowers at their stations add most of what actually
        resists pitching, and a coxswain 4.3 m up the bow adds more.
        Reporting a damping ratio against the bare hull said pitch was
        1.37 of critical -- over-damped, which it is emphatically not.
        """
        boat = self.boat
        inertia = np.asarray(boat.hull_inertia, dtype=float).copy()
        seats = np.array([seat.station_x for seat in boat.rig.seats],
                         dtype=float)
        if len(seats):
            per_seat = boat.crew_mass / len(seats)
            inertia[1, 1] += float((per_seat * seats ** 2).sum())
            inertia[2, 2] += float((per_seat * seats ** 2).sum())
        if boat.rig.has_coxswain:
            arm = float(boat.rig.coxswain_position[0]) ** 2
            inertia[1, 1] += boat.rig.coxswain_mass * arm
            inertia[2, 2] += boat.rig.coxswain_mass * arm
        return inertia

    def derivative(self, t: float, y: np.ndarray) -> np.ndarray:
        """State derivative, in the form ``solve_ivp`` expects."""
        state = State.from_vector(y)

        matrix = self.mass_matrix(t, state)
        forces = self.breakdown(t, state)
        acceleration = solve_accelerations(matrix, forces.generalised())

        return np.concatenate([
            state.velocity,
            euler_rates(state.attitude, state.omega),
            acceleration[0:3],
            acceleration[3:6],
        ])

    # -- stepping ---------------------------------------------------------
    def step(self, state: np.ndarray, t: float = 0.0,
             dt: float = 0.02) -> np.ndarray:
        """Advance the state by one fixed RK4 step.

        The seam between the batch world and the real-time one.
        :meth:`run` integrates a whole trajectory and hands back a
        :class:`~coxswain.sim.results.SimulationResult`, which is what
        every study in ``scripts/`` wants and is useless to a game loop:
        the loop owns the clock, and needs to advance the boat by one
        tick, draw it, read the tiller, and come back.

        This is **the same arithmetic** ``run`` performs -- both call
        :func:`coxswain.core.integrators.rk4_step` on
        :meth:`derivative` -- so a trajectory stepped by hand and one
        produced by ``run`` agree to the bit.  ``tests/test_stepwise.py``
        asserts exactly that against the stored golden trajectory.

        Stateless by design: it takes a state and returns a state, and
        keeps nothing between calls.  The caller owns the trajectory,
        which is what lets a game loop keep two of them (the one it is
        integrating and the one it is drawing) and interpolate between.
        """
        if self.scheme == "heun":
            return integrators.heun_step(self.derivative, float(t),
                                         np.asarray(state, dtype=float),
                                         float(dt))
        return integrators.rk4_step(self.derivative, float(t),
                                    np.asarray(state, dtype=float),
                                    float(dt))

    # -- running ----------------------------------------------------------
    def initial_state(self, surge_speed: float = 0.0,
                      trim: bool = True) -> np.ndarray:
        """A sensible starting state: in static trim, moving at ``surge_speed``.

        Starting out of trim excites a large heave/pitch transient that
        takes several strokes to decay and contaminates any short run.
        """
        if trim:
            heave, pitch = self.boat.trim_attitude(0.0)
        else:
            heave, pitch = 0.0, 0.0
        return np.concatenate([
            [0.0, 0.0, heave],
            [0.0, pitch, 0.0],
            [surge_speed, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])

    def run(self, duration: float, initial_state: np.ndarray = None,
            dt: float = None, method: str = "rk4",
            surge_speed: float = 4.5, on_stroke=None) -> SimulationResult:
        """Integrate for ``duration`` seconds.

        ``method`` is ``"rk4"`` (fixed step, reproducible) or
        ``"adaptive"`` (``solve_ivp``).

        ``on_stroke``, when given, is called as ``on_stroke(stroke_index,
        boat)`` at the top of every stroke cycle, starting with stroke 0
        before the first step.  Whatever it mutates on the boat -- power
        scales, phase offsets, anything the force path reads -- takes
        effect for that stroke.  This is the seam the stochastic crew
        plugs into: a fresh draw of who is strong and who is early, every
        stroke, which is what a real crew is.  Integration then proceeds
        stroke by stroke, so the callback cost is one call per 2 s of
        rowing, not per step.
        """
        if initial_state is None:
            initial_state = self.initial_state(surge_speed=surge_speed)
        initial_state = np.asarray(initial_state, dtype=float)
        if initial_state.shape != (STATE_SIZE,):
            raise ValueError(
                f"initial state must have shape ({STATE_SIZE},), "
                f"got {initial_state.shape}"
            )

        if dt is None:
            dt = integrators.estimate_step(self.boat.timing.period)

        if on_stroke is not None:
            if method != "rk4":
                raise ValueError("on_stroke needs the fixed-step integrator")
            period = float(self.boat.timing.period)
            pieces_t, pieces_y = [], []
            t0, y0 = 0.0, initial_state
            stroke = 0
            while t0 < duration - 1e-9:
                on_stroke(stroke, self.boat)
                t1 = min(t0 + period, duration)
                times, states = integrators.rk4(self.derivative, (t0, t1),
                                                y0, dt)
                keep = slice(0, -1) if t1 < duration else slice(None)
                pieces_t.append(times[keep])
                pieces_y.append(states[:, keep])
                t0, y0 = times[-1], states[:, -1]
                stroke += 1
            times = np.concatenate(pieces_t)
            states = np.concatenate(pieces_y, axis=1)
        elif method == "rk4":
            times, states = integrators.rk4(self.derivative, (0.0, duration),
                                            initial_state, dt)
        elif method == "adaptive":
            times, states = integrators.adaptive(
                self.derivative, (0.0, duration), initial_state,
                max_step=dt * 4, t_eval=np.arange(0.0, duration, dt),
            )
        else:
            raise ValueError(f"unknown method {method!r}")

        return SimulationResult(time=times, states=states, boat=self.boat)
