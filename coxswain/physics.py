"""Named physics configurations, and the freeze that keeps the game still.

Why this exists
---------------
Two known defects are being fixed offline -- the blade carries no velocity
term, and the crew kinematics are fitted from a stationary ergometer -- and
neither fix may reach the shipped trainer until it has been validated.  That
is not a branch: the offline report and the game are built from the same
package, run from the same working tree, and must be able to disagree about
the physics *at the same commit*.

So nothing constructs physics implicitly any more.  A caller names a
profile, and the profile owns every switch that has to move together:

    >>> from coxswain import physics
    >>> profile = physics.resolve("shipped")
    >>> profile.blade_tier
    0

``shipped`` is **frozen, not current**.  Its calibrations, golden
trajectories and speed targets stay pinned to it for as long as the game is
meant to stay still, and no research change may move them.  The guard is a
test (``tests/test_physics_profiles.py``), not a convention: every path the
game can take to a boat is checked to resolve ``shipped`` and nothing else.

The tiers
---------
Blade, after ``docs/SOURCES.md`` sec. 7 and the plan of 2026-09-12:

==== ============================= ====================================
tier  model                         state of play
==== ============================= ====================================
0     prescribed force profile      what ships; force is a function of
                                    stroke phase and nothing else
1     [CR06] Model 1, slip          normal load from blade slip, with
      quadratic                     the oar angle as a dynamic state
2     [CR06] Model 2 family, lift   lift and drag resolved against
      and drag on angle of attack   angle of attack
==== ============================= ====================================

Rower:

============ ==============================================================
prescribed    joint angles from ergometer motion capture, phase-driven
forward       torque-driven multibody rower (Rongere's formalism)
learned       a trained policy outputting joint torques
============ ==============================================================

Adding a profile is deliberately cheap; *changing* ``shipped`` is
deliberately not.  :func:`resolve` refuses to hand back a mutable view of a
frozen profile's configuration, and :meth:`PhysicsProfile.apply` on a frozen
profile asserts that it is a no-op against a freshly built boat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from .crew.forward_crew import ForwardCrew

__all__ = [
    "PhysicsProfile", "PROFILES", "SHIPPED", "resolve", "names",
    "FrozenProfileError",
]

#: The profile the game and the online report must always resolve.
SHIPPED = "shipped"


class FrozenProfileError(RuntimeError):
    """Raised when something tries to move a frozen profile's physics."""


@dataclass(frozen=True)
class PhysicsProfile:
    """One self-consistent physics configuration, resolved by name.

    A profile is not a bag of options.  The blade tier, the rower driver
    and the calibration constants that go with them only make sense
    together -- switching the blade model without re-calibrating cost 14%
    of boat speed the first time it was tried (SOURCES sec. 7) -- so they
    move as a unit or not at all.
    """

    name: str
    summary: str
    #: 0, 1 or 2; see the module docstring.
    blade_tier: int
    #: ``"prescribed"``, ``"forward"`` or ``"learned"``.
    rower: str
    #: How the oars load the hull.  ``"prescribed"``: a function of stroke
    #: phase, what ships.  ``"efficiency"``: the prescribed force scaled
    #: by slip efficiency -- tried, has no operating point, and kept only
    #: so the evidence stays buildable.  ``"dynamic"``: the oar angle as a
    #: state, with the blade model living in
    #: :class:`~coxswain.sim.dynamic_oar.DynamicOarSimulator`.
    oar: str = "prescribed"
    #: Wave resistance.  ``"michell"``: the boat's own deep-water Michell
    #: table times the chosen shallow-water factor, what ships.
    #: ``"sretenskii"``: Michell with trapezoid weights, which matches
    #: Lazauskas's printed Wigley curve, and Sretenskii's finite-depth
    #: integral in place of the shallow-water factor (SOURCES sec. 6).
    wave: str = "michell"
    #: How the dynamic oar's blade enters the water; see
    #: :attr:`~coxswain.sim.dynamic_oar.DynamicOarSimulator.CATCH_RULES`.
    #: ``"rest"``: parked at the catch, loaded at once -- what every profile
    #: has run so far.  ``"sweep"``: [CR06]'s entry at zero normal velocity,
    #: with rower power matched to include the energy the sweep carries in.
    catch: str = "rest"
    #: Mass of a sculling oar, kg, or ``None`` to keep the rig's own.  The
    #: catalogue scull sets no mass and so inherits ``Oar``'s 2.7 kg, which
    #: is documented as a composite *sweep* oar; [CR06] Table 1 measured a
    #: scull at 1.2 kg.  The shipped game reads oar mass for recovery roll
    #: authority, so the correction lives here and not in the catalogue.
    scull_mass: Optional[float] = None
    #: The hull carries its oars' mass (``Boat.oars_on_hull``): displacement and surge inertia. The stated boat
    #: masses (the class minimum weights of the catalogue; [CR06] Table 1's rigged boat; [BR24]'s 18 kg boat) leave
    #: the oars out, so without this 2.4-2.75 kg of a single and 21.6 kg of an eight displace no water
    #: (docs/SOURCES.md sec. 288; +1.0 % drag on a single). Research; the shipped game is frozen without it.
    oars_on_hull: bool = False
    #: Charge the whole still-air drag (``Boat.charge_still_air``), not only the excess over it. The simulator's
    #: premise is that hull coefficients fitted to measured totals already hold still air; the research hull is
    #: built from water-only terms, and Day et al. 2011's tank (no rower, no air) confirms its water drag within 3 %
    #: at racing speed (docs/SOURCES.md sec. 297). Off everywhere until the user decides; the shipped game never.
    still_air: bool = False
    #: Each oar carries its own air load (``Boat.oar_air``; :class:`~coxswain.hydro.oar_air.OarAirModel`): shaft and
    #: blade in strips, the blade in the air only on the recovery, feathered on measured timing, and the aero model's
    #: lumped oar share removed (docs/SOURCES.md sec. 301). Dynamic oar only. Off everywhere until the ladder has run
    #: on it; the shipped game never.
    oar_air: bool = False
    #: Equivalent blade force coefficient for *sculling* blades, N s^2/m^2,
    #: or ``None`` to keep :class:`~coxswain.crew.oarlock.BladeModel`'s
    #: computed 58.7.  [CR06] computed that value as ``(1/2) rho C0 A0``;
    #: the value that minimised the error against their own singles data was
    #: about 2.4x it, and with it their oar-angle error halved (their p. 208
    #: and Fig. 7).  Measured here three ways on [CR06]'s own athlete: her
    #: traces alone imply 2.3-3.4x, her oar angle needs 2.4x (rms against her
    #: 8.87 -> 2.26 deg), and on Holt's singles it closes the speed gap 3.0-3.5
    #: points and lifts blade efficiency into Kleshnev's band (TRACKING).
    #:
    #: **Exclusive of the Patton blade added mass**, but not for the reason
    #: [CR06] give.  They attribute their own 2.4x to transient added mass
    #: (citing Wang 2005), and that explanation does not survive their own
    #: athlete: fitting ``C2`` and an added mass jointly to the blade load her
    #: oar balance implies returns ``m_a = -1.5 +- 0.15 kg`` against Patton's
    #: 13.1, leaves ``C2`` at 140.3, and the two basis terms are orthogonal
    #: (r = 0.005) so the fit can see them separately (TRACKING, 2026-09-18).
    #: The 2.4x scales with slip squared, not with blade acceleration -- though
    #: the *mechanism* they name survives in another form: [G19] measured that
    #: a plate's entrained mass grows with travel and its transient lasts 7-8
    #: plate heights, her blade travels only 2.5 blade widths in a whole drive,
    #: and her effective coefficient does grow through it (C2 120 -> 160 across
    #: the two halves of that travel).
    #:
    #: **Do not quote this as a measured drag coefficient.**  It implies
    #: ``C_D = 2 C2 / (rho A0) = 3.12`` against [G19]'s measured 1.10 at the
    #: surface, 1.30 deep and 1.60 at 20 mm, and it is acutely sensitive to the
    #: assumed centre of pressure: at l = 1.9 m the same data give C2 = 88, and
    #: at her actual outboard 2.02 m, C2 = 53.  The defensible range for l is
    #: only 1.805-1.822 m, so the lever arm does not explain the level away.
    #: The value earns its place empirically -- her boat speed, her oar angle,
    #: Holt's singles -- not as a fluid-dynamic measurement.  The
    #: exclusion therefore stands on the measurement rather than the
    #: explanation: her stroke admits a large quasi-steady coefficient *or* a
    #: Patton-sized added mass, and running both adds a force she does not
    #: show.  ``DynamicOarSimulator`` refuses the combination.  Sweep blades
    #: keep 84.5: [CR06] fitted the 2.4x on singles only.
    scull_c2: Optional[float] = None
    #: Where the leg masses sit on their links; see
    #: :data:`~coxswain.crew.kinematics.SEGMENT_COM_MODES`.  ``"legacy"``
    #: measures the thigh CM from the knee and applies the lumped
    #: shank+foot fraction to the shank from the ankle -- both from the
    #: wrong end of de Leva's tables -- and is what ships.  ``"de_leva"``
    #: measures the thigh from the hip and the shank from the knee with the
    #: foot held on the stretcher: +0.9-1.0 cm of crew centre-of-mass
    #: travel (SOURCES sec. 157).
    segment_com: str = "legacy"
    #: Roll friction damping; see :class:`~coxswain.hydro.radiation.StripDamping`.
    #: ``"legacy"`` ships; ``"kato"`` is Kato's printed formula with Schmitke's speed
    #: factor (SOURCES sec. 166).
    roll_friction: str = "legacy"
    #: The body's segment clocks by name (:data:`coxswain.crew.body_options.CLOCKS`): each rower is rebuilt with
    #: these joints on their sourced time course. Empty ships (the ergometer keyframes' own timing);
    #: ``("pitto2024_trunk",)`` is the trunk on 12 on-water scullers' timing (SOURCES sec. 211, 213);
    #: ``("pitto2024_trunk_tapered",)``, the research default since 2026-12-06, the same with Lanczos' factors on its
    #: truncated series (SOURCES sec. 287, 290).
    body_clocks: tuple = ()
    #: The oar shaft's bending (:mod:`coxswain.crew.oar_bending`): ``None`` ships (the rigid oar); ``"sourced"``
    #: bends sculls by [L14]'s measured shaft as a quasi-static hinge under the sweep catch; sweep oars stay rigid
    #: (their bench law lags into the finish). No profile sets it: a default for part of 2026-11-03, withdrawn the same
    #: day on the evidence in SOURCES sec. 217.
    oar_bending: Optional[str] = None
    #: Lift law of the skeg and rudder; see
    #: :func:`~coxswain.hydro.appendages.lift_coefficient_at`.  ``"legacy"`` ships;
    #: ``"whicker_fehlner"`` is [WF58] eq. [1] as printed (SOURCES sec. 168-169).
    fin_law: str = "legacy"
    #: Under ``"whicker_fehlner"``: how much of a reflection plane the hull is, 1 (none) to 2
    #: ([WF58]'s ground board).  A named choice, not a fit (SOURCES sec. 169).
    fin_reflection: float = 2.0
    #: Under ``"whicker_fehlner"``: the cross-flow drag coefficient, [WF58]'s 0.80 for square
    #: tips.  Ignored under ``"legacy"``, which keeps each surface's own.
    fin_crossflow: float = 0.80
    #: Strength of the added-mass Munk moment, or ``None`` for
    #: :data:`~coxswain.hydro.addedmass.DEFAULT_MUNK_FACTOR`.  It sets directional stability
    #: against the fins, so a fin law and its Munk factor move together.
    munk_factor: Optional[float] = None
    #: The dynamic oar's blade law: ``"slip"`` ([CR06] Model 1, the normal load from slip) or ``"liftdrag"``
    #: (the load on the angle of attack; :class:`~coxswain.crew.liftdrag.LiftDragBlade` and its subclasses).
    #: Read by :meth:`blade_options`, which every profile-driven simulator goes through.
    blade_law: str = "slip"
    #: Under ``"liftdrag"``: the coefficient set, as :class:`~coxswain.sim.dynamic_oar.DynamicOarSimulator`
    #: names it (``"cg07"``, a full-scale correction, ``"crossflow@<face-on>"``,
    #: ``"crossflow-normal@<face-on>"``).
    blade_coefficients: str = "cg07"
    #: Integrate the blade load across the blade's own length (strips), the way the laws were tested.
    blade_strips: bool = False
    #: The forward crew's validated configuration (:class:`~coxswain.crew.forward_crew.ForwardCrew`; R1, adopted
    #: 2026-12-05): the hands on the handle, the flexible shaft, the blade's wetting and water, the release and the
    #: population drive the validation ladder runs; since R2 (2026-12-06) the stroke generated by the model's own body
    #: (held-arm catch, sourced reach terms). ``None``: the profile has no forward crew (shipped). Read by rung 2
    #: and the ladder through :meth:`forward_options`; ``simulator_for`` still builds the prescribed crew until the
    #: stroke clock moves into the package (R1's second stage).
    forward_crew: Optional[object] = None
    #: Frozen profiles may not be altered, and the game may resolve only
    #: a frozen one.
    frozen: bool = False

    def __post_init__(self) -> None:
        if self.blade_tier not in (0, 1, 2):
            raise ValueError(
                f"blade_tier must be 0, 1 or 2; got {self.blade_tier!r}")
        if self.rower not in ("prescribed", "forward", "learned"):
            raise ValueError(
                f"unknown rower driver {self.rower!r}")
        if self.oar not in ("prescribed", "efficiency", "dynamic"):
            raise ValueError(f"unknown oar driver {self.oar!r}")
        if self.wave not in ("michell", "sretenskii"):
            raise ValueError(f"unknown wave model {self.wave!r}")
        if self.segment_com not in ("legacy", "de_leva"):
            raise ValueError(
                f"unknown segment placement {self.segment_com!r}")
        if self.roll_friction not in ("legacy", "kato"):
            raise ValueError(f"unknown roll friction form {self.roll_friction!r}")
        if self.fin_law not in ("legacy", "whicker_fehlner"):
            raise ValueError(f"unknown fin lift law {self.fin_law!r}")
        if not 1.0 <= float(self.fin_reflection) <= 2.0:
            raise ValueError(
                f"fin_reflection must be between 1 and 2; got {self.fin_reflection!r}")
        if self.munk_factor is not None and not 0.0 <= self.munk_factor <= 1.0:
            raise ValueError(f"munk_factor must be between 0 and 1; got {self.munk_factor!r}")
        if self.catch not in ("rest", "sweep"):
            raise ValueError(f"unknown catch rule {self.catch!r}")
        if self.forward_crew is not None and self.oar != "dynamic":
            raise ValueError("a forward crew pulls a dynamic oar; this profile's oar is %r" % (self.oar,))
        if self.blade_law not in ("slip", "liftdrag"):
            raise ValueError(f"unknown blade law {self.blade_law!r}")
        if (self.blade_law != "slip" or self.blade_strips) and self.oar != "dynamic":
            raise ValueError("a blade law and strips belong to the dynamic oar; this profile's oar is %r" % (self.oar,))
        if self.blade_coefficients != "cg07" and self.blade_law != "liftdrag":
            raise ValueError("blade coefficients apply to the lift-drag law only; blade_law=%r" % (self.blade_law,))
        if self.scull_mass is not None and not self.scull_mass > 0.0:
            raise ValueError(
                f"scull_mass must be a positive mass in kg; got "
                f"{self.scull_mass!r}")
        if self.scull_c2 is not None and not self.scull_c2 > 0.0:
            raise ValueError(
                f"scull_c2 must be a positive blade coefficient in "
                f"N s^2/m^2; got {self.scull_c2!r}")
        if self.scull_c2 is not None and self.blade_tier == 0:
            raise ValueError(
                "scull_c2 sets a blade coefficient, and tier 0 has no blade "
                "model to set it on")
        if self.catch != "rest" and self.oar != "dynamic":
            raise ValueError(
                f"catch rule {self.catch!r} belongs to the dynamic oar; "
                f"this profile's oar is {self.oar!r}")
        # A blade model and a prescribed oar are a contradiction in either
        # direction: tier 0 has no blade to be dynamic, and a tier above 0
        # whose oar ignores the blade is tier 0 wearing a label.
        if (self.blade_tier == 0) != (self.oar == "prescribed"):
            raise ValueError(
                f"blade tier {self.blade_tier} cannot have a {self.oar!r} "
                "oar: tier 0 is exactly the prescribed oar")

    @property
    def uses_dynamic_oar(self) -> bool:
        """True when the oar angle is a state and the ordinary simulator's
        prescribed oar block must not be used for this physics."""
        return self.oar == "dynamic"

    # -- the blade -------------------------------------------------------
    def blade_options(self, boat=None) -> dict:
        """The dynamic oar's blade, as :class:`~coxswain.sim.dynamic_oar.DynamicOarSimulator` keyword arguments.

        One path for every profile-driven simulator (``simulator_for``, the validation scorecard), so the
        blade cannot differ between them (docs/STRUCTURAL_ISSUES.md: one path, one name, one key). Strips use
        the boat's own blade length; a rig without one is refused rather than read at the centre unannounced.
        """
        out = dict(blade_law=self.blade_law, blade_coefficients=self.blade_coefficients, blade_span=None)
        if self.blade_strips and boat is not None:
            lengths = {float(lock.oar.blade_length) for seat in boat.rig.seats for lock in seat.oarlocks}
            if not lengths or min(lengths) <= 0.0 or len(lengths) > 1:
                raise ValueError("profile %r integrates the blade in strips and needs one positive blade length "
                                 "on every oar; this rig has %s" % (self.name, sorted(lengths)))
            out["blade_span"] = lengths.pop()
        return out

    def forward_options(self, boat, ei=None) -> dict:
        """The hands-on-the-handle simulator's keyword arguments for ``boat``: this profile's blade plus its forward
        crew's oar-side settings (R1). Refused on a profile without a forward crew."""
        if self.forward_crew is None:
            raise ValueError("profile %r has no forward crew (R1)" % (self.name,))
        return self.forward_crew.simulator_options(boat, self, ei=ei)

    def blade_model(self, boat=None):
        """The :class:`~coxswain.crew.oarlock.BladeModel` for this profile.

        ``None`` at tier 0, which is what ``Boat.blade_model`` already
        means: the simulator then uses the oar's fixed
        ``blade_efficiency`` rather than computing one from slip.

        Above tier 0 the coefficient depends on the rig -- [CR06] fit
        ``C2`` separately for sculling (58.7) and sweep (84.5) -- so the
        boat is consulted when one is given.  A boat whose rig cannot be
        read falls back to the sweep fit, which is the conservative
        choice here: it is the larger coefficient, so it grips harder and
        slips less, and an error shows up as too *little* loss rather
        than a plausible-looking too much.
        """
        if self.blade_tier == 0:
            return None
        import dataclasses

        from .crew.oarlock import BladeModel

        sculling = False
        rig = getattr(boat, "rig", None)
        if rig is not None:
            try:
                sculling = not bool(rig.is_sweep)
            except Exception:
                sculling = False
        outboard = _outboard_of(boat)
        if sculling:
            blade = (BladeModel.sculling(outboard=outboard)
                     if outboard else BladeModel.sculling())
            return (dataclasses.replace(blade, c2=float(self.scull_c2))
                    if self.scull_c2 is not None else blade)
        return (BladeModel.sweep(outboard=outboard) if outboard
                else BladeModel.sweep())

    # -- application -----------------------------------------------------
    def apply(self, boat):
        """Configure ``boat`` for this profile, and return it.

        Mutates the boat in place -- a ``Boat`` is expensive to build and
        callers already hold references to it -- and returns it so this
        reads as a pipeline at the call site.
        """
        if self.oar == "efficiency":
            boat.blade_model = self.blade_model(boat)
        else:
            # Prescribed: tier 0 has none.  Dynamic: the blade lives in the
            # dynamic simulator and must NOT also be set here -- the
            # ordinary simulator reads ``blade_model`` and would lay the
            # efficiency-only wiring on top, which is the configuration
            # with no operating point.
            boat.blade_model = None
        if self.wave == "sretenskii":
            # Only where the boat already carries Michell's table: a boat
            # built on the constant wave coefficient stays on it.
            offsets = getattr(boat, "offsets", None)
            if offsets is not None and getattr(boat, "wave_table",
                                               None) is not None:
                from .hydro.finite_depth_michell import wave_table_for
                boat.wave_table = wave_table_for(offsets)
        if self.scull_mass is not None:
            _set_scull_mass(boat, float(self.scull_mass))
        boat.oars_on_hull = bool(self.oars_on_hull)
        boat.charge_still_air = bool(self.still_air)
        boat.oar_air = bool(self.oar_air)
        # Read by OarDynamics.from_boat when it builds the sculling blade.
        # Left unset on sweep rigs and on profiles that do not ask for it, so
        # a boat carries the attribute only where it changes something.
        if self.scull_c2 is not None and not bool(
                getattr(getattr(boat, "rig", None), "is_sweep", True)):
            boat.scull_c2 = float(self.scull_c2)
        if self.segment_com != "legacy":
            _set_segment_com(boat, self.segment_com)
        if self.roll_friction != "legacy":
            boat.roll_friction = self.roll_friction
        if self.body_clocks:
            _set_body_clocks(boat, tuple(self.body_clocks))
        if self.oar_bending == "sourced":
            boat.oar_bending = _sourced_bending(boat)
        elif self.oar_bending is not None:
            raise ValueError("oar_bending is None or 'sourced', not %r" % (self.oar_bending,))
        if self.fin_law != "legacy":
            _set_fin_law(boat, self.fin_law, float(self.fin_reflection),
                         float(self.fin_crossflow))
        if self.munk_factor is not None:
            # Read by the simulators when no factor is passed explicitly.
            boat.munk_factor = float(self.munk_factor)
        boat.physics_profile = self.name
        return boat

    def body(self, base=None):
        """The body options a boat should be *built* with under this profile: ``base`` plus the profile's clocks
        (``None`` when there are none). Builders that check the rower against a hand law at construction pass
        this, so the check sees the body the profile will run (``apply`` then has nothing to rebuild)."""
        if not self.body_clocks:
            return base
        return merged_body(base, tuple(self.body_clocks))

    def is_shipped(self) -> bool:
        return self.name == SHIPPED

    def __str__(self) -> str:  # pragma: no cover - display only
        return "%s (blade tier %d, %s rower)" % (
            self.name, self.blade_tier, self.rower)


def _set_scull_mass(boat, mass):
    """Give every sculling oar on ``boat`` this mass; sweep rigs untouched.

    Only the mass moves.  Geometry, and so the hands' reach and the blade's
    lever arm, stays as the rig built it.
    """
    import dataclasses

    rig = getattr(boat, "rig", None)
    if rig is None or bool(getattr(rig, "is_sweep", True)):
        return
    boat.rig = dataclasses.replace(rig, seats=tuple(
        dataclasses.replace(seat, oarlocks=tuple(
            dataclasses.replace(lock, oar=dataclasses.replace(lock.oar,
                                                              mass=mass))
            for lock in seat.oarlocks))
        for seat in rig.seats))


def _set_segment_com(boat, mode):
    """Place every rower's leg masses by ``mode``, and drop what cached the
    old placement.

    The rowers are switched in place rather than rebuilt: a rebuilt crew
    would have to repeat the boat's hand targets, warps and offsets, and
    this is the one field that differs.  The stroke tables and the seat
    groups are keyed on the kinematics signature, which the switch changes,
    but they are cleared anyway so a stale table cannot outlive it.
    """
    for member in getattr(boat, "crew", ()):
        member.rower.segment_com = mode
    boat._crew_group_cache = None
    boat.__dict__.pop("_stroke_tables", None)


def _sourced_bending(boat):
    """The sourced bending law for ``boat``'s oars: [L14]'s measured scull shaft through a uniform cantilever on the
    rig's own scull (``coxswain.crew.oar_bending``). Sweep oars stay rigid by default: under [RLBQV19]'s bench law the
    eight's blades build a 20-38 deg lag into the finish and its energy efficiency falls from 0.805 to 0.392 (SOURCES
    sec. 217); ``OarBending.robert2019_sweep()`` remains an explicit study option until that is understood."""
    from .crew.oar_bending import OarBending
    rig = getattr(boat, "rig", None)
    if rig is None:
        return None
    if bool(getattr(rig, "is_sweep", True)):
        return None
    oar = rig.seats[0].oarlocks[0].oar
    return OarBending.laschowski2014_scull(float(oar.blade_centre_outboard), float(oar.blade_length))


def merged_body(body, names):
    """``body`` (BodyOptions or None) with the named clocks added for joints it does not already clock."""
    import dataclasses
    from .crew.body_options import CLOCKS, DEFAULT_BODY
    body = body or DEFAULT_BODY
    have = {c.joint for c in body.clocks} | set(body.measured)      # measured joints take no clock (§228)
    extra = tuple(c for c in (CLOCKS[n]() for n in names) if c.joint not in have)
    return body if not extra else dataclasses.replace(body, clocks=body.clocks + extra)


def _set_body_clocks(boat, names):
    """Rebuild every rower on ``boat`` with these segment clocks added to its own body options.

    Unlike ``_set_segment_com`` this cannot switch in place: a clock changes the joint drivers, the seat
    height is unaffected but the arms' solve follows the shoulders, so each rower is rebuilt from its own
    constructor arguments (``JointDrivenRower.with_body``). A clock the boat already sets for the same joint
    is kept (an explicit study choice outranks the profile). The boat's own ``body`` is updated so a crew
    rebuilt later carries them too, and every cache keyed on the old crew is dropped.
    """
    for member in getattr(boat, "crew", ()):
        body = member.rower.body
        if merged_body(body, names) is not body:                # nothing to do if the boat was built with them
            member.rower = member.rower.with_body(merged_body(body, names))
    boat.body = merged_body(getattr(boat, "body", None), names)
    boat._crew_group_cache = None
    boat.__dict__.pop("_stroke_tables", None)


def _set_fin_law(boat, law, reflection, crossflow):
    """Put every skeg and rudder on ``boat`` on ``law``; geometry untouched."""
    import dataclasses

    boat.appendages = tuple(
        dataclasses.replace(surface, lift_model=law, reflection=reflection,
                            crossflow_coefficient=crossflow)
        for surface in getattr(boat, "appendages", ()))


def _outboard_of(boat):
    """The rig's outboard length, or ``None`` if it cannot be read.

    [CR06]'s ``C2`` is fitted with their own outboard, so using the rig's
    actual value is the consistent choice; but a catalogue boat is not the
    only thing that reaches here and the default must survive a boat with
    no rig at all.
    """
    rig = getattr(boat, "rig", None)
    if rig is None:
        return None
    try:
        for seat in rig.seats:
            for lock in seat.oarlocks:
                return float(lock.oar.outboard)
    except Exception:
        return None
    return None


#: Every configuration this repository knows how to build.
#:
#: ``shipped`` is what the trainer and the online report run.  It is frozen
#: and is to stay that way until a change has been justified against the
#: validation scorecard.  The other two are the offline programme.
PROFILES: Dict[str, PhysicsProfile] = {
    SHIPPED: PhysicsProfile(
        name=SHIPPED,
        summary="What the released trainer runs: prescribed oar force, "
                "prescribed crew kinematics. Frozen.",
        blade_tier=0,
        rower="prescribed",
        frozen=True,
    ),
    # The dynamic oar held phase 2's gate on the full 6-DOF hull on
    # 2026-09-12, so this no longer resolves to the efficiency-only wiring
    # (which collapsed the boat, and whose summary said UNSTABLE).  It is
    # still PARTIAL, and says what is unfinished: the crew is prescribed
    # and does not follow the dynamic oar, only synchronised crews run,
    # and only the validation scorecard is ported -- the prescribed oar
    # block refuses a boat carrying this stamp, so the report cannot
    # silently simulate the shipped oar under this name.
    "research": PhysicsProfile(
        name="research",
        summary="The offline programme: the blade's normal load on its angle "
                "of attack (the fins' cross-flow law, strips) with the oar "
                "angle a dynamic state, on the full 6-DOF hull, and the "
                "validated forward crew's configuration (R1: flexible shaft, "
                "blade wetting and water, release, population drive), which "
                "rung 2 and the ladder run. PARTIAL -- simulator_for still "
                "builds the prescribed crew from ergometer data, which does "
                "not follow the dynamic oar, until the stroke clock moves "
                "into the package; synchronised crews only; the report refuses.",
        blade_tier=2,
        rower="prescribed",
        oar="dynamic",
        wave="sretenskii",
        # [CR06]'s entry, since 2026-09-13: the rest catch let the water
        # start the drive and cost 5-7% of boat speed at equal power; the
        # scorecard kept every target's status (TRACKING).
        catch="sweep",
        # [CR06] Table 1's measured scull, since 2026-09-14; the catalogue
        # scull inherits the sweep oar's 2.7 kg.  +0.5% speed on the 1x at
        # equal torque, stable at the default step.
        scull_mass=1.2,
        # the hull carries its oars (SOURCES sec. 288; adopted 2026-12-06 under the adopt rule): +1.0 % drag on a single
        oars_on_hull=True,
        # The blade since 2026-10-31 (SOURCES sec. 199-202): the fins' cross-flow
        # law on the blade, normal load only (Helmbold's low-AR lift slope and a
        # face-on cross-flow coefficient, 2.2 below Froude ~0.9), integrated in
        # strips. Fits two measured blade loads open loop (sec. 184-191); [CG07]'s
        # measured points and [H10] put the tangential load at ~2-3 % of the
        # normal; closed loop it passes rung 2's gate on both athletes, nothing
        # fitted (sec. 202). Replaces the slip law, whose scull C2 (140.88,
        # 2.4 x [CR06]'s computed plate) was fitted to one athlete and is retired
        # from this profile (CALIBRATION_REGISTER).
        blade_law="liftdrag",
        blade_coefficients="crossflow-normal@2.2",
        blade_strips=True,
        # de Leva's leg CMs from the proximal joint, since 2026-09-26: the
        # legacy placement measured both from the distal end and cost the
        # crew 0.9-1.0 cm of centre-of-mass travel (SOURCES sec. 157).
        segment_com="de_leva",
        # Kato's roll friction as printed, with Schmitke's speed factor, since
        # 2026-09-29 (SOURCES sec. 166); the shipped form differed from the printed one.
        roll_friction="kato",
        # the trunk on the on-water population's timing (SOURCES sec. 211, 213; user decision 2026-11-02), its
        # truncated series Lanczos-tapered so the catch's corner does not ring (SOURCES sec. 287, 290; user decision
        # 2026-12-06)
        body_clocks=("pitto2024_trunk_tapered",),
        # oar bending ("sourced") was a default for a few hours on 2026-11-03 and was withdrawn the same day: with
        # the scull's measured stiffness rung 2 moves away from both athletes and the sweep law lags into the finish
        # (SOURCES sec. 217). Rigid until the bending model is fixed; the option stays.
        # Whicker & Fehlner's eq. [1] for the fins, since 2026-09-29 (SOURCES sec. 169).
        # Reflection 2 is their definition (the ground board); the hull as a full image
        # plane is a named choice, swept 1-2 in the study. Refitting the Munk factor by
        # sec. 36/60's procedure gave 0.49-0.50 at every reflection, so the literature 0.50
        # stands, and is pinned here because it moves with the fin law.
        fin_law="whicker_fehlner",
        fin_reflection=2.0,
        fin_crossflow=0.80,
        munk_factor=0.50,
        # the validated rung-2 configuration (R1; user decision 2026-12-05; docs/HYPOTHESIS_REGISTER.md)
        forward_crew=ForwardCrew(),
    ),
    # Declared so the shape of the programme is visible in the code and not
    # only in the plan.  NOTHING behind it exists yet: there is no tier 2
    # blade and no policy.  Resolving it gets you a tier-1 blade model and a
    # prescribed rower, which is not what the name says -- so it is named
    # UNBUILT for the same reason ``research`` is named UNSTABLE.
    "learned": PhysicsProfile(
        name="learned",
        summary="Training and study runs only: tier 2 blade, policy-driven "
                "rower. UNBUILT -- neither the tier 2 blade nor the policy "
                "exists; this is a placeholder for the shape of the "
                "programme. Not for any number at all.",
        blade_tier=2,
        rower="learned",
        oar="dynamic",
        wave="sretenskii",
        catch="sweep",
        scull_mass=1.2,
        oars_on_hull=True,
        blade_law="liftdrag",
        blade_coefficients="crossflow-normal@2.2",
        blade_strips=True,
        segment_com="de_leva",
        roll_friction="kato",
        # the trunk on the on-water population's timing (SOURCES sec. 211, 213; user decision 2026-11-02), its
        # truncated series Lanczos-tapered so the catch's corner does not ring (SOURCES sec. 287, 290; user decision
        # 2026-12-06)
        body_clocks=("pitto2024_trunk_tapered",),
        # oar bending ("sourced") was a default for a few hours on 2026-11-03 and was withdrawn the same day: with
        # the scull's measured stiffness rung 2 moves away from both athletes and the sweep law lags into the finish
        # (SOURCES sec. 217). Rigid until the bending model is fixed; the option stays.
        fin_law="whicker_fehlner",
        fin_reflection=2.0,
        fin_crossflow=0.80,
        munk_factor=0.50,
        # the validated rung-2 configuration (R1; user decision 2026-12-05; docs/HYPOTHESIS_REGISTER.md)
        forward_crew=ForwardCrew(),
    ),
}


def names():
    """Profile names, ``shipped`` first."""
    rest = sorted(n for n in PROFILES if n != SHIPPED)
    return [SHIPPED] + rest


def resolve(name=SHIPPED) -> PhysicsProfile:
    """The profile called ``name``.

    Defaults to :data:`SHIPPED`, so a caller that has not thought about it
    gets the frozen configuration rather than whatever is newest.  That
    default is the whole safety property: forgetting to pass a profile
    cannot silently promote research physics into the game.

    ``None`` resolves to :data:`SHIPPED` too, and deliberately.  A profile
    threads through call chains as an optional argument, and an unset
    optional argument arrives as ``None`` rather than as a missing one --
    so treating ``None`` as "unknown profile" would make the common way of
    forgetting raise instead of falling back to the safe configuration.
    """
    if name is None:
        name = SHIPPED
    if isinstance(name, PhysicsProfile):
        return name
    try:
        return PROFILES[str(name)]
    except KeyError:
        raise KeyError(
            "unknown physics profile %r; available: %s"
            % (name, ", ".join(names()))
        ) from None
