r"""The forward crew: the validated rung-2 configuration as one object (R1, docs/HYPOTHESIS_REGISTER.md).

Rung 2 (``research/crew/rung2_population.py``) drives the hands on the handle from a solved stroke clock, and the
validation ladder (docs/VALIDATION_LADDER.md: 27 criteria, 0 fail, 1 expected fail) was run on one configuration of it,
set until 2026-12-05 by the research scripts' command lines. Adopted by the user on 2026-12-05 (R1), that
configuration now lives here and on the research physics profile (``PhysicsProfile.forward_crew``), so the ladder and
every tool read one set of values:

========================  ===================================================  ==========
setting                   value                                                register
========================  ===================================================  ==========
catch takeover            once the blade is buried, 6 deg past the catch       H03
                          (BioRow's catch slip)
handle force-velocity     on-water line, V0 4.53 m/s (Nordez et al. 2025)      H10
the shaft                 [L14]'s medium scull shaft, the bend a dynamic       H11
                          state with the blade's mass and water
the grip                  damping ratio 0.14 with the blade out                H35
                          (Dong et al. 2007's hand-arm model)
release                   not before half the arc (``release_after`` 0.5)      H12
the blade's water         kappa 0.1 of Patton's at the surface, wetting over   H13
                          BioRow's 4 deg
the blade out             over BioRow's 16.6 deg release slip                  H18
the population's drive    RBN 2023/12's reference curves (>50 000 strokes)     H20
its recovery              the sculling averages                                H43
the athletes' channels    6 Hz low-pass (the rowing standard)                  H26
the athletes' legs        on their own measured travel                         H27
========================  ===================================================  ==========

The blade is the profile's own (the fins' cross-flow law, normal load only, in strips; H01), built by the simulator from
``blade_coefficients`` at the blade centre's outboard: numerically the same blade rung 2 built for itself before R1
(``tangential_level_sweep.ScaledTangential`` at scale 0, the same outboard; loads identical, maximum difference 0 over
4000 random states, 2026-12-05).

What this object does not do: run a crew. The handle crew's stroke clock and the population's muscle tables still live
in ``research/crew`` (``rung2_clock.ClockSim``); moving them into the package is R1's second stage, after which
``simulator_for`` can build the forward crew for any boat. Until then a tool on the research profile that goes through
``simulator_for`` rows the prescribed (clock) crew, and says so.
"""
from __future__ import annotations

from dataclasses import dataclass

#: BioRow's catch slip: the oar travel from the catch to the blade buried (rung2_clock.BIOROW_CATCH_TO_BURIED_DEG)
BIOROW_CATCH_TO_BURIED_DEG = 6.0


@dataclass(frozen=True)
class ForwardCrew:
    """The validated rung-2 configuration (see the module table)."""

    takeover_deg: float = BIOROW_CATCH_TO_BURIED_DEG     # H03
    handle_fv_v0: float = 4.53                            # H10 (coxswain.crew.handle_fv.NORDEZ2025_ONWATER_V0)
    hold_own: bool = True                                 # the hold's reference is the rower's own pace (beta 0)
    shaft: str = "l14_scull"                              # H11
    grip_damping: float = 0.14                            # H35 (oar_bending.GRIP_DAMPING_DONG2007)
    release_after: float = 0.5                            # H12
    surface_factor: float = 0.1                           # H13
    release_slip_deg: float = 16.6                        # H18
    blade_added_mass: str = "patton"                      # the water the blade carries (with kappa, H13)
    q_map: str = "split"                                  # the athlete's own body part plus the population's handle
    pop_drive: str = "rbn2023"                            # H20
    pop_recovery: str = "sculling"                        # H43
    channel_smoothing: str = "butter6"                    # H26
    athlete_body: str = "own"                             # H27

    def __post_init__(self):
        if self.shaft not in ("l14_scull", "rigid"):
            raise ValueError("the forward crew's shaft is 'l14_scull' or 'rigid', not %r" % (self.shaft,))
        if self.blade_added_mass not in ("none", "patton", "labbe"):
            raise ValueError("unknown blade added mass %r" % (self.blade_added_mass,))
        if self.q_map not in ("progress", "time", "split"):
            raise ValueError("unknown q_map %r" % (self.q_map,))
        if not 0.0 < float(self.surface_factor) <= 1.0:
            raise ValueError("surface_factor is a fraction of Patton's water in (0, 1], got %r" % (self.surface_factor,))

    # -- the pieces, each built one way -----------------------------------------------------------------------------
    def handle_fv(self):
        from .handle_fv import HandleForceVelocity
        return HandleForceVelocity(float(self.handle_fv_v0), "R1: Nordez et al. 2025 on-water, V0 %.2f m/s"
                                   % self.handle_fv_v0)

    def bend_dynamics(self):
        if self.shaft == "rigid":
            return None
        from .oar_bending import BendDynamics
        return BendDynamics(grip_damping_ratio=float(self.grip_damping))

    def oar_bending(self, boat, ei=None):
        """The shaft on ``boat``'s scull (``False``: rigid). ``ei`` overrides [L14]'s rigidity (a what-if)."""
        if self.shaft == "rigid":
            return False
        from .oar_bending import OarBending
        oar = boat.rig.seats[0].oarlocks[0].oar
        return OarBending.laschowski2014_scull(float(oar.blade_centre_outboard), float(oar.blade_length), ei=ei)

    def blade_immersion(self):
        from .blade_immersion import EntryImmersion
        return EntryImmersion(surface_factor=float(self.surface_factor), release_slip_deg=self.release_slip_deg)

    def simulator_options(self, boat, profile, ei=None) -> dict:
        """The hands-on-the-handle simulator's keyword arguments on ``boat`` under ``profile`` (its blade, by
        ``profile.blade_options``, plus this crew's oar-side settings): what rung 2 runs."""
        opts = dict(profile.blade_options(boat))
        if opts.get("blade_law") != "liftdrag" or not str(opts.get("blade_coefficients", "")).startswith(
                "crossflow-normal@"):
            raise ValueError("the forward crew was validated on the cross-flow normal blade; profile %r has %r"
                             % (profile.name, opts.get("blade_coefficients")))
        opts["blade_immersion"] = self.blade_immersion()
        opts["oar_bending"] = self.oar_bending(boat, ei=ei)
        bd = self.bend_dynamics()
        if bd is not None:
            opts["bend_dynamics"] = bd
        if self.release_after:
            opts["release_after"] = float(self.release_after)
        if self.blade_added_mass != "none":
            opts["blade_added_mass"] = self.blade_added_mass
        return opts

    def signature(self) -> tuple:
        """Every field, for cache keys and output names."""
        return tuple((f, getattr(self, f)) for f in self.__dataclass_fields__)
