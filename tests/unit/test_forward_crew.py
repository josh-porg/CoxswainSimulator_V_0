"""R1 (adopted 2026-12-05): the validated rung-2 configuration lives on the research profile as one ForwardCrew, and the
simulator's oar-side options come from it by one path (coxswain.crew.forward_crew)."""
import pytest

from coxswain import physics
from coxswain.boats import catalog
from coxswain.crew.forward_crew import ForwardCrew


def _scull():
    return physics.resolve("research").apply(catalog.build("1x", rate=32.0))


def test_the_research_profiles_carry_the_validated_crew_and_shipped_does_not():
    for name in ("research", "learned"):
        fc = physics.resolve(name).forward_crew
        assert fc == ForwardCrew()
        assert (fc.takeover_deg, fc.handle_fv_v0, fc.surface_factor, fc.release_slip_deg, fc.release_after,
                fc.grip_damping) == (6.0, 4.53, 0.1, 16.6, 0.5, 0.14)
    assert physics.resolve(physics.SHIPPED).forward_crew is None
    with pytest.raises(ValueError):
        physics.resolve(physics.SHIPPED).forward_options(catalog.build("1x", rate=32.0))


def test_the_options_are_the_ladders_configuration():
    profile = physics.resolve("research")
    boat = _scull()
    opts = profile.forward_options(boat)
    assert opts["blade_law"] == "liftdrag" and opts["blade_coefficients"].startswith("crossflow-normal@")
    assert opts["blade_span"] == pytest.approx(float(boat.rig.seats[0].oarlocks[0].oar.blade_length))
    assert opts["blade_immersion"].surface_factor == pytest.approx(0.1)
    assert opts["blade_immersion"].release_slip_deg == pytest.approx(16.6)
    assert opts["release_after"] == pytest.approx(0.5)
    assert opts["blade_added_mass"] == "patton"
    assert opts["bend_dynamics"].grip_damping_ratio == pytest.approx(0.14)
    assert opts["oar_bending"] is not False
    assert "liftdrag_blade" not in opts                    # the simulator builds the blade from the profile's name


def test_a_rigid_forward_crew_has_no_shaft_state():
    opts = ForwardCrew(shaft="rigid").simulator_options(_scull(), physics.resolve("research"))
    assert opts["oar_bending"] is False and "bend_dynamics" not in opts


def test_a_forward_crew_needs_the_dynamic_oar():
    with pytest.raises(ValueError):
        physics.PhysicsProfile(name="x", summary="", blade_tier=0, rower="prescribed", forward_crew=ForwardCrew())


def test_bad_settings_are_refused():
    for bad in (dict(shaft="bendy"), dict(blade_added_mass="lots"), dict(q_map="phase"), dict(surface_factor=0.0)):
        with pytest.raises(ValueError):
            ForwardCrew(**bad)
