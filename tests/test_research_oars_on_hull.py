"""Research hulls carry their oars; the shipped ones do not (docs/SOURCES.md sec. 288).

The catalogue's hull masses are the class minimum boat weights and the measured athletes' boat masses are the boat as
weighed without its oars, so ``Boat.total_mass`` (hull + crew + coxswain) left 2.4-2.75 kg of a single and 21.6 kg of
an eight displacing no water and carrying no surge momentum. The research profiles put the oars in ``total_mass``;
the shipped game is frozen without them.
"""

import dataclasses

from coxswain import physics
from coxswain.boats import catalog


def _oars(boat):
    return sum(lock.oar.mass for seat in boat.rig.seats for lock in seat.oarlocks)


def test_shipped_is_unchanged_and_the_research_profiles_carry_the_oars():
    assert physics.resolve(physics.SHIPPED).oars_on_hull is False
    assert physics.resolve("research").oars_on_hull is True
    assert physics.resolve("learned").oars_on_hull is True
    for name in ("1x", "8+"):
        built = catalog.build(name, rate=30.0)
        assert built.oars_on_hull is False and built.carried_oar_mass == 0.0      # as built, before any profile
        shipped = physics.resolve(physics.SHIPPED).apply(catalog.build(name, rate=30.0))
        assert shipped.carried_oar_mass == 0.0
        assert shipped.total_mass == shipped.hull_mass + shipped.crew_mass + shipped.coxswain_mass
        research = physics.resolve("research").apply(catalog.build(name, rate=30.0))
        assert research.carried_oar_mass == _oars(research) > 0.0
        assert abs(research.total_mass - (shipped.total_mass + _oars(research))) < 1e-9
        assert research.hull_mass == shipped.hull_mass                           # the hull's own mass is not edited


def test_the_carried_mass_is_the_rigs_own_oars():
    single = physics.resolve("research").apply(catalog.build("1x", rate=30.0))
    assert abs(single.carried_oar_mass - 2.4) < 1e-12                            # two 1.2 kg sculls ([CR06] Table 1)
    eight = physics.resolve("research").apply(catalog.build("8+", rate=30.0))
    assert abs(eight.carried_oar_mass - 8 * 2.7) < 1e-12


def test_an_oar_replaced_after_the_profile_is_carried_at_its_new_mass():
    """One path: the mass is read from the rig, not stored when the profile is applied, so a study that swaps the
    oar afterwards (rung 2's measured 1.375 kg scull) is carried right."""
    boat = physics.resolve("research").apply(catalog.build("1x", rate=30.0))
    before = boat.total_mass
    boat.rig = dataclasses.replace(boat.rig, seats=tuple(
        dataclasses.replace(seat, oarlocks=tuple(
            dataclasses.replace(lock, oar=dataclasses.replace(lock.oar, mass=1.375)) for lock in seat.oarlocks))
        for seat in boat.rig.seats))
    assert abs(boat.carried_oar_mass - 2.75) < 1e-12
    assert abs(boat.total_mass - (before + 0.35)) < 1e-9


def test_applying_the_shipped_profile_takes_the_oars_off_again():
    boat = physics.resolve("research").apply(catalog.build("1x", rate=30.0))
    carried = boat.total_mass
    physics.resolve(physics.SHIPPED).apply(boat)
    assert boat.carried_oar_mass == 0.0 and boat.total_mass < carried


def test_the_hull_sits_deeper_and_the_matched_torque_key_sees_it():
    from coxswain.sim.dynamic_oar import _match_key
    with_oars = physics.resolve("research").apply(catalog.build("1x", rate=30.0))
    without = physics.resolve("research").apply(catalog.build("1x", rate=30.0))
    without.oars_on_hull = False
    assert with_oars.equilibrium_heave() < without.equilibrium_heave()           # deeper: more water displaced
    args = (300.0, "sweep", "liftdrag")
    assert _match_key(with_oars, *args) != _match_key(without, *args)
