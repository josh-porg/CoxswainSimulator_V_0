"""Each oar's own air load in strips (SOURCES sec. 301): the plate law, the schedule, the geometry, the switch."""
import numpy as np
import pytest

from coxswain.hydro.oar_air import (OarAirModel, feather_angle, plate_cn, recovery_fractions, vertical_angle,
                                    cylinder_cd)
from coxswain.hydro.wind import AIR_DENSITY
from coxswain.physics import PROFILES

PIN = [0.0, 0.8, 0.32]


def model(**kw):
    return OarAirModel(tip=2.01, inboard=0.875, blade_area=0.0779, blade_length=0.45, **kw)


def test_no_profile_sets_oar_air_yet():
    for name, profile in PROFILES.items():
        assert profile.oar_air is False, name


def test_plate_law_matches_ortiz_face_on_and_torres_mueller_at_small_angles():
    assert plate_cn(np.pi / 2, 2.5) == pytest.approx(1.14)
    assert plate_cn(np.pi / 2, 0.4) == pytest.approx(1.04)
    # below their alpha_m, Torres & Mueller's law as a normal force, exactly, at every AR in their table
    from coxswain.hydro.oar_air import TORRES_MUELLER
    for ar, am, kp, _k in TORRES_MUELLER:
        a = np.radians(am - 0.5)
        assert plate_cn(a, ar) == pytest.approx(np.sin(a) * (kp * np.cos(a) + np.pi * np.sin(a)), rel=1e-12)
    # the bracket keeps the join used before: continuous where the law hands over to Ortiz et al. at 25 deg
    for ar in (0.5, 1.0, 2.5):
        assert plate_cn(np.radians(24.999), ar, "ortiz") == pytest.approx(plate_cn(np.radians(25.0), ar, "ortiz"),
                                                                           rel=1e-3)


def test_past_stall_the_plate_follows_mueller_and_torres_measurements_then_ortiz():
    """Their measured C_L cos a + C_D sin a at their last angle exactly (the misfit shift has faded); continuous at
    alpha_m, at the last measured angle and at the hand-over; Ortiz et al. beyond; the table is the committed CSV."""
    import csv
    import os
    from coxswain.hydro.oar_air import MUELLER_TORRES_STALL, ORTIZ_CN, STALL_HANDOVER, TORRES_MUELLER
    path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "literature", "mueller_torres_rect_re1e5.csv")
    rows = [r for r in csv.reader(open(path)) if r and not r[0].startswith("#")][1:]
    for ar, (a, cl, cd) in MUELLER_TORRES_STALL.items():
        mine = [(float(x), float(y), float(z)) for k, x, y, z in rows if float(k) == ar]
        assert mine == list(zip(a, cl, cd)), ar
        r = np.radians(a[-1])
        assert plate_cn(r, ar) == pytest.approx(cl[-1] * np.cos(r) + cd[-1] * np.sin(r), rel=1e-12)
    am = {ar: m for ar, m, _kp, _k in TORRES_MUELLER}
    for ar in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        end = MUELLER_TORRES_STALL[min(ar, 1.5)][0][-1]
        for knot in (am[ar], end, end + STALL_HANDOVER):
            lo, hi = plate_cn(np.radians(knot - 1e-6), ar), plate_cn(np.radians(knot + 1e-6), ar)
            assert lo == pytest.approx(hi, abs=1e-6), (ar, knot)
    w = np.log(2.0 / 0.4) / np.log(2.5 / 0.4)
    ortiz = (1 - w) * np.interp(70.0, *ORTIZ_CN[0.4]) + w * np.interp(70.0, *ORTIZ_CN[2.5])
    assert plate_cn(np.radians(70.0), 2.0) == pytest.approx(ortiz, rel=1e-12)
    # the two laboratories past stall: within ~10 % at AR 2 by 40 deg, 1.6-2 x apart at AR 0.5
    assert plate_cn(np.radians(40.0), 2.0) / plate_cn(np.radians(40.0), 2.0, "ortiz") == pytest.approx(1.0, abs=0.1)
    assert 1.6 < plate_cn(np.radians(40.0), 0.5) / plate_cn(np.radians(40.0), 0.5, "ortiz") < 2.0


def test_helmbold_is_torres_muellers_potential_slope():
    from coxswain.hydro.oar_air import TORRES_MUELLER, _helmbold
    for ar, _am, kp, _k in TORRES_MUELLER:
        assert _helmbold(ar) / kp == pytest.approx(1.0, abs=0.10)


def test_the_normal_force_reproduces_torres_muellers_drag_due_to_lift():
    """No leading-edge suction: the plate's force is normal to it, so its drag due to lift is C_L tan(alpha); Torres &
    Mueller measured C_D - C_D0 = K C_L^2."""
    from coxswain.hydro.oar_air import TORRES_MUELLER
    for ar, _am, _kp, k in TORRES_MUELLER:
        a = np.radians(10.0)
        cn = plate_cn(a, ar)
        cl, cdi = cn * np.cos(a), cn * np.sin(a)
        assert cdi / (k * cl * cl) == pytest.approx(1.0, abs=0.2), ar


def test_cylinder_cd_is_flat_on_the_shafts_range():
    assert np.all(np.abs(cylinder_cd([1e4, 2e4, 1e5]) - 1.18) < 0.05)


def test_feather_schedule_and_gravenhorst_cross_check():
    assert feather_angle(0.0, 32)[0] == pytest.approx(0.0)
    assert feather_angle(0.5, 32)[0] == pytest.approx(np.pi / 2)
    assert feather_angle(1.0, 32)[0] == pytest.approx(0.0, abs=1e-12)
    assert feather_angle(-0.2, 32) == (0.0, 0.0)                     # the drive: square
    s = np.linspace(0, 1, 4001)
    frac = np.mean([feather_angle(x, 32.0)[0] > np.pi / 4 for x in s])
    assert 0.6 < frac < 0.7                                          # Gravenhorst 0.599 at 29-36 spm
    f_f, f_c = recovery_fractions(22.0)
    assert f_f == pytest.approx(0.38 / 1.79) and f_c == pytest.approx(0.62 / 1.79)


def test_vertical_angle_is_zero_at_release_and_catch_and_kleshnevs_height_mid_recovery():
    assert vertical_angle(0.0, 32)[0] == pytest.approx(0.0)
    assert vertical_angle(1.0, 32)[0] == pytest.approx(0.0, abs=1e-12)
    assert np.degrees(vertical_angle(0.5, 32)[0]) == pytest.approx(3.0)
    assert np.degrees(vertical_angle(0.0, 32, drive_fraction_done=0.5)[0]) == pytest.approx(-6.0)


def _blade_only(m, *args):
    with_blade = m.loads(*args[:8], True, *args[8:])
    shaft = m.loads(*args[:8], False, *args[8:])
    return np.asarray(with_blade[0]) - np.asarray(shaft[0]), with_blade[2] - shaft[2]


def test_square_blade_in_still_air_is_the_plates_face_on_drag():
    m = model(induction=False)
    v = 5.0
    f, _ = _blade_only(m, PIN, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [v, 0, 0], np.zeros(3), np.zeros(3))
    expected = 0.5 * AIR_DENSITY * v * v * 0.0779 * plate_cn(np.pi / 2, 0.45 ** 2 / 0.0779)
    assert f[0] == pytest.approx(-expected, rel=1e-12)
    assert abs(f[1]) < 1e-12


def test_feathered_blade_is_a_lifting_plate_with_the_measured_zero_lift_drag():
    from coxswain.hydro.oar_air import AIR_VISCOSITY, EDGE_CD0
    m = model(induction=False)
    level = np.arcsin(0.32 / m.blade_centre)                 # the oar level: elevation zero
    f, _ = _blade_only(m, PIN, 1, 0.0, 0.0, level, 0.0, np.pi / 2, 0.0, [5.0, 0, 0], np.zeros(3), np.zeros(3))
    q_a = 0.5 * AIR_DENSITY * 25.0 * 0.0779
    re = 5.0 * (0.0779 / 0.45) / AIR_VISCOSITY
    assert f[0] == pytest.approx(-q_a * (2 * 1.328 / np.sqrt(re) + EDGE_CD0), rel=1e-12)
    assert abs(f[2]) < 1e-12                                  # no flow through the plate: no lift
    # 4 deg short of flat (the feather turning): the normal force is the plate law's, exactly
    up, _ = _blade_only(m, PIN, 1, 0.0, 0.0, level, 0.0, np.radians(86.0), 0.0, [5.0, 0, 0], np.zeros(3),
                        np.zeros(3))
    n = np.cos(np.radians(86.0)) * np.array([1.0, 0, 0]) + np.sin(np.radians(86.0)) * np.array([0, 0, 1.0])
    assert abs(up @ n) == pytest.approx(q_a * plate_cn(np.radians(4.0), 0.45 ** 2 / 0.0779), rel=1e-12)
    assert abs(up @ n) > 5 * abs(f[0])


def test_momentum_inflow_is_glauerts_for_the_oars_own_force():
    """The returned load is the fixed point: the strips' total force and Glauert's inflow of that force agree."""
    from coxswain.hydro.bemt import momentum_inflow
    on, off = model(), model(induction=False)
    args = (PIN, 1, 0.0, 0.0, np.arcsin(0.32 / on.blade_centre), 0.0, 0.0, 0.0, True, [5.0, 0, 0], np.zeros(3),
            np.zeros(3))
    f_on, f_off = on.loads(*args)[0], off.loads(*args)[0]
    w = momentum_inflow(f_on, [-5.0, 0.0, 0.0], np.pi * on.tip ** 2, AIR_DENSITY)
    again = on._loads(*args, induced=w)[0]
    assert np.max(np.abs(again - f_on)) < 1e-10 * np.linalg.norm(f_on)
    assert 0.0 < f_on[0] - f_off[0] < 0.01 * abs(f_off[0])    # it slows the air, by ~0.2 %


def test_the_shaft_follows_the_cross_flow_component():
    m = model()
    f0, _, _ = m.loads(PIN, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, [5.0, 0, 0], np.zeros(3), np.zeros(3))
    f30, _, _ = m.loads(PIN, 1, np.radians(30.0), 0.0, 0.0, 0.0, 0.0, 0.0, False, [5.0, 0, 0], np.zeros(3),
                        np.zeros(3))
    # yawed 30 deg: normal speed cos 30, force cos^2 30 along the normal, its fore-aft part one more cos 30
    ratio = f30[0] / f0[0]
    assert ratio == pytest.approx(np.cos(np.radians(30.0)) ** 3, rel=0.05)


def test_the_swing_moves_the_blades_centre_of_pressure_outboard():
    m = model()
    elev0 = np.arcsin(0.32 / m.blade_centre)
    f, pm = _blade_only(m, PIN, 1, 0.0, 2.6, elev0, 0.0, 0.0, 0.0, [4.6, 0, 0], np.zeros(3), np.zeros(3))
    r_cp = pm / f[0]
    assert m.blade_centre < r_cp < m.blade_centre + 0.02


def test_a_pair_of_oars_in_still_air_has_no_sway_force_or_yaw_moment():
    m = model()
    total_f, total_m = np.zeros(3), np.zeros(3)
    for side in (1, -1):
        f, mo, _ = m.loads([0.0, side * 0.8, 0.32], side, 0.3, 1.5, 0.05, 0.0, 0.7, 0.0, True, [5.0, 0, 0],
                           np.zeros(3), np.zeros(3))
        total_f += f
        total_m += mo
    assert abs(total_f[1]) < 1e-9 and abs(total_m[2]) < 1e-9 and abs(total_m[0]) < 1e-9


def test_headwind_raises_and_tailwind_lowers_the_drag():
    m = model()
    args = (PIN, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, [5.0, 0, 0], np.zeros(3))
    calm = m.loads(*args, np.zeros(3))[0][0]
    head = m.loads(*args, np.array([-5.0, 0, 0]))[0][0]
    tail = m.loads(*args, np.array([5.0, 0, 0]))[0][0]
    assert head < calm < tail < 0.0


def test_the_switch_removes_the_lumps_oar_share_and_enters_the_cache_key():
    from coxswain.boats.catalog import single_scull
    from coxswain.sim.dynamic_oar import DynamicOarSimulator, _match_key
    boat = single_scull()
    plain = DynamicOarSimulator(boat, peak_torque=100.0)
    assert plain.aero.oar_area > 0.0 and plain._oar_air is None
    key_off = _match_key(boat, 300.0, "rest", "slip")
    boat.oar_air = True
    sim = DynamicOarSimulator(boat, peak_torque=100.0)
    assert sim.aero.oar_area == 0.0 and sim._oar_air is not None
    assert sim.aero.crew_area == plain.aero.crew_area
    assert _match_key(boat, 300.0, "rest", "slip") != key_off


def test_in_a_calm_the_excess_convention_adds_nothing_and_still_air_adds_the_drag():
    from coxswain.boats.catalog import single_scull
    from coxswain.core.state import State
    from coxswain.sim.dynamic_oar import DynamicOarSimulator
    boat = single_scull()
    boat.oar_air = True
    sim = DynamicOarSimulator(boat, peak_torque=100.0)
    y = sim.augmented_initial_state(surge_speed=4.5)
    state = State.from_vector(y[:12])
    angles, rates = np.array([0.2]), np.array([1.5])
    sim._in_air = np.array([True])
    f, m = sim._with_oar_air(0.0, state, angles, rates, np.zeros(3), np.zeros(3))
    assert np.allclose(f, 0.0) and np.allclose(m, 0.0)
    out = sim._oar_air_torques(0.0, state, angles, rates, np.zeros((1, 2)))
    assert np.allclose(out, 0.0)
    boat.charge_still_air = True
    f, m = sim._with_oar_air(0.0, state, angles, rates, np.zeros(3), np.zeros(3))
    assert f[0] < -1.0 and abs(f[1]) < 1e-9 and abs(m[2]) < 1e-9     # both oars: drag, no sway, no yaw
