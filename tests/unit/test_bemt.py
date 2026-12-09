"""BEMT against known cases (SOURCES sec. 302): Glauert's momentum theory in its four regimes, the hover rotor's closed
forms, and Knight & Hefner's measured rotors."""
import csv
import os

import numpy as np
import pytest

from coxswain.hydro.bemt import momentum_inflow, rotor_hover

RHO = 1.225
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_hover_induced_velocity():
    T, A = 50.0, 2.0
    w = momentum_inflow([0.0, 0.0, T], [0.0, 0.0, 0.0], A, RHO)
    assert w[0] == 0.0 and w[1] == 0.0
    assert w[2] == pytest.approx(-np.sqrt(T / (2 * RHO * A)), rel=1e-9)


def test_axial_climb():
    T, A, vc = 50.0, 2.0, 3.0
    vh2 = T / (2 * RHO * A)
    w = momentum_inflow([0.0, 0.0, T], [0.0, 0.0, -vc], A, RHO)          # climbing: the air comes down through it
    assert -w[2] == pytest.approx(-vc / 2 + np.sqrt(vc * vc / 4 + vh2), rel=1e-9)


@pytest.mark.parametrize("a", [0.05, 0.2, 1.0 / 3.0, 0.45])
def test_actuator_disc_windmill(a):
    """A drag device in a stream U: C_T = 4 a (1 - a) gives back the axial induction a; power at a = 1/3 is Betz's."""
    U, A = 8.0, 3.0
    D = 0.5 * RHO * A * U * U * 4 * a * (1 - a)
    w = momentum_inflow([D, 0.0, 0.0], [U, 0.0, 0.0], A, RHO)
    assert -w[0] / U == pytest.approx(a, rel=1e-8)
    if abs(a - 1.0 / 3.0) < 1e-12:
        cp = D * (U + w[0]) / (0.5 * RHO * A * U ** 3)
        assert cp == pytest.approx(16.0 / 27.0, rel=1e-8)


def test_forward_flight_is_glauerts_relation_and_tends_to_the_elliptic_wing():
    """Edgewise, v sqrt(V^2 + v^2) = T / 2 rho A to round-off; Glauert's induced power T v tends to Prandtl's elliptic
    wing of span 2R, T^2 V / (q pi (2R)^2), the difference being exactly the factor V / sqrt(V^2 + v^2)."""
    R, T = 2.0, 5.0
    A = np.pi * R * R
    for V in (2.0, 5.0, 20.0):
        w = momentum_inflow([0.0, 0.0, T], [-V, 0.0, 0.0], A, RHO)
        v = -w[2]
        assert v * np.sqrt(V * V + v * v) == pytest.approx(T / (2 * RHO * A), rel=1e-12)
        assert w[0] == 0.0 and w[1] == 0.0
        q = 0.5 * RHO * V * V
        elliptic = T * T / (q * np.pi * (2 * R) ** 2) * V
        assert T * v / elliptic == pytest.approx(V / np.sqrt(V * V + v * v), rel=1e-12)


def _linear(a0):
    return lambda alpha, x, mach: (a0 * alpha, 0.0)


def test_untwisted_rotor_inflow_closed_form():
    """Linear aerodynamics, small angles, no tip loss: lambda(x) = (sigma a/16)(sqrt(1 + 32 theta x/(sigma a)) - 1)
    (Leishman eq. 3.59; Knight & Hefner's eq. 11) to the root-finder's tolerance, and dC_T/dx = 4 lambda^2 x."""
    R, c, N, a0, th = 1.0, 0.06, 3, 2 * np.pi, np.radians(4.0)
    res = rotor_hover(N, R, lambda x: c, lambda x: th, 30.0, _linear(a0), tip_loss=False, root=0.1, n=400,
                      small_angle=True)
    sig = N * c / (np.pi * R)
    closed = sig * a0 / 16 * (np.sqrt(1 + 32 * th * res.r / (sig * a0)) - 1)
    assert np.max(np.abs(res.inflow / closed - 1)) < 1e-12
    assert np.max(np.abs(res.dct_dr / (4 * closed ** 2 * res.r) - 1)) < 1e-11
    # the thrust integral: the midpoint rule's O(dx^2) error against adaptive quadrature
    from scipy.integrate import quad
    exact = quad(lambda x: 4 * x * (sig * a0 / 16 * (np.sqrt(1 + 32 * th * x / (sig * a0)) - 1)) ** 2, 0.1, 1.0,
                 epsabs=1e-15, epsrel=1e-13)[0]
    assert res.ct == pytest.approx(exact, rel=2e-6)


def test_ideal_twist_gives_uniform_inflow():
    """theta = theta_tip / x, small angles: uniform inflow (Leishman eq. 3.61), and C_T = 2 lambda^2 (1 - x_root^2)
    exactly (the integrand is linear in x, which the midpoint rule integrates exactly)."""
    R, c, N, a0, tht = 1.0, 0.06, 3, 2 * np.pi, np.radians(5.0)
    res = rotor_hover(N, R, lambda x: c, lambda x: tht / x, 30.0, _linear(a0), tip_loss=False, root=0.2, n=40,
                      small_angle=True)
    sig = N * c / (np.pi * R)
    lam = sig * a0 / 16 * (np.sqrt(1 + 32 * tht / (sig * a0)) - 1)
    assert np.max(np.abs(res.inflow / lam - 1)) < 1e-12
    assert res.ct == pytest.approx(2 * lam * lam * (1 - 0.2 ** 2), rel=1e-12)


def test_exact_angles_depart_from_the_closed_form_by_the_small_angle_terms_only():
    """Without the small-angle assumptions the inflow differs, by second order in phi: under 1 % at 4 deg."""
    R, c, N, a0, th = 1.0, 0.06, 3, 2 * np.pi, np.radians(4.0)
    full = rotor_hover(N, R, lambda x: c, lambda x: th, 30.0, _linear(a0), tip_loss=False, root=0.1, n=40)
    small = rotor_hover(N, R, lambda x: c, lambda x: th, 30.0, _linear(a0), tip_loss=False, root=0.1, n=40,
                        small_angle=True)
    phi = small.inflow / small.r
    assert np.all(np.abs(full.inflow / small.inflow - 1) < 2 * phi ** 2 + 1e-12)


def test_knight_hefner_measured_rotors():
    """Knight & Hefner's untwisted NACA 0015 rotors (a0 = 5.75): with Prandtl's tip loss, within 6 % from 6 to 12 deg
    and 11 % at 4 deg (at low pitch the theory reads high, as in their own comparison: "fairly good agreement ...
    except for small values")."""
    R, c = 0.762, 0.0508
    rows = [r for r in csv.reader(open(os.path.join(ROOT, "data", "literature", "knight_hefner1937_hover.csv")))
            if r and not r[0].startswith("#") and r[0] != "blades"]
    checked = 0
    for blades, _sig, deg, _kh, ct in rows:
        deg = float(deg)
        if deg < 4.0:
            continue
        res = rotor_hover(int(blades), R, lambda x: c, lambda x: np.radians(deg), 100.0,
                          lambda a, x, m: (5.75 * a, 0.01), tip_loss=True, root=5.0 / 30.0)
        assert res.ct / float(ct) == pytest.approx(1.0, abs=0.06 if deg >= 6.0 else 0.11), (blades, deg)
        checked += 1
    assert checked == 8
