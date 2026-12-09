r"""Blade-element momentum theory: the momentum half, and a strip solver for a hovering or climbing rotor
(SOURCES sec. 302).

The momentum half is one function, :func:`momentum_inflow`: the induced velocity of an actuator disc carrying a force
``F`` (on the disc, from the air) in a stream ``V`` (the air relative to the disc),

    w = -F / (2 rho A |V + w|),

Glauert's general form (Glauert 1926, ARC R&M 1111; Leishman, *Principles of Helicopter Aerodynamics*, 2nd ed.,
eqs. 2.124-2.126, 3.26). It contains hover (``V = 0``: ``|w| = sqrt(T / 2 rho A)``), axial climb
(``v (V_c + v) = T / 2 rho A``), the actuator disc of a wind turbine (``C_T = 4 a (1 - a)``, Betz's 16/27), and
forward flight (``v = T / 2 rho A sqrt(V^2 + v^2)``, which at high advance ratio is the elliptic wing of span 2R:
induced power ``T^2 / (q pi (2R)^2)``). :func:`rotor_hover` is the classical annulus-by-annulus solver for a rotor in
hover or axial climb, with Prandtl's tip loss; the tests check it against Leishman's closed forms and against
Caradonna & Tung's measured rotor (1981, NASA TM 81232).

The oar's air load (:mod:`coxswain.hydro.oar_air`) uses :func:`momentum_inflow` with Glauert's uniform inflow over the
oar's swept disc: its advance ratio ``V / (Omega R)`` is 1-3, where annulus momentum does not apply.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = ["momentum_inflow", "prandtl_tip_loss", "rotor_hover", "RotorResult"]


def momentum_inflow(force, stream, area, density):
    """Induced velocity ``w`` (vector, m/s) of an actuator disc of area ``area`` carrying ``force`` (the air's force
    on the disc, N) in the stream ``stream`` (the air's velocity relative to the disc far upstream, m/s).

    Solves ``w = -F / (2 rho A |V + w|)``: ``w = -m F_hat`` with ``m >= 0`` the smallest positive root of
    ``m^2 |V - m F_hat|^2 = (|F| / 2 rho A)^2`` (the normal working state; where ``V . F_hat > 0`` the larger roots
    are the turbulent-wake and windmill-brake branches, where momentum theory does not hold)."""
    force = np.asarray(force, dtype=float)
    stream = np.asarray(stream, dtype=float)
    f = float(np.linalg.norm(force))
    if f == 0.0:
        return np.zeros_like(force)
    u = force / f
    k = f / (2.0 * float(density) * float(area))
    vu = float(stream @ u)
    v2 = float(stream @ stream)
    roots = np.roots([1.0, -2.0 * vu, v2, 0.0, -k * k])
    real = roots[np.abs(roots.imag) < 1e-9 * max(1.0, np.abs(roots).max())].real
    m = float(real[real > 0.0].min())
    return -m * u


def prandtl_tip_loss(r, phi, blades):
    """Prandtl's tip-loss factor ``F = (2/pi) acos(exp(-f))``, ``f = (N/2)(1 - r)/(r phi)`` (``r`` = r/R, ``phi``
    the inflow angle, rad; Leishman eq. 3.105)."""
    r = np.asarray(r, dtype=float)
    phi = np.maximum(np.abs(np.asarray(phi, dtype=float)), 1e-9)
    f = 0.5 * blades * (1.0 - r) / (r * phi)
    return 2.0 / np.pi * np.arccos(np.clip(np.exp(-f), 0.0, 1.0))


@dataclass(frozen=True)
class RotorResult:
    thrust: float
    torque: float
    power: float
    ct: float
    cq: float
    r: np.ndarray            # r/R
    inflow: np.ndarray       # lambda(r) = (V_c + v) / (Omega R)
    dct_dr: np.ndarray


def rotor_hover(blades: int, radius: float, chord: Callable, twist: Callable, omega: float,
                polar: Callable, density: float = 1.225, climb: float = 0.0, tip_loss: bool = True,
                root: float = 0.1, n: int = 60, small_angle: bool = False) -> RotorResult:
    """Strip BEMT of a rotor in hover or axial climb.

    Each annulus balances the blade elements' thrust ``N 1/2 rho U^2 c (C_l cos phi - C_d sin phi) dr`` against the
    annulus momentum ``4 pi rho F (V_c + v) v r dr``. ``chord(x)``, ``twist(x)`` (rad) are functions of ``x = r/R``;
    ``polar(alpha, x, mach)`` returns ``(C_l, C_d)`` (``mach`` the section's Mach number at 340 m/s). ``root`` is the
    root cut-out (r/R). ``small_angle``: the classical closed forms' assumptions (``phi = lambda/x``, ``U = Omega r``,
    ``cos phi = 1``, ``sin phi = phi``), so that the solver can be checked against them to round-off. Returns thrust (N), torque (N m), power (W), ``C_T = T / rho A (Omega R)^2`` and ``C_Q``."""
    e = np.linspace(root, 1.0, n + 1)
    x = 0.5 * (e[1:] + e[:-1])
    dx = np.diff(e)
    tip_speed = omega * radius
    norm = density * np.pi * radius * radius * tip_speed ** 2
    lam_c = climb / tip_speed
    lam = np.zeros(n)
    dct = np.zeros(n)
    dcq = np.zeros(n)

    def element(li, xi):
        """Blade elements' (dC_T/dx, dC_Q/dx) at inflow ``li``: 1/2 sigma u^2 (C_l cos - C_d sin), times x for C_Q."""
        if small_angle:
            phi, u2, cos_p, sin_p = li / xi, xi * xi, 1.0, li / xi
        else:
            phi = np.arctan2(li, xi)
            u2, cos_p, sin_p = li * li + xi * xi, np.cos(phi), np.sin(phi)
        cl, cd = polar(twist(xi) - phi, xi, np.sqrt(u2) * tip_speed / 340.0)
        sigma_l = blades * chord(xi) / (np.pi * radius)
        return (0.5 * sigma_l * u2 * (cl * cos_p - cd * sin_p),
                0.5 * sigma_l * u2 * (cl * sin_p + cd * cos_p) * xi, phi)

    for i, xi in enumerate(x):
        def residual(li):
            t, _q, phi = element(li, xi)
            fl = prandtl_tip_loss(xi, phi, blades) if tip_loss else 1.0
            return t - 4.0 * fl * li * (li - lam_c) * xi       # blade element minus annulus momentum

        lo, hi = lam_c + 1e-12, lam_c + 0.6
        f_lo = residual(lo)
        for _ in range(200):
            if hi - lo < 1e-15:
                break
            mid = 0.5 * (lo + hi)
            f_mid = residual(mid)
            if (f_mid > 0.0) == (f_lo > 0.0):
                lo, f_lo = mid, f_mid
            else:
                hi = mid
        lam[i] = 0.5 * (lo + hi)
        dct[i], dcq[i], _ = element(lam[i], xi)
    ct = float(np.sum(dct * dx))
    cq = float(np.sum(dcq * dx))
    thrust, torque = ct * norm, cq * norm * radius
    return RotorResult(thrust, torque, torque * omega, ct, cq, x, lam, dct)
