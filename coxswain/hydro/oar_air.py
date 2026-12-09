r"""The air load on each oar, strip by strip: shaft and blade, square and feathered (SOURCES secs. 301-302).

Why the lump is replaced
------------------------
:class:`~coxswain.hydro.wind.AeroModel` carries the oars as half of [K13]'s calibrated still-air drag area, a bluff
body at one point 0.85 m to one side, driven by the hull's apparent wind. Filter's tunnel figure (the 50 % share) was
measured on static oars; on the water the blade is in the water for the drive, feathered for most of the recovery,
and swings about the pin, so the air it meets is

    w(r) = s(z) W  -  ( V_hull + omega x p(r) + r d(e_r)/dt )        (hull frame)

at a point ``p(r) = p_pin + r e_r`` along the oar: the wind ``W`` at the point's height through the logarithmic
profile ``s(z)`` (:func:`~coxswain.hydro.wind.log_profile_factor`), minus the hull's own velocity at that point and
the oar's swing about its offset pivot, the pin. Sized on a measured stroke (SOURCES sec. 300), the oars carry about
half the lump's still-air share, 83 % of it on the recovery.

The shaft: blade-element strips
-------------------------------
Each strip of the shaft is a circular cylinder in cross-flow. The cross-flow ("independence") principle -- the force
follows the velocity component normal to the axis, the axial component does nothing -- was verified on oar shafts
at 30 and 60 degrees of yaw by Kuyt, Greidanus & Westerweel (2016, Procedia Eng. 147:110), whose measured sculls set
the diameters (40 mm at the oarlock, 35 mm at the blade). ``C_D(Re)`` is the smooth cylinder's subcritical curve
(:data:`CYLINDER_CD`); a shaft of length/diameter ~40 needs no finite-length correction (0.98, White, Fluid Mechanics,
Table 7.3). The shaft's Reynolds numbers on a racing stroke, 5e3 to 2e4, sit on the curve's flat part.

The momentum half of blade-element-momentum theory is included although it is small, so that the method is the one
validated on known rotor cases (:mod:`coxswain.hydro.bemt`, SOURCES sec. 302). The boat advances at 1-3 times the
blade's swing speed (advance ratio ``V / Omega R``), where annulus momentum does not apply, so the inflow is Glauert's
uniform forward-flight form over the oar's swept disc, pin to tip (:func:`~coxswain.hydro.bemt.momentum_inflow`),
iterated with the strips: 0.01-0.05 m/s, about 0.2 % of the load. The blade's own near-field downwash is in its
measured low-aspect-ratio coefficients; its share of the disc-mean inflow is ~A_blade/A_disc, under 1 %.

The blade: a flat plate swinging about an offset pivot
------------------------------------------------------
Each spanwise strip of the blade sees its own velocity ``w(r)``, so the spanwise centre of pressure is not assumed:
it follows from the velocity varying along the span with the swing, as the water blade's strips do
(:mod:`coxswain.crew.blade_strips`). Strip theory with translating-plate coefficients is justified by the Rossby
number: the blade centre is ``r/c ~ 10`` chords from the pin, and the rotational (Coriolis and centripetal)
accelerations that change a revolving wing's flow scale as ``1/Ro`` and matter at ``Ro <~ 3`` (Lentink & Dickinson
2009, J. Exp. Biol. 212:2705); on the oar the boat's advance dominates the swing besides.

On each strip the load is the plate's **normal force** ``1/2 rho w^2 C_N(alpha) dA`` along the plate normal, ``alpha``
the angle between ``w`` and the plate's plane: Ortiz, Rival & Wood (2015, Energies 8:2438) measured the drag/lift
ratio of thin plates of aspect ratio 0.4-9 to follow ``tan(alpha)`` at every incidence (a pressure force, normal to
the plate) at Reynolds numbers 6e4-2e5, the blade's range on the recovery (4e4-1.2e5). ``C_N(alpha)`` is their
measured free-stream curve (:data:`ORTIZ_CN`), read at the aspect ratio the in-plane flow sees: across the blade
(feathered, the flow perpendicular to the shaft) the span is the blade's length, ``AR = L^2/A ~ 2.6``; along the shaft
(square, the flow's in-plane part runs along the shaft) it is the blade's width, ``AR = A/L^2 ~ 0.4`` -- the two
curves they measured, interpolated in log AR between. Below 25 deg it is Torres & Mueller's measured law for thin
rectangular plates of AR 0.5-2 at Re 7e4-1e5 (2004, AIAA J. 42:865; their fits tabulated by Ortiz et al., Table 1),
``C_L = sin a cos a (K_p cos a + pi sin a)`` -- potential lift and the side edges' vortex lift -- as a normal force;
past their ``alpha_m`` (13-35 deg) their own measurements through stall (Mueller & Torres's report, Fig. A.41/A.42,
``C_L cos a + C_D sin a``) to their last angle, 40-47.5 deg, handed over to Ortiz et al.'s curve within 10 degrees
(:func:`plate_cn`; Ortiz et al. from 25 deg is the bracket). Helmbold's slope is within 10 %
of their measured ``K_p``. With the force normal to the plate (no leading-edge suction) the drag due to lift is
``C_L tan(alpha)``, which reproduces their measured ``K C_L^2`` within 20 % at every AR (3 % at AR 2).

Feathered, the blade is still a lifting plate: flat, its plane holds both the boat's motion and the swing, and its
incidence comes from whatever tips the flow through it -- the feather turning, the oar rising and falling, the hull's
heave and pitch, the wind -- all through the same law. Its zero-lift drag is Torres & Mueller's measured ``C_D0``
0.015, as laminar friction on both faces (Blasius, ``1.328/sqrt(Re)``, so it rises at the blade's lower Re) plus the
rest, the edges' pressure drag (:data:`EDGE_CD0`), along the in-plane flow.

*Chordwise* centre of pressure: Ortiz et al. measured it 0-0.1 chord ahead of the plate centre over 25-70 deg
(their Fig. 9b; their "remarkably accurate" centre). It moves the pin moment's arm by at most 0.1 of the in-plane
chord, under 1 % of the 1.8 m arm, and is left at the strip's centre.

Near the water
--------------
Kleshnev (row2k, 29 Nov 2021, BioRow database n > 37 000) puts the blade's centre 8-10 cm above the water mid-recovery
(vertical oar angle ~2.5 deg, 3.0-3.5 in small sculling boats at high rates), rising 2-3 deg before the catch to give
room to square (the half-width is ~3 deg). A plate that close to a wall carries less force: Ortiz et al.'s minimum
clearance cut the normal coefficient of their AR 2.5 plate from ~1.15 to ~0.7 at 50-90 deg -- in their tunnel floor's
sheared boundary layer, so partly the slower air there, which the boat's own apparent wind does not have. So
:attr:`OarAirModel.near_wall` is a bracket on the blade's normal force, 1.0 (free stream, the default) to 0.6.

Unsteadiness
------------
Reduced frequencies on the recovery: the swing ``k = omega c / 2U`` 0.03-0.09 (quasi-steady at the low end,
mildly unsteady at the high end; Leishman, Principles of Helicopter Aerodynamics, sec. 8.2); the feather and the
squaring, on Sabatini & Genovese's measured durations (2006, WSEAS Conf. Automation & Information, Table 1), pitch
rates ``theta' c / 2U`` 0.05-0.10 and 0.03-0.04. The shaft sheds vortices at ~25 Hz against the stroke's 0.5 Hz, so
its mean load is quasi-steady. The pitching blade's first-order unsteady term, the rotational circulation of a plate
pitching about an axis at ``x0`` chords from its leading edge, ``dF = C_rot rho U theta' c^2 dr`` with
``C_rot = pi (3/4 - x0)`` (Sane & Dickinson 2002, J. Exp. Biol. 205:1087, eq. 3; the quasi-steady limit of
Theodorsen's pitch-rate term), is available as :attr:`OarAirModel.pitch_axis` (``None``: off). Where the shaft meets a
hatchet blade, and so ``x0``, is not sourced; the term is a bracket. Added mass in air is ~0.01 kg per blade and is
not modelled.

The feather and the blade's height
----------------------------------
:func:`feather_angle`: the blade turns 0 -> 90 deg over the first ``f_F`` of the recovery, holds, and squares over the
last ``f_C``, each turn a smoothstep (the bell-shaped rate pulses of Sabatini & Genovese's Fig. 3). ``f_F`` and ``f_C``
are their measured feather and squaring durations as fractions of the recovery, 0.21 / 0.35 at 22 spm and
0.25 / 0.57 at 44 spm, interpolated in stroke rate. Cross-check: at 29-36 spm Gravenhorst (2015, ETH thesis,
Table 12; 18 scullers) has the blade past 45 deg for 0.599 of the recovery; this schedule gives 0.66 at 32 spm.

:func:`vertical_angle`: Kleshnev's profile for a single sculler, 0 at the release and the catch (the blade centre at
the water), 2.8-3.6 deg through the recovery (rising with rate), up to 4.6-6.1 deg just before the catch; in the
drive, buried, -6 deg at its deepest (his Fig. 1). The vertical angle is about the pin and zero puts the blade centre
at the waterline, so the oar's elevation is ``psi - psi_0``, ``sin(psi_0) = z_pin / r_c``, and a strip at ``r`` is at
``z_pin + r sin(psi - psi_0)``.

What this module does not do: decide whether the still-air part is charged. The simulator charges the excess over
still air, as it does for the lump, unless the boat charges still air (SOURCES sec. 297).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bemt import momentum_inflow
from .wind import AIR_DENSITY, ANEMOMETER_HEIGHT, WATER_ROUGHNESS

__all__ = ["OarAirModel", "feather_angle", "vertical_angle", "recovery_fractions", "plate_cn", "cylinder_cd",
           "ORTIZ_CN", "TORRES_MUELLER", "MUELLER_TORRES_STALL", "EDGE_CD0", "CYLINDER_CD", "AIR_VISCOSITY"]

#: Kinematic viscosity of air at 15 C, m^2/s.
AIR_VISCOSITY = 1.48e-5

#: Smooth circular cylinder in cross-flow, subcritical: ``(Re, C_D)``, interpolated in log Re (White, Fluid
#: Mechanics, Fig. 5.3a / 7.16a, read at the decades; flat at ~1.2 from 1e4 to 2e5).
CYLINDER_CD = ((1e2, 1.6), (1e3, 1.0), (3e3, 0.95), (1e4, 1.15), (3e4, 1.2), (2e5, 1.2), (3e5, 0.9), (1e6, 0.35))

#: Ortiz, Rival & Wood (2015) Fig. 4c, free-stream normal coefficient of thin rectangular plates, read at their
#: measured incidences (deg) to +-0.05: ``{aspect ratio: ((alpha_deg...), (C_N...))}``. AR 0.4 and 2.5 bracket the
#: blade's two flow directions (along the shaft ~0.4, across it ~2.6).
ORTIZ_CN = {
    0.4: ((0.0, 25.0, 35.0, 45.0, 55.0, 60.0, 70.0, 80.0, 90.0),
          (0.0, 0.66, 0.83, 0.95, 1.00, 1.02, 1.03, 1.05, 1.04)),
    2.5: ((0.0, 25.0, 35.0, 45.0, 50.0, 55.0, 60.0, 70.0, 80.0, 90.0),
          (0.0, 0.72, 1.00, 1.20, 1.20, 1.05, 1.05, 1.10, 1.15, 1.14)),
}

#: Torres & Mueller (2004, AIAA J. 42:865), as tabulated by Ortiz et al. (2015) Table 1: thin rectangular flat plates
#: at chord Reynolds numbers 7e4-1e5, ``C_L = sin a cos a (K_p cos a + pi sin a)`` (potential lift plus the side
#: edges' vortex lift) up to ``alpha_m``, and ``C_D = C_D0 + K C_L^2``. ``(AR, alpha_m deg, K_p /rad, K)``.
TORRES_MUELLER = ((0.5, 35.0, 0.831, 0.67), (0.75, 33.0, 1.26, 0.565), (1.0, 28.0, 1.59, 0.53),
                  (1.25, 20.0, 1.85, 0.483), (1.5, 15.0, 2.10, 0.417), (1.75, 14.0, 2.35, 0.409),
                  (2.0, 13.0, 2.59, 0.374))

#: Mueller & Torres's report (Univ. Notre Dame, NRL contract N00173-98-C-2025) Fig. A.41/A.42: the same thin
#: rectangular plates at Re 1e5 through and past stall, read at 2.5-degree steps to +-0.03 in C_L and +-0.04 in C_D
#: (data/literature/mueller_torres_rect_re1e5.csv). ``{AR: ((alpha_deg...), (C_L...), (C_D...))}``; past stall AR 1.5,
#: 1.75 and 2.0 coincide within the reading error, so one set (key 1.5) serves AR >= 1.5. AR <= 1 were measured to
#: 47.5 deg, AR >= 1.25 to 40 deg.
MUELLER_TORRES_STALL = {
    0.5: ((15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 37.5, 40.0, 42.5, 45.0, 47.5),
          (0.385, 0.48, 0.585, 0.69, 0.80, 0.90, 0.99, 1.075, 1.15, 1.21, 1.22, 1.25, 1.33, 1.20),
          (0.13, 0.18, 0.25, 0.33, 0.43, 0.55, 0.665, 0.80, 0.93, 1.05, 1.16, 1.30, 1.52, 1.52)),
    0.75: ((15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 37.5, 40.0, 42.5, 45.0, 47.5),
           (0.49, 0.60, 0.725, 0.84, 0.95, 1.05, 1.13, 1.215, 1.27, 1.29, 1.25, 1.20, 1.13, 0.89),
           (0.165, 0.23, 0.315, 0.41, 0.515, 0.645, 0.775, 0.91, 1.05, 1.18, 1.26, 1.31, 1.35, 1.17)),
    1.0: ((15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 37.5, 40.0, 42.5, 45.0, 47.5),
          (0.60, 0.745, 0.87, 0.975, 1.06, 1.135, 1.21, 1.255, 1.27, 1.05, 0.96, 0.925, 0.86, 0.81),
          (0.21, 0.29, 0.39, 0.48, 0.595, 0.72, 0.855, 0.96, 1.09, 0.98, 0.98, 1.025, 1.04, 1.045)),
    1.25: ((15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 37.5, 40.0),
           (0.66, 0.79, 0.92, 0.935, 0.82, 0.84, 0.86, 0.875, 0.885, 0.895, 0.90),
           (0.25, 0.32, 0.40, 0.47, 0.50, 0.55, 0.63, 0.69, 0.765, 0.84, 0.915)),
    1.5: ((12.5, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 37.5, 40.0),
          (0.63, 0.74, 0.82, 0.84, 0.80, 0.795, 0.80, 0.80, 0.805, 0.80, 0.795, 0.78),
          (0.18, 0.255, 0.33, 0.405, 0.45, 0.485, 0.54, 0.59, 0.635, 0.70, 0.76, 0.825)),
}

#: Width of the hand-over from the last measured angle of :data:`MUELLER_TORRES_STALL` to Ortiz et al.'s curve, deg.
STALL_HANDOVER = 10.0

#: Their zero-lift drag of the thin plates, "typical values" 0.015 (Ortiz et al. 2015, p. 2439): taken at Re 1e5
#: and split into laminar friction on both faces (Blasius) and the rest, the edges' pressure drag.
TORRES_MUELLER_CD0 = 0.015
EDGE_CD0 = TORRES_MUELLER_CD0 - 2.0 * 1.328 / np.sqrt(1.0e5)

#: Sabatini & Genovese (2006) Table 1: one male single sculler, windless sea water, four trials. ``(spm, drive s,
#: recovery s, feather (finish pulse) s, squaring (catch pulse) s)``.
SABATINI_TIMING = ((22.0, 0.86, 1.79, 0.38, 0.62), (44.0, 0.56, 0.79, 0.20, 0.45))

#: Kleshnev (row2k 2021) Figs 2-3, single scull: ``(spm, mid-recovery vertical angle deg, max before catch deg)``.
KLESHNEV_HEIGHT = ((20.0, 2.8, 4.6), (28.0, 2.95, 5.3), (32.0, 3.0, 5.6), (36.0, 3.05, 6.0), (44.0, 3.6, 6.1))


def cylinder_cd(re):
    """Smooth cylinder ``C_D`` at Reynolds number ``re`` (array), :data:`CYLINDER_CD` in log Re."""
    re = np.maximum(np.asarray(re, dtype=float), 1.0)
    x, y = zip(*CYLINDER_CD)
    return np.interp(np.log10(re), np.log10(x), y)


def _helmbold(aspect):
    """Helmbold's low-aspect-ratio lift slope, per radian."""
    return 2.0 * np.pi * aspect / (2.0 + np.sqrt(aspect * aspect + 4.0))


def _torres_mueller(aspect):
    """``(alpha_m, K_p)`` at ``aspect``: their table interpolated in AR; outside 0.5-2, ``K_p`` scaled with Helmbold's
    slope from the nearest end and ``alpha_m`` held."""
    ar, am, kp, _k = (np.array(c) for c in zip(*TORRES_MUELLER))
    aspect = np.asarray(aspect, dtype=float)
    a_m = np.radians(np.interp(aspect, ar, am))
    k_p = np.interp(aspect, ar, kp)
    k_p = np.where(aspect < ar[0], kp[0] * _helmbold(aspect) / _helmbold(ar[0]), k_p)
    k_p = np.where(aspect > ar[-1], kp[-1] * _helmbold(aspect) / _helmbold(ar[-1]), k_p)
    return a_m, k_p


def _stall_data(deg, aspect):
    """Mueller & Torres's measured normal coefficient ``C_L cos a + C_D sin a`` (:data:`MUELLER_TORRES_STALL`) at
    ``deg``, linear in AR between their row sets (held outside 0.5-1.5) and held past each set's last angle; and the
    last measured angle at that AR. Arrays of one shape."""
    keys = sorted(MUELLER_TORRES_STALL)
    ars = np.array(keys)
    curves = []
    for k in keys:
        a, cl, cd = (np.array(c) for c in MUELLER_TORRES_STALL[k])
        r = np.radians(a)
        curves.append(np.interp(deg, a, cl * np.cos(r) + cd * np.sin(r)))
    vals = np.stack(curves)
    x = np.clip(aspect, ars[0], ars[-1])
    i = np.clip(np.searchsorted(ars, x, side="right") - 1, 0, len(ars) - 2)
    t = (x - ars[i]) / (ars[i + 1] - ars[i])
    take = lambda j: np.take_along_axis(vals, j[None], axis=0)[0]  # noqa: E731
    ends = np.array([MUELLER_TORRES_STALL[k][0][-1] for k in keys])
    return (1.0 - t) * take(i) + t * take(i + 1), np.interp(x, ars, ends)


def plate_cn(alpha, aspect, stall="measured"):
    """Normal-force coefficient of a thin plate at incidence ``alpha`` (rad, 0..pi/2) and aspect ratio ``aspect``.

    Up to Torres & Mueller's ``alpha_m`` their fitted law, ``C_N = sin a (K_p cos a + pi sin a)``
    (:data:`TORRES_MUELLER`). Past it (``stall="measured"``, the default) their own measurements through stall
    (:data:`MUELLER_TORRES_STALL`, ``C_L cos a + C_D sin a``), shifted by the law's misfit at ``alpha_m`` and the shift
    fading linearly to nothing at their last measured angle (40-47.5 deg); then a straight hand-over over
    :data:`STALL_HANDOVER` degrees to Ortiz et al.'s measured curve (:data:`ORTIZ_CN`, log AR between 0.4 and 2.5),
    which carries on to face-on. The two laboratories disagree past stall at low AR (Mueller & Torres's normal force
    1.6-2 x Ortiz et al.'s at AR <= 1, 30-45 deg; within ~10 % at AR 1.5-2 by 40 deg): ``stall="ortiz"`` is the
    bracket, the join used before (Ortiz et al. from 25 deg, described next).

    ``stall="ortiz"``: from 25 deg up, Ortiz et al.'s measured curves (:data:`ORTIZ_CN`), interpolated in log AR between 0.4 and 2.5 and
    held outside. Below, Torres & Mueller's measured law as a normal force, ``C_N = sin a (K_p cos a + pi sin a)``
    (:data:`TORRES_MUELLER`), up to their ``alpha_m``; from ``alpha_m`` (13-35 deg) it joins Ortiz et al.'s 25-degree
    value: linearly where ``alpha_m < 25 deg``, and where ``alpha_m >= 25 deg`` (AR below ~1.1) by scaling the law by
    ``1 + (r - 1)(alpha / 25 deg)^2``, ``r`` the ratio of the two data sets at 25 deg (0.75-1.0; the two measure
    different plates, and Ortiz et al. put the difference within the scatter between laboratories)."""
    alpha = np.asarray(alpha, dtype=float)
    deg = np.degrees(alpha)
    aspect = np.clip(np.asarray(aspect, dtype=float), 0.2, 4.0)
    a_or = np.clip(aspect, 0.4, 2.5)
    lo, hi = ORTIZ_CN[0.4], ORTIZ_CN[2.5]
    w = np.log(a_or / 0.4) / np.log(2.5 / 0.4)
    measured = (1.0 - w) * np.interp(deg, *lo) + w * np.interp(deg, *hi)
    at25 = (1.0 - w) * lo[1][1] + w * hi[1][1]
    a_m, k_p = _torres_mueller(aspect)
    a25 = np.radians(25.0)

    def law(a):
        return np.sin(a) * (k_p * np.cos(a) + np.pi * np.sin(a))

    low_stall = a_m < a25                                  # stalls before 25 deg: law, then a line to Ortiz's value
    a_s = np.minimum(a_m, a25)
    joined = np.where(alpha <= a_s, law(np.minimum(alpha, a_s)),
                      law(a_s) + (at25 - law(a_s)) * (alpha - a_s) / np.maximum(a25 - a_s, 1e-9))
    if stall == "ortiz":
        ratio = at25 / law(a25)
        scaled = law(alpha) * (1.0 + (ratio - 1.0) * (alpha / a25) ** 2)
        small = np.where(low_stall, joined, scaled)
        return np.where(deg < 25.0, small, measured)
    if stall != "measured":
        raise ValueError("stall must be 'measured' or 'ortiz', got %r" % (stall,))
    deg, aspect, a_m, k_p, alpha = np.broadcast_arrays(deg, aspect, a_m, k_p, alpha)
    deg_m = np.degrees(a_m)
    data, end = _stall_data(deg, aspect)
    data_m, _ = _stall_data(deg_m, aspect)
    data_end, _ = _stall_data(end, aspect)
    shift = (law(a_m) - data_m) * np.clip((end - deg) / np.maximum(end - deg_m, 1e-9), 0.0, 1.0)
    hand = end + STALL_HANDOVER
    or_hand = (1.0 - w) * np.interp(hand, *lo) + w * np.interp(hand, *hi)
    ramp = data_end + (or_hand - data_end) * (deg - end) / STALL_HANDOVER
    out = np.where(deg <= deg_m, law(alpha),
                   np.where(deg <= end, data + shift, np.where(deg < hand, ramp, measured)))
    return out if out.ndim else float(out)


def recovery_fractions(rate_spm):
    """``(f_F, f_C)``: the feather's and the squaring's durations as fractions of the recovery, Sabatini &
    Genovese's two rates interpolated (and held) in stroke rate."""
    (r0, _d0, rec0, f0, c0), (r1, _d1, rec1, f1, c1) = SABATINI_TIMING
    w = float(np.clip((float(rate_spm) - r0) / (r1 - r0), 0.0, 1.0))
    return (1.0 - w) * f0 / rec0 + w * f1 / rec1, (1.0 - w) * c0 / rec0 + w * c1 / rec1


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x), 6.0 * x * (1.0 - x)


def feather_angle(s, rate_spm):
    """``(theta, dtheta/ds)``: the blade's feather at recovery fraction ``s`` (0 at the release, 1 at the catch),
    radians from square; 0 through the drive (``s`` outside [0, 1])."""
    s = float(s)
    if not 0.0 <= s <= 1.0:
        return 0.0, 0.0
    f_f, f_c = recovery_fractions(rate_spm)
    if s < f_f:
        v, d = _smoothstep(s / f_f)
        return 0.5 * np.pi * v, 0.5 * np.pi * d / f_f
    if s > 1.0 - f_c:
        v, d = _smoothstep((s - (1.0 - f_c)) / f_c)
        return 0.5 * np.pi * (1.0 - v), -0.5 * np.pi * d / f_c
    return 0.5 * np.pi, 0.0


def vertical_angle(s, rate_spm, drive_fraction_done=None):
    """``(psi, dpsi/ds)``, radians, zero with the blade centre at the waterline. On the recovery (``s`` in [0, 1]):
    up to the mid-recovery height by 0.15, held, up to the pre-catch maximum at 0.95, down to 0 at the catch
    (Kleshnev's Fig. 1 shape). In the drive pass ``drive_fraction_done`` (0..1): ``-6 deg sin(pi x)``."""
    if drive_fraction_done is not None:
        x = float(np.clip(drive_fraction_done, 0.0, 1.0))
        return -np.radians(6.0) * np.sin(np.pi * x), -np.radians(6.0) * np.pi * np.cos(np.pi * x)
    rates, mid, top = zip(*KLESHNEV_HEIGHT)
    m = np.radians(np.interp(rate_spm, rates, mid))
    p = np.radians(np.interp(rate_spm, rates, top))
    s = float(np.clip(s, 0.0, 1.0))
    if s < 0.15:
        v, d = _smoothstep(s / 0.15)
        return m * v, m * d / 0.15
    if s < 0.70:
        return m, 0.0
    if s < 0.95:
        v, d = _smoothstep((s - 0.70) / 0.25)
        return m + (p - m) * v, (p - m) * d / 0.25
    v, d = _smoothstep((s - 0.95) / 0.05)
    return p * (1.0 - v), -p * d / 0.05


@dataclass(frozen=True)
class OarAirModel:
    """One oar's air load in strips. Geometry from the rig's oar; everything else sourced (module docstring)."""

    #: Pin to tip, m (``Oar.length - Oar.inboard``).
    tip: float = 2.0
    #: Pin to the handle's end, m.
    inboard: float = 0.88
    #: Blade area, m^2, and its length along the shaft, m.
    blade_area: float = 0.0822
    blade_length: float = 0.45
    #: The blade's zero-lift pressure drag beyond its skin friction, on its area (Torres & Mueller's thin plates).
    edge_cd0: float = EDGE_CD0
    #: Shaft diameters: at the pin, at the blade's root, and the inboard, m (Kuyt et al.'s sculls; the inboard
    #: grip ~30 mm).
    d_pin: float = 0.040
    d_root: float = 0.035
    d_inboard: float = 0.030
    #: Bracket on the blade's normal force near the water (module docstring): 1 free stream, 0.6 Ortiz et al.'s
    #: minimum clearance.
    near_wall: float = 1.0
    #: Chordwise position of the feathering axis from the leading edge, as a fraction of the chord, for the rotational
    #: term; ``None`` leaves the term out.
    pitch_axis: float = None
    #: The momentum half of BEMT: Glauert's uniform induced velocity over the oar's swept disc (pin to tip),
    #: :func:`~coxswain.hydro.bemt.momentum_inflow`, iterated with the strips.
    induction: bool = True
    #: Past Torres & Mueller's ``alpha_m``: ``"measured"``, their own data through stall, or ``"ortiz"``, the
    #: bracket (:func:`plate_cn`).
    stall: str = "measured"
    density: float = AIR_DENSITY
    viscosity: float = AIR_VISCOSITY
    reference_height: float = ANEMOMETER_HEIGHT
    roughness: float = WATER_ROUGHNESS
    shaft_strips: int = 24
    inboard_strips: int = 8
    blade_strips: int = 9

    @classmethod
    def for_oar(cls, oar, **kwargs) -> "OarAirModel":
        """From a rig's :class:`~coxswain.crew.oarlock.Oar` (``length``, ``inboard``, ``blade_area``,
        ``blade_length``)."""
        length = float(oar.length)
        inboard = float(oar.inboard)
        blade_length = float(getattr(oar, "blade_length", 0.0) or 0.45)
        return cls(tip=length - inboard, inboard=inboard, blade_area=float(oar.blade_area),
                   blade_length=blade_length, **kwargs)

    @property
    def blade_centre(self) -> float:
        return self.tip - 0.5 * self.blade_length

    @property
    def chord(self) -> float:
        return self.blade_area / self.blade_length

    def _strips(self):
        root = self.tip - self.blade_length
        e = np.linspace(0.0, root, self.shaft_strips + 1)
        r_out = 0.5 * (e[1:] + e[:-1])
        d_out = self.d_pin + (self.d_root - self.d_pin) * r_out / root
        e = np.linspace(-self.inboard, 0.0, self.inboard_strips + 1)
        r_in = 0.5 * (e[1:] + e[:-1])
        r_shaft = np.concatenate([r_in, r_out])
        dr_shaft = np.concatenate([np.full(self.inboard_strips, self.inboard / self.inboard_strips),
                                   np.full(self.shaft_strips, root / self.shaft_strips)])
        d_shaft = np.concatenate([np.full(self.inboard_strips, self.d_inboard), d_out])
        e = np.linspace(root, self.tip, self.blade_strips + 1)
        r_blade = 0.5 * (e[1:] + e[:-1])
        return r_shaft, dr_shaft, d_shaft, r_blade, self.blade_length / self.blade_strips

    def loads(self, pin, side, angle, rate, psi, psi_rate, theta, theta_rate, blade_out, velocity_hull, omega_hull,
              wind_hull):
        """``(force, moment, pin_moment)`` on one oar, hull frame: force, its moment about the hull origin, and the
        moment about the pin's vertical axis (the swing's; positive turning the blade toward the bow).

        ``pin``: the oarlock (hull frame, m, z up from the waterline); ``side`` +1/-1; ``angle``/``rate`` the oar's
        horizontal angle (catch positive) and its rate; ``psi``/``psi_rate`` its vertical angle (zero with the blade
        centre at the waterline) and rate; ``theta``/``theta_rate`` the feather (0 square, pi/2 flat) and rate;
        ``blade_out`` whether the blade is in the air; ``velocity_hull``/``omega_hull`` the hull's velocity over the
        ground and its rotation, hull frame; ``wind_hull`` the true wind at the anemometer height, hull frame.
        """
        args = (pin, side, angle, rate, psi, psi_rate, theta, theta_rate, blade_out, velocity_hull, omega_hull,
                wind_hull)
        induced = np.zeros(3)
        out = self._loads(*args, induced=induced)
        if not self.induction:
            return out
        pin = np.asarray(pin, dtype=float)
        # the stream through the disc: the air at the blade centre's height relative to the pin, the swing excluded
        z_c = max(float(pin[2]), 2.0 * self.roughness)
        shear = np.log(z_c / self.roughness) / np.log(self.reference_height / self.roughness)
        stream = shear * np.asarray(wind_hull, dtype=float) - (np.asarray(velocity_hull, dtype=float)
                                                               + np.cross(np.asarray(omega_hull, dtype=float), pin))
        area = np.pi * self.tip * self.tip
        for _ in range(30):                     # contracts by ~2|w|/|V| ~ 1e-2 per pass: 3-5 passes
            new = momentum_inflow(out[0], stream, area, self.density)
            if np.linalg.norm(new - induced) < 1e-11:
                break
            induced = new
            out = self._loads(*args, induced=induced)
        return out

    def _loads(self, pin, side, angle, rate, psi, psi_rate, theta, theta_rate, blade_out, velocity_hull, omega_hull,
               wind_hull, induced):
        """:meth:`loads` with the induced velocity ``induced`` (hull frame, m/s) added to the air at every strip."""
        pin = np.asarray(pin, dtype=float)
        side = int(side)
        # psi is Kleshnev's vertical angle, zero with the blade centre at the waterline: the oar's elevation above
        # horizontal is psi - psi_0, psi_0 = asin(z_pin / r_c) the slope that puts the centre on the water
        psi0 = float(np.arcsin(np.clip(float(pin[2]) / self.blade_centre, -1.0, 1.0)))
        elev = float(psi) - psi0
        c, s = np.cos(angle), np.sin(angle)
        ce, se = np.cos(elev), np.sin(elev)
        axis = np.array([s * ce, side * c * ce, se])                      # pin -> tip
        d_phi = np.array([c * ce, -side * s * ce, 0.0])                   # d axis / d angle
        d_psi = np.array([-s * se, -side * c * se, ce])                   # d axis / d psi
        swing = rate * d_phi + psi_rate * d_psi
        r_shaft, dr_shaft, d_shaft, r_blade, dr_blade = self._strips()
        force = np.zeros(3)
        moment = np.zeros(3)
        pin_moment = 0.0
        wind_hull = np.asarray(wind_hull, dtype=float)
        v0 = np.asarray(velocity_hull, dtype=float)
        om = np.asarray(omega_hull, dtype=float)
        log_ref = np.log(self.reference_height / self.roughness)

        def flow(r):
            pts = pin[None, :] + r[:, None] * axis[None, :]
            z = pts[:, 2]
            shear = np.log(np.maximum(z, 2.0 * self.roughness) / self.roughness) / log_ref
            point_v = v0[None, :] + np.cross(om[None, :], pts) + r[:, None] * swing[None, :]
            return pts, z, shear[:, None] * wind_hull[None, :] - point_v + induced[None, :]

        # -- the shaft -----------------------------------------------------------------------------------------
        pts, z, w = flow(r_shaft)
        w_perp = w - (w @ axis)[:, None] * axis[None, :]
        q = np.linalg.norm(w_perp, axis=1)
        dry = z > 0.0
        cd = cylinder_cd(q * d_shaft / self.viscosity)
        dF = (0.5 * self.density * cd * d_shaft * dr_shaft * q)[:, None] * w_perp
        dF[~dry] = 0.0
        force += dF.sum(axis=0)
        moment += np.cross(pts, dF).sum(axis=0)
        pin_moment += float(np.sum(r_shaft * (dF @ d_phi)))
        if not blade_out:
            return force, moment, pin_moment

        # -- the blade -----------------------------------------------------------------------------------------
        pts, z, w = flow(r_blade)
        n_sq = d_phi / max(np.linalg.norm(d_phi), 1e-12)
        # feathered, the face turns down to the water on both sides (mirror images): +z for a level oar
        n_fe = -side * np.cross(axis, n_sq)
        n = np.cos(theta) * n_sq + np.sin(theta) * n_fe
        w_n = w @ n
        w_p = w - w_n[:, None] * n[None, :]
        q_p = np.linalg.norm(w_p, axis=1)
        speed = np.sqrt(w_n * w_n + q_p * q_p)
        alpha = np.arctan2(np.abs(w_n), q_p)
        # the aspect ratio the in-plane flow sees: span across it
        cos_b = np.abs(w_p @ axis) / np.maximum(q_p, 1e-12)
        sin_b = np.sqrt(np.maximum(1.0 - cos_b * cos_b, 0.0))
        span = self.blade_length * sin_b + self.chord * cos_b
        aspect = span * span / self.blade_area
        cn = plate_cn(alpha, aspect, self.stall) * self.near_wall
        da = self.blade_area / self.blade_length * dr_blade
        dF = (0.5 * self.density * cn * speed * speed * da * np.sign(w_n))[:, None] * n[None, :]
        # rotational circulation of the pitching plate (Sane & Dickinson 2002), along the normal
        if self.pitch_axis is not None and theta_rate != 0.0:
            c_rot = np.pi * (0.75 - float(self.pitch_axis))
            chord_flow = self.blade_area / np.maximum(span, 1e-6)
            dF += (c_rot * self.density * q_p * theta_rate * chord_flow ** 2 * dr_blade)[:, None] * n[None, :]
        # skin friction on both faces, and the edges' pressure drag (the rest of the measured C_D0), in-plane
        chord_flow = self.blade_area / np.maximum(span, 1e-6)
        re = np.maximum(q_p * chord_flow / self.viscosity, 1.0)
        cf = 1.328 / np.sqrt(re)
        dF += (0.5 * self.density * 2.0 * da * cf * q_p)[:, None] * w_p
        dF += (0.5 * self.density * self.edge_cd0 * da * q_p)[:, None] * w_p
        force += dF.sum(axis=0)
        moment += np.cross(pts, dF).sum(axis=0)
        pin_moment += float(np.sum(r_blade * (dF @ d_phi)))
        return force, moment, pin_moment
