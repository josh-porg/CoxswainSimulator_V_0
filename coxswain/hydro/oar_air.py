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
``C_L cos a + C_D sin a``, every marker found on the scan) to their last angle, 40-49 deg, handed over to Ortiz et
al.'s curve within 10 degrees; above AR 1.25 (their AR 1.5-2 markers, drawn on top of each other, cannot be found)
fading to Ortiz et al.'s curve by AR 1.66, where it and Winter (1936) agree (:func:`plate_cn`; Ortiz et al. from 25
deg is the bracket). Helmbold's slope is within 10 %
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

__all__ = ["OarAirModel", "feather_angle", "vertical_angle", "recovery_fractions", "plate_cn", "ortiz_cn",
           "cylinder_cd", "ORTIZ_CN", "ORTIZ_ALPHA", "WINTER_CN", "TORRES_MUELLER", "MUELLER_TORRES_STALL", "EDGE_CD0",
           "CYLINDER_CD", "AIR_VISCOSITY"]

#: Kinematic viscosity of air at 15 C, m^2/s.
AIR_VISCOSITY = 1.48e-5

#: Smooth circular cylinder in cross-flow, subcritical: ``(Re, C_D)``, interpolated in log Re (White, Fluid
#: Mechanics, Fig. 5.3a / 7.16a, read at the decades; flat at ~1.2 from 1e4 to 2e5).
CYLINDER_CD = ((1e2, 1.6), (1e3, 1.0), (3e3, 0.95), (1e4, 1.15), (3e4, 1.2), (2e5, 1.2), (3e5, 0.9), (1e6, 0.35))

#: Ortiz, Rival & Wood (2015) Fig. 4c, free-stream normal coefficient of thin rectangular plates at their measured
#: incidences :data:`ORTIZ_ALPHA` (deg), extracted from the PDF's vector graphics (data/literature/ortiz2015_fig4c_cn.csv,
#: research/aero/ortiz_fig4c_extract.py; SOURCES sec. 305 -- the table before was misread from the figure). Keyed by
#: the plate's measured AR (their Table 2); 0 at 0 deg (their printed 0-deg values are set-up offsets). The blade's two
#: flow directions are AR ~0.4 (along the shaft) and ~2.6 (across it).
ORTIZ_ALPHA = (0.0, 25.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 70.0, 80.0, 90.0)
ORTIZ_CN = {
    0.4: (0.0, 0.669, 1.033, 1.112, 1.173, 1.207, 1.098, 1.078, 1.057, 1.067, 1.044),
    0.6: (0.0, 0.753, 1.078, 1.197, 1.275, 1.020, 1.030, 1.023, 1.047, 1.050, 1.037),
    1.0: (0.0, 0.910, 1.255, 0.914, 0.962, 0.982, 1.002, 1.013, 1.030, 1.047, 1.036),
    1.66: (0.0, 0.912, 0.824, 0.909, 0.977, 1.001, 1.011, 1.018, 1.032, 1.059, 1.045),
    2.48: (0.0, 0.985, 1.030, 0.938, 0.975, 0.999, 1.030, 1.050, 1.091, 1.108, 1.078),
    3.58: (0.0, 0.836, 0.829, 0.907, 0.948, 0.982, 1.023, 1.057, 1.108, 1.146, 1.129),
    6.0: (0.0, 0.740, 0.839, 0.873, 0.934, 0.969, 1.003, 1.037, 1.098, 1.136, 1.122),
    9.0: (0.0, 0.759, 0.861, 0.916, 0.956, 1.014, 1.042, 1.076, 1.124, 1.165, 1.154),
}

#: Torres & Mueller (2004, AIAA J. 42:865), as tabulated by Ortiz et al. (2015) Table 1: thin rectangular flat plates
#: at chord Reynolds numbers 7e4-1e5, ``C_L = sin a cos a (K_p cos a + pi sin a)`` (potential lift plus the side
#: edges' vortex lift) up to ``alpha_m``, and ``C_D = C_D0 + K C_L^2``. ``(AR, alpha_m deg, K_p /rad, K)``.
TORRES_MUELLER = ((0.5, 35.0, 0.831, 0.67), (0.75, 33.0, 1.26, 0.565), (1.0, 28.0, 1.59, 0.53),
                  (1.25, 20.0, 1.85, 0.483), (1.5, 15.0, 2.10, 0.417), (1.75, 14.0, 2.35, 0.409),
                  (2.0, 13.0, 2.59, 0.374))

#: Mueller & Torres's report (Univ. Notre Dame, NRL contract N00173-98-C-2025) Fig. A.41/A.42: the same thin
#: rectangular plates at Re 1e5 through and past stall. ``{AR: ((alpha_deg...), (C_L...), (C_D...))}``. Every value is a
#: plotted marker found on the report's scan by template matching and series tracing, one per measured angle (~1 deg
#: apart) from 12 deg to the last measured angle (49 deg at AR <= 1, 40 deg at AR 1.25): data/literature/
#: mueller_torres_rect_markers.csv, research/aero/mueller_torres_markers.py (the markertrace package), checked by
#: overlay on the scan (research/aero/plate_digitisation_overlay.py; SOURCES sec. 305). A marker that could not be
#: found with confidence is a gap, never a guess. Their AR 1.5-2.0 series are not used: past stall the three round
#: markers are drawn on top of each other and none is found with confidence; above AR 1.25 the table holds AR 1.25.
MUELLER_TORRES_STALL = {
    0.5: ((
          11.95, 12.97, 13.95, 14.97, 15.96, 16.96, 17.96, 18.98, 20.02, 21.07, 22.06, 23.08, 24.06, 25.10, 26.15,
          27.10, 28.14, 29.11, 30.13, 31.13, 32.13, 33.15, 34.17, 35.17, 36.19, 37.21, 38.23, 39.23, 40.25, 41.24,
          42.24, 43.26, 44.28, 45.30, 46.30, 47.30, 48.29, 49.29),
         (
          0.281, 0.315, 0.345, 0.378, 0.417, 0.455, 0.491, 0.532, 0.578, 0.626, 0.670, 0.711, 0.757, 0.795, 0.833,
          0.877, 0.918, 0.956, 0.992, 1.028, 1.058, 1.086, 1.115, 1.145, 1.168, 1.186, 1.204, 1.209, 1.202, 1.209,
          1.224, 1.299, 1.324, 1.319, 1.294, 1.219, 1.117, 1.056),
         (
          0.068, 0.086, 0.102, 0.120, 0.140, 0.162, 0.186, 0.214, 0.246, 0.278, 0.312, 0.346, 0.386, 0.428, 0.466,
          0.530, 0.560, 0.608, 0.660, 0.710, 0.762, 0.818, 0.868, 0.924, 0.980, 1.032, 1.088, 1.132, 1.160, 1.204,
          1.270, 1.406, 1.486, 1.528, 1.554, 1.510, 1.428, 1.398)),
    0.75: ((
          12.02, 13.02, 13.99, 15.01, 15.99, 17.01, 18.00, 19.05, 20.09, 21.11, 22.11, 23.13, 24.17, 25.19, 26.21,
          27.21, 28.19, 29.18, 30.18, 31.18, 32.20, 33.20, 34.24, 36.23, 37.25, 38.27, 39.27, 40.27, 42.26, 43.26,
          44.28, 45.30, 46.28, 47.25, 48.27, 49.24),
         (
          0.366, 0.407, 0.445, 0.483, 0.527, 0.575, 0.629, 0.680, 0.724, 0.767, 0.818, 0.862, 0.907, 0.948, 0.992,
          1.033, 1.066, 1.099, 1.135, 1.171, 1.194, 1.222, 1.248, 1.281, 1.288, 1.288, 1.270, 1.253, 1.204, 1.166,
          1.140, 1.125, 0.961, 0.905, 0.874, 0.821),
         (
          0.186, 0.116, 0.136, 0.158, 0.186, 0.212, 0.244, 0.282, 0.314, 0.350, 0.392, 0.436, 0.484, 0.524, 0.574,
          0.624, 0.674, 0.728, 0.782, 0.836, 0.894, 0.950, 1.006, 1.114, 1.170, 1.208, 1.236, 1.264, 1.300, 1.310,
          1.328, 1.352, 1.204, 1.166, 1.166, 1.132)),
    1.0: ((
          12.00, 13.00, 13.99, 15.01, 16.01, 17.03, 18.00, 19.00, 20.07, 21.14, 22.11, 23.18, 24.17, 25.19, 26.19,
          27.19, 28.19, 29.16, 30.16, 31.18, 32.20, 33.20, 34.19, 35.21, 36.23, 37.16, 38.18, 39.16, 40.18, 41.17,
          42.17, 43.19, 44.19, 45.21, 46.21, 47.20, 48.22, 49.22),
         (
          0.450, 0.496, 0.542, 0.593, 0.652, 0.711, 0.762, 0.816, 0.862, 0.897, 0.948, 0.987, 1.022, 1.058, 1.094,
          1.120, 1.150, 1.176, 1.199, 1.227, 1.235, 1.253, 1.265, 1.255, 1.207, 1.048, 0.982, 0.971, 0.951, 0.938,
          0.923, 0.902, 0.887, 0.846, 0.823, 0.795, 0.767, 0.749),
         (
          0.116, 0.136, 0.160, 0.188, 0.224, 0.260, 0.298, 0.338, 0.388, 0.422, 0.466, 0.510, 0.554, 0.602, 0.654,
          0.698, 0.752, 0.800, 0.854, 0.904, 0.950, 1.006, 1.058, 1.086, 1.084, 0.978, 0.944, 0.968, 0.980, 0.998,
          1.014, 1.026, 1.040, 1.028, 1.036, 1.036, 1.036, 1.044)),
    1.25: ((
          11.95, 12.97, 13.95, 14.94, 15.94, 16.91, 17.87, 18.98, 19.93, 20.97, 21.99, 23.04, 24.01, 25.01, 26.01,
          27.03, 28.09, 29.02, 30.00, 31.02, 32.01, 33.01, 34.03, 35.03, 36.03, 37.05, 38.04, 39.06, 40.08),
         (
          0.516, 0.562, 0.609, 0.662, 0.718, 0.803, 0.846, 0.877, 0.910, 0.930, 0.930, 0.925, 0.813, 0.787, 0.792,
          0.810, 0.810, 0.831, 0.851, 0.867, 0.874, 0.877, 0.884, 0.890, 0.895, 0.895, 0.895, 0.895, 0.895),
         (
          0.144, 0.210, 0.240, 0.270, 0.304, 0.326, 0.362, 0.380, 0.408, 0.412, 0.428, 0.448, 0.468, 0.484, 0.498,
          0.530, 0.554, 0.582, 0.618, 0.652, 0.682, 0.710, 0.740, 0.772, 0.804, 0.834, 0.862, 0.890, 0.922)),
}

#: Winter (1936, NACA TM 798) Fig. 3: normal coefficient of thin rectangular plates (bevelled sharp edges, Re
#: 0.3-1.7e5, jet-corrected), read by eye at its plotted markers to +-0.03 (data/literature/winter1936_rect_cn.csv; AR 2
#: only to 40 deg, where its curve merges with another in the scan). Not used by the model: the
#: third laboratory, against which the stall join is checked (SOURCES sec. 305). ``{AR: ((alpha_deg...), (C_N...))}``.
WINTER_CN = {
    0.35: ((35.8, 38.7, 41.9, 44.8, 47.7, 50.8, 52.8), (1.400, 1.529, 1.574, 1.498, 1.505, 1.469, 1.446)),
    0.5: ((35.8, 37.9, 40.6, 42.0, 45.0, 47.9, 51.0), (1.535, 1.673, 1.705, 1.712, 1.726, 1.688, 1.620)),
    2.0: ((18.5, 27.0, 30.0, 33.0, 35.8, 38.8, 40.0), (0.930, 0.860, 0.840, 0.865, 0.880, 0.906, 0.927)),
}

#: Width of the hand-over from the last measured angle of :data:`MUELLER_TORRES_STALL` to Ortiz et al.'s curve, deg.
STALL_HANDOVER = 10.0
#: Aspect-ratio span of the fade from Mueller & Torres's stall data (largest found AR) to the Ortiz join (their AR 1.66
#: plate), in log AR.
STALL_DATA_TOP_AR = 1.25
STALL_ORTIZ_AR = 1.66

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


def ortiz_cn(deg, aspect):
    """Ortiz et al.'s measured free-stream ``C_N`` (:data:`ORTIZ_CN`) at ``deg`` (deg), linear in angle between their
    incidences and in log AR between their plates (held outside AR 0.4-9)."""
    keys = sorted(ORTIZ_CN)
    logs = np.log(keys)
    x = np.log(np.clip(np.asarray(aspect, dtype=float), keys[0], keys[-1]))
    deg, x = np.broadcast_arrays(np.asarray(deg, dtype=float), x)
    vals = np.stack([np.interp(deg, ORTIZ_ALPHA, ORTIZ_CN[k]) for k in keys])
    i = np.clip(np.searchsorted(logs, x, side="right") - 1, 0, len(keys) - 2)
    t = (x - logs[i]) / (logs[i + 1] - logs[i])
    take = lambda j: np.take_along_axis(vals, j[None], axis=0)[0]  # noqa: E731
    return (1.0 - t) * take(i) + t * take(i + 1)


def plate_cn(alpha, aspect, stall="measured"):
    """Normal-force coefficient of a thin plate at incidence ``alpha`` (rad, 0..pi/2) and aspect ratio ``aspect``.

    Up to Torres & Mueller's ``alpha_m`` their fitted law, ``C_N = sin a (K_p cos a + pi sin a)``
    (:data:`TORRES_MUELLER`). Past it (``stall="measured"``, the default) their own measurements through stall
    (:data:`MUELLER_TORRES_STALL`, ``C_L cos a + C_D sin a``), shifted by the law's misfit at ``alpha_m`` and the shift
    fading linearly to nothing at their last measured angle (40-49 deg); then a straight hand-over over
    :data:`STALL_HANDOVER` degrees to Ortiz et al.'s measured curve (:data:`ORTIZ_CN`, log AR between 0.4 and 2.5),
    which carries on to face-on. Above AR 1.25 (the largest AR whose markers are found) the result fades in log AR
    to the ``stall="ortiz"`` join, complete at AR 1.66. The laboratories disagree past stall at low AR (Mueller &
    Torres's normal force 1.3-1.7 x Ortiz et al.'s at AR 0.5, 35-45 deg; Winter (1936) sides with Mueller & Torres);
    at AR 2 Ortiz et al. and Winter agree within 12 %. ``stall="ortiz"`` is the bracket (Ortiz et al. from 25 deg,
    described next).

    ``stall="ortiz"``: from 25 deg up, Ortiz et al.'s measured curves (:data:`ORTIZ_CN`), interpolated in log AR between 0.4 and 2.5 and
    held outside. Below, Torres & Mueller's measured law as a normal force, ``C_N = sin a (K_p cos a + pi sin a)``
    (:data:`TORRES_MUELLER`), up to their ``alpha_m``; from ``alpha_m`` (13-35 deg) it joins Ortiz et al.'s 25-degree
    value: linearly where ``alpha_m < 25 deg``, and where ``alpha_m >= 25 deg`` (AR below ~1.1) by scaling the law by
    ``1 + (r - 1)(alpha / 25 deg)^2``, ``r`` the ratio of the two data sets at 25 deg (0.75-1.0; the two measure
    different plates, and Ortiz et al. put the difference within the scatter between laboratories)."""
    alpha = np.asarray(alpha, dtype=float)
    deg = np.degrees(alpha)
    aspect = np.clip(np.asarray(aspect, dtype=float), 0.2, 4.0)
    measured = ortiz_cn(deg, aspect)
    at25 = ortiz_cn(25.0, aspect)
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
    or_hand = ortiz_cn(hand, aspect)
    ramp = data_end + (or_hand - data_end) * (deg - end) / STALL_HANDOVER
    out = np.where(deg <= deg_m, law(alpha),
                   np.where(deg <= end, data + shift, np.where(deg < hand, ramp, measured)))
    # above their AR 1.25 (their AR 1.5-2 markers cannot be found: SOURCES sec. 305) fade in log AR to the Ortiz
    # join, complete at Ortiz et al.'s AR 1.66 plate; at AR 2 Ortiz et al. and Winter (1936) agree within 12 %
    w = np.clip(np.log(aspect / STALL_DATA_TOP_AR) / np.log(STALL_ORTIZ_AR / STALL_DATA_TOP_AR), 0.0, 1.0)
    if np.any(w > 0.0):
        out = (1.0 - w) * out + w * plate_cn(alpha, aspect, "ortiz")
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
