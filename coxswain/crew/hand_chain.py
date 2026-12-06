r"""The hand as the end of a chain: the arm on its clock plus pluggable reach terms (SOURCES §209–211).

The body-generated hand (``research/crew/onwater_body.body_drive_table``) puts the grip on its arc at a reach from the
shoulders:

.. math::

    r = r_{arm}(\theta_e(x)) + \sum_i \Delta r_i(\text{context})

The arm term is always there (:mod:`coxswain.crew.arm_draw`: the held elbow, then the minimum-jerk draw, its finish
flexion solved from body and rig). Every other term is optional and named, so a mechanism is added by writing one
small class and registering it in ``TERMS``; nothing else changes:

* ``extra(ctx)``: the term's extra reach (m) at a :class:`HandContext` (phase, time fraction, handle force fraction);
* ``max_extra()``: its largest extra reach, which the chain adds to the kinematic rower's reach allowance
  (``BodyOptions.reach_allowance``) so the boat's own elbow solve accepts the hand;
* ``signature()``: for cache keys.

Registered terms:

* ``"stretch"`` (:class:`StretchTerm`): the upper-back-to-hand chain lengthening in proportion to the handle force,
  ``s0 F/F_peak`` (§210; ``arm_draw.PEAK_CHAIN_STRETCH``, measured on the test athletes, so not on by default).
* ``"thoracic"`` (:class:`ThoracicTerm`): the sourced thoracic-extension share of that stretch, 0.049 m (§277).
* ``"scapular"`` (:class:`ScapularTerm`): the scapulae's sourced retraction against time, 0.051 m (Price 2016 through
  the drive, Urbanczyk 2021 through the recovery; §281), interpolated smoothly round the cycle (§287);
  ``"scapular_linear"`` is the straight-line interpolation §281–286 were run on.
* ``"girdle"`` (:class:`GirdleTerm`): the shoulder girdle's series yield under the pull, force-proportional; by default
  the latissimus' short-range-stiffness yield, 11.3 mm (``"girdle@<metres>"`` for a sweep; §283).

Candidates that would plug in the same way: a wrist term (Pitto et al. 2024's wrist flexion), a trunk-rotation term for
sweep rowers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import arm_draw as A


@dataclass(frozen=True)
class HandContext:
    """Where in the stroke a reach term is evaluated."""

    phase: str                      # "drive" or "recovery"
    x: np.ndarray                   # time fraction of that phase, 0-1
    force_fraction: np.ndarray      # handle force / the stroke's peak (0 through the recovery)
    drive_fraction: float = None    # the drive's share of the cycle's time, for terms that must be smooth across the
    #                                 catch and the finish in real time; None: each phase on its own


@dataclass(frozen=True)
class StretchTerm:
    """The upper-back-to-hand chain's stretch under the handle force (SOURCES §210)."""

    peak: float = A.PEAK_CHAIN_STRETCH
    name: str = "stretch"

    def extra(self, ctx: HandContext):
        return A.chain_stretch(ctx.force_fraction, self.peak)

    def max_extra(self) -> float:
        return float(self.peak)

    def signature(self) -> tuple:
        return (self.name, round(float(self.peak), 9))


#: reach terms by name
#: The sourced part of the stretch (SOURCES §277): the thoracic spine's extension from the catch to mid-drive in Telfer
#: et al. 2023's open data (11 rowers, rate 32: 8.7 deg, i.e. 45-53 mm of shoulder travel over a 0.30-0.35 m upper
#: trunk), which a rigid trunk cannot make; the rest of the athletes' 0.124 m (scapular glide) stays unsourced.
THORACIC_STRETCH = 0.049


@dataclass(frozen=True)
class ThoracicTerm(StretchTerm):
    """The rigid trunk's missing thoracic extension under load, as a reach term (sourced, §277)."""

    peak: float = THORACIC_STRETCH
    name: str = "thoracic"


#: The scapular glide (SOURCES §281): Price 2016 (Queen's MSc, Fig. 17; 12 female rowers, ergometer, 120-180 W) measures
#: the acromion-T1-acromion angle at 140.9 deg at the catch, held to ~50 % of the drive, then opening to 172 deg at the
#: finish; on a T1-to-acromion distance of half the biacromial breadth (ANSUR II women at her cohort's 1.748 m: 0.385 m)
#: each acromion travels 0.051 m sternward relative to T1 (0.048-0.055 across the four power levels). The recovery
#: re-protracts on Urbanczyk 2021's scapulothoracic internal rotation (Fig. 6.7). The term is the protraction forward of
#: the finish's near-neutral scapula (172 deg): +0.051 m at the catch, where the footboard is solved for the held arm plus
#: it (``onwater_body.catch_reach``), held to mid-drive, gone by the finish. (Measured from the catch instead, as a
#: shortening, it left no finish the arm could reach: the model's skeletal shoulders carry no protraction at the catch.)
SCAPULAR_GLIDE = 0.051
PRICE2016_FILE = os.path.join(A.ROOT, "data", "literature", "price2016_transverse_shoulder.csv")
URBANCZYK2021_FILE = os.path.join(A.ROOT, "data", "literature", "urbanczyk2021_st_internal_rotation.csv")
#: Price's power levels with all 12 rowers (the fatigued levels above them had fewer and delayed the retraction)
PRICE2016_LEVELS = ("w120", "w140", "w160", "w180")
URBANCZYK2021_FINISH_PCT = 48.0             # the 32 spm finish (Fig. 6.7's diamond), % of the stroke


def _read_csv(path):
    import csv
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def price2016_glide_shape():
    """``(x, g)``: drive fraction and the acromion's forward offset from T1, normalised 1 at the catch, 0 at the finish
    (Price 2016 Fig. 17, mean of the 12-rower levels; offset = sin of half the angle's departure from 180 deg)."""
    d = _read_csv(PRICE2016_FILE)
    ang = np.mean([d[k] for k in PRICE2016_LEVELS], axis=0)
    off = np.sin(np.radians(0.5 * (180.0 - ang)))
    return d["drive_pct"] / 100.0, (off - off[-1]) / (off[0] - off[-1])


def urbanczyk2021_reprotraction():
    """``(y, h)``: recovery fraction and the re-protraction, 0 at the finish, 1 at the catch (Urbanczyk 2021 Fig. 6.7;
    slightly negative just after the finish, where the scapula keeps retracting as the arms go away)."""
    d = _read_csv(URBANCZYK2021_FILE)
    pct, a = d["stroke_pct"], d["st_internal_rotation_deg"]
    keep = pct >= URBANCZYK2021_FINISH_PCT
    y = (pct[keep] - URBANCZYK2021_FINISH_PCT) / (100.0 - URBANCZYK2021_FINISH_PCT)
    return y, (a[keep] - a[keep][0]) / (a[keep][-1] - a[keep][0])


@lru_cache(maxsize=None)
def _scapular_phase_shapes():
    """The two digitised shapes, each as a shape-preserving C1 interpolant on its own phase fraction."""
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(*price2016_glide_shape()), PchipInterpolator(*urbanczyk2021_reprotraction())


@lru_cache(maxsize=None)
def _scapular_cycle_shape(drive_fraction):
    """The protraction (1 at the catch, 0 at the finish) against the cycle's phase, 0-1, for a stroke whose drive takes
    ``drive_fraction`` of it: the two digitised shapes laid end to end in time and interpolated as one periodic
    shape-preserving curve, so the scapula's velocity is continuous at every data point and across the catch and the
    finish (SOURCES §287). It passes through every digitised point and never leaves the range of its neighbours."""
    from scipy.interpolate import PchipInterpolator
    df = float(drive_fraction)
    (xs, g), (ys, h) = price2016_glide_shape(), urbanczyk2021_reprotraction()
    p = np.concatenate([xs * df, df + ys[1:-1] * (1.0 - df)])     # one cycle, the next catch left to the next copy
    v = np.concatenate([g, h[1:-1]])
    return PchipInterpolator(np.concatenate([p - 1.0, p, p + 1.0, [2.0]]), np.concatenate([v, v, v, v[:1]]))


@dataclass(frozen=True)
class ScapularTerm:
    """The scapulae's retraction through the drive and re-protraction through the recovery (sourced, §281).

    ``interp``: how the digitised points are joined. ``"smooth"``: one periodic shape-preserving cubic round the cycle
    (given the context's ``drive_fraction``; each phase on its own without it). ``"linear"``: straight lines, as
    §281–286 were run, which leaves a jump in the oar's rate at every digitised point and at the catch and the finish
    (4–9 deg/s; SOURCES §287)."""

    peak: float = SCAPULAR_GLIDE
    name: str = "scapular"
    interp: str = "smooth"

    def __post_init__(self):
        if self.interp not in ("smooth", "linear"):
            raise ValueError("ScapularTerm.interp is 'smooth' or 'linear', not %r" % (self.interp,))

    def extra(self, ctx: HandContext):
        x = np.asarray(ctx.x, dtype=float)
        drive = ctx.phase == "drive"
        if self.interp == "linear":
            xs, g = price2016_glide_shape() if drive else urbanczyk2021_reprotraction()
            return float(self.peak) * np.interp(x, xs, g)
        if ctx.drive_fraction is None:
            return float(self.peak) * _scapular_phase_shapes()[0 if drive else 1](np.clip(x, 0.0, 1.0))
        df = float(ctx.drive_fraction)
        phase = x * df if drive else df + x * (1.0 - df)
        return float(self.peak) * _scapular_cycle_shape(round(df, 12))(phase)

    def max_extra(self) -> float:
        _, g = price2016_glide_shape()
        _, h = urbanczyk2021_reprotraction()
        return float(self.peak) * float(max(1.0, np.max(g), np.max(h)))

    def signature(self) -> tuple:
        base = (self.name, round(float(self.peak), 9))
        return base if self.name == "scapular_linear" else base + (self.interp,)


@dataclass(frozen=True)
class ScapularLinearTerm(ScapularTerm):
    """The scapular term on straight-line interpolation, as SOURCES §281–286 were run (kept to reproduce them)."""

    name: str = "scapular_linear"
    interp: str = "linear"


#: The shoulder girdle's series compliance under the pull (B3's stiffness; SOURCES §283): the scapular retractors carry
#: the handle force, and an active muscle's short-range stiffness is K = gamma F / l0 with gamma = 23.4 (Cui et al. 2008;
#: Hu, Murray & Perreault 2011, which reproduces the human arm's measured endpoint stiffness with it, nothing fitted). For
#: parallel muscles sharing F the yield F / K = l0 / gamma, whatever the force: the rhomboids' 0.099-0.115 m optimal fibre
#: lengths give 4.2-4.9 mm, the latissimus dorsi's 0.264 m (Gerling & Brown 2013, 12 cadavers) 11.3 mm. Short-range
#: stiffness holds over a small stretch only (beyond it the fibres yield) and tendon adds compliance in series, so these
#: are the stiff end of the range. The term is force-proportional (the boat's drive force shape), as the stretch term.
GIRDLE_SRS_GAMMA = 23.4
LATISSIMUS_FIBRE_LENGTH = 0.264                  # Gerling & Brown 2013, normalised fascicle length (J Anat 223:112)
GIRDLE_SRS_YIELD = LATISSIMUS_FIBRE_LENGTH / GIRDLE_SRS_GAMMA


@dataclass(frozen=True)
class GirdleTerm(StretchTerm):
    """The shoulder girdle's yield under the handle force, ``peak`` at the stroke's peak force (SOURCES §283).
    Named ``"girdle"`` (the latissimus' short-range estimate) or ``"girdle@<metres>"`` for a sweep."""

    peak: float = GIRDLE_SRS_YIELD
    name: str = "girdle"


TERMS = {"stretch": StretchTerm, "thoracic": ThoracicTerm, "scapular": ScapularTerm,
         "scapular_linear": ScapularLinearTerm, "girdle": GirdleTerm}


def _term(spec):
    """A term from a name, ``"<name>@<peak metres>"`` for a parameterised one, or a term object."""
    if not isinstance(spec, str):
        return spec
    name, _, peak = spec.partition("@")
    if name not in TERMS:
        raise KeyError("unknown hand-chain term %r; known: %s" % (name, ", ".join(TERMS)))
    return TERMS[name](peak=float(peak)) if peak else TERMS[name]()


@dataclass(frozen=True)
class HandChain:
    """The arm on its clock plus optional reach terms."""

    terms: tuple = ()

    def extra(self, ctx: HandContext):
        total = np.zeros_like(np.asarray(ctx.x, dtype=float))
        for term in self.terms:
            total = total + np.asarray(term.extra(ctx), dtype=float)
        return total

    def max_extra(self) -> float:
        return float(sum(term.max_extra() for term in self.terms))

    def reach_allowance(self):
        """The kinematic rower's reach allowance this chain needs (m), or None for the shipped one."""
        if not self.terms:
            return None
        from .kinematics import MAX_SHOULDER_PROTRACTION
        return float(MAX_SHOULDER_PROTRACTION + self.max_extra())

    def signature(self) -> tuple:
        return tuple(term.signature() for term in self.terms)


def hand_chain(terms=()) -> HandChain:
    """A chain from term names (``TERMS``, default parameters; ``"<name>@<peak>"`` sets the peak) or term objects."""
    return HandChain(tuple(_term(t) for t in terms))
