"""The sourced scapular reach term (SOURCES §281): the full protraction at the catch, held to mid-drive, gone at the
finish (Price 2016), continuous across the finish and back to the full protraction at the next catch (Urbanczyk 2021);
the footboard is solved for the held arm plus it (onwater_body.catch_reach)."""
import numpy as np

from coxswain.crew import hand_chain as H


def _extra(phase, x):
    return H.ScapularTerm().extra(H.HandContext(phase, np.asarray(x, float), np.zeros(len(x))))


def test_full_protraction_at_the_catch_none_at_the_finish():
    d = _extra("drive", [0.0, 1.0])
    assert abs(d[0] - H.SCAPULAR_GLIDE) < 1e-12
    assert abs(d[1]) < 1e-12


def test_continuous_across_the_finish_and_closed_at_the_catch():
    r = _extra("recovery", [0.0, 1.0])
    assert abs(r[0] - _extra("drive", [1.0])[0]) < 1e-12
    assert abs(r[1] - _extra("drive", [0.0])[0]) < 1e-12


def test_the_retraction_comes_late_in_the_drive():
    """Price 2016: the acromions hold their catch position to about half the drive, then open."""
    d = _extra("drive", [0.5, 0.8])
    assert d[0] > 0.9 * H.SCAPULAR_GLIDE
    assert d[1] < 0.7 * H.SCAPULAR_GLIDE


def test_the_allowance_covers_the_term():
    x = np.linspace(0.0, 1.0, 101)
    assert np.all(_extra("drive", x) <= H.ScapularTerm().max_extra() + 1e-12)
    assert "scapular" in H.TERMS


def test_terms_zero_at_the_catch_leave_the_footboard_alone():
    """Only a term with reach at the catch moves the footboard (the thoracic term is force-proportional, zero there)."""
    ctx = H.HandContext("drive", np.zeros(1), np.zeros(1))
    assert float(H.hand_chain(["thoracic"]).extra(ctx)[0]) == 0.0
    assert abs(float(H.hand_chain(["thoracic", "scapular"]).extra(ctx)[0]) - H.SCAPULAR_GLIDE) < 1e-12


def test_the_girdle_yield_is_force_proportional_and_parameterised():
    """§283: the girdle's series yield follows the handle force; by default the latissimus' short-range estimate
    (l0 / 23.4), ``girdle@<m>`` sets it for a sweep."""
    assert abs(H.GirdleTerm().peak - 0.264 / 23.4) < 1e-12
    chain = H.hand_chain(["girdle@0.02"])
    ctx = H.HandContext("drive", np.array([0.0, 0.5]), np.array([0.0, 1.0]))
    e = chain.extra(ctx)
    assert e[0] == 0.0 and abs(e[1] - 0.02) < 1e-12
    assert abs(chain.max_extra() - 0.02) < 1e-12
    assert chain.signature() == (("girdle", 0.02),)
