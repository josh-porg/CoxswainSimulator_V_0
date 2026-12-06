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


def test_smooth_scapula_passes_through_the_data_with_no_rate_jump():
    """§287: straight lines between the digitised points left a jump in the hand's rate at each of them and at the
    catch and the finish; the periodic shape-preserving curve passes through the same points with a continuous rate
    in real time (the drive and the recovery differ in length)."""
    df = 0.53
    term = H.ScapularTerm()
    xs, g = H.price2016_glide_shape()
    ys, h = H.urbanczyk2021_reprotraction()
    zero = np.zeros
    assert np.allclose(term.extra(H.HandContext("drive", xs, zero(xs.size), df)), term.peak * g, atol=1e-12)
    assert np.allclose(term.extra(H.HandContext("recovery", ys, zero(ys.size), df)), term.peak * h, atol=1e-12)

    def rate(phase, x0, side):                 # per unit of the cycle, one-sided
        e = 1e-6
        x = np.array([x0, x0 + side * e])
        v = term.extra(H.HandContext(phase, x, zero(2), df))
        return side * (v[1] - v[0]) / (e * (df if phase == "drive" else 1.0 - df))
    assert abs(rate("recovery", 1.0, -1) - rate("drive", 0.0, +1)) < 1e-4       # across the catch
    assert abs(rate("drive", 1.0, -1) - rate("recovery", 0.0, +1)) < 1e-4       # across the finish
    for x0 in xs[1:-1]:                                                        # and at every digitised point
        assert abs(rate("drive", x0, -1) - rate("drive", x0, +1)) < 1e-4
    lin = H.hand_chain(["scapular_linear"]).terms[0]
    x = np.linspace(0.0, 1.0, 41)
    assert np.allclose(lin.extra(H.HandContext("drive", x, zero(41), df)), lin.peak * np.interp(x, xs, g))
    assert lin.signature() == ("scapular_linear", round(H.SCAPULAR_GLIDE, 9))
    assert term.signature() != lin.signature()
