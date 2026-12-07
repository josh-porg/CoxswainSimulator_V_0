"""The rung-2 clock hands over to the recovery at the release, not one step after it (SOURCES §291, S20).

``DynamicOarSimulator`` marks a blade out after each step; the clock's step wrapper read that only after integrating
the next step, so the clock ran one step free with no blade load and the recovery inherited a step-dependent rate.
``ClockSim._handover_at_release`` acts before the step, from the state the release was seen in.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "research", "crew"), os.path.join(ROOT, "research", "biorow"),
                os.path.join(ROOT, "research", "blade")]

import rung2_clock as C2  # noqa: E402


def _stub(done, rec=None, placing=False):
    calls = []
    stub = SimpleNamespace(_handle_done=None if done is None else np.array(done), _rec=rec, _placing=placing,
                           _stroke_start=10.0)
    stub._start_recovery = lambda c0, tau0, td0: calls.append((c0, tau0, td0))
    return stub, calls


def test_hands_over_before_the_step_from_the_state_the_release_was_seen_in():
    stub, calls = _stub([True, True])
    y = np.array([0.0, 0.0, 0.83, 1.10])                     # ..., tau, tau'
    assert C2.ClockSim._handover_at_release(stub, 10.84, y) is True
    c0, tau0, td0 = calls[0]
    assert abs(c0 - 0.84) < 1e-12 and tau0 == 0.83 and td0 == 1.10


def test_waits_while_any_blade_is_still_in_the_water_or_placing():
    for done, placing in (([True, False], False), (None, False), ([True, True], True)):
        stub, calls = _stub(done, placing=placing)
        assert C2.ClockSim._handover_at_release(stub, 10.5, np.zeros(4)) is False and not calls


def test_does_not_restart_a_recovery_already_under_way():
    stub, calls = _stub([True, True], rec=(0.8, 0.8, 1.1, 1.85))
    assert C2.ClockSim._handover_at_release(stub, 10.9, np.zeros(4)) is False and not calls


def test_the_old_order_is_reproducible():
    stub, calls = _stub([True, True])
    old = C2.HANDOVER_AT_RELEASE
    try:
        C2.HANDOVER_AT_RELEASE = False
        assert C2.ClockSim._handover_at_release(stub, 10.84, np.zeros(4)) is False and not calls
    finally:
        C2.HANDOVER_AT_RELEASE = old


def test_the_release_is_located_inside_its_step():
    """The blade's normal velocity crosses zero a quarter of the way into the step: the recovery starts there, from
    the clock interpolated to that point, not from the step's end."""
    stub, calls = _stub([True, True])
    stub._release_marks = [(0.840, 0.830, 1.20, [-0.3]), (0.844, 0.835, 1.40, [0.9])]
    y = np.array([0.0, 0.0, 0.835, 1.40])
    assert C2.ClockSim._handover_at_release(stub, 10.844, y) is True
    c0, tau0, td0 = calls[0]
    assert abs(c0 - 0.841) < 1e-12 and abs(tau0 - 0.83125) < 1e-12 and abs(td0 - 1.25) < 1e-12


def test_a_release_without_a_crossing_starts_at_the_steps_end():
    """Released by the finish angle or the arc rule, the velocity never crossed: the step's end, as before."""
    stub, calls = _stub([True, True])
    stub._release_marks = [(0.840, 0.830, 1.20, [0.1]), (0.844, 0.835, 1.40, [0.2])]
    C2.ClockSim._handover_at_release(stub, 10.844, np.array([0.0, 0.0, 0.835, 1.40]))
    c0, tau0, td0 = calls[0]
    assert abs(c0 - 0.844) < 1e-12 and tau0 == 0.835 and td0 == 1.40
