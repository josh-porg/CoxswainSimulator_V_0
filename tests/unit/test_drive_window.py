"""The drive read from a handle-force trace has one definition (research/crew/drive_window.py; STRUCTURAL_ISSUES S18).

The old rule (last sample above 5 % of the peak) read the whole cycle as the drive once the flexible shaft's ringing
after the release crossed the threshold; a first-zero-after-the-peak rule ends the drive at a catch spike's dip.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "research", "crew"))
from drive_window import drive_mask, drive_window                # noqa: E402

T = np.arange(0.0, 1.9, 0.0125)
BELL = 600.0 * np.clip(np.sin(np.pi * T / 0.85), 0.0, None) * (T <= 0.85)


def test_a_clean_stroke_ends_where_the_force_does():
    i0, i1 = drive_window(BELL)
    assert T[i0] < 0.03 and 0.82 < T[i1] < 0.86


def test_ringing_after_the_release_is_not_the_drive():
    # the shaft rings from the release, first lobe negative (the hands push the handle away), as in the logged runs
    ring = np.where(T > 0.86, -80.0 * np.sin(2 * np.pi * (T - 0.86) / 0.1) * np.exp(-(T - 0.86) / 0.6), 0.0)
    F = BELL + ring
    assert np.flatnonzero(F > 0.05 * F.max())[-1] > np.searchsorted(T, 1.2)      # the old rule's failure
    assert 0.82 < T[drive_window(F)[1]] < 0.90
    assert not drive_mask(F)[np.searchsorted(T, 1.0):].any()


def test_a_catch_spike_and_its_dip_do_not_end_the_drive():
    F = BELL.copy()
    k = np.searchsorted(T, 0.1375)
    F[k], F[k + 1] = 1750.0, -40.0                                # the spike is the peak; the force dips below zero
    F[np.searchsorted(T, 0.80):np.searchsorted(T, 0.86)] = 100.0  # the drive's tail stays above 5 % of the spike
    assert 0.82 < T[drive_window(F)[1]] < 0.87


def test_a_dip_inside_the_drive_is_kept():
    F = BELL.copy()
    F[np.searchsorted(T, 0.30):np.searchsorted(T, 0.33)] = 5.0    # below the threshold, not negative
    assert 0.82 < T[drive_window(F)[1]] < 0.86
