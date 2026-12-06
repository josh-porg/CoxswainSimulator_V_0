"""The drive read from a handle-force trace: one definition for every script that needs it (STRUCTURAL_ISSUES S18).

Four scripts took the drive's end as the last sample above 5 % of the peak handle force (robust to a dip inside the
drive). That holds only while nothing after the release reaches 5 % of the peak. On the flexible oar the shaft rings
after the release (tens of N at the hands, both signs) and the peak is lower, so recovery samples crossed the threshold
and the "drive" ran to the end of the cycle (found 2026-12-06, SOURCES §286). The drive ends at the last sample above
the threshold *before the force first turns negative after its centroid* (the blade is out and the hands push the
handle away; the centroid of the positive force, not the peak, because a catch spike can be the peak and is followed by
a dip). It starts at the first sample of the run above the threshold that leads up to the peak. On every stroke logged
before §286 where the old rule had not already failed, this gives the same end; it had failed, silently, on four
[CR06] files (the drive read as the whole cycle), found by this check.
"""
import numpy as np


def drive_window(F, fraction=0.05):
    """``(first, last)`` sample indices of the drive in the handle-force trace ``F`` (one stroke from its catch)."""
    F = np.asarray(F, float)
    k = int(np.nanargmax(F))
    live = F > fraction * F[k]
    pos = np.clip(F, 0.0, None)
    c = int(round(float(np.sum(np.arange(F.size) * pos) / np.sum(pos))))   # the positive force's centroid (sample)
    negative = np.flatnonzero(F[c:] < 0.0)
    stop = c + int(negative[0]) if negative.size else F.size
    i1 = int(np.flatnonzero(live[:stop])[-1])
    i0 = k
    while i0 > 0 and live[i0 - 1]:
        i0 -= 1
    return i0, i1


def drive_mask(F, fraction=0.05):
    """The samples the old rule called the drive (above the threshold), up to the drive's end."""
    F = np.asarray(F, float)
    m = F > fraction * np.nanmax(F)
    m[drive_window(F, fraction)[1] + 1:] = False
    return m
