"""The ladder's state cannot change unnoticed (user, 2026-12-07: "now we have 0 x fails make sure if something changes
it gets noted correctly").

``research/validation/ladder_baseline.json`` records the adopted ladder's state (statuses only). Every ladder run
compares itself with it and prints STATE CHANGED for any difference. These tests pin the comparison, and pin the
baseline to the code: an expected failure added to ``XFAIL`` without a re-recorded baseline (and so without its
write-up) fails here.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "research", "validation"), os.path.join(ROOT, "research", "crew"),
                os.path.join(ROOT, "research", "biorow"), os.path.join(ROOT, "research", "blade")]

import ladder as L  # noqa: E402

BASELINES = [L.BASELINE, os.path.join(os.path.dirname(L.BASELINE), "ladder_baseline_ownbody.json")]


def _rows(*spec):
    return L.keyed([dict(rung=r, what=w, status=s) for r, w, s in spec])


def test_keys_are_stable_when_the_values_in_a_label_change():
    a = _rows(("D1", "cr06 speed 4.155 vs 4.191 m/s", "ok"), ("D1", "br24 speed 4.753 vs 4.641 m/s", "ok"))
    b = _rows(("D1", "cr06 speed 4.170 vs 4.191 m/s", "ok"), ("D1", "br24 speed 4.700 vs 4.641 m/s", "ok"))
    assert [r["key"] for r in a] == [r["key"] for r in b] == ["D1 cr06 #1", "D1 br24 #1"]


def test_every_kind_of_change_is_reported():
    base = L.state(_rows(("A1", "x", "ok"), ("D1", "cr06 speed", "ok"), ("E1", "scorecard", "ok")))
    now = L.state(_rows(("A1", "x", "ok"), ("D1", "cr06 speed", "XFAIL"), ("B9", "new", "ok")))
    out = "\n".join(L.compare(now, base))
    assert "D1 cr06 #1   ok -> XFAIL" in out          # a pass turned expected failure
    assert "E1 #1        ok -> (absent)" in out       # a criterion lost
    assert "B9 #1        (absent) -> ok" in out       # a criterion added
    assert "n_xfail      0 -> 1" in out


def test_an_unchanged_state_reports_nothing():
    s = L.state(_rows(("A1", "x", "ok"), ("D1", "cr06 speed", "ok")))
    assert L.compare(s, s) == []


def test_the_recorded_baselines_agree_with_the_code():
    """The adopted ladder is 27 / 0 / 0 on both configurations (SOURCES §291); XFAIL and the baselines move together."""
    for path in BASELINES:
        base = json.load(open(path, encoding="utf-8"))
        assert base["xfail"] == sorted("%s | %s" % k for k in L.XFAIL), path
        assert base["n_xfail"] == sum(s == "XFAIL" for s in base["status"].values()), path
        assert base["n_fail"] == sum(s == "FAIL" for s in base["status"].values()), path
        assert base["n_criteria"] == len(base["status"]), path
        assert base["source"].startswith("SOURCES §"), path


def test_the_adopted_state_has_no_failures_and_no_expected_failures():
    for path in BASELINES:
        base = json.load(open(path, encoding="utf-8"))
        assert (base["n_criteria"], base["n_fail"], base["n_xfail"], base["n_xpass"]) == (27, 0, 0, 0), path
