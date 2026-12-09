"""Does fog come down from above? Cloud base lowering onto the hills as an early warning of fog in the valley.

    .venv/Scripts/python.exe research/lakes/sammamish/stratus_lowering.py

Why (user, 2026-12-08): fog on the Sammamish Plateau does not mean fog in the valley, nor the reverse, but fog seen
coming down the plateau may mean valley fog is next. Two ways fog forms in a valley: from the bottom up (radiation fog
and the cold-air pool, the valley floor first) and from the top down (a stratus deck lowering until its base reaches the
ground: Dupont et al. 2012/2016, ParisFog). The top-down kind shows first on high ground: the cloud base is on the plateau
(~130 m, ~400 ft above the lake and Renton) before it reaches the valley floor.
The cameras have no history yet, but Renton's METARs report the cloud base (lowest broken/overcast layer or vertical
visibility, ft), 2023-2026. So, on Renton's own fog (visibility under 1 km or FG, dry hours), October-March:
1. Each fog onset (fog after 3 dry hours without): the lowest ceiling in each of the 3 hours before. Top-down if a
   ceiling at or below CEIL_HILL ft (cloud on the plateau) came before the onset; bottom-up if the sky was clear or the
   base high.
2. Early warning: from each hour without fog (issued 18-09 h), the chance of fog within 1, 2, 3 h given the ceiling now
   (on the hills / low / high / none) and whether it fell over the last 2 h; and a logistic on dew-point depression,
   wind and hour with and without the ceiling terms, by week-out cross-validation (Brier).
Writes data/local/sammamish/fog/stratus_lowering.json.
"""
import csv, json, math, os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "local", "sammamish", "fog"))
PT = ZoneInfo("America/Los_Angeles")
H = timedelta(hours=1)
CEIL_HILL = 500          # ft above the field: the plateau's edge is ~400 ft above the valley floor
SEASON = (10, 11, 12, 1, 2, 3)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def hourly(path):
    """Local hour -> dict(fog, wet, vis_mi, ceil_ft (inf if none), dpd_f, wind_kt)."""
    A = {}
    for r in csv.DictReader(open(path)):
        t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M")        # already Pacific time (fog_history.py asks IEM for it), as lake_fog_data reads it
        k = (t + timedelta(minutes=30)).replace(minute=0)
        wx = r["wxcodes"] if r["wxcodes"] not in ("M", "") else ""
        vis = f(r["vsby"]); T, Td, w = f(r["tmpf"]), f(r["dwpf"]), f(r["sknt"])
        ceil = math.inf
        for c, l in (("skyc1", "skyl1"), ("skyc2", "skyl2")):
            if r.get(c) in ("BKN", "OVC", "VV ", "VV") and f(r.get(l)) is not None:
                ceil = min(ceil, f(r[l]))
        a = A.setdefault(k, dict(fog=False, wet=False, vis=None, ceil=math.inf, dpd=None, wind=None))
        a["fog"] |= ("FG" in wx and "BCFG" not in wx and "MIFG" not in wx) or (vis is not None and vis < 0.62)
        a["wet"] |= any(p in wx for p in ("RA", "DZ", "SN", "PL", "GR"))
        a["ceil"] = min(a["ceil"], ceil)
        if vis is not None:
            a["vis"] = vis if a["vis"] is None else min(a["vis"], vis)
        if T is not None and Td is not None:
            a["dpd"] = T - Td
        if w is not None:
            a["wind"] = w
    return A


def ceil_class(c):
    return "on the hills (<= %d ft)" % CEIL_HILL if c <= CEIL_HILL else ("low (500-1500 ft)" if c <= 1500 else ("high (> 1500 ft)" if c < math.inf else "none"))


def main():
    A = hourly(os.path.join(HERE, "obs_KRNT.csv"))
    # 1. onsets
    onsets = defaultdict(int); kinds = []
    for t in sorted(A):
        a = A[t]
        if t.month not in SEASON or not a["fog"] or a["wet"]:
            continue
        prev = [A.get(t - k * H) for k in (1, 2, 3)]
        if any(p is None or p["fog"] or p["wet"] for p in prev):
            continue
        cmin = min(p["ceil"] for p in prev)
        kind = "top-down (cloud on the hills before)" if cmin <= CEIL_HILL else ("low cloud before (500-1500 ft)" if cmin <= 1500 else "bottom-up (clear or high cloud before)")
        onsets[kind] += 1
        kinds.append(dict(t=t.isoformat(), kind=kind, ceilings_before=[None if p["ceil"] == math.inf else p["ceil"] for p in prev]))
    print("fog onsets at Renton, Oct-Mar 2023-26:", dict(onsets))
    # 2. early warning from hours without fog
    rows = []
    for t in sorted(A):
        a = A[t]
        if t.month not in SEASON or not (t.hour >= 18 or t.hour <= 9) or a["fog"] or a["wet"] or a["dpd"] is None:
            continue
        nxt = [A.get(t + k * H) for k in (1, 2, 3)]; p2 = A.get(t - 2 * H)
        if any(n is None for n in nxt) or p2 is None:
            continue
        fell = a["ceil"] < p2["ceil"] - 1 and a["ceil"] <= 1500
        y = [int(any(n["fog"] for n in nxt[:k])) for k in (1, 2, 3)]
        rows.append(dict(t=t, c=a["ceil"], cls=ceil_class(a["ceil"]), fell=fell, dpd=a["dpd"], wind=a["wind"] or 0.0, y=y))
    table = {}
    for cls in sorted({r["cls"] for r in rows}):
        for fell in (False, True):
            R = [r for r in rows if r["cls"] == cls and r["fell"] == fell]
            if len(R) >= 20:
                table["%s, %s" % (cls, "falling" if fell else "steady or rising")] = dict(hours=len(R), **{"fog within %d h" % (k + 1): round(float(np.mean([r["y"][k] for r in R])), 3) for k in range(3)})
    base = {"fog within %d h" % (k + 1): round(float(np.mean([r["y"][k] for r in rows])), 3) for k in range(3)}
    for k, v in table.items():
        print("%-48s n=%5d  %s" % (k, v["hours"], {kk: vv for kk, vv in v.items() if kk != "hours"}))
    print("all hours without fog: n=%d" % len(rows), base)
    wk = np.array([(r["t"].date().toordinal()) // 7 for r in rows])
    hr = np.array([r["t"].hour for r in rows]); hs, hc = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    X0 = np.column_stack([[min(r["dpd"], 15) for r in rows], [min(r["wind"], 15) for r in rows], hs, hc])
    lc = np.array([math.log10(min(r["c"], 10000) + 50) for r in rows])
    X1 = np.column_stack([X0, lc, [float(r["c"] <= CEIL_HILL) for r in rows], [float(r["fell"]) for r in rows], [float(r["c"] == math.inf) for r in rows]])
    cv = {}
    for k in range(3):
        y = np.array([r["y"][k] for r in rows]); out = {}
        for name, X in (("dew point, wind, hour", X0), ("+ cloud base and its fall", X1)):
            mu, sd = X.mean(0), X.std(0) + 1e-9; p = np.zeros(len(y))
            for w in np.unique(wk // 4):                                   # four-week blocks out
                te = wk // 4 == w; tr = ~te
                p[te] = LogisticRegression(max_iter=3000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
            out[name] = round(float(np.mean((p - y) ** 2)), 5)
        out["climatology"] = round(float(np.mean((y.mean() - y) ** 2)), 5)
        cv["fog within %d h" % (k + 1)] = out
    print("cross-validated Brier:", json.dumps(cv, indent=1))
    json.dump(dict(ceil_hill_ft=CEIL_HILL, onsets=onsets, onset_list=kinds, warning_table=table, base_rate=base, cross_validated_brier=cv, hours=len(rows)),
              open(os.path.join(HERE, "stratus_lowering.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
