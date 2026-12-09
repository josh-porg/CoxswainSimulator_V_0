"""Fog in space: does fog on the high ground warn of fog in the valley? (user, 2026-12-08)

    .venv/Scripts/python.exe research/lakes/sammamish/fog_spatial.py [--sync]

Fog on the Sammamish Plateau (~120-150 m, ~400 ft above the lake) does not mean fog in the valley, nor the reverse:
radiation fog and the cold-air pool start on the valley floor and grow upward (bottom-up); a stratus deck lowering onto
the ground shows on the high ground first and comes down (top-down; Dupont et al. 2012/2016). Only the top-down kind gives
a warning from above, so the question is how often valley fog follows fog seen up high, and how soon.

Inputs, hour by hour (camera_label.py):
  valley    the label: field camera + WSDOT SR 520 Marymoor Park + W Lake Sammamish Pkwy (combined)
  high      plateau_north, plateau_south (City of Sammamish cameras), field_hills (the plateau's edge behind the field
            camera's treeline); fog, clear or none
  ceiling   Renton's lowest broken/overcast layer (obs_KRNT.csv; stratus_lowering.py): on the hills if <= 500 ft
What it reports, from every hour with the valley clear (issued round the clock, then 18-09 h):
  1. transitions: of the valley fog onsets, how many had fog on the high ground in the 3 hours before (top-down), how many
     had none (bottom-up); and of the high-ground fog spells, how many reached the valley within 3 hours;
  2. the warning table: P(valley fog within 1, 2, 3 h | high ground fog now / not, ceiling on the hills / not);
  3. once there are at least MIN_EVENTS valley onsets with high-ground readings: a logistic on the high-ground and
     ceiling states, by leave-one-week-out (Brier against climatology and against the ceiling alone).
The camera record starts 2026-12-02 (field) and 2026-12-08 (WSDOT, plateau), so this is mostly empty at first; re-run as
days accrue (the sync is weekly). stratus_lowering.py is the historical test of the same idea on Renton's ceilings.
Writes data/local/sammamish/fog/fog_spatial.json.
"""
import json, math, os, sys
from collections import defaultdict
from datetime import timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, ".."))
import camera_label as CL                                  # noqa: E402
import stratus_lowering as SL                              # noqa: E402

H = timedelta(hours=1)
HIGH = ("plateau_north", "plateau_south", "field_hills")
MIN_EVENTS = 8


def main():
    if "--sync" in sys.argv:
        import sync_cameras
        sync_cameras.sync()
    C = CL.hourly(); A = SL.hourly(os.path.join(SL.HERE, "obs_KRNT.csv"))

    def valley(t):
        v = C.get(t, {}).get("combined"); return None if v in (None, "mixed") else v == "fog"

    def high(t):
        st = [C.get(t, {}).get("sites", {}).get(s, {}).get("state") for s in HIGH]
        st = [x for x in st if x in ("fog", "clear")]
        return None if not st else ("fog" in st)

    def hills_ceiling(t):
        a = A.get(t); return None if a is None else a["ceil"] <= SL.CEIL_HILL

    onsets = defaultdict(int); spells = defaultdict(int); rows = []
    for t in sorted(C):
        v0 = valley(t)
        if v0 is None:
            continue
        prev = [valley(t - k * H) for k in (1, 2, 3)]
        hp = [high(t - k * H) for k in (0, 1, 2, 3)]
        if v0 and all(p is False for p in prev):
            kind = "no high-ground reading" if all(h is None for h in hp[1:]) else ("top-down (fog up high first)" if any(hp[1:]) else "bottom-up (high ground clear)")
            onsets[kind] += 1
        if hp[0] and hp[1] is False:                            # a high-ground fog spell starts
            nxt = [valley(t + k * H) for k in (0, 1, 2, 3)]
            spells["reached the valley within 3 h" if any(nxt) else ("did not" if all(x is False for x in nxt) else "valley unknown")] += 1
        if not v0:
            nxt = [valley(t + k * H) for k in (1, 2, 3)]
            if any(x is None for x in nxt):
                continue
            rows.append(dict(t=t, high=hp[0], high_prev=hp[1], ceil_hills=hills_ceiling(t), y=[int(any(nxt[:k])) for k in (1, 2, 3)]))
    table = {}
    for name, sel in (("high ground fog now", lambda r: r["high"] is True), ("high ground clear now", lambda r: r["high"] is False),
                      ("high ground fog, coming on (clear an hour before)", lambda r: r["high"] is True and r["high_prev"] is False),
                      ("ceiling on the hills (Renton <= 500 ft)", lambda r: r["ceil_hills"] is True), ("all hours, valley clear", lambda r: True)):
        R = [r for r in rows if sel(r)]
        table[name] = dict(hours=len(R), **({"valley fog within %d h" % (k + 1): round(float(np.mean([r["y"][k] for r in R])), 3) for k in range(3)} if R else {}))
    out = dict(camera_hours=len(C), valley_clear_issues=len(rows), onsets=dict(onsets), high_spells=dict(spells), warning_table=table)
    n_on = sum(v for k, v in onsets.items() if k != "no high-ground reading")
    if n_on >= MIN_EVENTS:
        R = [r for r in rows if r["high"] is not None and r["ceil_hills"] is not None]
        wk = np.array([r["t"].date().toordinal() // 7 for r in R])
        Xh = np.array([[float(r["high"]), float(r["high"] and r["high_prev"] is False), float(r["ceil_hills"])] for r in R])
        Xc = Xh[:, 2:3]
        cv = {}
        for k in range(3):
            y = np.array([r["y"][k] for r in R]); res = {}
            for name, X in (("ceiling alone", Xc), ("high ground + ceiling", Xh)):
                p = np.zeros(len(y))
                for w in np.unique(wk):
                    te = wk == w; tr = ~te
                    p[te] = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] if len(set(y[tr])) > 1 else y[tr].mean()
                res[name] = round(float(np.mean((p - y) ** 2)), 5)
            res["climatology"] = round(float(np.mean((y.mean() - y) ** 2)), 5)
            cv["valley fog within %d h" % (k + 1)] = res
        out["cross_validated_brier"] = cv
    else:
        out["model"] = "waiting: %d valley fog onsets with high-ground readings so far, %d needed" % (n_on, MIN_EVENTS)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(CL.HERE, "fog", "fog_spatial.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
