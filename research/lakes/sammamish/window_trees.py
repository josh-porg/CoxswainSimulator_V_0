"""Boosted trees on the raw hours, against the page's fog filter, on Lake Sammamish's open water.

    .venv/Scripts/python.exe research/lakes/sammamish/window_trees.py data/local/sammamish/lake.json

Why (2026-12-08): on the seven lakeshore airports (lakeshore/encoder_model.py) boosted trees reading the last 12 hours
and the next forecast hours beat the hand-built logistic significantly, and an encoder-only transformer added nothing
over the same inputs. This repeats the trees on Sammamish's own fog record, on exactly fog_filter.py's test:
the open-water label (the buoy's fog detector >= 50%), fitted on 2023-24, scored on every issue hour of 2025-26
(September-March), each lead (1, 2, 3, 6 h) and fog at some point in the next 3 h.

Inputs, as the page could have them at the issue hour t0 (missing readings left missing; the trees route them):
  past 12 hours (t0-11 .. t0)   Renton: log visibility, fog, ceiling under 1500 ft, rain; the forecast score z;
                                 the buoy's air (water minus air, wind) up to t0-1 (its readings reach the page ~1 h late)
                                 and, in the 'with buoy humidity' variant, the buoy's fog detector up to t0-1
  ahead (t0+1 .. t0+6)          the forecast score z, hours from sunrise, the forecast's dew-point depression, wind,
                                 low cloud, log visibility, water minus forecast air, Saunders' mixing excess
  issue                         hour of day, day of year (sin, cos)
One HistGradientBoosting classifier per target. Against, on the same issues: the page's filter (live now, buoy 1 h old),
the filter with the buoy's humidity 1 h old (a scenario: not in the live feed), the model alone and persistence.
Significance: block bootstrap of Brier differences over whole days and weeks (lakeshore/encoder_model.bootstrap).
Writes data/local/sammamish/fog/window_trees.json.
"""
import json, math, os, sys
from collections import defaultdict
from datetime import timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "..", "lakeshore"))
import fog_filter as FF                                    # noqa: E402  (reads lake.json from sys.argv[1])
from encoder_model import bootstrap                        # noqa: E402
LF, LD = FF.LF, FF.LD
H = timedelta(hours=1)
PAST, AHEAD = 12, 6
LEADS = FF.LEADS
TARGETS = list(LEADS) + ["any3"]
NAN = float("nan")


def feats(T, R, t0, humidity):
    q0 = T.get(t0)
    if q0 is None:
        return None
    v = []
    for j in range(-PAST + 1, 1):
        q = T.get(t0 + j * H); x = q["x"] if q else {}
        a = x.get("airport") or [NAN] * 4
        b = (T.get(t0 + (j - 1) * H) or {}).get("x", {}).get("buoy_air") or [NAN, NAN]        # one hour late
        v += list(a) + [q["z"] if q else NAN] + list(b)
        if humidity:
            v += (T.get(t0 + (j - 1) * H) or {}).get("x", {}).get("buoy_rh") or [NAN]
    for k in range(1, AHEAD + 1):
        t = t0 + k * H; q = T.get(t); r = R.get(t)
        if q is None or r is None:
            return None
        f = r["f"]; T2, Td = f["temperature_2m"], f["dew_point_2m"]; tw = r["tw"]
        mix = LD.mixing_excess(T2, Td, tw) if np.isfinite(tw) else NAN
        v += [q["z"], q["hs"], T2 - Td, (f.get("wind_speed_10m") or 0) / 3.6, (f.get("cloud_cover_low") or 0) / 100,
              math.log10(max(f["visibility"], 50)) if f.get("visibility") is not None else NAN, (tw - T2) if np.isfinite(tw) else NAN, mix]
    d = t0.timetuple().tm_yday
    v += [t0.hour, math.sin(2 * math.pi * d / 365.25), math.cos(2 * math.pi * d / 365.25)]
    return v


def labels(T, t0):
    fut = {k: T.get(t0 + k * H) for k in range(1, 7)}
    if any(fut[k] is None or fut[k]["open"] is None for k in LEADS) or T[t0]["open"] is None:
        return None
    y = {k: fut[k]["open"] for k in LEADS}; y["any3"] = int(any(fut[k]["open"] for k in (1, 2, 3)))
    return y


def main():
    T = FF.table(); R = {r["t"]: r for r in LD.table(LF.CFG_PATH)}
    season = lambda t: t.month in (9, 10, 11, 12, 1, 2, 3)                   # noqa: E731
    Xtr, ytr = FF.FW.chain_rows(T, lambda d: d.year <= 2024); C_tr = FF.FW.fit_chain(Xtr, ytr)
    rows_for = lambda s, keep: [(q["x"][s], q["z"], q["open"]) for t, q in T.items() if keep(t) and q["x"][s] is not None and q["open"] is not None]   # noqa: E731
    S_open = {s: FF.fit_sensor(rows_for(s, lambda t: t.year <= 2024)) for s in ("buoy_air_1h", "airport", "buoy_rh_1h")}

    # training: every September-March hour of 2023-24 with labels
    models = {}
    for hum in (False, True):
        X, Y = [], defaultdict(list)
        for t0 in sorted(T):
            if t0.year > 2024 or not season(t0):
                continue
            y = labels(T, t0); x = feats(T, R, t0, hum) if y else None
            if x is None:
                continue
            X.append(x); [Y[k].append(y[k]) for k in TARGETS]
        X = np.array(X, float)
        models[hum] = {k: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=400, min_samples_leaf=60,
                                                         l2_regularization=1.0, random_state=0).fit(X, np.array(Y[k])) for k in TARGETS}
        print("trees%s: %d training hours, fog in next 3 h %.1f%%" % (" with buoy humidity" if hum else "", len(X), 100 * np.mean(Y["any3"])))

    # scoring: the same issues as fog_filter.py
    P = defaultdict(lambda: defaultdict(list)); Y = defaultdict(list); when = []
    sets = {"page filter (live now, buoy 1 h old)": ["buoy_air_1h", "airport"], "filter with buoy humidity, 1 h old": ["buoy_air_1h", "airport", "buoy_rh_1h"]}
    for t0 in sorted(T):
        if t0.year < 2025 or not season(t0):
            continue
        y = labels(T, t0)
        if y is None:
            continue
        res = {}
        m0 = FF.filtered(C_tr, T, t0, "z", [], S_open)
        if m0 is None:
            continue
        res["model alone"] = FF.ahead(C_tr, T, t0, "z", m0, LEADS)
        for name, sens in sets.items():
            res[name] = FF.ahead(C_tr, T, t0, "z", FF.filtered(C_tr, T, t0, "z", sens, S_open), LEADS)
        prev = (T.get(t0 - H) or {}).get("open")                                 # what the page could know: the detector 1 h ago
        res["persistence (detector 1 h old)"] = None if prev is None else {**{k: float(prev) for k in LEADS}, "any3": float(prev)}
        for hum, name in ((False, "trees (live now, buoy 1 h old)"), (True, "trees with buoy humidity, 1 h old")):
            x = feats(T, R, t0, hum)
            res[name] = None if x is None else {k: float(models[hum][k].predict_proba(np.array([x], float))[0, 1]) for k in TARGETS}
        if any(v is None for v in res.values()):
            continue
        for name, a in res.items():
            for k in TARGETS:
                P[name][k].append(a[k])
        for k in TARGETS:
            Y[k].append(y[k])
        when.append(t0)

    tag = lambda k: "lead %dh" % k if k != "any3" else "fog in next 3 h"     # noqa: E731
    yv = {k: np.array(Y[k], float) for k in TARGETS}; Pv = {n: {k: np.array(v[k]) for k in TARGETS} for n, v in P.items()}
    practice = np.array([4 <= t.hour <= 9 for t in when])
    out = dict(issues=len(when), practice_issues=int(practice.sum()), event_rate={tag(k): round(float(yv[k].mean()), 4) for k in TARGETS},
               brier={n: {tag(k): round(FF.brier(Pv[n][k], yv[k]), 4) for k in TARGETS} for n in Pv},
               brier_4_9_am={n: {tag(k): round(FF.brier(Pv[n][k][practice], yv[k][practice]), 4) for k in TARGETS} for n in Pv})
    day = np.array([t.date().isoformat() for t in when]); week = np.array([(t.date().toordinal() - 1) // 7 for t in when])
    pairs = [("page filter (live now, buoy 1 h old)", "trees (live now, buoy 1 h old)"),
             ("filter with buoy humidity, 1 h old", "trees with buoy humidity, 1 h old"),
             ("persistence (detector 1 h old)", "trees with buoy humidity, 1 h old")]
    sig = {}
    for k in TARGETS:
        Pk = {n: Pv[n][k] for n in Pv}
        sig[tag(k)] = dict(day_blocks=bootstrap(Pk, yv[k], day, pairs), week_blocks=bootstrap(Pk, yv[k], week, pairs))
        Pk4 = {n: Pv[n][k][practice] for n in Pv}
        sig[tag(k)]["day_blocks_4_9_am"] = bootstrap(Pk4, yv[k][practice], day[practice], pairs)
    out["significance"] = sig
    out["note"] = ("Brier (lower is better). Bootstrap: diff = Brier(first) - Brier(second), positive when the second (trees) is better; "
                   "lo/hi the 95% interval over 4000 resamples of whole days or weeks; share_b_better the share of resamples where the trees win.")
    print(json.dumps({k: out[k] for k in ("issues", "practice_issues", "event_rate", "brier", "brier_4_9_am")}, indent=1))
    for k in TARGETS:
        for kind in ("day_blocks", "week_blocks", "day_blocks_4_9_am"):
            for pr, v in sig[tag(k)][kind].items():
                print("%-16s %-18s %-90s %+.5f [%+.5f, %+.5f] %.1f%%" % (tag(k), kind, pr, v["diff"], v["lo"], v["hi"], 100 * v["share_b_better"]))
    json.dump(out, open(os.path.join(LF.D, "window_trees.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
