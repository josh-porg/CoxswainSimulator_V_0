"""Does the evening cold pool tell the north end's morning fog? PurpleAir slope sensors against the valley floor.

    .venv/Scripts/python.exe research/lakes/fog_window.py data/local/sammamish/lake.json   (first, for fog_window.json)
    .venv/Scripts/python.exe research/lakes/sammamish/cold_pool.py data/local/sammamish/lake.json

The north end's evening-before chance is the page's weak point: the forecast does not see the cold air pooling in
the Sammamish valley overnight, which is what makes the river air cold enough (6 C below the lake) for steam fog.
PurpleAir's outdoor sensors (fetch_purpleair.py) run from the valley floor to the plateaus about 150 m above it.

Cold pool CP(t) = mean temperature of the high sensors (450-600 ft) minus the low north-end sensors (under 100 ft),
less its own median over well-mixed afternoons (13-16 h), so the housing bias of each sensor (PurpleAir reads several
degrees warm) and the afternoon lapse rate cancel. CP > 0 is a stable layer, larger is a stronger inversion (deg F).

Test, per morning since 2026-10-11 (first GW8062 record): the north label in 5:00-7:30 (any dry hour north_end.fog, at
least two of the three hours dry), against the page's evening-before chance (the window chain on the recalibrated north score), with
logistic models of logit(chance) plus one evening feature, cross-validated leaving a week out. Evening features at
21:00: CP; the low sensors' cooling since 16:00; GW8062's humidity and its air below the lake (gap). Writes
fog/cold_pool.json. Small sample (about 45 mornings): read the numbers as a screen, not a calibration.
"""
import csv, json, math, os, sys
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, CODE)
import fog_window as FW                                  # noqa: E402  (reads lake.json from sys.argv[1])
import north_end as NE                                   # noqa: E402
LF = FW.LF
PA = os.path.join(NE.HERE, "purpleair")
LOW_FT = 100            # the valley floor at the north end (the lake is at about 30 ft)
HIGH_FT = (450, 600)    # the plateaus either side
NORTH_LAT = 47.64       # north of here counts as the north end
EVENING = 21
WINDOW = (5, 6, 7)
MIN_DRY = 2             # GW8062 flags rain in odd single hours (2 Dec 6:00 under fog); a morning counts with two dry hours of three


def sensors():
    S = json.load(open(os.path.join(PA, "sensors.json")))["sensors"]
    low = [s["sensor_index"] for s in S if s["altitude"] < LOW_FT and s["latitude"] > NORTH_LAT]
    high = [s["sensor_index"] for s in S if HIGH_FT[0] <= s["altitude"] <= HIGH_FT[1]]
    return low, high


def hourly(idx):
    out = {}
    p = os.path.join(PA, "history", "%d.csv" % idx)
    for r in csv.DictReader(open(p)):
        try:
            t = datetime.fromtimestamp(int(r["time_stamp"]), timezone.utc).astimezone(NE.PT).replace(tzinfo=None, minute=0, second=0)
            out[t] = (float(r["temperature"]), float(r["humidity"]))
        except (ValueError, TypeError):
            pass
    return out


def cold_pool():
    low, high = sensors()
    L = [hourly(i) for i in low]; H = [hourly(i) for i in high]
    ts = sorted(set().union(*[set(h) for h in L]))
    raw = {}
    for t in ts:
        lo = [h[t][0] for h in L if t in h]; hi = [h[t][0] for h in H if t in h]
        if lo and len(hi) >= 5:
            raw[t] = (float(np.median(hi)) - float(np.mean(lo)), float(np.mean(lo)), float(np.mean([h[t][1] for h in L if t in h])))
    base = float(np.median([v[0] for t, v in raw.items() if 13 <= t.hour <= 16]))
    return {t: dict(cp=v[0] - base, t_low=v[1], rh_low=v[2]) for t, v in raw.items()}, dict(low=low, high=high, afternoon_median_f=round(base, 2))


def logit(p):
    p = min(max(p, 0.01), 0.99); return math.log(p / (1 - p))


def brier(p, y):
    return float(np.mean((np.array(p) - np.array(y)) ** 2))


def build(CP, C, T, N, eh):
    """One row per morning with two or more dry window hours: label, the page's chance, and the evening features at hour eh."""
    rows = []
    d = datetime(2026, 10, 12).date()
    while d <= max(t.date() for t in N):
        ts = [datetime(d.year, d.month, d.day, h) for h in WINDOW]
        eve = datetime(d.year, d.month, d.day, eh) - timedelta(days=1)
        dry = [t for t in ts if t in N and not N[t]["rain"] and t in T and not T[t]["rain"]]
        if len(dry) >= MIN_DRY and all(t in T for t in ts):
            w = FW.window_probs(C, T, d, WINDOW, "zn")
            c, c16 = CP.get(eve), CP.get(eve - timedelta(hours=eh - 16))
            ne = N.get(eve)
            if w and c and c16 and ne:
                rows.append(dict(date=d.isoformat(), eh=eh, y=int(any(NE.fog(N[t]) for t in dry)), p=w[0], cp=c["cp"], cool=c16["t_low"] - c["t_low"],
                                 rh_low=c["rh_low"], rh_n=ne["rh"], gap_n=ne["gap"]))
        d += timedelta(days=1)
    return rows


def evaluate(rows, sets):
    y = np.array([r["y"] for r in rows]); lp = np.array([logit(r["p"]) for r in rows])
    wk = np.array([(datetime.fromisoformat(r["date"]).date() - datetime(2026, 10, 12).date()).days // 7 for r in rows])
    res = dict(mornings=len({r["date"] for r in rows}), foggy=int(sum(r["y"] for r in rows if r["eh"] == rows[0]["eh"])),
               as_is=round(brier([r["p"] for r in rows], y), 4), climatology_cv=round(brier([y[wk != k].mean() for k in wk], y), 4), cv={})
    for cols in sets:
        X = np.column_stack([lp] + [np.array([r[c] for r in rows]) for c in cols])
        mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd
        p = np.zeros(len(y))
        for k in np.unique(wk):
            tr, te = wk != k, wk == k
            p[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        full = LogisticRegression(C=1.0, max_iter=3000).fit(X, y)
        res["cv"]["+".join(["chance"] + cols)] = dict(brier=round(brier(p, y), 4), features=["logit_p"] + cols, mean=mu.round(4).tolist(),
                                                     sd=sd.round(4).tolist(), coef=full.coef_[0].round(4).tolist(), intercept=round(float(full.intercept_[0]), 4))
        for r, pp in zip(rows, p):
            r["cv_" + "+".join(cols or ["recal"])] = round(float(pp), 3)
    return res


SETS = ([], ["cp"], ["cool"], ["rh_low"], ["rh_n"], ["gap_n"], ["cp", "gap_n"], ["rh_n", "gap_n"])


def main():
    CP, info = cold_pool()
    C = json.load(open(os.path.join(LF.D, "fog_window.json")))["chain"]
    M = json.load(open(os.path.join(LF.D, "lake_fog_model_24h.json")))
    T = FW.hours_table(M)
    nf = LF.CFG["north_fog"]
    for q in T.values():
        q["zn"] = nf["a"] + nf["b"] * q["z"]
    N = NE.north_hourly()
    rows = build(CP, C, T, N, EVENING)
    res = evaluate(rows, SETS)
    for lab in (0, 1):
        v = [r["cp"] for r in rows if r["y"] == lab]
        res["cp_%dh_%s" % (EVENING, "fog" if lab else "no_fog")] = dict(n=len(v), median=round(float(np.median(v)), 2), q25=round(float(np.percentile(v, 25)), 2), q75=round(float(np.percentile(v, 75)), 2))
    by_hour = {eh: evaluate(build(CP, C, T, N, eh), [[], ["cp"], ["rh_n"], ["gap_n"]]) for eh in range(16, 24)}
    pooled_rows = [r for eh in range(18, 24) for r in build(CP, C, T, N, eh)]
    pooled = evaluate(pooled_rows, [[], ["gap_n"], ["rh_n", "gap_n"]])
    out = dict(info=info, evening_hour=EVENING, window=list(WINDOW), min_dry=MIN_DRY, test=res,
               by_evening_hour={eh: dict(mornings=v["mornings"], as_is=v["as_is"], climatology_cv=v["climatology_cv"], cv={a: b["brier"] for a, b in v["cv"].items()}) for eh, v in by_hour.items()},
               pooled_18_23=pooled, mornings=rows)
    json.dump(out, open(os.path.join(LF.D, "cold_pool.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(info=info, test={k: (v if k != "cv" else {a: b["brier"] for a, b in v.items()}) for k, v in res.items()}), indent=1))
    print("by evening hour:", json.dumps(out["by_evening_hour"], indent=0))
    print("pooled 18-23:", json.dumps({k: (v if k != "cv" else {a: (b["brier"], b["coef"], b["intercept"], b["mean"], b["sd"]) for a, b in v.items()}) for k, v in pooled.items()}))
    for r in rows:
        print("%s fog=%d chance=%3.0f%% cp=%+5.1fF cool=%+5.1fF rh_low=%3.0f rh_n=%3.0f gap_n=%+4.1fC  recal=%3.0f%% +gap(cv)=%3.0f%%" % (
            r["date"], r["y"], 100 * r["p"], r["cp"], r["cool"], r["rh_low"], r["rh_n"], r["gap_n"], 100 * r["cv_recal"], 100 * r["cv_gap_n"]))


if __name__ == "__main__":
    main()
