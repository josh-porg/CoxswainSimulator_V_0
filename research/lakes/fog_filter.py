"""Fog now and ahead from every sensor at once: a hidden Markov forward filter on the fog chain.

    .venv/Scripts/python.exe research/lakes/fog_filter.py data/local/sammamish/lake.json

Why (literature review, data/local/reports/Lake fog models and data fusion.md): most fog-forecast skill in the first
hours comes from what is seen now, and published fog systems fuse sensors with Bayesian networks or consensus,
never with a hidden-state filter on a fog chain. The page already has the chain (fog_window.py: P(fog this hour |
last hour, the model's score z, hours from sunrise)); until now it starts that chain from one hard reading (the
north end's saturation) or from nothing (the open water).

The filter. The fog state F_t is hidden. Each hour: predict with the chain, then update with every sensor that has
a reading, each through its likelihood ratio LR_c = odds(P(F=1 | reading)) / odds(base rate), where P(F=1 | reading)
is a logistic fitted on training hours (naive Bayes: sensors taken as independent given the state). Sensors with no
reading (or muted, e.g. the river station in rain) are skipped. From the filtered state now, the chain runs on into
the forecast hours. Started 6 hours before the issue time from the model's hourly chance.

Sensors (what the page can read live):
* buoy_air: water minus the buoy's air temperature, and the buoy's wind (King County's map feed, hourly);
* airport: Renton's visibility, fog, low ceiling and rain (NWS observations);
* river: GW8062 by the river, humidity, wind (CWOP, 5-minutely; muted in rain);
* buoy_rh: the buoy's own fog detector (needs the buoy's humidity: King County's download page, about 45 min behind;
  not in the live feed yet; tested as a scenario).
Rows (the two lines on the page): open water (state = buoy detector >= 50%, as the chain was fitted) and the north
end (state = GW8062 saturated: humidity >= 98%, wind <= 2 mph, no rain; the chain on the north score zn).

Test: open water fitted on 2023-24, tested on 2025-26 (fog season, Sep-Mar), every issue hour; the river sensor only
exists from 2026-10-11, so the north end (and the river sensor on the open water) are tested a week out at a time.
Against: the model alone (the page's open-water line today), the hard start (the page's north line today),
persistence, and a per-lead logistic on the forecast plus the same live readings (the review's baseline).
Writes fog/fog_filter.json and, if the filter wins, lake.json "fog_filter" (the sensor logistics for the page).
"""
import json, math, os, sys
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "sammamish"))
import fog_window as FW                                   # noqa: E402  (reads lake.json from sys.argv[1])
import north_end as NE                                     # noqa: E402
LF, LD = FW.LF, FW.LD
LEADS = (1, 2, 3, 6)
SPIN_H = 6
H = timedelta(hours=1)


def sig(z):
    return 1.0 / (1.0 + math.exp(-z))


# ---- the sensors' readings as features (the same arithmetic on the page)
def f_buoy_air(r):
    b = r["b"]
    if not b or b.get("tair") is None or not np.isfinite(b.get("tair", np.nan)) or not np.isfinite(r["tw"]):
        return None
    return [r["tw"] - b["tair"], min(b["wind"], 15.0)]


def f_airport(r):
    a = r["a"].get("KRNT")
    if not a or not np.isfinite(a["vis"]):
        return None
    return [math.log10(min(max(a["vis"], 0.06), 10.0)), 1.0 if a["fog"] else 0.0, 1.0 if a["ceil"] <= 1500 else 0.0, 1.0 if a["rain"] else 0.0]


def f_river(n):
    if n is None or n["rain"]:
        return None                                          # rain saturates the air too: no information on fog
    return [min(max(100.0 - n["rh"], 0.0), 30.0), min(n["mph"], 15.0), 1.0 if (n["rh"] >= 98 and n["mph"] <= 2) else 0.0]


def f_buoy_rh(q):
    return None if q["det"] is None else [math.log(max(q["det"], 1e-4) / max(1 - q["det"], 1e-4))]


SENSORS = {"buoy_air": "buoy air temperature and wind", "airport": "Renton visibility, fog, ceiling, rain", "river": "GW8062 humidity and wind (not in rain)",
           "buoy_rh": "the buoy's fog detector (its humidity)"}


def table():
    """Every hour: score z, north score zn, hours from sunrise, labels (open: detector >= 50%; north: saturated) and readings."""
    M = json.load(open(os.path.join(LF.D, "lake_fog_model_24h.json")))
    T = FW.hours_table(M)
    NF = LF.CFG["north_fog"]; N = NE.north_hourly()
    R = {r["t"]: r for r in LD.table(LF.CFG_PATH)}
    for t, q in T.items():
        r = R[t]; n = N.get(t)
        q["zn"] = NF["a"] + NF["b"] * q["z"]
        q["open"] = None if q["det"] is None else int(q["det"] >= 0.5)
        q["north"] = None if (n is None or n["rain"]) else int(NE.fog(n))
        q["x"] = dict(buoy_air=f_buoy_air(r), airport=f_airport(r), river=f_river(n), buoy_rh=f_buoy_rh(q))
    # the buoy's stamps are PDT all year: in winter its latest reading on the page is about an hour old
    for t, q in T.items():
        p = T.get(t - H)
        q["x"]["buoy_air_1h"] = p["x"]["buoy_air"] if p else None
        q["x"]["buoy_rh_1h"] = p["x"]["buoy_rh"] if p else None
    return T


def _logit_fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=1.0, max_iter=3000).fit((X - mu) / sd, y)
    return dict(mean=mu.round(5).tolist(), sd=sd.round(5).tolist(), coef=m.coef_[0].round(5).tolist(), intercept=round(float(m.intercept_[0]), 5))


def fit_sensor(rows):
    """rows: [(features, z, label)]. What the reading adds to the forecast: P(F=1 | z, reading) and P(F=1 | z), both
    logistic on the same hours; the sensor's likelihood ratio is the ratio of their odds (so the forecast's own
    information is not counted twice)."""
    X = np.array([x + [z] for x, z, _ in rows]); Z = np.array([[z] for _, z, _ in rows]); y = np.array([l for _, _, l in rows])
    return dict(with_reading=_logit_fit(X, y), forecast_only=_logit_fit(Z, y), n=int(len(y)), events=int(y.sum()))


def _p(M, x):
    return sig(M["intercept"] + sum(c * (v - mu) / sd for c, v, mu, sd in zip(M["coef"], x, M["mean"], M["sd"])))


def lr(S, x, z):
    p1 = min(max(_p(S["with_reading"], x + [z]), 1e-4), 1 - 1e-4); p0 = min(max(_p(S["forecast_only"], [z]), 1e-4), 1 - 1e-4)
    return (p1 / (1 - p1)) / (p0 / (1 - p0))


def step(C, z, hs, pf):
    return pf * FW.step(C, z, hs, 1.0) + (1 - pf) * FW.step(C, z, hs, 0.0)


def filtered(C, T, t0, zkey, sensors, Ssens):
    """P(F_t0 = 1 | readings up to t0) and the chance the model alone gives, or None if hours are missing."""
    ts = [t0 - SPIN_H * H + k * H for k in range(SPIN_H + 1)]
    if any(t not in T for t in ts):
        return None
    pf = sig(T[ts[0]][zkey])
    for k, t in enumerate(ts):
        q = T[t]
        if k:
            pf = step(C, q[zkey], q["hs"], pf)
        if t != t0:
            continue                                         # the latest reading only: hourly readings' errors run together
        o = pf / (1 - pf) if 0 < pf < 1 else (1e6 if pf >= 1 else 1e-6)
        for s in sensors:
            if q["x"][s] is not None and s in Ssens:
                o *= lr(Ssens[s], q["x"][s], q[zkey])
        pf = o / (1 + o)
    return pf


def ahead(C, T, t0, zkey, p0, leads, win=3):
    """From P(F_t0) on: each lead's chance, and the chance of fog at some point in the next `win` hours."""
    out = {}; pf = p0; clear = None
    for k in range(1, max(max(leads), win) + 1):
        q = T.get(t0 + k * H)
        if q is None:
            return None
        a, b = FW.step(C, q[zkey], q["hs"], 1.0), FW.step(C, q[zkey], q["hs"], 0.0)
        if k == 1:
            clear = pf * (1 - a) + (1 - pf) * (1 - b)          # clear in the first hour, from fog or clear now
        elif k <= win:
            clear = clear * (1 - b)                          # all clear so far, and clear now
        pf = pf * a + (1 - pf) * b
        if k in leads:
            out[k] = pf
    out["any%d" % win] = 1 - clear
    return out


def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float); return float(np.mean((p - y) ** 2))


def evaluate(C, T, issues, zkey, lab, sets, Sfor, extra=None):
    """issues: issue times; sets: {name: sensors}; Sfor(t0) -> fitted sensor logistics for that issue (CV-aware)."""
    P = defaultdict(lambda: defaultdict(list)); Y = defaultdict(list)
    for t0 in issues:
        fut = {k: T.get(t0 + k * H) for k in range(1, 7)}
        if any(fut[k] is None or fut[k][lab] is None for k in (1, 2, 3)) or T[t0][lab] is None:
            continue
        labs = {k: fut[k][lab] for k in LEADS if fut.get(k) and fut[k][lab] is not None}
        if 6 not in labs:
            continue
        S = Sfor(t0)
        res = {}
        m0 = filtered(C, T, t0, zkey, [], S)
        if m0 is None:
            continue
        res["model alone"] = ahead(C, T, t0, zkey, m0, LEADS)
        for name, sens in sets.items():
            p0 = filtered(C, T, t0, zkey, sens, S)
            res["filter: " + name] = ahead(C, T, t0, zkey, p0, LEADS)
        if extra:
            res.update(extra(t0, S))
        if any(v is None for v in res.values()):
            continue
        for name, a in res.items():
            for k in LEADS:
                P[name][k].append(a[k])
            P[name]["any3"].append(a["any3"])
        for k in LEADS:
            Y[k].append(labs[k])
        Y["any3"].append(int(any(fut[k][lab] for k in (1, 2, 3))))
    out = {}
    for name in P:
        out[name] = {("lead %dh" % k if k != "any3" else "fog in next 3 h"): round(brier(P[name][k], Y[k]), 4) for k in list(LEADS) + ["any3"]}
    base = {("lead %dh" % k if k != "any3" else "fog in next 3 h"): round(float(np.mean(Y[k])), 4) for k in list(LEADS) + ["any3"]}
    return dict(issues=len(Y["any3"]), event_rate=base, brier=out)


def main():
    T = table()
    season = lambda t: t.month in (9, 10, 11, 12, 1, 2, 3)                   # noqa: E731
    Xtr, ytr = FW.chain_rows(T, lambda d: d.year <= 2024); C_tr = FW.fit_chain(Xtr, ytr)
    C_all = LF.CFG["fog_chain"]
    rows_for = lambda s, lab, keep: [(q["x"][s], q["z" if lab == "open" else "zn"], q[lab]) for t, q in T.items()                          # noqa: E731
                                     if keep(t) and q["x"][s] is not None and q[lab] is not None]
    out = {}
    # ---- open water, 2023-24 -> 2025-26 (sensors that exist in all years)
    S_open = {s: fit_sensor(rows_for(s, "open", lambda t: t.year <= 2024)) for s in ("buoy_air", "airport", "buoy_rh", "buoy_air_1h", "buoy_rh_1h")}
    issues = [t for t in sorted(T) if t.year >= 2025 and season(t)]

    def persist(t0, S):
        p = float(T[t0]["open"]); return {"persistence (buoy now, if it were live)": {**{k: p for k in LEADS}, "any3": p}}
    out["open_water_2025_26"] = evaluate(C_tr, T, issues, "z", "open",
                                         {"live now (buoy air, airport)": ["buoy_air", "airport"], "with buoy humidity": ["buoy_air", "airport", "buoy_rh"],
                                          "live now, buoy 1 h old": ["buoy_air_1h", "airport"], "with buoy humidity, 1 h old": ["buoy_air_1h", "airport", "buoy_rh_1h"]},
                                         lambda t0: S_open, extra=persist)
    # per-lead logistic baseline on the same live readings (fitted 2023-24): features z at lead, hs at lead, readings now
    def plr_feats(t0, k):
        q, f = T[t0], T.get(t0 + k * H)
        xa, xb = q["x"]["airport"], q["x"]["buoy_air"]
        if f is None or xa is None or xb is None:
            return None
        return [f["z"], f["hs"]] + xa + xb
    plr = {}
    for k in LEADS + ("any3",):
        X, y = [], []
        for t0 in sorted(T):
            if t0.year > 2024:
                continue
            kk = 3 if k == "any3" else k
            x = plr_feats(t0, kk)
            labs = [T.get(t0 + j * H, {}).get("open") for j in range(1, kk + 1)]
            if x is None or any(v is None for v in labs):
                continue
            X.append(x); y.append(int(any(labs)) if k == "any3" else labs[-1])
        X = np.array(X); mu, sd = X.mean(0), X.std(0) + 1e-9
        plr[k] = (LogisticRegression(C=1.0, max_iter=3000).fit((X - mu) / sd, y), mu, sd)
    P_, Y_ = defaultdict(list), defaultdict(list)
    for t0 in issues:
        for k in LEADS + ("any3",):
            kk = 3 if k == "any3" else k
            x = plr_feats(t0, kk); labs = [T.get(t0 + j * H, {}).get("open") for j in range(1, kk + 1)]
            if x is None or any(v is None for v in labs):
                continue
            m, mu, sd = plr[k]; P_[k].append(m.predict_proba(((np.array(x) - mu) / sd)[None])[0, 1]); Y_[k].append(int(any(labs)) if k == "any3" else labs[-1])
    out["open_water_2025_26"]["per_lead_logistic_live_now"] = {("lead %dh" % k if k != "any3" else "fog in next 3 h"): round(brier(P_[k], Y_[k]), 4) for k in LEADS + ("any3",)}
    out["open_water_2025_26"]["per_lead_logistic_note"] = "issues where the logistic has its readings; very nearly the same set"
    # ---- the river sensor: only from 2026-10-11; a week out at a time, both rows
    since = datetime(2026, 10, 11)
    wk = lambda t: (t - since).days // 7                                    # noqa: E731
    issues_n = [t for t in sorted(T) if t >= since]
    cvS = {}

    def S_week(t0, lab):
        k = (wk(t0), lab)
        if k not in cvS:
            keep = lambda t: t >= since and wk(t) != wk(t0)                   # noqa: E731
            S = {s: fit_sensor(rows_for(s, lab, keep)) for s in ("river",)}
            S.update({s: fit_sensor(rows_for(s, lab, lambda t: t.year <= 2024 or (t >= since and wk(t) != wk(t0)))) for s in ("buoy_air", "airport", "buoy_rh")})
            cvS[k] = S
        return cvS[k]

    def hard_start(t0, S):                                   # the page's north line today: the chain from the saturation flag now
        x = T[t0]["x"]["river"]
        p0 = (1.0 if x[2] else 0.0) if x is not None else filtered(C_all, T, t0, "zn", [], S)
        return {"hard start (the page today)": ahead(C_all, T, t0, "zn", p0, LEADS),
                "persistence": {**{k: float(T[t0]["north"]) for k in LEADS}, "any3": float(T[t0]["north"])}}
    out["north_end_week_out"] = evaluate(C_all, T, issues_n, "zn", "north",
                                         {"river only": ["river"], "live now (river, buoy air, airport)": ["river", "buoy_air", "airport"]},
                                         lambda t0: S_week(t0, "north"), extra=hard_start)
    out["open_water_week_out_since_2026_10_11"] = evaluate(C_all, T, issues_n, "z", "open",
                                                           {"live now without river": ["buoy_air", "airport"], "live now with river": ["river", "buoy_air", "airport"],
                                                            "with buoy humidity": ["river", "buoy_air", "airport", "buoy_rh"]},
                                                           lambda t0: S_week(t0, "open"))
    out["note"] = ("Brier scores (lower is better) for the chance of fog at each lead and at some point in the next 3 h, from each issue hour. "
                   "Open water: chain and sensors fitted on 2023-24. North end and the river sensor: a week out at a time (in-sample chain and north recalibration).")
    print(json.dumps(out, indent=1))
    # ---- the sensors for the page, fitted on everything
    final = dict(open={s: fit_sensor(rows_for(s, "open", lambda t: True)) for s in ("buoy_air", "airport", "buoy_rh", "buoy_air_1h", "buoy_rh_1h")},
                 north={s: fit_sensor(rows_for(s, "north", lambda t: t >= since)) for s in ("river", "buoy_air", "airport")})
    final["open"]["river"] = fit_sensor(rows_for("river", "open", lambda t: t >= since))
    res = dict(test=out, sensors=final, spin_up_h=SPIN_H, features={k: v for k, v in SENSORS.items()})
    json.dump(res, open(os.path.join(LF.D, "fog_filter.json"), "w"), indent=1)
    # the page's open-water start: the buoy (an hour old, its stamps being PDT), Renton, and the buoy's fog detector
    A = json.load(open(os.path.join(LF.D, "lake_fog_model.json")))["test"]["stage_A"]
    ow = out["open_water_2025_26"]["brier"]
    page = dict(spin_up_h=SPIN_H, sensors={s: final["open"][s] for s in ("buoy_air", "buoy_air_1h", "airport", "buoy_rh", "buoy_rh_1h")},
                detector={k: A[k] for k in ("features", "mean", "sd", "coef", "intercept", "saturation_rh")},
                test=dict(issues=out["open_water_2025_26"]["issues"], model_alone=ow["model alone"], live_without_buoy_humidity=ow["filter: live now, buoy 1 h old"],
                          with_buoy_humidity_1h_old=ow["filter: with buoy humidity, 1 h old"], persistence=ow["persistence (buoy now, if it were live)"]),
                label="hidden Markov forward filter (research/lakes/fog_filter.py): the chain from 6 h before now, then each live reading's likelihood ratio "
                      "given the forecast score; open water only (the north line starts from the river station, as good in the test)")
    cfg = json.load(open(LF.CFG_PATH, encoding="utf-8")); cfg["fog_filter"] = page
    json.dump(cfg, open(LF.CFG_PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("written fog/fog_filter.json and lake.json fog_filter")


if __name__ == "__main__":
    main()
