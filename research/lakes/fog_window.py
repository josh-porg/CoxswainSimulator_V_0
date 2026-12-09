"""Fog over a practice, not just per hour: an hour-to-hour chain, and the north end where crews launch.

    .venv/Scripts/python.exe research/lakes/fog_window.py data/local/sammamish/lake.json

Why (2 December 2026): the north end fogged from before 5:00 until about 8:20 (the crews; the Marymoor RC field
camera), while the page gave 20% at most and "lifting by 6". Two faults:
1. The page's per-hour chances say nothing about a practice as a whole. Fog comes and goes in spells: an hour
   of fog makes the next hour likely foggy too, and before sunrise fog seldom lifts. The chance of fog at some
   point in 5:00-7:30 is neither the largest hourly chance nor the hours treated as independent.
2. The lake fog model is labelled by the buoy in the open water of the south half. The north end, where the
   Sammamish River valley drains cold air onto the lake, saturates far more often: GW8062 (Redmond, by the river)
   was saturated on 35 of 52 dry mornings from 11 October to 3 December 2026, the buoy foggy on 21.

What this fits:
* Chain: P(fog this hour | fog last hour, the model's score this hour, hours from sunrise), a logistic on the
  buoy detector's mornings (fog = detector >= 50%), hours 3-10. Fitted on 2023-24, tested on 2025-26 for two
  practice windows (5-8 h and 8:30-10:30, i.e. hours 5-7 and 8-10) against "fog at some point" and "fog in the last
  hour", beside the two naive answers (the largest hourly chance; the hours as independent). Refitted on all years.
* North end (interim, until the field camera's record is long enough to label fog itself): the page model's score
  recalibrated to the north end's fog label (north_end.fog: GW8062 saturated, calm and dry, and its air at least
  MIN_GAP_C colder than the lake; since 2026-12-05, after saturation alone called fog on the clear 4 December),
  tested by leaving out one week at a time. Physics, not fog seen on a camera.
Writes fog/fog_window.json and lake.json "fog_chain" and "north_fog".
"""
import json, math, os, sys
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "sammamish"))
import lake_fog as LF                                    # noqa: E402  (reads lake.json from sys.argv[1])
import north_end as NE                                   # noqa: E402
LD = LF.LD
CHAIN = ["z", "prev", "prev_x_sun", "clear_x_sun"]
WINDOWS = {"5:00-7:30": (5, 6, 7), "8:30-10:30": (8, 9, 10), "16:00-18:00": (16, 17), "21:00-23:00": (21, 22)}


def sig(z):
    return 1.0 / (1.0 + math.exp(-z))


def lin(M, x):
    return M["intercept"] + sum(c * (v - mu) / sd for c, v, mu, sd in zip(M["coef"], x, M["mean"], M["sd"]))


def hours_table(M):
    """Every hour: the model's score z, hours from sunrise round the clock, the buoy detector's chance (rain -> 0)."""
    A = json.load(open(os.path.join(LF.D, "lake_fog_model.json")))["test"]["stage_A"]
    T = {}
    for r in LD.table(LF.CFG_PATH):
        if not np.isfinite(r["tw"]) or not np.isfinite(r["tw_eve"]) or r["f"]["visibility"] is None:
            continue
        if M["features"] != LF.NAMES24 and not (3 <= r["t"].hour <= 10):
            continue
        x = LF.model_x(M, r, LF.sunrise(r["t"]))
        det = None
        if r["b"]:
            b = r["b"]; y = [max(A["saturation_rh"].get(str(r["t"].year), 98.0) - b["rh"], 0.0), b["wind"], r["tw"] - b["tair"]]
            det = sig(lin(A, y))
            if any(v.get("rain") for v in r["a"].values()) and not any(v["fog"] for v in r["a"].values()):
                det = 0.0
        T[r["t"]] = dict(z=float(np.clip(lin(M, x), -8, 8)), hs=LF.to_sunrise(r), det=det, t=r["t"], rain=any(v.get("rain") for v in r["a"].values()))
    return T


def chain_rows(T, keep):
    X, y = [], []
    for t, b in T.items():
        a = T.get(t - timedelta(hours=1))
        if not keep(t.date()) or not a or a["det"] is None or b["det"] is None:
            continue
        f0 = 1.0 if a["det"] >= 0.5 else 0.0
        X.append([b["z"], f0, f0 * b["hs"], (1 - f0) * b["hs"]]); y.append(1 if b["det"] >= 0.5 else 0)
    return np.array(X), np.array(y)


def fit_chain(X, y):
    m = LogisticRegression(C=1.0, max_iter=3000).fit(X, y)
    return dict(features=CHAIN, coef=m.coef_[0].round(4).tolist(), intercept=round(float(m.intercept_[0]), 4))


def step(C, z, hs, prev):
    return sig(C["intercept"] + C["coef"][0] * z + C["coef"][1] * prev + C["coef"][2] * prev * hs + C["coef"][3] * (1 - prev) * hs)


SPIN_UP_H = 4          # the page starts the chain this many hours before a window (from the hourly chance), or at now


def window_probs(C, T, d, hours, zkey="z"):
    """Exact two-state forward pass from SPIN_UP_H hours before the window: P(fog at some point in it), P(fog in its last hour)."""
    t0 = datetime(d.year, d.month, d.day) + timedelta(hours=hours[0] - SPIN_UP_H); t1 = datetime(d.year, d.month, d.day, hours[-1])
    seq = []
    t = t0
    while t <= t1:
        if t not in T:
            return None
        seq.append((t, T[t])); t += timedelta(hours=1)
    pf = sig(seq[0][1][zkey]); clear_run = None
    for t, q in seq[1:]:
        a = step(C, q[zkey], q["hs"], 1.0); b = step(C, q[zkey], q["hs"], 0.0)
        if t.hour == hours[0]:
            pf = pf * a + (1 - pf) * b; clear_run = 1 - pf
        elif t.hour > hours[0]:
            pf = pf * a + (1 - pf) * b; clear_run = clear_run * (1 - b)
        else:
            pf = pf * a + (1 - pf) * b
    return 1 - clear_run, pf


def brier(p, y):
    p, y = np.array(p), np.array(y); return float(np.mean((p - y) ** 2))


def reliability(p, y, edges=(0, 0.1, 0.25, 0.5, 0.75, 1.01)):
    p, y = np.array(p), np.array(y); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b)
        if m.sum():
            out.append(dict(range="%d-%d%%" % (100 * a, min(100, 100 * b)), n=int(m.sum()), forecast=round(float(p[m].mean()), 3), observed=round(float(y[m].mean()), 3)))
    return out


def test_windows(C, T, keep, label_fn, zkey="z"):
    res = {}
    days = sorted({t.date() for t in T})
    for name, hrs in WINDOWS.items():
        P = dict(chain_any=[], chain_end=[], max=[], indep=[]); Y = dict(any=[], end=[])
        for d in days:
            ts = [datetime(d.year, d.month, d.day, h) for h in hrs]
            if not keep(d) or any(t not in T or label_fn(T[t]) is None for t in ts):
                continue
            w = window_probs(C, T, d, hrs, zkey)
            if w is None:
                continue
            ps = [sig(T[t][zkey]) for t in ts]
            P["chain_any"].append(w[0]); P["chain_end"].append(w[1]); P["max"].append(max(ps)); P["indep"].append(1 - np.prod([1 - p for p in ps]))
            labs = [label_fn(T[t]) for t in ts]
            Y["any"].append(int(any(labs))); Y["end"].append(int(labs[-1]))
        if not Y["any"]:
            continue
        clim = np.mean(Y["any"])
        res[name] = dict(mornings=len(Y["any"]), foggy=int(sum(Y["any"])),
                         brier_any=dict(chain=round(brier(P["chain_any"], Y["any"]), 4), largest_hour=round(brier(P["max"], Y["any"]), 4),
                                        independent_hours=round(brier(P["indep"], Y["any"]), 4), climatology=round(brier([clim] * len(Y["any"]), Y["any"]), 4)),
                         brier_last_hour=dict(chain=round(brier(P["chain_end"], Y["end"]), 4)),
                         reliability_any=reliability(P["chain_any"], Y["any"]))
    return res


# The evening's river air against the lake tells the next morning (2026-12-05). sammamish/cold_pool.py screened the
# evening candidates for the north end's 5:00-7:30 chance: the PurpleAir slope-minus-valley cold pool did not help
# (1 F resolution, sensors by houses); GW8062's gap (lake minus river air) at the issue hour did, at every evening hour.
# Used as the north score for the next morning's hours: zn' = k0 + k1 zn + k2 gap, issued GAP_ISSUE hours, targets 4-10 h.
# From 19:00: at 18:00 the gap made the hourly score worse (cross-validated 0.174 against 0.165), the air still mixing.
GAP_ISSUE = (19, 20, 21, 22, 23, 0, 1, 2, 3)
GAP_TARGET = range(4, 11)


def morning_of(t):
    return (t + timedelta(days=1)).date() if t.hour >= 12 else t.date()


def evening_gap(C, T, N):
    rows = []
    for ti, n in N.items():
        if ti.hour not in GAP_ISSUE or n.get("gap") is None or not np.isfinite(n["gap"]):
            continue
        d = morning_of(ti)
        for h in GAP_TARGET:
            t = datetime(d.year, d.month, d.day, h)
            if t in T and t in N and not N[t]["rain"] and not T[t]["rain"]:
                rows.append((ti, t, T[t]["zn"], n["gap"], int(NE.fog(N[t]))))
    zn = np.array([r[2] for r in rows]); g = np.array([r[3] for r in rows]); y = np.array([r[4] for r in rows])
    wk = np.array([(r[1].date() - datetime(2026, 10, 11).date()).days // 7 for r in rows])
    X = np.column_stack([zn, g])
    p0, p1, MW = np.zeros(len(y)), np.zeros(len(y)), {}
    for k in np.unique(wk):
        tr, te = wk != k, wk == k
        MW[k] = LogisticRegression(C=10.0, max_iter=3000).fit(X[tr], y[tr])
        p1[te] = MW[k].predict_proba(X[te])[:, 1]
        p0[te] = sig_v(zn[te])
    m = LogisticRegression(C=10.0, max_iter=3000).fit(X, y)
    k0, k1, k2 = float(m.intercept_[0]), float(m.coef_[0][0]), float(m.coef_[0][1])
    by = {}
    for eh in GAP_ISSUE:
        s = np.array([r[0].hour == eh for r in rows])
        by[str(eh)] = dict(hours=int(s.sum()), north_score=round(brier(p0[s], y[s]), 4), with_gap_cv=round(brier(p1[s], y[s]), 4))
    # windows: the 5:00-7:30 chance issued at 21:00 the evening before, with and without the gap (chain from 1:00 as the page)
    P0, P1, Y = [], [], []
    for d in sorted({r[1].date() for r in rows}):
        ti = datetime(d.year, d.month, d.day, 21) - timedelta(days=1); ts = [datetime(d.year, d.month, d.day, h) for h in (5, 6, 7)]
        if ti not in N or any(T.get(t, {}).get("north") is None for t in ts):
            continue
        w0 = window_probs(C, T, d, (5, 6, 7), "zn")
        mk = MW.get((d - datetime(2026, 10, 11).date()).days // 7)
        if mk is None:
            continue
        a0, a1, a2 = float(mk.intercept_[0]), float(mk.coef_[0][0]), float(mk.coef_[0][1])
        T2 = {t: (dict(q, zn=a0 + a1 * q["zn"] + a2 * N[ti]["gap"]) if (t.date() == d and t.hour in GAP_TARGET) else q) for t, q in T.items()
              if d - timedelta(days=1) <= t.date() <= d}
        w1 = window_probs(C, T2, d, (5, 6, 7), "zn")
        if w0 and w1:
            P0.append(w0[0]); P1.append(w1[0]); Y.append(int(any(T[t]["north"] for t in ts)))
    return dict(issue_hours=list(GAP_ISSUE), target_hours=[GAP_TARGET.start, GAP_TARGET.stop - 1], k0=round(k0, 4), k1=round(k1, 4), k2=round(k2, 4),
                hours=int(len(y)), brier_hours=dict(north_score=round(brier(p0, y), 4), with_gap_cv=round(brier(p1, y), 4)), by_issue_hour=by,
                window_5_730_issued_21h_cv=dict(mornings=len(Y), foggy=int(sum(Y)), north_score=round(brier(P0, Y), 4), with_gap=round(brier(P1, Y), 4)),
                note="zn' = k0 + k1*zn + k2*gap, gap = lake minus GW8062 air (C) at the issue hour; for the next morning's 4-10 h only; provisional (about 50 mornings)")


def sig_v(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z)))


def main():
    M = json.load(open(os.path.join(LF.D, "lake_fog_model_24h.json")))
    T = hours_table(M)
    season = lambda d: d.month in (9, 10, 11, 12, 1, 2, 3)                      # noqa: E731
    Xtr, ytr = chain_rows(T, lambda d: d.year <= 2024)
    C_tr = fit_chain(Xtr, ytr)
    print("chain fitted on 2023-24 (%d hour pairs, every hour):" % len(ytr), C_tr)
    det_label = lambda H: None if H["det"] is None else int(H["det"] >= 0.5)    # noqa: E731
    test = test_windows(C_tr, T, lambda d: d.year >= 2025 and season(d), det_label)
    print(json.dumps(test, indent=1))
    Xall, yall = chain_rows(T, lambda d: True)
    C = fit_chain(Xall, yall)
    C["test_2025_26_fog_season"] = test
    C["spin_up_h"] = SPIN_UP_H
    C["label"] = ("the buoy detector's fog (>= 50%) hour to hour, every hour of the day; hs = hours from sunrise round the clock "
                  "(since sunrise up to 4 while the sun is up, minus the hours to the next sunrise down to -5 while dark); fitted on all years after the 2023-24/2025-26 test")
    print("chain, all years:", {k: C[k] for k in ("coef", "intercept")})
    # ---- north end: recalibrate the page's score to the north fog label (saturated and colder than the lake; dry hours), every hour
    N = NE.north_hourly()
    rows = []
    for t, q in T.items():
        n = N.get(t)
        if n is None or n["rain"] or q["rain"]:
            continue
        rows.append((t.date(), q, int(NE.fog(n))))
    z = np.array([q["z"] for _, q, _ in rows]); y = np.array([l for _, _, l in rows]); hr = np.array([q["t"].hour for _, q, _ in rows])
    wk = np.array([(d - datetime(2026, 10, 11).date()).days // 7 for d, _, _ in rows])
    p_cv = np.zeros(len(y))
    for k in np.unique(wk):
        tr, te = wk != k, wk == k
        m = LogisticRegression(C=10.0, max_iter=3000).fit(z[tr][:, None], y[tr]); p_cv[te] = m.predict_proba(z[te][:, None])[:, 1]
    p_page = 1 / (1 + np.exp(-z))
    clim_cv = np.array([y[wk != k].mean() for k in wk])
    mo = (hr >= 4) & (hr <= 10)
    north_test = dict(hours=int(len(y)), saturated=int(y.sum()), days=len({d for d, _, _ in rows}),
                      brier=dict(recalibrated_cv=round(brier(p_cv, y), 4), page_as_is=round(brier(p_page, y), 4), climatology_cv=round(brier(clim_cv, y), 4)),
                      brier_practice_hours_4_10=dict(hours=int(mo.sum()), recalibrated_cv=round(brier(p_cv[mo], y[mo]), 4), page_as_is=round(brier(p_page[mo], y[mo]), 4),
                                                     climatology_cv=round(brier(clim_cv[mo], y[mo]), 4)),
                      reliability_cv=reliability(p_cv, y), page_mean=round(float(p_page.mean()), 3), observed_mean=round(float(y.mean()), 3),
                      mornings=len({d for (d, _, _), m_ in zip(rows, mo) if m_}), observed_mean_4_10=round(float(y[mo].mean()), 3), page_mean_4_10=round(float(p_page[mo].mean()), 3))
    mN = LogisticRegression(C=10.0, max_iter=3000).fit(z[:, None], y)
    north = dict(station="GW8062", a=round(float(mN.intercept_[0]), 4), b=round(float(mN.coef_[0][0]), 4), test=north_test,
                 since="2026-10-11", until=max(d for d, _, _ in rows).isoformat(),
                 min_gap_c=NE.MIN_GAP_C,
                 label="fog at the north end (north_end.fog): GW8062 (Redmond by the river) saturated (humidity >= 98%%, wind <= 2 mph, no rain) and its air "
                       "at least %.0f C colder than the lake (steam fog, Saunders); every hour; interim, to be relabelled with the Marymoor RC field camera's fog "
                       "once its record is long enough" % NE.MIN_GAP_C)
    print("north end:", json.dumps(north, indent=1))
    for t, q in T.items():
        q["zn"] = north["a"] + north["b"] * q["z"]
        n = N.get(t); q["north"] = None if (n is None or n["rain"] or q["rain"]) else int(NE.fog(n))
    north["window_test_in_sample"] = test_windows(C, T, lambda d: d >= datetime(2026, 10, 11).date(), lambda H: H["north"], zkey="zn")
    print("north windows (in sample for the recalibration, out of sample for the chain):", json.dumps(north["window_test_in_sample"], indent=1))
    north["evening_gap"] = evening_gap(C, T, N)
    print("north evening gap:", json.dumps({k: v for k, v in north["evening_gap"].items() if k != "by_issue_hour"}, indent=1))
    out = dict(chain=C, north=north)
    json.dump(out, open(os.path.join(LF.D, "fog_window.json"), "w"), indent=1)
    cfg = json.load(open(LF.CFG_PATH, encoding="utf-8"))
    keep = {k: cfg["lake_fog_model"][k] for k in ("water_station", "water_weekly_clim") if k in cfg["lake_fog_model"]}
    cfg["lake_fog_model"] = dict(M, **keep)                    # the every-hour model (lake_fog.py), for the page's timeline
    if "nowcast_shift" in cfg.get("north_fog", {}):                   # sammamish/north_nowcast.py's; refit it after this
        north["nowcast_shift"] = cfg["north_fog"]["nowcast_shift"]
    cfg["fog_chain"] = C; cfg["north_fog"] = north
    json.dump(cfg, open(LF.CFG_PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("written fog/fog_window.json and lake.json lake_fog_model (every hour), fog_chain, north_fog")


if __name__ == "__main__":
    main()
