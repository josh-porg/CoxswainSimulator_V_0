"""The north end's fog in the next few hours, checked shortly before practice: the page against simple baselines and
against changes measured in the last hours (relative readings, so each sensor's own bias cancels).

    .venv/Scripts/python.exe research/lakes/sammamish/north_nowcast.py data/local/sammamish/lake.json

Use case (user, 2026-12-05): the page is opened from a few minutes to an hour before practice, for the next few hours.
So: issue at each hour 4-9 h on mornings since 2026-10-12, target the north fog label (north_end.fog) in the next
1, 2 and 3 hours and at any point in them (two or more of the three dry). Predictors known at the issue hour:

  page        the page's chain from the label now (hard start) on the recalibrated north score
  persist     the label now; climatology (week out)
  gap, rh     GW8062 now: lake minus river air (C), humidity
  d_gap3      change of the gap over the last 3 h (cooling river air -> gap grows)
  d_rh3       change of GW8062 humidity over the last 3 h
  pa_cool3    PurpleAir north valley sensors (< 100 ft): their own temperature fall over the last 3 h (F)
  pa_dcp3     PurpleAir slope minus valley change over the last 3 h (the inversion strengthening, F)
  pa_drh3     PurpleAir valley humidity rise over the last 3 h

Logistic on logit(page) plus one or two of these, week-out cross-validation. The label is a proxy from the river
station itself, so this scores forecasts of that proxy; the camera (camera_fog.py) is the independent check.
Writes fog/north_nowcast.json and lake.json north_fog.nowcast_shift (run after fog_window.py, which keeps it).
"""
import json, math, os, sys
from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, CODE)
import fog_window as FW                                  # noqa: E402  (reads lake.json from sys.argv[1])
import north_end as NE                                   # noqa: E402
import cold_pool as CPm                                  # noqa: E402
LF = FW.LF
ISSUE = range(4, 10)
LEADS = (1, 2, 3)
H = timedelta(hours=1)


def logit(p):
    p = min(max(p, 0.01), 0.99); return math.log(p / (1 - p))


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def pa_series():
    """PurpleAir hourly means of the north valley sensors and the slope sensors (temperature F, humidity)."""
    low, high = CPm.sensors()
    L = [CPm.hourly(i) for i in low]; Hs = [CPm.hourly(i) for i in high]
    out = {}
    for t in sorted(set().union(*[set(h) for h in L])):
        lo = [h[t] for h in L if t in h]; hi = [h[t][0] for h in Hs if t in h]
        if lo and len(hi) >= 5:
            out[t] = dict(t_low=float(np.mean([v[0] for v in lo])), rh_low=float(np.mean([v[1] for v in lo])), t_high=float(np.median(hi)))
    return out


def page_forecast(C, T, t, s):
    """From state s (P fog at t), the chain's P(fog) at t+1..t+3 and P(fog at some point in t+1..t+3)."""
    pf, clear, out = s, None, []
    for k in LEADS:
        q = T[t + k * H]
        a = FW.step(C, q["zn"], q["hs"], 1.0); b = FW.step(C, q["zn"], q["hs"], 0.0)
        clear = (1 - (pf * a + (1 - pf) * b)) if clear is None else clear * (1 - b)
        pf = pf * a + (1 - pf) * b; out.append(pf)
    return out, 1 - clear


def rows_table(C, T, N, P):
    rows = []
    d = datetime(2026, 10, 12)
    last = max(N)
    while d <= last:
        for h in ISSUE:
            t = d.replace(hour=h)
            if not all(x in T for x in [t] + [t + k * H for k in LEADS]) or t not in N or (t - 3 * H) not in N:
                continue
            n, n3 = N[t], N[t - 3 * H]
            if n["rain"] or T[t]["rain"]:
                continue
            dry = [t + k * H for k in LEADS if (t + k * H) in N and not N[t + k * H]["rain"] and not T[t + k * H]["rain"]]
            if len(dry) < 2:
                continue
            now = int(NE.fog(n))
            per, anyp = page_forecast(C, T, t, float(now))
            r = dict(t=t.isoformat(), now=now, p_any=anyp, gap=n["gap"], rh=n["rh"], d_gap3=n["gap"] - n3["gap"], d_rh3=n["rh"] - n3["rh"],
                     y_any=int(any(NE.fog(N[x]) for x in dry)))
            for k, p in zip(LEADS, per):
                x = t + k * H
                r["p%d" % k] = p
                r["y%d" % k] = None if x not in dry else int(NE.fog(N[x]))
            a, b = P.get(t), P.get(t - 3 * H)
            if a and b:
                r.update(pa_cool3=b["t_low"] - a["t_low"], pa_dcp3=(a["t_high"] - a["t_low"]) - (b["t_high"] - b["t_low"]), pa_drh3=a["rh_low"] - b["rh_low"])
            rows.append(r)
        d += timedelta(days=1)
    return rows


def evaluate(rows, ykey, pkey, sets, score=None):
    """Week-out CV on all rows; scored on all rows, or only on those where score(row) is true (fitted on all)."""
    R = [r for r in rows if r[ykey] is not None and all(r.get(c) is not None for s in sets for c in s)]
    y = np.array([r[ykey] for r in R]); lp = np.array([logit(r[pkey]) for r in R])
    wk = np.array([(datetime.fromisoformat(r["t"]).date() - datetime(2026, 10, 12).date()).days // 7 for r in R])
    m = np.array([bool(score(r)) if score else True for r in R])
    clim = np.array([y[wk != k].mean() for k in wk])
    res = dict(n=int(m.sum()), mornings=len({r["t"][:10] for r, k in zip(R, m) if k}), observed=round(float(y[m].mean()), 3),
               page=round(brier(np.array([r[pkey] for r in R])[m], y[m]), 4), persistence=round(brier(np.array([r["now"] for r in R])[m], y[m]), 4),
               climatology_cv=round(brier(clim[m], y[m]), 4), cv={})
    for cols in sets:
        X = np.column_stack([lp] + [np.array([r[c] for r in R]) for c in cols])
        mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd
        p = np.zeros(len(y))
        for k in np.unique(wk):
            tr, te = wk != k, wk == k
            if len(set(y[tr])) < 2:
                p[te] = y[tr].mean(); continue
            p[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        full = LogisticRegression(C=1.0, max_iter=3000).fit(X, y)
        res["cv"]["+".join(["page"] + cols) if cols else "page_recalibrated"] = dict(
            brier=round(brier(p[m], y[m]), 4), features=["logit_page"] + cols, mean=mu.round(4).tolist(), sd=sd.round(4).tolist(),
            coef=full.coef_[0].round(4).tolist(), intercept=round(float(full.intercept_[0]), 4))
    return res


SETS = ([], ["gap"], ["d_gap3"], ["d_rh3"], ["gap", "d_gap3"], ["pa_cool3"], ["pa_dcp3"], ["pa_drh3"], ["gap", "d_gap3", "pa_cool3"])


# The page's form (2026-12-05): the chain from the label now, with the north score for the next SHIFT_H hours shifted by
# what the river station did in the last 3 h: zn' = zn + s0 + s1*(gap - 5) + s2*d_gap3. Fitted on the log loss of each
# hour's chance (1-3 h ahead), week-out cross-validated, so it can be compared with the logistic screens above.
SHIFT_H = 3


def shifted(C, T, t, now, th):
    per, anyp = None, None
    s0, s1, s2 = th["v"]
    T2 = {x: (dict(T[x], zn=T[x]["zn"] + s0 + s1 * (th["gap"] - 5.0) + s2 * th["dg"])) for x in [t + k * H for k in LEADS]}
    return page_forecast(C, T2, t, now)


def fit_shift(C, T, rows, train):
    from scipy.optimize import minimize
    R = [r for r in rows if train(r)]
    def loss(v):
        L = 0.0
        for r in R:
            t = datetime.fromisoformat(r["t"])
            per, _ = shifted(C, T, t, float(r["now"]), dict(v=v, gap=r["gap"], dg=r["d_gap3"]))
            for k, p in zip(LEADS, per):
                y = r["y%d" % k]
                if y is not None:
                    p = min(max(p, 1e-4), 1 - 1e-4); L -= y * math.log(p) + (1 - y) * math.log(1 - p)
        return L / len(R) + 0.01 * float(np.dot(v, v))
    return minimize(loss, np.zeros(3), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=2000)).x


def test_shift(C, T, rows):
    wk = lambda r: (datetime.fromisoformat(r["t"]).date() - datetime(2026, 10, 12).date()).days // 7      # noqa: E731
    for r in rows:
        r.pop("sh_any", None)
    for k in sorted({wk(r) for r in rows}):
        v = fit_shift(C, T, rows, lambda r: wk(r) != k)
        for r in rows:
            if wk(r) == k:
                per, a = shifted(C, T, datetime.fromisoformat(r["t"]), float(r["now"]), dict(v=v, gap=r["gap"], dg=r["d_gap3"]))
                r["sh_any"] = a; r.update({"sh%d" % j: p for j, p in zip(LEADS, per)})
    v = fit_shift(C, T, rows, lambda r: True)
    changes = lambda r: r["y_any"] != r["now"] or (r["y3"] is not None and r["y3"] != r["now"])          # noqa: E731
    res = dict(s0=round(float(v[0]), 4), s1=round(float(v[1]), 4), s2=round(float(v[2]), 4), hours=SHIFT_H)
    for name, yk, pk, sk in [("any_next_3h", "y_any", "p_any", "sh_any")] + [("hour_%d" % j, "y%d" % j, "p%d" % j, "sh%d" % j) for j in LEADS]:
        for tag, f in (("", lambda r: True), ("_where_state_changes", changes)):
            R = [r for r in rows if r[yk] is not None and f(r)]
            y = [r[yk] for r in R]
            res[name + tag] = dict(n=len(R), page=round(brier([r[pk] for r in R], y), 4), shifted_cv=round(brier([r[sk] for r in R], y), 4),
                                   persistence=round(brier([r["now"] for r in R], y), 4))
    return res


def main():
    C = json.load(open(os.path.join(LF.D, "fog_window.json")))["chain"]
    M = json.load(open(os.path.join(LF.D, "lake_fog_model_24h.json")))
    T = FW.hours_table(M)
    nf = LF.CFG["north_fog"]
    for q in T.values():
        q["zn"] = nf["a"] + nf["b"] * q["z"]
    N = NE.north_hourly(); P = pa_series()
    rows = rows_table(C, T, N, P)
    out = dict(issue_hours=[ISSUE.start, ISSUE.stop - 1], tests={})
    for name, yk, pk in [("any_next_3h", "y_any", "p_any")] + [("hour_%d" % k, "y%d" % k, "p%d" % k) for k in LEADS]:
        out["tests"][name] = evaluate(rows, yk, pk, SETS)
    # where the label changes: the hours that matter (fog forming or lifting within the next 3 h)
    changes = lambda r: r["y_any"] != r["now"] or (r["y3"] is not None and r["y3"] != r["now"])      # noqa: E731
    out["changes"] = dict(n=sum(map(changes, rows)), share=round(sum(map(changes, rows)) / len(rows), 3))
    out["tests"]["any_next_3h_scored_where_state_changes"] = evaluate(rows, "y_any", "p_any", SETS, score=changes)
    out["tests"]["hour_3_scored_where_state_changes"] = evaluate(rows, "y3", "p3", SETS, score=changes)
    out["page_shift"] = test_shift(C, T, rows)
    print("page shift:", json.dumps(out["page_shift"]))
    ps = out["page_shift"]
    out["rows"] = rows
    cfg = json.load(open(LF.CFG_PATH, encoding="utf-8"))
    cfg["north_fog"]["nowcast_shift"] = dict(s0=ps["s0"], s1=ps["s1"], s2=ps["s2"], hours=SHIFT_H, taper_to_h=6, issue_hours=[ISSUE.start, ISSUE.stop - 1],
                                             fitted_on=dict(a=nf["a"], b=nf["b"]), test={k: v for k, v in ps.items() if isinstance(v, dict)},
                                             note="the next 3 h of the north score: zn + s0 + s1 (gap - 5) + s2 d_gap3 (d_gap3 = the river air's fall over the last 3 h, C); "
                                                  "the page tapers it to nothing by 6 h ahead (display only, not tested); refit after any fog_window.py run")
    json.dump(cfg, open(LF.CFG_PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(out, open(os.path.join(LF.D, "north_nowcast.json"), "w"), indent=1, default=float)
    for name, v in out["tests"].items():
        print("%-32s n=%3d mornings=%2d obs=%.2f page=%.3f persist=%.3f clim=%.3f | %s" % (
            name, v["n"], v["mornings"], v["observed"], v["page"], v["persistence"], v["climatology_cv"],
            "  ".join("%s %.3f" % (k, c["brier"]) for k, c in v["cv"].items())))
    print("issue hours where the state changes within 3 h:", out["changes"])


if __name__ == "__main__":
    main()
