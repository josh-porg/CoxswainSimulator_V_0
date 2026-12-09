"""Longer context for the north-end nowcast: does more than the last 3 hours help, and does a light learned model on a
12-hour sequence beat the logistic? Same checks and labels as north_nowcast.py (issued 4-9 h, fog in the next 3 h).

    .venv/Scripts/python.exe research/lakes/sammamish/north_context.py data/local/sammamish/lake.json

Features from GW8062, all relative or physical (no raw biased levels except the gap and humidity themselves):
  d_gap1, d_gap3, d_gap6, d_gap12   the gap's change over the last 1/3/6/12 h (river air's fall)
  gap_max12                         the largest gap in the last 12 h (how cold the night got against the lake)
  hrs_sat12                         hours saturated (>= 98%) in the last 12 h
  wind_mean6                        mean wind over the last 6 h (mixing stops the cold pool)
Models, week-out CV: logistic on logit(page) + chosen features; and a gradient-boosted tree (sklearn
HistGradientBoosting, shallow, strong regularisation) on logit(page) + the raw 12-h sequence of gap, humidity, wind
(36 numbers). Writes fog/north_context.json.
"""
import json, math, os, sys
from datetime import datetime, timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, CODE)
import north_nowcast as NN                               # noqa: E402  (reads lake.json from sys.argv[1])
FW, NE, LF = NN.FW, NN.NE, NN.LF
H = timedelta(hours=1)


def context(N, t):
    seq = [N.get(t - k * H) for k in range(12, -1, -1)]          # t-12 .. t
    if any(s is None for s in seq[-7:]) or seq[0] is None:
        return None
    g = [s["gap"] if s else np.nan for s in seq]; rh = [s["rh"] if s else np.nan for s in seq]; w = [s["mph"] if s else np.nan for s in seq]
    f = dict(d_gap1=g[-1] - g[-2], d_gap3=g[-1] - g[-4], d_gap6=g[-1] - g[-7], d_gap12=g[-1] - g[0], gap_max12=float(np.nanmax(g)),
             hrs_sat12=float(np.nansum([x >= 98 for x in rh])), wind_mean6=float(np.nanmean(w[-7:])))
    f["seq"] = [x - g[-1] for x in g[:-1]] + [x - rh[-1] for x in rh[:-1]] + w     # the window relative to now, plus wind
    return f


def main():
    C = json.load(open(os.path.join(LF.D, "fog_window.json")))["chain"]
    M = json.load(open(os.path.join(LF.D, "lake_fog_model_24h.json")))
    T = FW.hours_table(M)
    nf = LF.CFG["north_fog"]
    for q in T.values():
        q["zn"] = nf["a"] + nf["b"] * q["z"]
    N = NE.north_hourly(); P = NN.pa_series()
    rows = []
    for r in NN.rows_table(C, T, N, P):
        f = context(N, datetime.fromisoformat(r["t"]))
        if f:
            r.update(f); rows.append(r)
    y = np.array([r["y_any"] for r in rows]); lp = np.array([NN.logit(r["p_any"]) for r in rows])
    wk = np.array([(datetime.fromisoformat(r["t"]).date() - datetime(2026, 10, 12).date()).days // 7 for r in rows])
    ch = np.array([r["y_any"] != r["now"] or (r["y3"] is not None and r["y3"] != r["now"]) for r in rows])

    def cv(make, X):
        p = np.zeros(len(y))
        for k in np.unique(wk):
            tr, te = wk != k, wk == k
            p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return dict(all=round(NN.brier(p, y), 4), state_changes=round(NN.brier(p[ch], y[ch]), 4))

    def std(X):
        return (X - X.mean(0)) / (X.std(0) + 1e-9)
    res = dict(checks=len(rows), changes=int(ch.sum()), page=dict(all=round(NN.brier([r["p_any"] for r in rows], y), 4),
                                                                  state_changes=round(NN.brier(np.array([r["p_any"] for r in rows])[ch], y[ch]), 4)), logistic={})
    for cols in (["gap", "d_gap3"], ["gap", "d_gap1"], ["gap", "d_gap6"], ["gap", "d_gap12"], ["gap", "d_gap1", "d_gap3"], ["gap", "d_gap3", "d_gap6"],
                 ["gap", "d_gap3", "gap_max12"], ["gap", "d_gap3", "hrs_sat12"], ["gap", "d_gap3", "wind_mean6"],
                 ["gap", "d_gap1", "d_gap3", "d_gap6", "d_gap12", "gap_max12", "hrs_sat12", "wind_mean6"]):
        X = std(np.column_stack([lp] + [np.array([r[c] for r in rows]) for c in cols]))
        res["logistic"]["+".join(cols)] = cv(lambda: LogisticRegression(C=1.0, max_iter=3000), X)
    Xs = np.column_stack([lp, np.array([r["gap"] for r in rows]), np.array([r["seq"] for r in rows])])
    gb = lambda: HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150, min_samples_leaf=15, l2_regularization=1.0)  # noqa: E731
    res["boosted_trees_12h_sequence"] = cv(gb, Xs)
    Xl = std(Xs)
    res["logistic_12h_sequence_strong_l2"] = cv(lambda: LogisticRegression(C=0.05, max_iter=5000), Xl)
    json.dump(res, open(os.path.join(LF.D, "north_context.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
