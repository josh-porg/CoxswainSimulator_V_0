"""Fog that is already there: does it persist, does it clear, and the forecast scored the way published studies score it.

    .venv/Scripts/python.exe research/lakes/camnet/fog_persist.py [--quick]

Why (user, 2026-12-11): the onset study (fog_network_ml.py) only ever asks hours that start clear. Published fog
forecasts are "state" forecasts (fog at the valid time, whether or not fog is there now), where persistence carries
much of the score; to compare with them, and to say how well fog that has set in is forecast to last or lift, every
season hour is asked here, in fog or not.

Samples: every September-March hour at the 13 airports whose fog state now and in the next 3 hours is known (same
network inputs as net-gbt, inputs.py). Target: fog AT hour t+L (L = 1, 2, 3), the published definition. Split as fog_network_ml.
Inputs, two cases:
  B+now   the place's temperature, dew point, wind + whether it is in fog now (the lake with its camera) + the network
  A       the same with the place's own visibility and cloud base instead of the flag (an airport)
Baselines:
  persistence   fog at t+L if fog now
  markov        rate of fog at t+L by place, month, local hour and fog now (training years): a persistence that knows
                the hour of the night
Scores, all on the test period with one alert threshold per model chosen on the tuning year (highest ETS):
  all hours     the published comparison (POD, precision, F1, CSI, Peirce, HSS, SEDI; ROC, average precision)
  in fog now    the same forecast, for fog still there at t+L; and the other side, fog gone by t+L (clearing as the
                event, its own threshold chosen on the tuning year's fog hours)
  clear now     the same forecast, for fog newly there at t+L
Resource-aware and resumable (resources.py). Writes data/local/camnet/fog_persist.json.
"""
import argparse, json, os, sys, time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import fog_network_ml as F  # noqa: E402
import inputs as I  # noqa: E402
import resources as R  # noqa: E402
import verify as V  # noqa: E402

OUT = F.OUT


def clf(X, y):
    R.guard(); R.apply_threads()
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=250, min_samples_leaf=80, l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, y)


def best_threshold(p, y):
    """Highest ETS over the whole range (fog that persists is common, so verify.best_threshold's upper half is not enough)."""
    best = (-1, 0.5)
    for q in np.unique(np.quantile(p, np.linspace(0.01, 0.999, 200))):
        s = V.scores(*V.contingency(p >= q, y))["ets"]
        if s is not None and s > best[0]:
            best = (s, float(q))
    return best[1]


def summary(alert, p, y):
    s = V.scores(*V.contingency(alert, y)); P, Rr = s["precision"] or 0, s["pod"] or 0
    o = dict(base_rate=s["base_rate"], pod=s["pod"], precision=s["precision"], f1=round(2 * P * Rr / (P + Rr), 3) if P + Rr else 0.0,
             csi=s["csi"], ets=s["ets"], peirce=s["peirce"], heidke=s["heidke"], sedi=s["sedi"], hits=s["hits"], false_alarms=s["false_alarms"], misses=s["misses"])
    if p is not None and 0 < y.mean() < 1:
        o["roc_auc"] = round(float(roc_auc_score(y, p)), 3); o["avg_precision"] = round(float(average_precision_score(y, p)), 3)
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true", help="every 6th hour: mechanics only")
    a = ap.parse_args(); t00 = time.time(); R.start("fog_persist", need_gb=3.0)
    S, ids, A, nT = F.load(); D, G = F.build(S, ids, A, nT, now=None); N = len(D["y"])
    fog = np.stack([A[i]["fog"] for i in ids]); k = D["k"].astype(np.int64); j = D["j"]
    now = fog[j, k].astype(np.float32)
    yat = np.column_stack([fog[j, np.minimum(k + L, fog.shape[1] - 1)] for L in F.LEADS]).astype(np.float32)
    net = I.network(D); del D["nb"]; sk = I.sky(D, A, ids, nT)
    X = {"B+now": np.concatenate([I.net_gbt(D, "B", sk, net), now[:, None]], 1),                  # net-gbt's default inputs (inputs.py)
         "A": I.net_gbt(D, "A", sk, net)}
    del net, sk
    tr = D["t"] < F.TRAIN_END; tu = (D["t"] >= F.TRAIN_END) & (D["t"] < F.TUNE_END); te = D["t"] >= F.TUNE_END
    if a.quick:
        thin = np.arange(N) % 6 == 0; tr &= thin; tu &= thin; te &= thin
    keep = tu | te
    print("samples %d (in fog now %.1f%%): fit %d, tune %d, test %d (%.0f s)" % (N, 100 * now.mean(), tr.sum(), tu.sum(), te.sum(), time.time() - t00), flush=True)
    out = dict(samples=dict(total=N, fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum()), in_fog_now_share=round(float(now.mean()), 4),
                            test_in_fog_now=int((te & (now == 1)).sum())), results={})
    cp = R.Checkpoint("fog_persist", dict(samples=N, fit=int(tr.sum()), test=int(te.sum()), last_hour=int(k.max()), quick=a.quick, inputs=I.VERSION))
    key = (j * 10000 + D["month"] * 100 + D["hour"]) * 2 + now.astype(np.int64); u, inv = np.unique(key, return_inverse=True)
    for li, L in enumerate(F.LEADS):
        y = yat[:, li]; P = {"persistence": now.copy()}
        base = y[tr].mean(); s = np.bincount(inv[tr], weights=y[tr], minlength=len(u)); c = np.bincount(inv[tr], minlength=len(u))
        P["markov"] = ((s + 5 * base) / (c + 5))[inv].astype(np.float32)
        for name, Xm in X.items():
            p = np.zeros(N, np.float32)
            p[keep] = cp.get("%s/%dh" % (name, L), lambda: clf(Xm[tr], y[tr]).predict_proba(Xm[keep])[:, 1].astype(np.float32))
            P["trees, " + name] = p
            print("  %d h %s fitted (%.0f s)" % (L, name, time.time() - t00), flush=True)
        r = {}
        for name, p in P.items():
            thr = 0.5 if name == "persistence" else best_threshold(p[tu], y[tu]); al = p >= thr
            fg, cl = te & (now == 1), te & (now == 0)
            o = dict(threshold=round(thr, 3), all_hours=summary(al[te], p[te], y[te]), in_fog_now=summary(al[fg], p[fg], y[fg]), clear_now=summary(al[cl], p[cl], y[cl]))
            if name != "persistence":                                                    # clearing as the event, in the fog hours
                fu = tu & (now == 1); q = 1 - p; thc = best_threshold(q[fu], 1 - y[fu])
                o["clearing_in_fog"] = dict(threshold=round(thc, 3), **summary(q[fg] >= thc, q[fg], 1 - y[fg]))
            r[name] = o
        out["results"]["fog at +%d h" % L] = r
        for name, o in r.items():
            al_, f_ = o["all_hours"], o["in_fog_now"]
            print("  +%d h %-16s all: POD %.2f prec %.2f F1 %.3f CSI %.3f Peirce %.3f | in fog: persists %.0f%%, POD %.2f prec %.2f F1 %.3f%s" % (
                L, name, al_["pod"], al_["precision"], al_["f1"], al_["csi"], al_["peirce"], 100 * f_["base_rate"], f_["pod"], f_["precision"], f_["f1"],
                " | clearing F1 %.3f" % o["clearing_in_fog"]["f1"] if "clearing_in_fog" in o else ""), flush=True)
        json.dump(out, open(os.path.join(OUT, "fog_persist%s.json" % ("_quick" if a.quick else "")), "w"), indent=1)
    print("done in %.0f min" % ((time.time() - t00) / 60), flush=True)


if __name__ == "__main__":
    main()
