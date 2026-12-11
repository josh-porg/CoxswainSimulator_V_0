"""Does the longer single-station memory a published benchmark uses lift our network forecast at Puget Sound?

    .venv/Scripts/python.exe research/lakes/camnet/fog_rich.py [--quick]

Why (user, 2026-12-11, after bench_ltac.py): on the Ankara benchmark our trees matched the best published technique at
1-2 h but trailed by 0.02-0.06 CSI at 3-6 h, where the benchmark's 77 hand-built single-station inputs lead; ours give
each airport five weather numbers. So add what a station can offer (fog_network_ml.rich_features: absolute temperature,
dew point, humidity, wind components, calm, 1/3/6 h changes, cooling since the 12 h maximum, 6 h minimum dew-point
depression and maximum humidity, wind mean and maximum, pressure and its 3/12 h change, rain now and over 12 h, hours
since sunset; at an airport also visibility minima, fog share over 6/24 h, hours since fog, mist share, visibility
trends) for the target place, and refit net-gbt with and without them.
Same samples, split and settings as net-gbt (fog_network_ml.py: hours not in fog; fit to 2024-06, tune 2024-07..2025-06,
test 2025-07 on; fog within 1/2/3 h), in both regimes: A (an airport: own visibility) and B (a weather station only, as
at the lake: only the weather part of the new block). For B at 2 h also without pressure (the lake's home stations
report it; the river station does not). Scores as verify.py; paired day-block intervals of the differences.
Pressure: data/local/camnet/airports_pressure (fetch_metar.py --fields "alti mslp"). Writes data/local/camnet/fog_rich.json.
"""
import argparse, glob, json, os, sys, time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import fog_network_ml as F  # noqa: E402
import resources as R  # noqa: E402
import verify as V  # noqa: E402


def clf(X, y):
    R.guard(); R.apply_threads()
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=250, min_samples_leaf=80, l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, y)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true", help="every 6th hour: mechanics only")
    a = ap.parse_args(); t00 = time.time(); R.start("fog_rich", need_gb=3.0)
    S, ids, A, nT = F.load(); D, G = F.build(S, ids, A, nT); N = len(D["y"])
    net = np.concatenate([D["summ"], D["nb"][:, :F.NEAR].reshape(N, -1)], 1).astype(np.float32); del D["nb"]
    rwx, rvz = D["rich_wx"], D["rich_vz"]; no_p = [i for i in range(rwx.shape[1]) if i not in (19, 20, 21)]   # pressure and its changes
    sets = {"B": np.concatenate([D["own_wx"], net], 1), "B + rich": np.concatenate([D["own_wx"], rwx, net], 1),
            "B + rich without pressure": np.concatenate([D["own_wx"], rwx[:, no_p], net], 1),
            "A": np.concatenate([D["own_wx"], D["own_vz"], net], 1), "A + rich": np.concatenate([D["own_wx"], D["own_vz"], rwx, rvz, net], 1)}
    del net
    tr = D["t"] < F.TRAIN_END; tu = (D["t"] >= F.TRAIN_END) & (D["t"] < F.TUNE_END); te = D["t"] >= F.TUNE_END
    if a.quick:
        thin = np.arange(N) % 6 == 0; tr &= thin; tu &= thin; te &= thin
    keep = tu | te; days = (D["k"].astype(np.int64) - 8) // 24
    p_cover = float(np.isfinite(rwx[te, 19]).mean())
    print("samples %d: fit %d, tune %d, test %d; pressure on %.0f%% of test hours (%.0f s)" % (N, tr.sum(), tu.sum(), te.sum(), 100 * p_cover, time.time() - t00), flush=True)
    out = dict(samples=dict(fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum())), pressure_share_of_test_hours=round(p_cover, 3),
               new_inputs=dict(weather=int(rwx.shape[1]), visibility=int(rvz.shape[1])), results={})
    cp = R.Checkpoint("fog_rich", dict(samples=N, fit=int(tr.sum()), test=int(te.sum()), last_hour=int(D["k"].max()), quick=a.quick,
                                       pressure_files=len(glob.glob(os.path.join(F.OUT, "airports_pressure", "*.csv.gz"))), rich=[rwx.shape[1], rvz.shape[1]]))
    for li, L in enumerate(F.LEADS):
        y = D["y"][:, li].astype(np.float32); P = {}
        for name, X in sets.items():
            if name == "B + rich without pressure" and L != 2:
                continue
            p = np.zeros(N, np.float32)
            p[keep] = cp.get("%s/%dh" % (name, L), lambda: clf(X[tr], y[tr]).predict_proba(X[keep])[:, 1].astype(np.float32))
            P[name] = p
        r = {}; ye, de = y[te], days[te]
        for name, p in P.items():
            thr = V.best_threshold(p[tu], y[tu]); s = V.scores(*V.contingency(p[te] >= thr, ye))
            r[name] = dict(roc_auc=round(float(roc_auc_score(ye, p[te])), 3), avg_precision=round(float(average_precision_score(ye, p[te])), 3),
                           brier=round(float(np.mean((p[te] - ye) ** 2)), 5), threshold=round(thr, 3),
                           **{k: s[k] for k in ("pod", "precision", "csi", "ets", "peirce", "sedi")})
            r[name]["f1"] = round(2 * s["pod"] * s["precision"] / (s["pod"] + s["precision"]), 3) if s["pod"] + s["precision"] else 0.0
        for base, new in (("B", "B + rich"), ("A", "A + rich"), ("B", "B + rich without pressure")):
            if new not in P:
                continue
            pb, pn = P[base][te], P[new][te]
            r["%s minus %s" % (new, base)] = dict(
                avg_precision_ci95=V.boot(lambda i: average_precision_score(ye[i], pn[i]) - average_precision_score(ye[i], pb[i]), de, 300),
                brier_ci95=V.boot(lambda i: float(np.mean((pn[i] - ye[i]) ** 2) - np.mean((pb[i] - ye[i]) ** 2)), de, 300))
        out["results"]["fog within %d h" % L] = r
        print("  %d h: " % L + " | ".join("%s AP %.3f ROC %.3f ETS %.3f F1 %.3f" % (k, v["avg_precision"], v["roc_auc"], v["ets"], v["f1"]) for k, v in r.items() if "minus" not in k), flush=True)
        print("        " + " | ".join("%s: AP %s" % (k, v["avg_precision_ci95"]) for k, v in r.items() if "minus" in k), flush=True)
        json.dump(out, open(os.path.join(F.OUT, "fog_rich%s.json" % ("_quick" if a.quick else "")), "w"), indent=1)
    print("done in %.1f min" % ((time.time() - t00) / 60), flush=True)


if __name__ == "__main__":
    main()
