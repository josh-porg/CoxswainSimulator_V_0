"""Does a denser network forecast fog better? Fog onset within 2 h at an airport, with the network thinned around it.

    .venv/Scripts/python.exe research/lakes/camnet/fog_spacing.py --region iowa|puget [--quick]

Why (user, 2026-12-11): the diagnosis (fog_diagnose.py) says the Puget Sound forecast is limited because fog is smaller
than the network (airports ~16 km apart). The direct test: the same model (net-gbt's inputs without the model sky: the
place's own weather and memory, network summaries, the NEAR nearest neighbours' readings) with every neighbour closer
than R km hidden from it. If skill falls as R grows, the spacing claim holds and denser sensors (cameras) should help.
Same targets, hours, split (fit to 2024-06, tune 2024-07..2025-06, test from 2025-07) and labels at every R; only the
neighbours change, so the scores are paired. The summaries and neighbour block use the CAP nearest nodes beyond R.
Regions: puget (13 airports, data/local/camnet/airports) and iowa (Iowa airports as targets, every ASOS/AWOS within
~100 km as neighbours, data/local/iowa/airports from iowa_catalogue.py + fetch_metar.py; CST).
Scores (verify.py): ROC area, precision-recall area, Brier skill against the base rate, and at the alert threshold
tuned by ETS on the tuning year: POD, precision, F1, ETS; day-block 95% intervals of the precision-recall area's loss
against R = 0. Writes data/local/camnet/fog_spacing_<region>.json.
"""
import argparse, json, math, os, sys, time

import numpy as np
from sklearn.metrics import average_precision_score

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import fog_network_ml as F                                                         # noqa: E402
import inputs as I                                                                 # noqa: E402
import resources as R                                                              # noqa: E402
import verify as V                                                                 # noqa: E402

REGIONS = {"puget": dict(airports="airports", tz=8, lat=47.5, state=None, radii=(0, 10, 20, 30, 50)),
           "iowa": dict(airports=os.path.join("..", "iowa", "airports"), tz=6, lat=42.0, state="IA", radii=(0, 30, 45, 60, 90, 130))}
CAP = F.NEAR
LEAD = 1                                                                           # index into F.LEADS: 2 h
MAX_TARGETS = 30


def spread(ids, dist, keep, n):
    """n targets spread over the region: start with the best-recorded, then repeatedly the farthest from those chosen."""
    chosen = [keep[0]]
    while len(chosen) < min(n, len(keep)):
        rest = [k for k in keep if k not in chosen]
        chosen.append(max(rest, key=lambda k: min(dist[k, c] for c in chosen)))
    return sorted(chosen)


def build(C, A, ids, dist, targets, rmin):
    rows = {}
    for j in targets:
        order = [m for m in np.argsort(dist[j]) if m != j and dist[j, m] >= rmin][:CAP]
        r = F.target_rows(C, A[ids[j]], C["fog"][j], C["lat"][j], C["lon"][j], C["el"][j], order)
        if r is None:
            continue
        if r["nb"].shape[1] < CAP:                                                 # fewer than CAP nodes beyond R: pad with unknowns
            pad = np.full((r["nb"].shape[0], CAP - r["nb"].shape[1], r["nb"].shape[2]), np.nan, np.float32)
            r["nb"] = np.concatenate([r["nb"], pad], 1)
        r["nb"] = r["nb"][:, :CAP]; r["j"] = np.full(len(r["k"]), j)
        for k, v in r.items():
            rows.setdefault(k, []).append(v)
    return F.finish(rows, C)


def evaluate(p_tu, y_tu, p_te, y_te):
    out = V.threshold_free(p_te, y_te)
    for k in ("table_forecast_observed_n",):
        out.pop(k, None)
    q = V.best_threshold(p_tu, y_tu); s = V.scores(*V.contingency(p_te >= q, y_te))
    f1 = 2 * s["pod"] * s["precision"] / max(s["pod"] + s["precision"], 1e-9) if s["pod"] is not None else None
    out.update(threshold=round(q, 4), pod=s["pod"], precision=s["precision"], f1=None if f1 is None else round(f1, 3), ets=s["ets"])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--region", choices=sorted(REGIONS), required=True); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); G = REGIONS[a.region]
    F.AIRPORTS, F.TZ, F.LAT = G["airports"], G["tz"], G["lat"]
    R.start("fog_spacing_" + a.region, need_gb=5.0)
    t0 = time.time()
    S, ids, A, nT = F.load(); C = F.context(S, ids, A, nT)
    n = len(ids); km = 111.2 * math.cos(math.radians(F.LAT))
    dist = np.hypot((C["lon"][None] - C["lon"][:, None]) * km, (C["lat"][None] - C["lat"][:, None]) * 111.2)
    cand = [j for j in range(n) if G["state"] is None or S[ids[j]].get("state") == G["state"]]
    cand = [j for j in cand if (dist[j][np.arange(n) != j] >= max(G["radii"])).sum() >= 2]
    cand.sort(key=lambda j: -np.nansum(A[ids[j]]["fog"] == A[ids[j]]["fog"]))
    targets = spread(ids, dist, cand, 6 if a.quick else MAX_TARGETS)
    nn = [float(np.sort(dist[j][np.arange(n) != j])[0]) for j in targets]
    print("%s: %d nodes, %d targets, nearest neighbour median %.0f km (%.0f-%.0f) (%.0f s)" % (a.region, n, len(targets), np.median(nn), min(nn), max(nn), time.time() - t0), flush=True)
    res = dict(region=a.region, nodes=n, targets=[ids[j] for j in targets], nearest_neighbour_km=[round(x, 1) for x in nn], radii={}, cap=CAP)
    preds = {}
    for rmin in G["radii"]:
        D = build(C, A, ids, dist, targets, rmin)
        if a.quick:
            keep = np.arange(len(D["y"])) % 4 == 0
            D = {k: (v[keep] if hasattr(v, "__len__") and len(v) == len(keep) else v) for k, v in D.items()}
        t = D["t"]; tr = t < F.TRAIN_END; tu = (t >= F.TRAIN_END) & (t < F.TUNE_END); te = t >= F.TUNE_END
        y = D["y"][:, LEAD]
        Xo = I.own(D, "B"); X = np.concatenate([Xo, I.network(D)], 1); del D["nb"]
        if rmin == G["radii"][0]:
            m = F.gbt(Xo[tr], y[tr]); po_tu, po_te = m.predict_proba(Xo[tu])[:, 1], m.predict_proba(Xo[te])[:, 1]
            res["own weather only"] = evaluate(po_tu, y[tu], po_te, y[te])
            days = np.array([(x - F.timedelta(hours=F.TZ)).strftime("%Y-%m-%d") for x in t[te]]); y_te = y[te]
            res["rows"] = dict(fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum()), test_onsets=int(y_te.sum()))
            print("  rows: fit %d, tune %d, test %d (%d fog-followed, base rate %.4f)" % (tr.sum(), tu.sum(), te.sum(), y_te.sum(), y_te.mean()), flush=True)
            print("  own weather only        ROC %.3f AP %.3f F1 %s" % (res["own weather only"]["roc_auc"], res["own weather only"]["avg_precision"], res["own weather only"]["f1"]), flush=True)
        m = F.gbt(X[tr], y[tr]); p_tu, p_te = m.predict_proba(X[tu])[:, 1], m.predict_proba(X[te])[:, 1]
        preds[rmin] = p_te; e = evaluate(p_tu, y[tu], p_te, y[te])
        if rmin != G["radii"][0]:
            p0 = preds[G["radii"][0]]
            e["avg_precision_loss_vs_all_ci"] = V.boot(lambda i: average_precision_score(y_te[i], p0[i]) - average_precision_score(y_te[i], p_te[i]), days, n=200)
        res["radii"][str(rmin)] = e
        print("  neighbours beyond %3d km ROC %.3f AP %.3f F1 %s ETS %s %s (%.0f s)" % (rmin, e["roc_auc"], e["avg_precision"], e["f1"], e["ets"],
              e.get("avg_precision_loss_vs_all_ci", ""), time.time() - t0), flush=True)
        del X, Xo, D
    fn = os.path.join(F.OUT, "fog_spacing_%s%s.json" % (a.region, "_quick" if a.quick else ""))
    json.dump(res, open(fn, "w"), indent=1); print("wrote", fn, "in %.0f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
