"""Does water near the coast help the fog network? net-gbt with and without water-side stations as extra inputs.

    .venv/Scripts/python.exe research/lakes/camnet/fog_water.py [--quick]

Why (user, 2026-12-11, via a side chat): mixed sensor types in the fog network, starting with water temperature. Water
nodes: the NDBC buoys and shore stations of fetch_water_net.py (water temperature WTMP, air temperature, wind; UTC) and
King County's lake buoys on Lake Washington and Lake Sammamish (sammamish/fetch_buoy.py: water temperature from the
hourly sonde, air temperature and wind from the met record; Pacific clock).
For each target place and hour, from the nearest water node within NEAR_KM that reported that hour (NaN if none):
water temperature, water minus the place's air temperature, wind over the water, water-side air minus water (steam
fog), distance; plus, for every place, the median Puget Sound water temperature minus the place's air temperature.
net-gbt (inputs.net_gbt: own weather and memory + model sky + network) refitted with and without, regimes B (weather
station only, the lake) and A (with the place's own visibility), fog onset within 2 h; same samples and split (fit to
2024-06, tune 2024-07..2025-06, test from 2025-07). Paired day-block 95% intervals of the precision-recall area gain,
over all places and over the places that have a water node within NEAR_KM. Writes data/local/camnet/fog_water.json.
"""
import argparse, csv, glob, gzip, json, math, os, sys, time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import average_precision_score

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import fog_network_ml as F                                                         # noqa: E402
import inputs as I                                                                 # noqa: E402
import resources as R                                                              # noqa: E402
import verify as V                                                                 # noqa: E402

LOCAL = os.path.join(F.ROOT, "data", "local")
NEAR_KM = 25.0
LEAD = 1
LAKES = {"lake_washington": (47.61, -122.25, "washington"), "lake_sammamish": (47.5817, -122.09, "sammamish")}
PAC = ZoneInfo("America/Los_Angeles")


def hourly(nT, times, vals):
    """Mean of the readings in each UTC hour since F.T0."""
    s, c = np.zeros(nT), np.zeros(nT)
    for t, v in zip(times, vals):
        k = int((t - F.T0).total_seconds() // 3600)
        if 0 <= k < nT and v == v:
            s[k] += v; c[k] += 1
    with np.errstate(invalid="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def ndbc(sid, nT):
    T, W, A, U = [], [], [], []
    for p in sorted(glob.glob(os.path.join(LOCAL, "camnet", "water", sid + "_*.txt.gz"))):
        for line in gzip.open(p, "rt"):
            if line.startswith("#"):
                continue
            f = line.split()
            try:
                t = datetime(int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]))
            except (ValueError, IndexError):
                continue
            def g(i, bad):
                try:
                    v = float(f[i]); return np.nan if v >= bad else v
                except (ValueError, IndexError):
                    return np.nan
            T.append(t); U.append(g(6, 98)); A.append(g(13, 98)); W.append(g(14, 98))
    return dict(tw=hourly(nT, T, W), ta=hourly(nT, T, A), ws=hourly(nT, T, U))


def kc(folder, nT):
    def read(kind, col):
        T, V_ = [], []
        for p in sorted(glob.glob(os.path.join(LOCAL, folder, "buoy", "%s_*.csv" % kind))):
            rows = csv.reader(open(p, encoding="utf-8", errors="replace"), delimiter="\t"); head = next(rows, [])
            j = next((i for i, h in enumerate(head) if h.startswith(col)), None)
            if j is None:
                continue
            for r in rows:
                try:
                    t = datetime.strptime(r[0].strip(), "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=PAC).astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
                    T.append(t); V_.append(float(r[j]))
                except (ValueError, IndexError):
                    pass
        return hourly(nT, T, V_)
    return dict(tw=read("hourly", "Temperature"), ta=read("met", "Air Temperature"), ws=read("met", "Wind Speed"))


def water_nodes(nT):
    S = json.load(open(os.path.join(LOCAL, "camnet", "water", "stations.json")))
    N = {sid: dict(lat=v["lat"], lon=v["lon"], sound=True, **ndbc(sid, nT)) for sid, v in S.items()}
    for name, (lat, lon, folder) in LAKES.items():
        N[name] = dict(lat=lat, lon=lon, sound=False, **kc(folder, nT))
    return {k: v for k, v in N.items() if np.isfinite(v["tw"]).sum() > 500}


def water_block(D, S, ids, N, nT):
    names = sorted(N); km = 111.2 * math.cos(math.radians(F.LAT))
    tw = np.stack([N[n]["tw"] for n in names]); ta = np.stack([N[n]["ta"] for n in names]); ws = np.stack([N[n]["ws"] for n in names])
    sound = np.array([N[n]["sound"] for n in names])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); sound_med = np.nanmedian(tw[sound], 0)
    k, j = D["k"], D["j"]; out = np.full((len(k), 6), np.nan, np.float32); near = {}
    for jj in np.unique(j):
        s = S[ids[jj]]
        d = np.array([math.hypot((N[n]["lon"] - s["lon"]) * km, (N[n]["lat"] - s["lat"]) * 111.2) for n in names])
        order = [i for i in np.argsort(d) if d[i] <= NEAR_KM]; near[ids[jj]] = [(names[i], round(float(d[i]), 1)) for i in order]
        rows = np.where(j == jj)[0]; kk = k[rows]
        Ta = (F_A[ids[jj]]["T"][kk] - 32) / 1.8
        got = np.zeros(len(rows), bool)
        for i in order:
            have = ~got & np.isfinite(tw[i, kk])
            out[rows[have], 0] = tw[i, kk][have]; out[rows[have], 1] = tw[i, kk][have] - Ta[have]; out[rows[have], 2] = ws[i, kk][have]
            out[rows[have], 3] = ta[i, kk][have] - tw[i, kk][have]; out[rows[have], 4] = d[i]; got |= have
        out[rows, 5] = sound_med[kk] - Ta
    return out, near


F_A = {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    R.start("fog_water", need_gb=4.0); t0 = time.time()
    S, ids, A, nT = F.load(); F_A.update(A)
    N = water_nodes(nT)
    print("water nodes with data: %s (%.0f s)" % (", ".join("%s %d h" % (n, np.isfinite(N[n]["tw"]).sum()) for n in sorted(N)), time.time() - t0), flush=True)
    D, _ = F.build(S, ids, A, nT)
    if a.quick:
        keep = np.arange(len(D["y"])) % 6 == 0
        D = {k: (v[keep] if hasattr(v, "__len__") and len(v) == len(keep) else v) for k, v in D.items()}
    sk = I.sky(D, A, ids, nT); net = I.network(D); del D["nb"]
    W, near = water_block(D, S, ids, N, nT)
    t = D["t"]; tr = t < F.TRAIN_END; tu = (t >= F.TRAIN_END) & (t < F.TUNE_END); te = t >= F.TUNE_END; y = D["y"][:, LEAD]
    days = np.array([(x - timedelta(hours=F.TZ)).strftime("%Y-%m-%d") for x in t[te]]); y_te = y[te]
    has_te = np.array([bool(near[ids[jj]]) for jj in D["j"][te]])
    res = dict(near_km=NEAR_KM, nodes={n: int(np.isfinite(N[n]["tw"]).sum()) for n in N}, near=near, rows=dict(fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum())),
               water_reported_share_test=round(float(np.isfinite(W[te, 0]).mean()), 3), places_with_water=int(len({ids[jj] for jj in D["j"] if near[ids[jj]]})), regimes={})
    print("rows: fit %d tune %d test %d; test rows with a water reading %.0f%%; places with a node within %.0f km: %s" % (
        tr.sum(), tu.sum(), te.sum(), 100 * res["water_reported_share_test"], NEAR_KM, ", ".join(p for p in near if near[p])), flush=True)
    for regime in ("B", "A"):
        X0 = I.net_gbt(D, regime, sk, net); X1 = np.concatenate([X0, W], 1); out = {}; P = {}
        for name, X in (("net-gbt", X0), ("net-gbt + water", X1)):
            m = F.gbt(X[tr], y[tr]); p_tu, p_te = m.predict_proba(X[tu])[:, 1], m.predict_proba(X[te])[:, 1]; P[name] = p_te
            e = V.threshold_free(p_te, y_te); e.pop("table_forecast_observed_n", None)
            q = V.best_threshold(p_tu, y[tu]); s = V.scores(*V.contingency(p_te >= q, y_te))
            e.update(pod=s["pod"], precision=s["precision"], ets=s["ets"], f1=round(2 * s["pod"] * s["precision"] / max(s["pod"] + s["precision"], 1e-9), 3))
            e["near_water_places"] = dict(roc_auc=round(float(V.roc_auc_score(y_te[has_te], p_te[has_te])), 3), avg_precision=round(float(average_precision_score(y_te[has_te], p_te[has_te])), 3),
                                          base_rate=round(float(y_te[has_te].mean()), 4))
            out[name] = e
            print("  %s %-16s ROC %.3f AP %.3f F1 %.3f | near water: AP %.3f (%.0f s)" % (regime, name, e["roc_auc"], e["avg_precision"], e["f1"], e["near_water_places"]["avg_precision"], time.time() - t0), flush=True)
        p0, p1 = P["net-gbt"], P["net-gbt + water"]
        out["gain_ci_all"] = V.boot(lambda i: average_precision_score(y_te[i], p1[i]) - average_precision_score(y_te[i], p0[i]), days, n=300)
        hi = np.where(has_te)[0]
        out["gain_ci_near_water"] = V.boot(lambda i: average_precision_score(y_te[hi[i]], p1[hi[i]]) - average_precision_score(y_te[hi[i]], p0[hi[i]]), days[hi], n=300)
        print("  %s gain in precision-recall area: all %s, near water %s" % (regime, out["gain_ci_all"], out["gain_ci_near_water"]), flush=True)
        res["regimes"][regime] = out; del X0, X1
    fn = os.path.join(F.OUT, "fog_water%s.json" % ("_quick" if a.quick else "")); json.dump(res, open(fn, "w"), indent=1)
    print("wrote", fn, "in %.0f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
