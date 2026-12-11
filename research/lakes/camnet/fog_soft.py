"""Two tests on the airport network: does the air column help, and what does the rowing target look like there?

    .venv/Scripts/python.exe research/lakes/camnet/fog_soft.py [--quick]

Why (user, 2026-12-10): (1) the diagnosis says the surface cannot tell which saturated hours fog, so add published
model output for the column and the sky (fetch_column.py); (2) forecast fog that impedes a practice for ten minutes or
more on a soft scale (impairment.py), not any fog in a point-hour.
Same samples, inputs and split as net-gbt in fog_network_ml.py (regime B: the place has a weather station only; hours
not in fog now; fit to 2024-06, tune 2024-07..2025-06, test 2025-07 on), 2 h lead only.

Column inputs (per airport, the model hour at or before the report, and its change over 3 h): low/mid/high cloud,
boundary-layer height, the model's visibility and dew-point depression, temperature at 975/950/925/850 hPa minus 2 m
(inversion strength), humidity aloft, wind at 10 m, 80 m and 925 hPa, sunshine, rain, and the station's temperature
minus the model's (how much colder the place is than the model thinks: a cold pool). The archive's profile starts
later than its surface fields, so "sky" (clouds, visibility, 2 m, wind, sunshine: all years) and "column" (sky + the
profile: the years that have it) are fitted separately, each against net-gbt refitted on the SAME rows.
Caution: the archive joins the first hours of each model run; in real time the latest run is about an hour old, so
these scores are slightly kinder than a live forecast would be.

Soft target: each airport's reports -> impairment on a 5-minute grid (a report holds until the next, at most 75 min;
rain or snow without a fog code counts as none) -> soft minimum over 10 minutes -> the highest value in each hour.
Target = the highest hourly value in the next 2 h. Scores: skill against the place-month-hour mean (1 - MSE ratio),
rank correlation, and the event "0.08 or more" (under 1/4 mile held for ten minutes), with the old yes/no forecast
turned into an impairment (its probability x the mean impairment when fog follows) as the thing to beat.
Resource-aware and resumable (resources.py): every fitted model's forecasts are saved as they finish.
Writes data/local/camnet/fog_soft.json.
"""
import argparse, csv, glob, gzip, json, os, sys, time, warnings
from datetime import datetime

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import fog_network_ml as F  # noqa: E402
import impairment as IM  # noqa: E402
import resources as R  # noqa: E402
import verify as V  # noqa: E402

OUT = F.OUT; COL = os.path.join(OUT, "column"); LEAD = 1                     # index of the 2 h lead
SKY = ["cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "visibility", "temperature_2m", "dew_point_2m", "wind_speed_10m", "wind_speed_80m", "shortwave_radiation", "precipitation"]
PROFILE = ["boundary_layer_height"] + ["temperature_%dhPa" % p for p in (975, 950, 925, 850)] + ["relative_humidity_%dhPa" % p for p in (975, 950, 925, 850)] + ["wind_speed_925hPa"]
EVENT = 0.08


def column(ids, nT):
    """{variable: [stations, hours]} from the fetched model series (NaN where none)."""
    M = {v: np.full((len(ids), nT), np.nan, np.float32) for v in SKY + PROFILE}
    for j, sid in enumerate(ids):
        for p in sorted(glob.glob(os.path.join(COL, sid + "_*.csv.gz"))):
            rows = list(csv.reader(gzip.open(p, "rt"))); head = [h.split(" (")[0] for h in rows[0]]; ix = {v: head.index(v) for v in M if v in head}
            k = np.array([int((datetime.strptime(r[0], "%Y-%m-%dT%H:%M") - F.T0).total_seconds() // 3600) for r in rows[1:]]); ok = (k >= 0) & (k < nT)
            for v, i in ix.items():
                M[v][j, k[ok]] = np.array([float(r[i]) if r[i] not in ("", "NaN") else np.nan for r in rows[1:]], np.float32)[ok]
    return M


def column_features(M, D, A, ids, which):
    """Rows of D -> model features at the row's hour and their 3 h change. which: 'sky' or 'column'."""
    j, k = D["j"], D["k"]; g = lambda v, lag=0: M[v][j, np.clip(k - lag, 0, None)]                    # noqa: E731
    t2 = g("temperature_2m"); obs_c = np.array([(A[ids[q]]["T"][kk] - 32) / 1.8 for q, kk in zip(j, k)], np.float32)
    f = [g("cloud_cover_low"), g("cloud_cover_mid"), g("cloud_cover_high"), g("cloud_cover_low") - g("cloud_cover_low", 3), g("cloud_cover_high") - g("cloud_cover_high", 3),
         np.log10(np.clip(g("visibility"), 50, 50000)), t2 - g("dew_point_2m"), (t2 - g("dew_point_2m")) - (g("temperature_2m", 3) - g("dew_point_2m", 3)),
         g("wind_speed_10m"), g("wind_speed_80m"), g("shortwave_radiation"), g("precipitation"), obs_c - t2]
    if which == "column":
        f += [g("boundary_layer_height"), g("boundary_layer_height") - g("boundary_layer_height", 3)] + [g("temperature_%dhPa" % p) - t2 for p in (975, 950, 925, 850)]
        f += [g("relative_humidity_%dhPa" % p) for p in (975, 950, 925, 850)] + [g("wind_speed_925hPa")]
    return np.column_stack(f).astype(np.float32)


def report_grid(sid, nT):
    """5-minute grids from every report: impairment and 'wet' (rain or snow without a fog code), each held at most 75 min."""
    nG = nT * 12; g = np.full(nG, np.nan); wg = np.full(nG, np.nan)
    for p in sorted(glob.glob(os.path.join(OUT, "airports", sid + "_*.csv.gz"))):
        for r in csv.DictReader(gzip.open(p, "rt")):
            try:
                t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M"); v = float(r["vsby"])
            except (ValueError, KeyError):
                continue
            i = int((t - F.T0).total_seconds() // 300)
            if not 0 <= i < nG:
                continue
            wx = r["wxcodes"] if r["wxcodes"] != "M" else ""; wet = any(c in wx for c in ("RA", "SN", "DZ", "PL", "GR", "UP")) and "FG" not in wx
            I = 0.0 if wet else float(IM.from_miles(v, automatic_floor=(sid != "SEA")))
            g[i] = I if not np.isfinite(g[i]) else max(g[i], I); wg[i] = float(wet) if not np.isfinite(wg[i]) else max(wg[i], float(wet))
    last = np.maximum.accumulate(np.where(np.isfinite(g), np.arange(nG), -1)); ok = (last >= 0) & (np.arange(nG) - last <= 15); li = np.clip(last, 0, None)
    return np.where(ok, g[li], np.nan), np.where(ok, wg[li], np.nan)


SENSOR = os.path.join(OUT, "asos1min")


def sensor_minutes(sid, nT):
    """Per-minute meteorological optical range (m) from the one-minute extinction record: MOR = 3.0 / sigma miles
    (Koschmieder at the 5% contrast threshold; sigma per mile, checked against SEA's reports 2026-12-11: where it
    reported 1/8 mile or less, the median 3/sigma over the 10 minutes before was 0.11 mile). Sensor 1, else 2."""
    nM = nT * 60; mor = np.full(nM, np.nan, np.float32)
    for p in sorted(glob.glob(os.path.join(SENSOR, sid + "_*.csv.gz"))):
        for r in csv.DictReader(gzip.open(p, "rt")):
            c = r["c1"] if r["c1"] not in ("M", "") else r["c2"]
            if c in ("M", ""):
                continue
            i = int((datetime.strptime(r["valid"], "%Y-%m-%d %H:%M") - F.T0).total_seconds() // 60)
            if 0 <= i < nM:
                mor[i] = 3.0 / max(float(c), 1e-3) * IM.MILE
    return mor


def soft_labels(ids, nT, truth="reports"):
    """[stations, hours]: the hour's highest 10-minute-sustained impairment. truth 'reports': every report (not the
    hourly bins). truth 'sensor': the one-minute optical range (gaps of 1-2 minutes held; minutes in rain or snow
    without fog, by the reports, count as none); NaN at airports without the record."""
    out = np.full((len(ids), nT), np.nan, np.float32); stats = {}
    for j, sid in enumerate(ids):
        if truth == "sensor":
            mor = sensor_minutes(sid, nT)
            if not np.isfinite(mor).any():
                continue
            _, wet = report_grid(sid, nT); wet = np.repeat(wet, 5)
            last = np.maximum.accumulate(np.where(np.isfinite(mor), np.arange(len(mor)), -1)); ok = (last >= 0) & (np.arange(len(mor)) - last <= 2)
            I = np.where(ok, IM.impairment(mor[np.clip(last, 0, None)]), np.nan); I = np.where(wet == 1, 0.0, I)
            J = IM.sustained(I, 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); h = J.reshape(nT, 60); cover = np.isfinite(h).mean(1); out[j] = np.where(cover >= 0.5, np.nanmax(h, 1), np.nan)
            stats[sid] = dict(hours=int(np.isfinite(out[j]).sum()), hours_any=int((out[j] > 0.005).sum()), hours_event=int((out[j] >= EVENT).sum()),
                              **{"hours_%s" % k: int((out[j] >= q).sum()) for k, q in (("0p2", 0.2), ("0p4", 0.4), ("0p7", 0.7))}, highest=round(float(np.nanmax(out[j])), 3))
            continue
        held, _ = report_grid(sid, nT)
        J = IM.sustained(held, 5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); out[j] = np.nanmax(J.reshape(nT, 12), 1)
        stats[sid] = dict(hours=int(np.isfinite(out[j]).sum()), hours_any=int((out[j] > 0.005).sum()), hours_event=int((out[j] >= EVENT).sum()), hours_over_0p2=int((out[j] >= 0.2).sum()), highest=round(float(np.nanmax(out[j])), 3))
    return out, stats


def clf(X, y):
    R.guard(); R.apply_threads()
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=250, min_samples_leaf=80, l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, y)


def reg(X, y, loss="squared_error"):
    R.guard(); R.apply_threads()
    return HistGradientBoostingRegressor(loss=loss, max_depth=4, learning_rate=0.08, max_iter=250, min_samples_leaf=80, l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, y)


def clim_mean(D, y, fit):
    key = D["j"] * 10000 + D["month"] * 100 + D["hour"]; u, inv = np.unique(key, return_inverse=True); base = y[fit].mean()
    s = np.bincount(inv[fit], weights=y[fit], minlength=len(u)); c = np.bincount(inv[fit], minlength=len(u))
    return ((s + 5 * base) / (c + 5))[inv]


def paired(fn, days):
    return V.boot(fn, days, 300)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true", help="every 6th hour: mechanics only")
    ap.add_argument("--skip-column", action="store_true", help="only the soft target (the column files may still be downloading)")
    ap.add_argument("--truth", choices=("reports", "sensor"), default="reports",
                    help="soft target from every report (all 13 airports; floor at 1/4 mile at 11) or from the one-minute sensor record (7 airports, no floor; fetch_asos1min.py)")
    a = ap.parse_args(); t00 = time.time(); R.start("fog_soft", need_gb=2.5)
    S, ids, A, nT = F.load(); D, G = F.build(S, ids, A, nT); N = len(D["y"]); y = D["y"][:, LEAD].astype(np.float32); t = D["k"].astype(np.int64)
    X = np.concatenate([D["own_wx"], D["summ"], D["nb"][:, :F.NEAR].reshape(N, -1)], 1).astype(np.float32); del D["nb"]
    tr = D["t"] < F.TRAIN_END; tu = (D["t"] >= F.TRAIN_END) & (D["t"] < F.TUNE_END); te = D["t"] >= F.TUNE_END
    if a.quick:
        thin = np.arange(N) % 6 == 0; tr &= thin; tu &= thin; te &= thin
    days = (t - 8) // 24; dpd = D["own_wx"][:, 0]; out = dict(samples=dict(fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum())))
    print("samples %d: fit %d, tune %d, test %d (%.0f s)" % (N, tr.sum(), tu.sum(), te.sum(), time.time() - t00), flush=True)
    M = column(ids, nT); got = {v: float(np.isfinite(M[v][D["j"], t]).mean()) for v in ("cloud_cover_low", "temperature_925hPa")}
    sig = dict(samples=N, fit=int(tr.sum()), test=int(te.sum()), last_hour=int(t.max()), quick=a.quick)
    cp = R.Checkpoint("fog_soft_column", dict(sig, column_files=len(glob.glob(os.path.join(COL, "*.csv.gz")))))      # pieces that use the column: redone when more of it has arrived
    tsig = dict(sig, truth=a.truth, sensor_files=len(glob.glob(os.path.join(SENSOR, "*.csv.gz"))) if a.truth == "sensor" else 0, steps=IM.STEPS, m14=IM.M14, sharp=IM.SHARP, window=IM.WINDOW_MIN)
    cps = R.Checkpoint("fog_soft_target", tsig)                                                                   # pieces that depend on the target (truth and impairment scale)
    cpk = R.Checkpoint("fog_soft_target_sky", dict(tsig, column_files=len(glob.glob(os.path.join(COL, "*.csv.gz")))))  # ... and on the column

    def score(p, m, thr_from=None):
        o = V.threshold_free(p[m], y[m]); o = {q: o[q] for q in ("base_rate", "brier_skill", "roc_auc", "avg_precision")}
        if thr_from is not None:
            o["ets"] = V.scores(*V.contingency(p[m] >= V.best_threshold(p[thr_from], y[thr_from]), y[m]))["ets"]
        return o

    # ---- 1 the column and the sky, on the yes/no target
    out["column"] = dict(rows_with_sky=round(got["cloud_cover_low"], 3), rows_with_profile=round(got["temperature_925hPa"], 3))
    for which, need in (() if (a.skip_column or a.truth == "sensor") else (("sky", "cloud_cover_low"), ("column", "temperature_925hPa"))):
        C = column_features(M, D, A, ids, which); has = np.isfinite(M[need][D["j"], t]); f, u, e = tr & has, tu & has, te & has
        filled = np.isfinite(C[f]).mean(0); dropped = [int(q) for q in np.where(filled < 0.05)[0]]; C = C[:, filled >= 0.05]   # an input the archive leaves empty (boundary-layer height) is dropped
        if f.sum() < 20000 or y[f].sum() < 300 or e.sum() < 5000:
            out["column"][which] = dict(status="too few rows with it", fit=int(f.sum()), test=int(e.sum())); print("  %s: too few rows (fit %d, test %d)" % (which, f.sum(), e.sum()), flush=True); continue
        keep = f | u | e; t0 = time.time()
        pb = np.zeros(N, np.float32); pb[keep] = cp.get("bin/%s/net" % which, lambda: clf(X[f], y[f]).predict_proba(X[keep])[:, 1].astype(np.float32))
        XC = np.concatenate([X, C], 1); pc = np.zeros(N, np.float32); pc[keep] = cp.get("bin/%s/net+%s" % (which, which), lambda: clf(XC[f], y[f]).predict_proba(XC[keep])[:, 1].astype(np.float32))
        po = np.zeros(N, np.float32); po[keep] = cp.get("bin/%s/only" % which, lambda: clf(np.concatenate([D["own_wx"], C], 1)[f], y[f]).predict_proba(np.concatenate([D["own_wx"], C], 1)[keep])[:, 1].astype(np.float32))
        sat = e & (dpd <= 1); ye, de = y[e], days[e]; r = dict(fit_rows=int(f.sum()), fit_from=str(D["t"][f].min())[:10], test_rows=int(e.sum()), features=int(C.shape[1]), inputs_dropped_as_empty=dropped)
        r["net"] = score(pb, e, u); r["net+" + which] = score(pc, e, u); r["own weather + %s, no network" % which] = score(po, e, u)
        r["saturated hours"] = {"net": score(pb, sat), "net+" + which: score(pc, sat)}
        r["difference_ci95"] = dict(avg_precision=paired(lambda i: average_precision_score(ye[i], pc[e][i]) - average_precision_score(ye[i], pb[e][i]), de),
                                    roc_auc=paired(lambda i: roc_auc_score(ye[i], pc[e][i]) - roc_auc_score(ye[i], pb[e][i]), de),
                                    brier=paired(lambda i: float(np.mean((pc[e][i] - ye[i]) ** 2) - np.mean((pb[e][i] - ye[i]) ** 2)), de))
        out["column"][which] = r
        print("  %s (fit from %s, %d rows; %.0f s): net ROC %.3f AP %.3f ETS %.3f | +%s ROC %.3f AP %.3f ETS %.3f | AP difference %s | saturated ROC %.3f -> %.3f"
              % (which, r["fit_from"], f.sum(), time.time() - t0, r["net"]["roc_auc"], r["net"]["avg_precision"], r["net"]["ets"], which, r["net+" + which]["roc_auc"], r["net+" + which]["avg_precision"],
                 r["net+" + which]["ets"], r["difference_ci95"]["avg_precision"], r["saturated hours"]["net"]["roc_auc"], r["saturated hours"]["net+" + which]["roc_auc"]), flush=True)
        json.dump(out, open(os.path.join(OUT, "fog_soft_partial.json"), "w"), indent=1)

    # ---- 2 the rowing target
    Jh, stats = soft_labels(ids, nT, a.truth); j = D["j"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); ys = np.fmax(Jh[j, np.clip(t + 1, 0, nT - 1)], Jh[j, np.clip(t + 2, 0, nT - 1)])
    ok = np.isfinite(ys); f, u, e = tr & ok, tu & ok, te & ok; keep = f | u | e; ev = (ys >= EVENT).astype(np.float32)
    cl = clim_mean(D, np.nan_to_num(ys), f); t0 = time.time()
    ps = np.zeros(N, np.float32); ps[keep] = cps.get("soft/net", lambda: np.clip(reg(X[f], ys[f]).predict(X[keep]), 0, 1).astype(np.float32))
    pp = np.zeros(N, np.float32); pp[keep] = cps.get("soft/net-poisson", lambda: np.clip(reg(X[f], ys[f], "poisson").predict(X[keep]), 0, 1).astype(np.float32))
    pe = np.zeros(N, np.float32); pe[keep] = cps.get("soft/event", lambda: clf(X[f], ev[f]).predict_proba(X[keep])[:, 1].astype(np.float32))
    pb = np.zeros(N, np.float32); pb[keep] = cps.get("soft/yesno", lambda: clf(X[f], y[f]).predict_proba(X[keep])[:, 1].astype(np.float32))
    via = pb * float(ys[f & (y == 1)].mean())                                                         # the yes/no forecast read as an impairment
    C = column_features(M, D, A, ids, "sky"); has = np.isfinite(M["cloud_cover_low"][j, t])
    P = {"place-month-hour mean": cl, "yes/no forecast x mean impairment in fog": via, "trees on the soft target (squared error)": ps, "trees on the soft target (Poisson)": pp,
         "trees on the event x mean impairment in the event": pe * float(ys[f & (ev == 1)].mean())}
    if not a.skip_column and (f & has).sum() > 0.8 * f.sum():
        XC = np.concatenate([X, C], 1); pk = np.zeros(N, np.float32); pk[keep] = cpk.get("soft/net+sky", lambda: np.clip(reg(XC[f], ys[f], "poisson").predict(XC[keep]), 0, 1).astype(np.float32))
        P["trees on the soft target (Poisson) + sky"] = pk
    mse0 = float(np.mean((cl[e] - ys[e]) ** 2))
    soft = dict(hours=int(e.sum()), mean_target=round(float(ys[e].mean()), 5), share_any=round(float((ys[e] > 0.005).mean()), 4), share_event=round(float(ev[e].mean()), 4),
                old_label_followed=round(float(y[e].mean()), 4), mean_target_when_old_label_fog=round(float(ys[e & (y == 1)].mean()), 3),
                share_of_old_fog_reaching_event=round(float(ev[e & (y == 1)].mean()), 3), per_airport=stats, models={})
    for name, p in P.items():
        o = dict(skill=round(1 - float(np.mean((p[e] - ys[e]) ** 2)) / mse0, 3), rank_correlation=round(float(spearmanr(p[e], ys[e])[0]), 3))
        if ev[e].sum() >= 20:
            thr = V.best_threshold(p[u], ev[u]); o["event"] = dict(roc_auc=round(float(roc_auc_score(ev[e], p[e])), 3), avg_precision=round(float(average_precision_score(ev[e], p[e])), 3),
                                                                  **{q: V.scores(*V.contingency(p[e] >= thr, ev[e]))[q] for q in ("pod", "precision", "ets")})
        for lv in ((0.2, 0.4) if a.truth == "sensor" else ()):                # denser: fleet out of sight (~200 m), no stopping room (~110 m)
            el = (ys >= lv).astype(np.float32)
            if el[e].sum() >= 20 and el[u].sum() >= 5:
                thr = V.best_threshold(p[u], el[u]); o["event_%s" % str(lv).replace(".", "p")] = dict(base_rate=round(float(el[e].mean()), 4), roc_auc=round(float(roc_auc_score(el[e], p[e])), 3),
                    avg_precision=round(float(average_precision_score(el[e], p[e])), 3), **{q: V.scores(*V.contingency(p[e] >= thr, el[e]))[q] for q in ("pod", "precision", "ets")})
        soft["models"][name] = o; print("  soft %-42s skill %+.3f rank r %.3f event %s %s %s" % (name, o["skill"], o["rank_correlation"], o.get("event"), o.get("event_0p2", ""), o.get("event_0p4", "")), flush=True)
    if a.truth == "sensor":                                                # the two truths, hour by hour, where both exist
        Jr, _ = soft_labels(ids, nT, "reports"); both = np.isfinite(Jh) & np.isfinite(Jr); cmpd = {}
        for name, m in (("reports say under 1/4 mile (0.08+)", both & (Jr >= EVENT)), ("reports say 1/4-1 mile", both & (Jr > 0.005) & (Jr < EVENT)), ("reports say clear of fog", both & (Jr <= 0.005))):
            v = Jh[m]
            if v.size:
                cmpd[name] = dict(hours=int(v.size), sensor_median=round(float(np.median(v)), 3), sensor_share_0p2_or_more=round(float((v >= 0.2).mean()), 3),
                                  sensor_share_0p4_or_more=round(float((v >= 0.4).mean()), 3), sensor_share_under_0p08=round(float((v < EVENT).mean()), 3))
        soft["sensor_vs_reports"] = cmpd; print("  sensor vs reports:", cmpd, flush=True)
    out["soft target"] = soft; print("  soft target fitted and scored (%.0f s)" % (time.time() - t0), flush=True)
    if not a.quick:
        path = os.path.join(OUT, "fog_soft.json" if a.truth == "reports" else "fog_soft_sensor.json"); old = json.load(open(path)) if os.path.exists(path) else {}
        if a.skip_column and "column" in old:
            out["column"] = old["column"]                              # keep an earlier run's column result
        json.dump(out, open(path, "w"), indent=1)
    print("done in %.0f min" % ((time.time() - t00) / 60))


if __name__ == "__main__":
    main()
