"""Our fog models on a published benchmark, scored exactly as published: Ankara Esenboga (LTAC), fog = visibility < 1000 m.

    .venv/Scripts/python.exe research/lakes/camnet/bench_ltac.py [--quick]

Why (user, 2026-12-11): compare our models with existing ones apples for apples. Published fog scores come from other
places, fog definitions, leads and test years, so the only fair comparison is to run our method on a published
benchmark's own record, target, split and scores. The benchmark: github.com/AtaSakik/esenboga-fog-nowcasting (thirteen
techniques, 2005-2026 reports, test seasons 2022/23-2025/26, CSI at a threshold chosen on validation seasons; README
and results/tables/scores_all.csv). Its protocol, followed here:
  grid      30-min slots at HH:20 and HH:50 UTC; the state at slot t is the latest report in (t - 29 min, t]
  fog       prevailing visibility < 1000 m (decoded here from the report text; CAVOK = 10 km)
  target    fog at t + h, h = 1..6 h (state at the valid slot, same rule)
  split     by issue time: fit 2005-01..2019-06, validation 2019-07..2022-06 (threshold: highest CSI on a 0.02..0.90
            grid), test 2022-07..2026-06, every month ("all" season)
  scores    POD, FAR, CSI, HSS, SEDI, PR-AUC, ROC-AUC, BSS against P(fog | month, UTC hour of the valid time) from the
            fit years; onset = fog at t after four clear slots (2 h), dissipation = clear at t after two fog slots, a
            hit when the forecast issued h hours before is above (onset) or below (dissipation) the threshold
Our method (as net-gbt in fog_network_ml.py): boosted trees on the place's own readings, with
and without the neighbouring airports (each neighbour's fog, visibility, dew-point depression, wind, cloud base and
their changes; shares of the network in fog near and far; distance to the nearest fog; new fog in the last hour), each
with net-gbt's fixed settings and with settings chosen on the validation seasons from three (the benchmark tuned its own).
The neighbours: every station within 260 km in IEM's Turkey network with a record from 2005: LTAB, LTAD, LTAE (30-37 km),
LTAL, LTAV, LTAS, LTAZ, LTBI, LTBY, LTAN, LTAP (150-240 km). Data: fetch_metar.py --out benchmarks/ltac.
Check of the rebuilt labels: persistence must reproduce the published 0.652 / 0.458 / 0.321 / 0.230 / 0.168 / 0.129.
Writes data/local/benchmarks/ltac/bench_ltac.json.
"""
import argparse, csv, glob, gzip, json, math, os, re, sys, time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import resources as R  # noqa: E402

ROOT = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
DATA = os.path.join(ROOT, "data", "local", "benchmarks", "ltac")
TARGET = "LTAC"
POS = {"LTAC": (40.1281, 32.9951), "LTAB": (39.9498, 32.6886), "LTAD": (40.0789, 32.5656), "LTAE": (40.0788, 32.5656), "LTAL": (41.3142, 33.7958),
       "LTAV": (39.4514, 31.3653), "LTAS": (41.5065, 32.0886), "LTAZ": (38.7719, 34.5345), "LTBI": (39.7841, 30.5821), "LTBY": (39.8099, 30.5194),
       "LTAN": (37.9790, 32.5619), "LTAP": (40.8294, 35.5220)}
NEIGH = ["LTAB", "LTAD", "LTAE", "LTAL", "LTAV", "LTAS", "LTAZ", "LTBI", "LTBY", "LTAN", "LTAP"]
T0 = np.datetime64("2005-01-01T00:20"); STEP = 30                    # minutes
TRAIN_END, VALID_END, TEST_END = np.datetime64("2019-07-01"), np.datetime64("2022-07-01"), np.datetime64("2026-07-01")
HORIZONS = [1, 2, 3, 4, 5, 6]
PUBLISHED = {  # results/tables/scores_all.csv, fog, test, all seasons: (best technique, its CSI, LightGBM CSI, persistence CSI)
    1: ("ensemble / LightGBM", 0.729, 0.729, 0.652), 2: ("LightGBM", 0.544, 0.544, 0.458), 3: ("LSTM", 0.472, 0.467, 0.321),
    4: ("LightGBM", 0.384, 0.384, 0.230), 5: ("LightGBM", 0.346, 0.346, 0.168), 6: ("ensemble", 0.341, 0.297, 0.129)}
PUBLISHED_ONSET = {1: (0.104, 0.125), 3: (0.021, 0.062), 6: (0.229, 0.208)}          # share of onsets flagged: ensemble, LightGBM
PUBLISHED_DISSIP = {1: (0.295, 0.341), 3: (0.591, 0.523), 6: (0.682, 0.659)}
WIND = re.compile(r"^(\d{3}|VRB)\d{2,3}(G\d{2,3})?(KT|MPS)$"); VARW = re.compile(r"^\d{3}V\d{3}$"); VIS = re.compile(r"^(\d{4})(NDV)?$")


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def vis_from_text(m):
    """Prevailing visibility (m) from the report: the 4-digit group (or CAVOK) after the wind; NaN if absent."""
    tok = m.split()
    for i, t in enumerate(tok):
        if WIND.match(t):
            j = i + 1
            if j < len(tok) and VARW.match(tok[j]):
                j += 1
            if j < len(tok):
                if tok[j] == "CAVOK":
                    return 10000.0
                v = VIS.match(tok[j])
                if v:
                    return min(float(v.group(1)), 10000.0)
            return math.nan
    return math.nan


def load_station(sid):
    """Reports of one station: times (minutes since T0) and readings, original reports only, sorted."""
    rows = []
    for fn in sorted(glob.glob(os.path.join(DATA, "%s_*.csv.gz" % sid))):
        with gzip.open(fn, "rt", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                m = r.get("metar") or ""
                if "IEM_DS3505" in m:
                    continue
                t = (np.datetime64(r["valid"].replace(" ", "T")) - T0).astype("timedelta64[m]").astype(np.int64)
                v = vis_from_text(m)
                if not np.isfinite(v):
                    v = f(r["vsby"]) * 1609.344 if f(r["vsby"]) == f(r["vsby"]) else math.nan
                T = (f(r["tmpf"]) - 32) / 1.8; Td = (f(r["dwpf"]) - 32) / 1.8
                if Td > T + 0.5:
                    Td = math.nan
                ceil = math.nan; low = 0.0
                for k in (1, 2, 3):
                    c = r.get("skyc%d" % k) or ""; h = f(r.get("skyl%d" % k))
                    if c in ("BKN", "OVC", "VV ", "VV") and math.isnan(ceil) and h == h:
                        ceil = h
                    if c in ("BKN", "OVC", "VV ", "VV", "SCT", "FEW") and h == h and h <= 1000:
                        low = max(low, {"FEW": 0.25, "SCT": 0.5, "BKN": 0.75}.get(c, 1.0))
                wx = r.get("wxcodes") or ""
                rows.append((t, v, T, Td, f(r["sknt"]), f(r["drct"]), ceil, low, float("FG" in wx and not re.search(r"(BC|MI|PR|VC)FG", wx)),
                             float("BR" in wx), float(bool(re.search(r"(RA|DZ|SN|SG|PL|GR|GS)", wx)))))
    a = np.array(sorted(rows), float)
    return a[np.r_[True, np.diff(a[:, 0]) > 0]] if len(a) else a                   # one report per minute


def on_grid(a, n, window):
    """State on the slot grid: the latest report in (t - window, t], NaN where none."""
    t = T0_MIN + np.arange(n) * STEP
    idx = np.searchsorted(a[:, 0], t, side="right") - 1
    ok = (idx >= 0) & (t - a[np.clip(idx, 0, None), 0] < window)
    out = np.full((n, a.shape[1] - 1), np.nan, np.float32); out[ok] = a[idx[ok], 1:]
    return out


T0_MIN = 0


def lagged(x, k):
    """x at k slots earlier (NaN before the start)."""
    out = np.full_like(x, np.nan); out[k:] = x[:-k]
    return out


def features(G, n_slots):
    """Our own-place inputs from a station's grid G: columns vis, T, Td, wind, dir, ceil, low, fg, br, precip."""
    vis, T, Td, w, d, ceil, low, fg, br, pr = [G[:, i] for i in range(10)]
    lv = np.log10(np.clip(vis, 10, 10000)); dpd = T - Td; fog = (vis < 1000).astype(np.float32); fog[~np.isfinite(vis)] = np.nan
    u = -w * np.sin(np.radians(d)); v = -w * np.cos(np.radians(d)); lc = np.log10(np.clip(np.nan_to_num(ceil, nan=20000), 50, 20000))
    cols = [lv, fog, T, Td, dpd, w, u, v, (w <= 2).astype(np.float32), lc, low, fg, br, pr]
    for k in (2, 6, 12):                                           # 1, 3, 6 h changes
        cols += [T - lagged(T, k), Td - lagged(Td, k), dpd - lagged(dpd, k), lv - lagged(lv, k), w - lagged(w, k)]
    win = lambda x, k, fn: fn(np.stack([lagged(x, j) if j else x for j in range(k)]), axis=0)      # noqa: E731
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cols += [win(dpd, 12, np.nanmin), win(lv, 6, np.nanmin), win(lv, 12, np.nanmin), win(fog, 12, np.nanmean), win(fog, 48, np.nanmean),
                     win(T, 24, np.nanmax) - T, win(pr, 24, np.nanmean)]
    last = np.where(fog == 1, np.arange(n_slots), -1).astype(float); last = np.maximum.accumulate(last)
    cols.append(np.where(last >= 0, np.minimum((np.arange(n_slots) - last) / 2, 72), 72))
    return np.column_stack(cols).astype(np.float32), fog


CONFIGS = {"fixed": dict(max_depth=4, learning_rate=0.08, max_iter=250, min_samples_leaf=80),        # net-gbt's settings, as used at Puget Sound
           "deeper": dict(max_depth=6, learning_rate=0.05, max_iter=500, min_samples_leaf=40),
           "deepest": dict(max_depth=8, learning_rate=0.04, max_iter=800, min_samples_leaf=20)}


def clf(X, y, cfg="fixed"):
    R.guard(); R.apply_threads()
    return HistGradientBoostingClassifier(l2_regularization=1.0, early_stopping=False, random_state=0, **CONFIGS[cfg]).fit(X, y)


def cat_scores(yhat, y):
    a = int((yhat & (y == 1)).sum()); b = int((yhat & (y == 0)).sum()); c = int((~yhat & (y == 1)).sum()); d = int((~yhat & (y == 0)).sum()); n = a + b + c + d
    H = a / max(a + c, 1); F = b / max(b + d, 1); far = b / max(a + b, 1); csi = a / max(a + b + c, 1)
    exp = ((a + b) * (a + c) + (c + d) * (b + d)) / max(n * n, 1); hss = ((a + d) / max(n, 1) - exp) / max(1 - exp, 1e-9)
    sedi = None
    if 0 < H < 1 and 0 < F < 1:
        sedi = (math.log(F) - math.log(H) - math.log(1 - F) + math.log(1 - H)) / (math.log(F) + math.log(H) + math.log(1 - F) + math.log(1 - H))
    P = 1 - far
    return dict(POD=round(H, 3), FAR=round(far, 3), precision=round(P, 3), F1=round(2 * P * H / (P + H), 3) if P + H else 0.0, CSI=round(csi, 3),
                HSS=round(hss, 3), SEDI=None if sedi is None else round(sedi, 3), hits=a, false_alarms=b, misses=c)


def best_threshold(p, y):
    grid = np.linspace(0.02, 0.9, 89); vals = [cat_scores(p >= t, y)["CSI"] for t in grid]
    return float(grid[int(np.argmax(vals))])


def day_boot(fn, days, n=500, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(days); pos = {d: np.where(days == d)[0] for d in u}; vals = []
    for _ in range(n):
        idx = np.concatenate([pos[d] for d in rng.choice(u, len(u))]); vals.append(fn(idx))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true", help="horizons 1 and 3 only")
    a = ap.parse_args(); t00 = time.time(); R.start("bench_ltac", need_gb=2.5)
    st = {s: load_station(s) for s in [TARGET] + NEIGH}
    st = {s: v for s, v in st.items() if len(v)}
    end = int(max(v[-1, 0] for v in st.values())); n = end // STEP + 7 * 2 * 6
    times = T0 + np.arange(n) * np.timedelta64(STEP, "m")
    print("reports: " + ", ".join("%s %d" % (s, len(v)) for s, v in st.items()) + " (%.0f s)" % (time.time() - t00), flush=True)
    own, fog = features(on_grid(st[TARGET], n, 30), n)              # the published rule: latest report in (t - 29 min, t]
    nb_names = [s for s in NEIGH if s in st]; nb = []; nfog = []
    km = {s: math.hypot((POS[s][1] - POS[TARGET][1]) * 111.2 * math.cos(math.radians(40.1)), (POS[s][0] - POS[TARGET][0]) * 111.2) for s in nb_names}
    for s in nb_names:
        Fs, fs = features(on_grid(st[s], n, 61), n)                  # neighbours: latest report within the hour
        nb.append(Fs[:, [0, 1, 4, 5, 6, 7, 9, 10, 17, 22]]); nfog.append(fs)   # log vis, fog, dew-point depression, wind, u, v, ceiling, low cloud, log vis change 1 h and 3 h
    nfog = np.stack(nfog, 1); have = np.isfinite(nfog); nf = np.nan_to_num(nfog)
    near = np.array([km[s] < 60 for s in nb_names]); dist = np.array([km[s] for s in nb_names])
    new = np.nan_to_num(nfog - np.vstack([np.full((2, len(nb_names)), np.nan), nfog[:-2]])) > 0
    summ = np.column_stack([(nf * near).sum(1) / np.clip((have * near).sum(1), 1, None), (nf * ~near).sum(1) / np.clip((have * ~near).sum(1), 1, None),
                            np.log10(np.where(nf > 0, dist[None], 999).min(1) + 1), (new * near).sum(1), (new * ~near).sum(1)]).astype(np.float32)
    lt = (times - np.timedelta64(0, "m")).astype("datetime64[m]").astype(np.int64) / 60.0 + POS[TARGET][1] / 15   # local solar hours since epoch
    hr = lt % 24; doy = ((times - times.astype("datetime64[Y]")).astype("timedelta64[D]").astype(int) + 1).astype(float)
    tfe = np.column_stack([np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24), np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]).astype(np.float32)
    X = {"ours, own station": np.concatenate([own, tfe], 1), "ours, + network": np.concatenate([own, tfe, summ] + nb, 1)}
    split = np.where(times < TRAIN_END, 0, np.where(times < VALID_END, 1, np.where(times < TEST_END, 2, 3)))
    month = times.astype("datetime64[M]").astype(int) % 12 + 1; uhour = (times.astype("datetime64[h]").astype(int)) % 24
    days = times.astype("datetime64[D]").astype(int)
    prev4 = np.stack([lagged(fog, k) for k in range(1, 5)], 1); prev2 = np.stack([lagged(fog, k) for k in range(1, 3)], 1)
    onset = (fog == 1) & (prev4 == 0).all(1); dissip = (fog == 0) & (prev2 == 1).all(1)
    out = dict(benchmark="github.com/AtaSakik/esenboga-fog-nowcasting (test seasons 2022/23-2025/26, fog = visibility < 1000 m)",
               neighbours={s: round(km[s]) for s in nb_names}, label_check={}, results={})
    ok_vis = np.isfinite(own[:, 0])
    te_all = split == 2
    out["label_check"]["test_slots_with_fog_now"] = int(np.nansum(fog[te_all & ok_vis])); out["label_check"]["test_slots"] = int((te_all & ok_vis).sum())
    out["label_check"]["published"] = "446 fog slots of 70,073 in test (key_numbers.json)"
    cp = R.Checkpoint("bench_ltac", dict(n=n, reports={s: len(v) for s, v in st.items()}, features=[x.shape[1] for x in X.values()]))
    for h in ([1, 3] if a.quick else HORIZONS):
        k = 2 * h; y = np.full(n, np.nan, np.float32); y[:-k] = fog[k:]
        m = ok_vis & np.isfinite(y); tr, va, te = m & (split == 0), m & (split == 1), m & (split == 2)
        clim_key = ((month * 100 + uhour)[np.r_[np.arange(k, n), np.full(k, n - 1)]])           # month and UTC hour of the valid time
        rate = {}; base = y[tr].mean()
        for kk in np.unique(clim_key[tr]):
            rate[kk] = y[tr][clim_key[tr] == kk].mean()
        clim = np.array([rate.get(kk, base) for kk in clim_key], np.float32)
        res = {}; P = {"persistence": fog.copy()}; tuned_pick = {}
        for name, Xm in X.items():
            keep = va | te; got = {}
            for cfg in CONFIGS:
                p = np.zeros(n, np.float32)
                p[keep] = cp.get("%s/%s/%dh" % (name, cfg, h), lambda: clf(Xm[tr], y[tr], cfg).predict_proba(Xm[keep])[:, 1].astype(np.float32))
                got[cfg] = p
            P[name] = got["fixed"]                                     # our model as it is
            pick = max(CONFIGS, key=lambda c_: average_precision_score(y[va], got[c_][va]))   # settings chosen on the validation seasons, as the benchmark tuned its own
            P[name + ", tuned on validation"] = got[pick]; tuned_pick[name] = pick
        for name, p in P.items():
            thr = 0.5 if name == "persistence" else best_threshold(p[va], y[va]); yhat = p >= thr
            o = dict(threshold=round(thr, 2), test_slots=int(te.sum()), base_rate=round(float(y[te].mean()), 4), **cat_scores(yhat[te], y[te]))
            if name != "persistence":
                o["PR_AUC"] = round(float(average_precision_score(y[te], p[te])), 3); o["ROC_AUC"] = round(float(roc_auc_score(y[te], p[te])), 3)
                o["BSS"] = round(1 - float(np.mean((p[te] - y[te]) ** 2)) / float(np.mean((clim[te] - y[te]) ** 2)), 3)
                ye, ce, de = y[te], (p[te] >= thr), days[te]
                o["CSI_ci95"] = day_boot(lambda i: cat_scores(ce[i], ye[i])["CSI"], de)
                pe_ = fog[te] == 1
                o["CSI_minus_persistence_ci95"] = day_boot(lambda i: cat_scores(ce[i], ye[i])["CSI"] - cat_scores(pe_[i], ye[i])["CSI"], de)
            for kind, ev, want in (("onsets_flagged", onset, 1), ("dissipations_flagged", dissip, 0)):
                vt = np.where(ev & (split == 2))[0]; iss = vt - k; iss = iss[(iss >= 0) & (split[iss] == 2) & ok_vis[iss]]
                o[kind] = dict(n=int(len(iss)), share=round(float(((p[iss] >= thr) == want).mean()), 3) if len(iss) else None)
            res[name] = o
        res["tuned_settings"] = tuned_pick
        pub = PUBLISHED[h]
        res["published"] = dict(best=pub[0], best_CSI=pub[1], LightGBM_CSI=pub[2], persistence_CSI=pub[3],
                                onsets_flagged_ens_lgbm=PUBLISHED_ONSET.get(h), dissipations_flagged_ens_lgbm=PUBLISHED_DISSIP.get(h))
        out["results"]["+%d h" % h] = res
        print("+%d h: persistence CSI %.3f (published %.3f) | own %.3f, tuned %.3f | +network %.3f, tuned %.3f | published best %.3f (%s), LightGBM %.3f  (%.0f s)" % (
            h, res["persistence"]["CSI"], pub[3], res["ours, own station"]["CSI"], res["ours, own station, tuned on validation"]["CSI"], res["ours, + network"]["CSI"],
            res["ours, + network, tuned on validation"]["CSI"], pub[1], pub[0], pub[2], time.time() - t00), flush=True)
        json.dump(out, open(os.path.join(DATA, "bench_ltac%s.json" % ("_quick" if a.quick else "")), "w"), indent=1)
    print("done in %.1f min" % ((time.time() - t00) / 60), flush=True)


if __name__ == "__main__":
    main()
