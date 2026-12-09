"""An encoder-only transformer for lakeshore fog, against the hand-built logistic models of pooled_model.py.

    .venv/Scripts/python.exe research/lakes/lakeshore/encoder_model.py [--seeds 5] [--epochs 40]

The question: given the same airports, water temperatures and model forecasts, does a sequence model that reads the raw
hours (BERT-style: tokens in, a classification token out, no decoder) beat the logistic on hand-made physical features?

Tokens, one per hour, for the 12 hours up to the issue hour and the 3 hours ahead (15 tokens):
  observed part (zero ahead of the issue hour, flagged)  fog, log visibility, temperature change since the token,
                                                          dew-point depression, wind, rain, water minus air, and the
                                                          Saunders mixing excess over the water (LD.mixing_excess)
  forecast part (every token)                             log visibility, low and total cloud, wind, 925 hPa minus 2 m,
                                                          log mixing height, forecast temperature against the observed
                                                          one at issue, dew-point depression, water minus air, mixing excess
  time                                                    hour of day (sin, cos); day of year in the classification token
No site geography (the forward test of pooled_model.py found the pooled models transfer best without it).

Target and checks as pooled_model.py: fog at the airport in the next 3 h (visibility under 1 km or WMO 40-49, dry hours).
Training: every hour October-March before FORWARD at all seven sites (about four times the 4-9 am checks), the last
half-season held out for early stopping. Scored on exactly pooled_model's forward checks (4-9 am, 2025-07-01 on).
Controls on the same rows: persistence, climatology, pooled_model's in-domain logistic, and logistic and boosted trees
on the flattened tokens (same inputs and samples as the transformer, no attention): if those match the transformer,
the gain is the data, not the architecture.
Significance: block bootstrap of the Brier differences between models, resampling whole (site, day) and (site, week)
blocks of checks (fog comes in spells, so single checks are not independent).
Writes data/local/lakeshore/encoder_results.json and encoder_predictions.csv (every forward check, every model);
caches the samples in encoder_cache.pkl (rebuilt when any site file is newer).
"""
import argparse, csv, glob, json, math, os, pickle, sys
from datetime import datetime, timedelta

import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, ".."))
import pooled_model as PM                                # noqa: E402
import lake_fog_data as LD                               # noqa: E402

OUT = PM.OUT
H = timedelta(hours=1)
PAST, AHEAD = 12, 3
SITES = ["KBKL", "KBTV", "KDYT", "KFFC", "KMNM", "KRNT", "KSLB"]
VAL_FROM = "2025-01-01"                                  # early-stopping hold-out inside the training period
SEASON = (10, 11, 12, 1, 2, 3)
NAN = float("nan")


def lv(v):
    return math.log(max(min(v, 16000), 50))


def mix(T, Td, Tw):
    try:
        return LD.mixing_excess(T, Td, Tw)
    except Exception:
        return NAN


def site_samples(icao):
    """Token arrays (n, 15, f), the day-of-year pair (n, 2), targets, issue times, and whether each is a 4-9 am check."""
    S, F, A, W = PM.load(icao)
    keys = sorted(W)
    wk = np.array(keys, dtype="datetime64[s]") if keys else None

    def water(t):
        return PM.water_at(W, keys, t) if keys else NAN

    def ok(a):
        return a is not None and a["T"] is not None and a["Td"] is not None

    tok, doy, ys, ts = [], [], [], []
    for t in sorted(A):
        if t.month not in SEASON:
            continue
        a = A[t]; nxt = [A.get(t + k * H) for k in (1, 2, 3)]
        if not ok(a) or a["rain"] or any(x is None for x in nxt) or sum(x["rain"] for x in nxt) > 1:
            continue
        Tw = water(t)
        if not np.isfinite(Tw):
            continue
        T0 = a["T"]; rows = []
        for j in range(-PAST + 1, AHEAD + 1):
            u = t + j * H; o = A.get(u) if j <= 0 else None; fc = F.get(u, {})
            if ok(o):
                obs = [1.0, float(o["fog"]), lv(o["vis"] or 16000), T0 - o["T"], o["T"] - o["Td"], o["wind"] or 0.0, float(o["rain"]),
                       Tw - o["T"], mix(o["T"], o["Td"], Tw)]
            else:
                obs = [0.0] + [0.0] * 8
            fT, fTd = fc.get("temperature_2m"), fc.get("dew_point_2m")
            if fT is not None and fTd is not None and fc.get("visibility") is not None:
                fcv = [1.0, lv(fc["visibility"]), (fc.get("cloud_cover_low") or 0) / 100, (fc.get("cloud_cover") or 0) / 100,
                       fc.get("wind_speed_10m") or 0.0, (fc["temperature_925hPa"] - fT) if fc.get("temperature_925hPa") is not None else 0.0,
                       math.log(max(fc.get("boundary_layer_height") or 50, 10)), fT - T0, fT - fTd, Tw - fT, mix(fT, fTd, Tw)]
            else:
                fcv = [0.0] * 11
            rows.append(obs + fcv + [math.sin(2 * math.pi * u.hour / 24), math.cos(2 * math.pi * u.hour / 24), float(j > 0)])
        if rows[PAST - 1][9] == 0.0:                                 # no forecast at the issue hour
            continue
        d = t.timetuple().tm_yday
        tok.append(rows); doy.append([math.sin(2 * math.pi * d / 365.25), math.cos(2 * math.pi * d / 365.25)])
        ys.append(int(any(x["fog"] for x in nxt if not x["rain"]))); ts.append(t)
    X = np.nan_to_num(np.array(tok, dtype=np.float32), nan=0.0)
    return X, np.array(doy, dtype=np.float32), np.array(ys, dtype=np.float32), ts


class Encoder(nn.Module):
    def __init__(self, nf, d=32, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(nf, d); self.pos = nn.Parameter(torch.zeros(1, PAST + AHEAD + 1, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d)); self.doy = nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers); self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.normal_(self.pos, std=0.02); nn.init.normal_(self.cls, std=0.02)

    def forward(self, x, doy):
        c = self.cls.expand(len(x), -1, -1) + self.doy(doy)[:, None]
        h = self.enc(torch.cat([c, self.inp(x)], 1) + self.pos)
        return self.head(h[:, 0]).squeeze(-1)


def train(Xtr, Dtr, ytr, Xva, Dva, yva, seed, epochs, log):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Encoder(Xtr.shape[-1]); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss(); best, state, bad = 1e9, None, 0
    Xt, Dt, yt = map(torch.from_numpy, (Xtr, Dtr, ytr)); Xv, Dv = torch.from_numpy(Xva), torch.from_numpy(Dva)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(yt))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]; opt.zero_grad(); lossf(m(Xt[b], Dt[b]), yt[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pv = torch.sigmoid(m(Xv, Dv)).numpy()
        bv = PM.brier(pv, yva)
        if bv < best - 1e-6:
            best, state, bad = bv, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
        if bad >= 6:
            break
    log("    seed %d: %d epochs, validation Brier %.5f" % (seed, ep + 1, best))
    m.load_state_dict(state); m.eval()
    return m


def predict(models, X, D):
    with torch.no_grad():
        Xt, Dt = torch.from_numpy(X), torch.from_numpy(D)
        return np.mean([torch.sigmoid(m(Xt, Dt)).numpy() for m in models], 0)


def bootstrap(P, y, blocks, pairs, n=4000, seed=0):
    """For each (a, b): Brier(a) - Brier(b) on all checks, its 95% interval and the share of resamples where b is better."""
    rng = np.random.default_rng(seed); ub, inv = np.unique(blocks, return_inverse=True)
    se = {k: (P[k] - y) ** 2 for k in P}; cnt = np.bincount(inv)
    sums = {k: np.bincount(inv, weights=v) for k, v in se.items()}; out = {}
    draws = rng.integers(0, len(ub), size=(n, len(ub)))
    w = np.stack([np.bincount(d, minlength=len(ub)) for d in draws])            # times each block is drawn
    N = w @ cnt
    for a, b in pairs:
        d = (w @ (sums[a] - sums[b])) / N
        full = float(np.mean(se[a] - se[b]))
        out["%s - %s" % (a, b)] = dict(diff=round(full, 5), lo=round(float(np.percentile(d, 2.5)), 5), hi=round(float(np.percentile(d, 97.5)), 5),
                                       share_b_better=round(float(np.mean(d > 0)), 3))
    return out


def samples_cached():
    cache = os.path.join(OUT, "encoder_cache.pkl")
    newest = max(os.path.getmtime(f) for s in SITES for f in glob.glob(os.path.join(OUT, s, "*")))
    if os.path.exists(cache) and os.path.getmtime(cache) > max(newest, os.path.getmtime(os.path.abspath(__file__)), os.path.getmtime(PM.__file__)):
        return pickle.load(open(cache, "rb"))
    data, checks = {}, {}
    for s in SITES:
        data[s] = site_samples(s); checks[s] = PM.checks(s)
    pickle.dump((data, checks), open(cache, "wb"))
    return data, checks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    data, checks = samples_cached()
    for s in SITES:
        print("%s: %d hourly samples (fog %.1f%%), %d checks" % (s, len(data[s][2]), 100 * data[s][2].mean(), len(checks[s])))
    # standardise on the training period, continuous columns only (flags and sin/cos left alone)
    tr_mask = {s: np.array([t.isoformat() < PM.FORWARD for t in data[s][3]]) for s in SITES}
    va_mask = {s: np.array([VAL_FROM <= t.isoformat() < PM.FORWARD for t in data[s][3]]) for s in SITES}
    Xall = np.concatenate([data[s][0][tr_mask[s] & ~va_mask[s]] for s in SITES])
    cont = [2, 3, 4, 5, 7, 8, 10, 13, 14, 15, 16, 17, 18, 19]
    mu = Xall[..., cont].reshape(-1, len(cont)).mean(0); sd = Xall[..., cont].reshape(-1, len(cont)).std(0) + 1e-6

    def norm(X):
        X = X.copy(); X[..., cont] = (X[..., cont] - mu) / sd; return X

    def part(mask_of):
        return (np.concatenate([norm(data[s][0][mask_of[s]]) for s in SITES]), np.concatenate([data[s][1][mask_of[s]] for s in SITES]),
                np.concatenate([data[s][2][mask_of[s]] for s in SITES]))

    fit = {s: tr_mask[s] & ~va_mask[s] for s in SITES}
    Xtr, Dtr, ytr = part(fit); Xva, Dva, yva = part(va_mask)
    print("training %d samples (fog %.1f%%), early-stopping %d" % (len(ytr), 100 * ytr.mean(), len(yva)))
    models = [train(Xtr, Dtr, ytr, Xva, Dva, yva, k, args.epochs, print) for k in range(args.seeds)]
    nparams = sum(p.numel() for p in models[0].parameters())

    # controls on the same inputs and samples, flattened (train + early-stopping period together, as no early stopping)
    Xflat = np.concatenate([Xtr, Xva]).reshape(len(ytr) + len(yva), -1); Dflat = np.concatenate([Dtr, Dva])
    Yflat = np.concatenate([ytr, yva]); Zflat = np.hstack([Xflat, Dflat])
    sf = PM.Std().fit(Zflat); lg = PM.logit_fit(sf(Zflat), Yflat, C=0.1)
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=400, min_samples_leaf=60, l2_regularization=1.0).fit(Zflat, Yflat)

    res, allp = {}, {k: [] for k in ("y", "persistence", "climatology", "logistic_features", "logistic_tokens", "trees_tokens", "encoder")}
    keys = []
    for s in SITES:
        idx = {t: i for i, t in enumerate(data[s][3])}
        R = [r for r in checks[s] if r["t"] >= PM.FORWARD and datetime.fromisoformat(r["t"]) in idx]
        if len(R) < 100:
            continue
        ii = np.array([idx[datetime.fromisoformat(r["t"])] for r in R])
        X, D = norm(data[s][0][ii]), data[s][1][ii]; y = np.array([r["y"] for r in R], dtype=float)
        assert np.array_equal(y, data[s][2][ii]), s                  # the same target both ways
        old = [r for r in checks[s] if r["t"] < PM.FORWARD]
        other_old = [r for o in SITES if o != s for r in checks[o] if r["t"] < PM.FORWARD]
        Xh = np.vstack([PM.mat(other_old, PM.DYN), PM.mat(old, PM.DYN)]); Yh = np.array([r["y"] for r in other_old + old]); sh = PM.Std().fit(Xh)
        Z = np.hstack([X.reshape(len(X), -1), D])
        p = dict(persistence=np.array([r["now"] for r in R], float), climatology=np.full(len(y), np.mean([r["y"] for r in old])),
                 logistic_features=PM.logit_fit(sh(Xh), Yh).predict_proba(sh(PM.mat(R, PM.DYN)))[:, 1],
                 logistic_tokens=lg.predict_proba(sf(Z))[:, 1], trees_tokens=gb.predict_proba(Z)[:, 1], encoder=predict(models, X, D))
        res[s] = dict(test_checks=len(y), test_fog=round(float(y.mean()), 3), **{k: round(PM.brier(v, y), 4) for k, v in p.items()})
        allp["y"].append(y); [allp[k].append(v) for k, v in p.items()]; keys += [(s, r["t"]) for r in R]
        print("%s n=%4d fog %4.1f%% | " % (s, len(y), 100 * y.mean()) + " ".join("%s %.4f" % (k, res[s][k]) for k in p))
    y = np.concatenate(allp["y"]); pooled = {k: round(PM.brier(np.concatenate(v), y), 5) for k, v in allp.items() if k != "y"}
    ref = pooled["persistence"]; skill = {k: round(1 - v / ref, 3) for k, v in pooled.items()}
    print("all sites:", pooled); print("skill against persistence:", skill)
    P = {k: np.concatenate(v) for k, v in allp.items() if k != "y"}
    day = np.array(["%s %s" % (s, t[:10]) for s, t in keys])
    week = np.array(["%s %s" % (s, (datetime.fromisoformat(t).date().toordinal() - 1) // 7) for s, t in keys])
    pairs = [("logistic_features", "trees_tokens"), ("logistic_features", "encoder"), ("logistic_features", "logistic_tokens"),
             ("encoder", "trees_tokens"), ("logistic_tokens", "encoder"), ("logistic_tokens", "trees_tokens")]
    sig = dict(day_blocks=bootstrap(P, y, day, pairs), week_blocks=bootstrap(P, y, week, pairs),
               n_days=int(len(set(day))), n_weeks=int(len(set(week))))
    loso = {}                                                    # leave one site out: does the ranking hold without each site?
    sites_arr = np.array([s for s, _ in keys])
    for s in SITES:
        m = sites_arr != s
        if m.sum() < len(m):
            loso[s] = {k: round(1 - PM.brier(v[m], y[m]) / PM.brier(P["persistence"][m], y[m]), 3) for k, v in P.items() if k != "persistence"}
    sig["skill_without_site"] = loso
    for kind in ("day_blocks", "week_blocks"):
        print(kind, "(%d blocks)" % sig["n_days" if kind == "day_blocks" else "n_weeks"])
        for k, v in sig[kind].items():
            print("   %-40s %+.5f  [%+.5f, %+.5f]  second better in %.1f%%" % (k, v["diff"], v["lo"], v["hi"], 100 * v["share_b_better"]))
    with open(os.path.join(OUT, "encoder_predictions.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["site", "time_local", "y"] + list(P))
        for i, (s, t) in enumerate(keys):
            wr.writerow([s, t, int(y[i])] + ["%.5f" % P[k][i] for k in P])
    json.dump(dict(design=dict(past_hours=PAST, ahead_hours=AHEAD, tokens=PAST + AHEAD, features_per_token=int(Xtr.shape[-1]),
                               parameters=int(nparams), seeds=args.seeds, train_samples=int(len(ytr)), early_stop_samples=int(len(yva)),
                               forward_from=PM.FORWARD, early_stop_from=VAL_FROM),
                   all_sites=dict(brier=pooled, skill_vs_persistence=skill, checks=int(len(y)), fog=round(float(y.mean()), 4)), significance=sig, sites=res),
              open(os.path.join(OUT, "encoder_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
