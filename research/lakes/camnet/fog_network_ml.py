"""Can fog at one place be forecast from visibility drops at others? Several learners on the Puget Sound airport network.

    .venv/Scripts/python.exe research/lakes/camnet/fog_network_ml.py [--no-nn] [--epochs 6]

Why (user, 2026-12-08): use a network of sensors (in the end ~500 traffic cameras, relay/cam_network.py) to alert a place
that fog is coming, by proper machine learning rather than one rule, and then see whether physics helps. The cameras have
no history yet, so this is run on the sensors that do: the airports' visibility reports (fetch_airports.py), 2018 on.
The code takes any set of nodes with positions, so the cameras join as nodes when their record is long enough.

Setup. Hourly bins (UTC). A node is in fog in an hour if any report has FG, or visibility under 5/8 mile without rain or
snow. Samples: every September-March hour at every node that is NOT in fog now; targets: fog there within 1, 2, 3 hours.
Split by time, the same for every model: fit to 2024-06, tune on 2024-07..2025-06 (early stopping, alert threshold),
test on 2025-07 on.
Two regimes for what the target place has:
  A  its own visibility and cloud base as well as temperature, dew point and wind (an airport)
  B  temperature, dew point and wind only (a home weather station, as at the lake): its visibility is never an input
Models (inputs from inputs.py since 2026-12-11: own = the place's readings + the longer single-station memory without
pressure; every network model also gets the model sky over the place):
  clim      fog rate by node, month and local hour (training years)
  own-lr    logistic on the place's own readings
  own-gbt   boosted trees on the same
  net-lr    + hand-made network summaries (share of nodes in fog, distance-weighted share, nearest fog, new onsets...)
  net-gbt   boosted trees on own + summaries + the NEAR nearest neighbours' readings with distance, bearing and height
  net-attn  an encoder-only transformer over the nodes (one token per node with its readings and position relative to
            the target; the target's token is read out): attention learns which neighbours matter (--no-nn skips it)
  phys-gbt  net-gbt + physics terms: hours to saturation by Brunt's sqrt-of-time cooling, the arrival time of fog from
            upwind nodes (distance along the wind / wind speed), the cloud base's time to ground at its rate of fall
  near-lr   the simple rule as a baseline: a logistic on how near and how widespread fog already is
Scores: verify.py (base rate, ROC area, average precision and its lift, Brier parts, the alert's ETS / Peirce / SEDI,
onsets warned and alert episodes), from the saved predictions (fog_network_pred.npz). Day-block bootstrap of Brier differences.
Leave-one-node-out (regime U: B with every model refitted without the place, scored against the other places'
climatology): fog at a place the model never saw.
Writes data/local/camnet/fog_network_ml.json.
"""
import argparse, csv, glob, gzip, json, math, os, sys
from datetime import datetime, timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, "..", "lakeshore"))
ROOT = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet")
T0 = datetime(2018, 1, 1)
LEADS = (1, 2, 3)
NEAR = 8
TRAIN_END, TUNE_END = datetime(2024, 7, 1), datetime(2025, 7, 1)
NAN = np.nan
AIRPORTS, TZ, LAT = "airports", 8, 47.5     # the region: folder under data/local/camnet, hours behind UTC, latitude (fog_spacing.py sets Iowa's)
MIN_COVER, MIN_FOG_HOURS = 0.5, 150         # a node needs this share of hours reported and fog hours (network_live.py sets 0 for a 3-day window)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def load():
    S = json.load(open(os.path.join(OUT, AIRPORTS, "stations.json")))
    nT = int((datetime.utcnow() - T0).total_seconds() // 3600) + 1
    ids = []; A = {}
    for sid in sorted(S):
        files = sorted(glob.glob(os.path.join(OUT, AIRPORTS, sid + "_*.csv.gz")))
        if not files:
            continue
        a = dict(fog=np.full(nT, NAN), vis=np.full(nT, NAN), T=np.full(nT, NAN), Td=np.full(nT, NAN), w=np.full(nT, NAN), d=np.full(nT, NAN), ceil=np.full(nT, NAN),
                 wet=np.full(nT, NAN), br=np.full(nT, NAN), p=np.full(nT, NAN))
        n = 0
        for p in files:
            for r in csv.DictReader(gzip.open(p, "rt")):
                try:
                    t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M")        # UTC (fetch_airports.py asks IEM for UTC)
                except (ValueError, KeyError):
                    continue
                k = int((t - T0).total_seconds() // 3600)
                if not 0 <= k < nT:
                    continue
                wx = r["wxcodes"] if r["wxcodes"] != "M" else ""; vis = f(r["vsby"])
                wet = any(c in wx for c in ("RA", "SN", "DZ", "PL", "GR", "UP"))
                fg = ("FG" in wx and "BCFG" not in wx and "MIFG" not in wx and "VCFG" not in wx) or (vis == vis and vis < 0.625 and not wet)
                if vis == vis or wx:
                    a["fog"][k] = max(a["fog"][k], float(fg)) if a["fog"][k] == a["fog"][k] else float(fg)
                if vis == vis:
                    a["vis"][k] = min(a["vis"][k], vis) if a["vis"][k] == a["vis"][k] else vis
                if vis == vis or wx:
                    a["wet"][k] = max(np.nan_to_num(a["wet"][k]), float(wet)); a["br"][k] = max(np.nan_to_num(a["br"][k]), float("BR" in wx))
                for key, col in (("T", "tmpf"), ("Td", "dwpf"), ("w", "sknt"), ("d", "drct")):
                    v = f(r[col])
                    if v == v:
                        a[key][k] = v
                c = math.inf
                for cc, ll in (("skyc1", "skyl1"), ("skyc2", "skyl2"), ("skyc3", "skyl3")):
                    if r.get(cc) in ("BKN", "OVC", "VV ", "VV") and f(r.get(ll)) == f(r.get(ll)):
                        c = min(c, f(r[ll]))
                if r.get("skyc1") not in (None, "M", ""):
                    c = min(c, 12000.0); a["ceil"][k] = min(a["ceil"][k], c) if a["ceil"][k] == a["ceil"][k] else c
                n += 1
        for p in sorted(glob.glob(os.path.join(OUT, "airports_pressure", sid + "_*.csv.gz"))):      # altimeter setting, hPa (fetch_metar.py --fields "alti mslp")
            for r in csv.DictReader(gzip.open(p, "rt")):
                try:
                    k = int((datetime.strptime(r["valid"], "%Y-%m-%d %H:%M") - T0).total_seconds() // 3600)
                except (ValueError, KeyError):
                    continue
                v = f(r.get("alti")) * 33.8639
                if 0 <= k < nT and 900 < v < 1080:
                    a["p"][k] = v
        if np.nanmean(a["fog"] == a["fog"]) < MIN_COVER or np.nansum(a["fog"]) < MIN_FOG_HOURS:
            print("  %s left out (%d reports, %.0f%% of hours, %d fog hours)" % (sid, n, 100 * np.mean(a["fog"] == a["fog"]), np.nansum(a["fog"])))
            continue
        ids.append(sid); A[sid] = a
    return S, ids, A, nT


def lag(x, k):
    out = np.full_like(x, NAN); out[k:] = x[:-k]; return out


def node_features(a, hrs_local, doy):
    """Per hour: readings a node can offer. Returns (weather-only block, visibility block)."""
    dpd = a["T"] - a["Td"]; lv = np.log10(np.clip(a["vis"], 0.06, 10)); lc = np.log10(np.clip(a["ceil"], 100, 12000))
    wx = np.column_stack([np.clip(dpd, 0, 30), dpd - lag(dpd, 1), dpd - lag(dpd, 3), a["T"] - lag(a["T"], 3), np.clip(a["w"], 0, 30)])
    vz = np.column_stack([lv, lv - lag(lv, 1), np.fmin(lv, np.fmin(lag(lv, 1), lag(lv, 2))), lc, lc - lag(lc, 2), (a["ceil"] <= 500).astype(float) + 0 * a["ceil"],
                          lag(a["fog"], 1), np.fmax(lag(a["fog"], 1), np.fmax(lag(a["fog"], 2), lag(a["fog"], 3)))])
    return wx, vz


def _win(x, k, fn):
    """fn over the last k hours (this one included), NaN-aware."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(np.stack([x] + [lag(x, j) for j in range(1, k)]), axis=0)


def rich_features(a, tau):
    """The longer memory a single station offers, as a published benchmark builds it (github.com/AtaSakik/esenboga-fog-nowcasting):
    returns (weather block: temperature, dew point, humidity, wind, pressure, rain; visibility block: visibility, fog and mist
    history). Used for the target place only (for every neighbour it would cost ~1 GB). Missing readings are NaN."""
    n = len(a["T"]); get = lambda k: a.get(k, np.full(n, NAN))                                          # noqa: E731
    T, Td, w, d, p, wet = a["T"], a["Td"], a["w"], a["d"], get("p"), get("wet")
    Tc, Tdc = (T - 32) / 1.8, (Td - 32) / 1.8; dpd = T - Td
    rh = 100 * np.exp(17.625 * Tdc / (243.04 + Tdc)) / np.exp(17.625 * Tc / (243.04 + Tc))
    u = -w * np.sin(np.radians(d)); v = -w * np.cos(np.radians(d))
    wx = np.column_stack([T, Td, rh, u, v, (w <= 3).astype(float) + 0 * w, T - lag(T, 1), T - lag(T, 6), Td - lag(Td, 1), Td - lag(Td, 3), Td - lag(Td, 6),
                          dpd - lag(dpd, 6), w - lag(w, 1), w - lag(w, 3), _win(T, 12, np.nanmax) - T, _win(dpd, 6, np.nanmin), _win(rh, 6, np.nanmax),
                          _win(w, 3, np.nanmean), _win(w, 6, np.nanmax), p, p - lag(p, 3), p - lag(p, 12), wet, _win(wet, 12, np.nanmean), tau])
    lv = np.log10(np.clip(get("vis"), 0.06, 10)); fog = get("fog")
    last = np.maximum.accumulate(np.where(fog == 1, np.arange(n), -1).astype(float))
    since = np.where(last >= 0, np.minimum(np.arange(n) - last, 72), 72).astype(float)
    vz = np.column_stack([_win(lv, 3, np.nanmin), _win(lv, 6, np.nanmin), _win(fog, 6, np.nanmean), _win(fog, 24, np.nanmean), since,
                          _win(get("br"), 6, np.nanmean), lv - lag(lv, 3), lv - lag(lv, 6)])
    return wx, vz


def sunset_tau(hrs_local, doy):
    """Hours since sunset (0 by day), at latitude LAT, clock ~ solar time."""
    dec = -23.44 * np.cos(2 * np.pi * (doy + 10) / 365.25); cosw = -np.tan(np.radians(LAT)) * np.tan(np.radians(dec))
    half = np.degrees(np.arccos(np.clip(cosw, -1, 1))) / 15.0; ss, sr = 12 + half, 12 - half
    return np.where(hrs_local >= ss, hrs_local - ss, np.where(hrs_local < sr, hrs_local + 24 - ss, 0.0))


def context(S, ids, A, nT):
    """Everything about the network that does not depend on the target place."""
    t_utc = np.array([T0 + timedelta(hours=int(k)) for k in range(nT)])
    loc = np.array([t - timedelta(hours=TZ) for t in t_utc]); hrs = np.array([t.hour for t in loc], float); doy = np.array([t.timetuple().tm_yday for t in loc], float)
    month = np.array([t.month for t in loc]); fog = np.stack([A[i]["fog"] for i in ids])
    return dict(t_utc=t_utc, hrs=hrs, doy=doy, month=month, season=np.isin(month, (9, 10, 11, 12, 1, 2, 3)), fog=fog,
                lat=np.array([S[i]["lat"] for i in ids]), lon=np.array([S[i]["lon"] for i in ids]), el=np.array([S[i]["elev_m"] or 0 for i in ids], float),
                feats=[node_features(A[i], hrs, doy) for i in ids], tau=sunset_tau(hrs, doy),
                onset=np.stack([(fog[i] == 1) & (lag(fog[i], 1) == 0) for i in range(len(ids))]).astype(float),
                tfe=np.column_stack([np.sin(2 * np.pi * hrs / 24), np.cos(2 * np.pi * hrs / 24), np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]))


def target_rows(C, a, fj, lat0, lon0, el0, others, need_label=True, now=0):
    """Samples for one target place: a = its readings (T, Td, w, d; vis and ceil may be all NaN), fj = its fog record
    (NaN where unknown), others = indices of the network nodes it may read. need_label: only hours whose fog state now is
    `now` (0 out of fog, 1 in fog, None either, known) with the next three hours known; otherwise every season hour with
    its own weather (y is NaN where unknown)."""
    fog, feats, onset, tau, el = C["fog"], C["feats"], C["onset"], C["tau"], C["el"]
    others = np.asarray(others)
    dx = (C["lon"][others] - lon0) * 111.2 * math.cos(math.radians(LAT)); dy = (C["lat"][others] - lat0) * 111.2      # km east, north of the target
    dist = np.hypot(dx, dy); srt = np.argsort(dist); o = others[srt]; dx, dy, dist = dx[srt], dy[srt], dist[srt]
    fwx, fvz = node_features(a, C["hrs"], C["doy"])
    sh = [np.concatenate([fj[h:], np.full(h, NAN)]) for h in range(1, max(LEADS) + 1)]
    fut = [np.fmax.reduce(sh[:L]) for L in LEADS]                                                                     # fog within L hours
    ok = C["season"] & np.isfinite(a["T"]) & np.isfinite(a["Td"]) & np.isfinite(lag(a["T"], 3))
    if need_label:
        ok &= (np.isfinite(fj) if now is None else (fj == now)) & np.isfinite(np.array(sh)).all(0)
    K = np.where(ok)[0]
    if not len(K):
        return None
    y = np.column_stack([x[K] for x in fut])
    if not need_label:
        y = np.where(np.isfinite(np.array(sh)).all(0)[K, None] | (y == 1), y, NAN)
    nbw = np.stack([feats[m][0][K] for m in o], 1); nbv = np.stack([feats[m][1][K] for m in o], 1)
    nfog = np.stack([fog[m][K] for m in o], 1)                                                                        # [N, others]
    geo = np.column_stack([dist / 50, dx / 50, dy / 50, (el[o] - el0) / 100])
    nb = np.concatenate([nfog[:, :, None], nbw, nbv, np.broadcast_to(geo[None], (len(K),) + geo.shape)], 2).astype(np.float32)
    # hand-made network summaries
    have = np.isfinite(nfog); nf = np.where(have, nfog, 0); cnt = have.sum(1).clip(1)
    wgt = np.exp(-dist / 30.0)[None] * have
    dfog = np.where(nf > 0, dist[None], 999.0).min(1)
    new1 = np.stack([onset[m][K] for m in o], 1); new2 = np.stack([np.fmax(onset[m], lag(onset[m], 1))[K] for m in o], 1)
    nlv = nbv[:, :, 0]; ndp = nbw[:, :, 0]
    lower = (el[o] < el0 - 30)[None] * have; higher = (el[o] > el0 + 30)[None] * have
    summ = np.column_stack([nf.sum(1) / cnt, (nf * wgt).sum(1) / wgt.sum(1).clip(1e-6), np.log10(dfog + 1), np.nansum(new1, 1), np.nansum(new2, 1),
                            np.nanmin(np.where(np.isfinite(nlv), nlv, 9), 1), np.nanmean(np.where(np.isfinite(ndp), ndp, NAN), 1),
                            np.nanmin(np.where(np.isfinite(ndp), ndp, 99), 1), (nf * lower).sum(1) / lower.sum(1).clip(1), (nf * higher).sum(1) / higher.sum(1).clip(1),
                            nf[:, :3].sum(1)])
    # physics terms
    dpd = (a["T"] - a["Td"])[K]; cool3 = (lag(a["T"], 3) - a["T"])[K] / 3.0; tk = tau[K]
    t_sat_lin = np.clip(dpd / np.clip(cool3, 0.05, None), 0, 48)
    amp = np.where(tk > 3.2, cool3 * 3.0 / (np.sqrt(tk) - np.sqrt(np.clip(tk - 3, 0, None))).clip(0.05), cool3 * 3.0 / math.sqrt(3))   # Brunt: T falls as a*sqrt(tau)
    brunt = [dpd - np.clip(amp, 0, None) * (np.sqrt(tk + h) - np.sqrt(tk)) * (tk > 0) for h in LEADS]                # projected dew-point depression (dew point steady)
    ws = np.nan_to_num(a["w"][K], nan=0.0) * 1.852; wd = np.radians(np.nan_to_num(a["d"][K], nan=0.0))                 # km/h; direction the wind comes FROM
    up = dx[None] * np.sin(wd)[:, None] + dy[None] * np.cos(wd)[:, None]                                               # km upwind of the target
    eta = np.where((nf > 0) & (up > 0.5 * dist[None]) & (ws[:, None] > 2), up / ws[:, None].clip(0.5), 48.0)
    c = a["ceil"][K]; fall = (lag(a["ceil"], 2)[K] - c) / 2.0
    t_ground = np.where((fall > 20) & (c < 3000), c / fall.clip(1), 48.0)
    phys = np.column_stack([t_sat_lin, brunt[0], brunt[1], brunt[2], tk, eta.min(1), np.exp(-eta / 2).sum(1), np.clip(t_ground, 0, 48), ws,
                            np.nan_to_num((fall > 20) & (c <= 1000)).astype(float)])
    rwx, rvz = rich_features(a, tau)
    return dict(k=K, y=y, own_wx=np.column_stack([fwx[K], C["tfe"][K]]), own_vz=fvz[K], nb=nb, summ=summ, phys=phys, rich_wx=rwx[K], rich_vz=rvz[K])


def finish(rows, C):
    D = {k: np.concatenate(v) for k, v in rows.items()}
    for k in ("own_wx", "own_vz", "summ", "phys", "rich_wx", "rich_vz"):
        D[k] = D[k].astype(np.float32)
    D["t"] = C["t_utc"][D["k"]]; D["month"] = C["month"][D["k"]]; D["hour"] = C["hrs"][D["k"]].astype(int)
    return D


def build(S, ids, A, nT, now=0):
    C = context(S, ids, A, nT); n = len(ids); rows = {}
    for j in range(n):
        r = target_rows(C, A[ids[j]], C["fog"][j], C["lat"][j], C["lon"][j], C["el"][j], [m for m in range(n) if m != j], now=now)
        if r is None:
            continue
        r["j"] = np.full(len(r["k"]), j)
        for k, v in r.items():
            rows.setdefault(k, []).append(v)
    dist = np.hypot((C["lon"][None] - C["lon"][:, None]) * 111.2 * math.cos(math.radians(LAT)), (C["lat"][None] - C["lat"][:, None]) * 111.2)
    return finish(rows, C), dict(ids=ids, dist=dist.round(1).tolist(), elev=C["el"].tolist())


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def gbt(X, y, Xv=None, yv=None):
    import resources as R
    R.guard(); R.apply_threads()
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=250, min_samples_leaf=80, l2_regularization=1.0,
                                       early_stopping=False, random_state=0)
    return m.fit(X, y)


def lr(X, y):
    mu = np.nanmean(X, 0); sd = np.nanstd(X, 0) + 1e-9
    Z = np.nan_to_num((X - mu) / sd)
    m = LogisticRegression(C=1.0, max_iter=400).fit(Z, y)
    return lambda Q: m.predict_proba(np.nan_to_num((Q - mu) / sd))[:, 1]


def attention_model(D, own, tr, tu, te_all, epochs, n_nodes):
    import torch
    from torch import nn
    torch.manual_seed(0); torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    Fn = D["nb"].shape[2]; Fo = own.shape[1]
    def norm_fit(X):
        mu = np.nanmean(X.reshape(-1, X.shape[-1]), 0); sd = np.nanstd(X.reshape(-1, X.shape[-1]), 0) + 1e-6; return mu, sd
    mo, so = norm_fit(own[tr]); mn, sn = norm_fit(D["nb"][np.where(tr)[0][::7]])
    def prep(idx):
        o = (own[idx] - mo) / so; nb = (D["nb"][idx] - mn) / sn
        return (torch.from_numpy(np.nan_to_num(o).astype(np.float32)), torch.from_numpy(np.isnan(o).astype(np.float32)),
                torch.from_numpy(np.nan_to_num(nb).astype(np.float32)), torch.from_numpy(np.isnan(nb).astype(np.float32)))

    class Net(nn.Module):
        def __init__(self, d=48):
            super().__init__()
            self.own = nn.Linear(2 * Fo, d); self.nb = nn.Linear(2 * Fn, d)
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False); self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(LEADS)))

        def forward(self, o, om, nb, nm):
            tok = torch.cat([self.own(torch.cat([o, om], 1))[:, None], self.nb(torch.cat([nb, nm], 2))], 1)
            return self.head(self.enc(tok)[:, 0])
    m = Net(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3); lossf = nn.BCEWithLogitsLoss()
    itr = np.where(tr)[0]; ytr = torch.from_numpy(D["y"][itr].astype(np.float32))
    Vt = prep(np.where(tu)[0]); yv = D["y"][tu]
    best, state = 1e9, None
    for ep in range(epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(len(itr))
        for b0 in range(0, len(perm), 512):
            b = perm[b0:b0 + 512]; xb = prep(itr[b]); opt.zero_grad()
            lossf(m(*xb), ytr[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pv = torch.sigmoid(torch.cat([m(*[x[i:i + 20000] for x in Vt]) for i in range(0, len(yv), 20000)])).numpy()
        bv = float(np.mean((pv - yv) ** 2)); print("    attention epoch %d: tuning Brier %.5f" % (ep + 1, bv), flush=True)
        if bv < best:
            best, state = bv, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval(); out = np.zeros((len(D["y"]), len(LEADS)), np.float32)
    idx = np.where(te_all)[0]
    with torch.no_grad():
        for i in range(0, len(idx), 20000):
            out[idx[i:i + 20000]] = torch.sigmoid(m(*prep(idx[i:i + 20000]))).numpy()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-nn", action="store_true"); ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    from encoder_model import bootstrap
    import inputs as I
    import resources as R
    R.start("fog_network_ml", need_gb=3.0)
    S, ids, A, nT = load(); print(len(ids), "nodes:", " ".join(ids))
    D, G = build(S, ids, A, nT); N = len(D["y"]); sk = I.sky(D, A, ids, nT)
    tr = D["t"] < TRAIN_END; tu = (D["t"] >= TRAIN_END) & (D["t"] < TUNE_END); te = D["t"] >= TUNE_END
    print("samples %d: train %d, tune %d, test %d; fog within 3 h: %.2f%% (test %.2f%%)" % (N, tr.sum(), tu.sum(), te.sum(), 100 * D["y"][:, 2].mean(), 100 * D["y"][te, 2].mean()))
    nbflat = D["nb"][:, :NEAR].reshape(N, -1)
    res = {}; keep_pred = {}; keep = tu | te; save = {}; models = {}
    # climatology by node, month, hour
    clim = np.zeros((N, len(LEADS)))
    key = D["j"] * 10000 + D["month"] * 100 + D["hour"]
    for li in range(len(LEADS)):
        sums = {}; cnts = {}
        for k_, y_ in zip(key[tr], D["y"][tr, li]):
            sums[k_] = sums.get(k_, 0.0) + y_; cnts[k_] = cnts.get(k_, 0) + 1
        base = D["y"][tr, li].mean()
        clim[:, li] = [(sums.get(k_, 0.0) + 5 * base) / (cnts.get(k_, 0) + 5) for k_ in key]
    for regime in ("A", "B"):
        own = I.own(D, regime)                                           # inputs.py: own readings + the longer single-station memory
        sets = {"own": own, "net-summ": np.concatenate([own, sk, D["summ"]], 1), "net": np.concatenate([own, sk, D["summ"], nbflat], 1),
                "phys": np.concatenate([own, sk, D["summ"], nbflat, D["phys"] if regime == "A" else D["phys"][:, :7]], 1)}
        fit = tr
        P = {"clim": clim}
        P["near-lr"] = np.column_stack([lr(D["summ"][fit][:, 1:3], D["y"][fit, li])(D["summ"][:, 1:3]) for li in range(len(LEADS))])   # the simple rule: fog nearby?
        P["own-lr"] = np.column_stack([lr(sets["own"][fit], D["y"][fit, li])(sets["own"]) for li in range(len(LEADS))])
        P["own-gbt"] = np.column_stack([gbt(sets["own"][fit], D["y"][fit, li]).predict_proba(sets["own"])[:, 1] for li in range(len(LEADS))])
        P["net-lr"] = np.column_stack([lr(sets["net-summ"][fit], D["y"][fit, li])(sets["net-summ"]) for li in range(len(LEADS))])
        P["net-gbt"] = np.column_stack([gbt(sets["net"][fit], D["y"][fit, li]).predict_proba(sets["net"])[:, 1] for li in range(len(LEADS))])
        P["phys-gbt"] = np.column_stack([gbt(sets["phys"][fit], D["y"][fit, li]).predict_proba(sets["phys"])[:, 1] for li in range(len(LEADS))])
        print("regime %s: trees and logistic fitted" % regime, flush=True)
        if not args.no_nn:
            P["net-attn"] = attention_model(D, np.concatenate([own, sk], 1), tr, tu, tu | te, args.epochs, len(ids))
        out = {}
        for name, p in P.items():
            o = {}
            for li, L in enumerate(LEADS):
                y = D["y"][te, li]; b = brier(p[te, li], y)
                o["%d h" % L] = dict(brier=round(b, 5), skill=round(1 - b / brier(clim[te, li], y), 3), avg_precision=round(float(average_precision_score(y, p[te, li])), 3))
            out[name] = o
            print("  %s %-9s " % (regime, name) + "  ".join("%s: skill %+.3f AP %.3f" % (k, v["skill"], v["avg_precision"]) for k, v in o.items() if k.endswith(" h") and "alert" not in k), flush=True)
        day = np.array([(t - timedelta(hours=TZ)).strftime("%Y-%m-%d") for t in D["t"][te]])
        pairs = [("own-gbt", "net-gbt"), ("net-lr", "net-gbt"), ("net-gbt", "phys-gbt")] + ([("net-gbt", "net-attn")] if "net-attn" in P else [])
        out["bootstrap_2h_days"] = bootstrap({k: v[te, 1] for k, v in P.items()}, D["y"][te, 1], day, pairs, n=2000)
        by = {}
        for j, sid in enumerate(ids):
            m = te & (D["j"] == j)
            if m.sum() > 200 and D["y"][m, 1].sum() >= 5:
                by[sid] = dict(n=int(m.sum()), events=int(D["y"][m, 1].sum()), **{k: round(1 - brier(v[m, 1], D["y"][m, 1]) / brier(clim[m, 1], D["y"][m, 1]), 3) for k, v in P.items() if k != "clim"})
        out["skill_2h_by_node"] = by
        res["regime " + regime] = out; keep_pred[regime] = P
        for name, p in P.items():
            save["%s/%s" % (regime, name)] = p[keep].astype(np.float32)
        models[regime] = list(P)
        if regime == "B":                                                # leave one node out: a place never seen
            loo = {}; U = {k: np.full((N, len(LEADS)), np.nan, np.float32) for k in ("clim", "near-lr", "own-gbt", "net-gbt", "phys-gbt")}
            mh = D["month"] * 100 + D["hour"]
            for j, sid in enumerate(ids):                                    # every model refitted without the place; its climatology is the other places'
                m_j = keep & (D["j"] == j); m_te = te & (D["j"] == j); m_fit = fit & (D["j"] != j)
                for li in range(len(LEADS)):
                    yy = D["y"][m_fit, li]; base = yy.mean(); sums = np.bincount(mh[m_fit], weights=yy, minlength=1300); cnts = np.bincount(mh[m_fit], minlength=1300)
                    U["clim"][m_j, li] = ((sums + 5 * base) / (cnts + 5))[mh[m_j]]
                    U["near-lr"][m_j, li] = lr(D["summ"][m_fit][:, 1:3], yy)(D["summ"][m_j][:, 1:3])
                    for name in ("own", "net", "phys"):
                        U[name + "-gbt"][m_j, li] = gbt(sets[name][m_fit], yy).predict_proba(sets[name][m_j])[:, 1]
                if m_te.sum() >= 200 and D["y"][m_te, 1].sum() >= 5:
                    y = D["y"][m_te, 1]; cb = brier(clim[m_te, 1], y)
                    loo[sid] = {k: dict(skill_vs_own_climatology=round(1 - brier(U[k][m_te, 1], y) / cb, 3), avg_precision=round(float(average_precision_score(y, U[k][m_te, 1])), 3))
                                for k in ("own-gbt", "net-gbt", "phys-gbt")}
                    print("  leave out %s: %s" % (sid, loo[sid]), flush=True)
            res["leave_one_node_out_B_2h"] = loo
            for name, p in U.items():
                save["U/" + name] = p[keep]
            models["U"] = list(U)
    json.dump(dict(nodes=G, samples=dict(total=int(N), train=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum())),
                   base_rate_test={"%d h" % L: round(float(D["y"][te, li].mean()), 4) for li, L in enumerate(LEADS)}, results=res),
              open(os.path.join(OUT, "fog_network_ml.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "fog_network_pred.npz"), models=json.dumps(models), y=D["y"][keep].astype(np.float32), node=D["j"][keep], hour=D["k"][keep],
                        is_test=te[keep], ids=np.array(ids), inputs=I.VERSION, **save)
    import verify
    verify.main()


if __name__ == "__main__":
    main()
