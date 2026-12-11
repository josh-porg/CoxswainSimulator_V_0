"""A physical field between the weather stations: temperature, dew point and cloud base on the terrain, tested by
leaving each station out.

    .venv/Scripts/python.exe research/lakes/camnet/field_interp.py [--set region|lake|homes|all] [--map 2026-12-05T14]

Why (user, 2026-12-09): the stations are discrete points; the air between them is a continuum shaped by the ground and
the water. Fill the gaps physically (terrain, water), and evaluate it.

The field. For V = temperature or dew point at hour t, with Vbar(t) the mean over the stations reporting:
    V(x, t) = Vbar(t) + beta . X(x, t) + R(x, t)
X holds the physical contrasts between the place x and the network's average place, each switched by the weather:
    height            dz = (z - zbar) / 100 m              alone (the mean lapse), x S (night inversion), x D (day mixing)
    valley depth      dv = -(tpi2 - mean) / 20 m           alone, x S (cold air pooling on calm clear nights), x D
    water nearby      dw2, dw10 = share of water within 2 km, 10 km (minus the network's)
                      x (Tw - Vbar): the water pulls the air's temperature, and by evaporation its dew point, toward its own
    S(t) = night x exp(-U/2.5 m/s) x (1 - cloud)   radiative-cooling strength (U, cloud: network means)
    D(t) = sun height (0-1) x (1 - cloud)
beta (8 numbers per variable) is fitted once by least squares on the training hours, each coefficient held inside what
the physics allows (BOUNDS: cooler with height, inversion and pooling only at night, a water pull between 0 and 1;
an unbounded fit on 13 airports gave a 35 K water term from two shore stations); R is what is left at each
station, spread by inverse-distance-squared weighting (the unexplained, smooth part). Terrain: terrain.py (USGS 3DEP).
beta . X is the same as four coefficients for the hour (K per 100 m of height, per 20 m of valley depth, per share of
water within 2 km and 10 km) that the regime sets: c0(t). 'physical+hourly' then lets the hour's stations correct
them: least squares on the stations' readings, pulled toward c0(t) with weight lam (a prior). lam -> infinity is the
fixed regime model, lam = 0 a free fit each hour; lam is chosen on the training hours (LAMS).
Water temperature: Tacoma tide station for the region (fetch_water.py), King County's buoy for the lake.
The same form with beta = 0 is plain inverse-distance weighting, so every baseline is a special case:
    nearest        the nearest station's value
    idw            inverse-distance weighting of the values
    lapse          idw after a fixed -6.5 K/km (temperature only)
    hourly-lapse   a lapse rate fitted to the stations each hour (bounded), then idw of what is left
    physical       the field above with the regime's coefficients c0(t)
    physical+hourly   the same, the coefficients corrected by the hour's stations
    learned        boosted trees given the same ingredients (the contrasts, S, D, Tw - Tbar, the idw and nearest values,
                   the hourly lapse, the hour): what a model finds beyond the linear physics
Test: leave one station out (above 40 stations: ten groups of stations, each left out together). Everything (beta, the trees) is fitted without it on the training hours, then asked for
its hours in the test period. Scores: mean absolute error and bias of T, Td and the dew-point depression T - Td; for
near-saturation (T - Td <= 1 C, the fog condition) the ROC area and the equitable threat score (verify.py).
Two networks:
  region   13 Puget Sound airports, hourly 2018-26 (fetch_airports.py), ~30 km apart; fit to 2024-06, test 2025-07 on
  homes    every station with a position across the region (home stations, road weather, airports; ~140, ~5 km
           apart; madis_region.py and the camera network's hourly record); first two thirds of the hours / last third
  lake     the home stations around Lake Sammamish from MADIS (madis_archive.py; positions from madis_region.py),
           ~3 km apart, Oct 2026 on; fit on the first two thirds of the hours, test on the last third
Cloud base (region only): interpolated as a height above ground (naive) against as a height above sea level minus the
place's own elevation (the cloud deck is level; the ground is not), scored on ceilings at or below 150 m (hill fog).
Fog at a place with no sensor (region): the fog now, and fog within 2 h, at the left-out airport from the field alone:
'near' (how much fog the others report, weighted by distance), 'field' (trees on the field's T - Td, wind, cloud base
above the place, fog nearby and their changes), 'field-raw' (the same without the physical T/Td field: plain idw).
Writes data/local/camnet/field_interp.json (and field_map_<hour>.png with --map).
"""
import argparse, csv, glob, gzip, json, math, os, sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from scipy.optimize import lsq_linear

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, os.path.join(CODE, "..", "sammamish"))
import fog_network_ml as F                                   # noqa: E402
import terrain as TR                                         # noqa: E402
import verify as V                                           # noqa: E402

OUT = F.OUT
PT = ZoneInfo("America/Los_Angeles")
NAN = np.nan
RIDGE = 1.0
KM0 = 1.0                                                    # idw softening, km
PRACTICE, LOO_MAX = 40, 40                                    # practice targets per fit; above LOO_MAX stations, leave groups out
LAMS = (0.03, 0.1, 0.3, 1.0, 3.0)                             # prior weights tried for the hourly correction
FEATS = ["dz", "dz*S", "dz*D", "dv", "dv*S", "dv*D", "dw2*dTw", "dw10*dTw"]
# What the physics allows each coefficient to be (lower, upper): K per 100 m, per 20 m of valley depth, per share of water.
BOUNDS = {"T": ([-1.0, 0.0, -1.0, -0.5, -3.0, -0.5, 0.0, 0.0], [0.0, 4.0, 0.5, 0.5, 0.0, 0.5, 1.0, 1.0]),      # cooler with height; inversions and pooling at night; pulled toward the water
          "Td": ([-1.0, -1.0, -1.0, -0.5, -3.0, -0.5, 0.0, 0.0], [0.5, 2.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0])}


# ---------------------------------------------------------------- the two networks, in one shape
def sound_water(nT):
    w = np.full(nT, NAN)
    p = os.path.join(OUT, "sound_water_9446484.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            k = int((datetime.strptime(r["time_utc"], "%Y-%m-%dT%H:%M") - F.T0).total_seconds() // 3600)
            if 0 <= k < nT:
                w[k] = float(r["water_c"])
    idx = np.arange(nT); ok = np.isfinite(w)
    return np.interp(idx, idx[ok], w[ok]) if ok.sum() > 10 else w


def regime(C, U, cloud):
    """S (night cooling strength) and D (day mixing), from the hour, the network's mean wind (m/s) and cloud share."""
    hrs, doy = C["hrs"], C["doy"]
    dec = -23.44 * np.cos(2 * np.pi * (doy + 10) / 365.25); half = np.degrees(np.arccos(np.clip(-np.tan(np.radians(47.5)) * np.tan(np.radians(dec)), -1, 1))) / 15.0
    sun = np.clip(np.sin(np.pi * (hrs - (12 - half)) / (2 * half)), 0, None) * ((hrs > 12 - half) & (hrs < 12 + half))
    night = (C["tau"] > 0).astype(float)
    cl = np.nan_to_num(cloud, nan=0.5); u = np.nan_to_num(U, nan=2.0)
    return night * np.exp(-u / 2.5) * (1 - cl), sun * (1 - cl)


def region():
    S, ids, A, nT = F.load(); C = F.context(S, ids, A, nT)
    T = np.stack([(A[i]["T"] - 32) / 1.8 for i in ids]); Td = np.stack([(A[i]["Td"] - 32) / 1.8 for i in ids]); U = np.stack([A[i]["w"] * 0.5144 for i in ids])
    ceil = np.stack([A[i]["ceil"] * 0.3048 for i in ids]); fog = C["fog"]
    cloud = np.nanmean(np.where(np.isfinite(ceil), ceil < 3600, NAN), 0)
    lat, lon, z = C["lat"], C["lon"], C["el"]
    N = dict(name="region", ids=ids, lat=lat, lon=lon, z=z, T=T, Td=Td, U=U, ceil=ceil, fog=fog, C=C, cloud=cloud, Tw=sound_water(nT),
             train=(C["t_utc"] < F.TRAIN_END) & C["season"], test=(C["t_utc"] >= F.TUNE_END) & C["season"])
    return N, (S, ids, A, nT, C, cloud)


def lake(reg):
    """Home stations around Lake Sammamish (MADIS), hourly, on the region's hour axis."""
    S, ids_r, A, nT, C, cloud = reg
    import lake_fog_data as LD
    meta = json.load(open(os.path.join(OUT, "madis", "stations_meta.json")))
    acc = {}
    for p in sorted(glob.glob(os.path.join(F.ROOT, "data", "local", "madis", "sammamish", "*.csv"))):
        for r in csv.DictReader(open(p)):
            if r["station"] not in meta or r["t_q"] in ("X", "Q", "B") or r["td_q"] in ("X", "Q", "B"):
                continue
            try:
                t = datetime.strptime(r["time_utc"], "%Y-%m-%dT%H:%M"); k = int(((t - timedelta(minutes=1)) - F.T0).total_seconds() // 3600)
                v = (float(r["t_k"]) - 273.15, float(r["td_k"]) - 273.15, F.f(r["ff_ms"]))
            except ValueError:
                continue
            if 0 <= k < nT and -30 < v[0] < 45 and v[1] <= v[0] + 0.6:
                acc.setdefault(r["station"], {})[k] = v
    ids = sorted(s for s, d in acc.items() if len(d) >= 400)
    T = np.full((len(ids), nT), NAN); Td = T.copy(); U = T.copy()
    for i, s in enumerate(ids):
        for k, v in acc[s].items():
            T[i, k], Td[i, k], U[i, k] = v
    lat = np.array([meta[s]["lat"] for s in ids]); lon = np.array([meta[s]["lon"] for s in ids]); z = np.array([meta[s]["elev_m"] for s in ids], float)
    hours = np.where(np.isfinite(T).sum(0) >= 8)[0]
    W = LD.water(os.path.join(F.ROOT, "data", "local", "sammamish")); Tw = np.full(nT, NAN)
    for k in hours:
        Tw[k] = LD.water_at(W, C["t_utc"][k].replace(tzinfo=timezone.utc).astimezone(PT).replace(tzinfo=None))
    cut = hours[int(len(hours) * 2 / 3)]; idx = np.arange(nT); has = np.isin(idx, hours)
    return dict(name="lake", ids=ids, lat=lat, lon=lon, z=z, T=T, Td=Td, U=U, ceil=None, fog=None, C=C, cloud=cloud, Tw=Tw,
                train=has & (idx < cut), test=has & (idx >= cut))


def homes(reg, min_hours=200, min_stations=20):
    """Every station with a position in the region's box (home stations, road weather stations, airports; MADIS): the
    regional archive (madis_region.py) and what the camera network's relay records each hour. None if too little yet."""
    S, ids_r, A, nT, C, cloud = reg
    meta = {}
    for p in (os.path.join(OUT, "madis", "stations_meta.json"), os.path.join(OUT, "stations_meta.json")):
        if os.path.exists(p):
            meta.update(json.load(open(p, encoding="utf-8")))
    acc = {}

    def take(r, tkey, late):
        try:
            t = datetime.strptime(r[tkey], "%Y-%m-%dT%H:%M") - timedelta(minutes=late); k = int((t - F.T0).total_seconds() // 3600)
            v = (float(r["t_c"]), float(r["td_c"]), F.f(r["ff_ms"]))
        except (ValueError, KeyError):
            return
        if 0 <= k < nT and -30 < v[0] < 45 and v[1] <= v[0] + 0.6 and r["station"] in meta:
            acc.setdefault(r["station"], {}).setdefault(k, v)
    for p in sorted(glob.glob(os.path.join(OUT, "madis", "????-??.csv"))):
        for r in csv.DictReader(open(p)):
            take(r, "hour_utc", 0)
    for p in sorted(glob.glob(os.path.join(OUT, "stations", "*.csv*"))):
        for r in csv.DictReader(gzip.open(p, "rt") if p.endswith(".gz") else open(p)):
            take(r, "time_utc", 1)
    ok = lambda m: m.get("lat") is not None and m.get("elev_m") is not None and TR.BOUNDS[0] < m["lat"] < TR.BOUNDS[2] and TR.BOUNDS[1] < m["lon"] < TR.BOUNDS[3]   # noqa: E731
    ids = sorted(s for s, d in acc.items() if len(d) >= min_hours and ok(meta[s]))
    if len(ids) < min_stations:
        return None
    T = np.full((len(ids), nT), NAN); Td = T.copy(); U = T.copy()
    for i, s in enumerate(ids):
        for k, v in acc[s].items():
            T[i, k], Td[i, k], U[i, k] = v
    with np.errstate(all="ignore"):                               # a sensor indoors or in the sun: far from the network's median most of the time
        off = np.nanmedian(np.abs(T - np.nanmedian(T, 0)), 1)
    keepers = off < 3.0; ids = [s for s, g in zip(ids, keepers) if g]; T, Td, U = T[keepers], Td[keepers], U[keepers]
    hours = np.where(np.isfinite(T).sum(0) >= min_stations)[0]
    if len(hours) < min_hours:
        return None
    lat = np.array([meta[s]["lat"] for s in ids]); lon = np.array([meta[s]["lon"] for s in ids]); z = np.array([meta[s]["elev_m"] for s in ids], float)
    cut = hours[int(len(hours) * 2 / 3)]; idx = np.arange(nT); has = np.isin(idx, hours)
    return dict(name="homes", ids=ids, lat=lat, lon=lon, z=z, T=T, Td=Td, U=U, ceil=None, fog=None, C=C, cloud=cloud, Tw=sound_water(nT),
                train=has & (idx < cut), test=has & (idx >= cut), dropped=int((~keepers).sum()))


# ---------------------------------------------------------------- the field
def geometry(N):
    lat, lon = N["lat"], N["lon"]
    dx = (lon[None] - lon[:, None]) * 111.2 * math.cos(math.radians(47.5)); dy = (lat[None] - lat[:, None]) * 111.2
    N["dist"] = np.hypot(dx, dy)
    d = TR.descriptors(lat, lon, N["z"])
    N["desc"] = np.column_stack([d["z"] / 100.0, -d["tpi2"] / 20.0, d["wat2"], d["wat10"]])            # z, valley depth, water 2 km, water 10 km
    N["extra"] = np.column_stack([d["floor2"] / 20.0, np.log1p(d["dwater"])])
    return N


def weather(N, src, K, var="T"):
    """The hour's regime from the stations src: S, D, and the water's temperature minus the network's mean of `var`."""
    T = N[var][src][:, K]; M = np.isfinite(T); Tbar = np.where(M, T, 0).sum(0) / M.sum(0).clip(1)
    with np.errstate(all="ignore"):
        Ubar = np.nanmean(N["U"][src][:, K], 0)
    S, D = regime({k: N["C"][k][K] for k in ("hrs", "doy", "tau")}, Ubar, N["cloud"][K])
    return S, D, np.nan_to_num(N["Tw"][K] - Tbar, nan=0.0)


def design(dd, S, D, dTw):
    """The eight regime-switched contrasts from the place-minus-network descriptors dd [..., 4]."""
    return np.stack([dd[..., 0], dd[..., 0] * S, dd[..., 0] * D, dd[..., 1], dd[..., 1] * S, dd[..., 1] * D, dd[..., 2] * dTw, dd[..., 3] * dTw], -1)


def prior_coef(beta, S, D, dTw):
    """What the fitted regime model expects of the hour: K per unit of height, valley depth, water 2 km, water 10 km. [hours, 4]"""
    return np.column_stack([beta[0] + beta[1] * S + beta[2] * D, beta[3] + beta[4] * S + beta[5] * D, beta[6] * dTw, beta[7] * dTw])


def idw(vals, M, d):
    """Inverse-distance-squared mean of vals [n_src, n_hours] (mask M) at a place d km from each source."""
    w = (1.0 / (d ** 2 + KM0 ** 2))[:, None] * M
    return (np.where(M, vals, 0) * w).sum(0) / w.sum(0).clip(1e-12), w.sum(0) > 0


def hourly_coef(G, an, M, c0, lam, dTw=None):
    """The hour's own coefficients: least squares on the stations, pulled toward the regime model's c0 with weight lam
    (lam = 1: the prior counts as much as a typical hour's stations). G [n, hours, 4], an [n, hours], c0 [hours, 4]."""
    Gm = G * M[:, :, None]; a0 = np.where(M, an, 0.0)
    scale = (Gm ** 2).sum(0).mean(0) + 1e-6                                                             # [4]
    A = np.einsum("skp,skq->kpq", Gm, G) + lam * np.diag(scale)[None]
    rhs = np.einsum("skp,sk->kp", Gm, a0) + lam * scale[None] * c0
    c = np.linalg.solve(A, rhs[..., None])[..., 0]
    c[:, 0] = np.clip(c[:, 0], -1.2, 3.0)                                                               # -12 to +30 K per km
    if dTw is not None:                                                                                 # water cannot move the air past its own temperature
        for q in (2, 3):
            c[:, q] = np.clip(c[:, q], np.minimum(0, dTw), np.maximum(0, dTw))
    return c


def place(N, i, src):
    """Station number i, or any point given as dict(lat, lon, z): its descriptors and distance to the stations src."""
    if not isinstance(i, dict):
        return dict(desc=N["desc"][i], extra=N["extra"][i], z=N["z"][i], d=N["dist"][i, src])
    if "desc" not in i:
        t = TR.descriptors([i["lat"]], [i["lon"]], [i.get("z", NAN)])
        i["desc"] = np.array([t["z"][0] / 100.0, -t["tpi2"][0] / 20.0, t["wat2"][0], t["wat10"][0]]); i["extra"] = np.array([t["floor2"][0] / 20.0, np.log1p(t["dwater"][0])]); i["z"] = float(t["z"][0])
    d = np.hypot((N["lon"][src] - i["lon"]) * 111.2 * math.cos(math.radians(47.5)), (N["lat"][src] - i["lat"]) * 111.2)
    return dict(desc=i["desc"], extra=i["extra"], z=i["z"], d=d)


def estimates(N, var, i, src, K, beta=None, lams=()):
    """Every method's estimate of station i's `var` at hours K from the stations src (i not in src), and the pieces the
    fits need. 'physical+hourly@lam' for each lam given."""
    P = place(N, i, src); d = P["d"]
    Vs = N[var][src][:, K]; M = np.isfinite(Vs); cnt = M.sum(0).clip(1)
    Vbar = np.where(M, Vs, 0).sum(0) / cnt; an = Vs - Vbar
    mean = (N["desc"][src][:, None, :] * M[:, :, None]).sum(0) / cnt[:, None]                           # the network's average place, per hour
    G = N["desc"][src][:, None, :] - mean[None]; gi = P["desc"][None, :] - mean                      # [n, hours, 4], [hours, 4]
    S, D, dTw = weather(N, src, K, var); Xi = design(gi, S, D, dTw)
    out = {}
    nv = np.full(len(K), NAN); nd = np.full(len(K), NAN)
    for j in np.argsort(d)[::-1]:
        nv = np.where(M[j], Vs[j], nv); nd = np.where(M[j], d[j], nd)
    out["nearest"] = nv
    a0, ok = idw(an, M, d); out["idw"] = Vbar + a0
    zs = N["z"][src]; zi = P["z"]
    if var == "T":
        a1, _ = idw(an + 0.0065 * (zs[:, None] - zs.mean()), M, d); out["lapse"] = Vbar + a1 - 0.0065 * (zi - zs.mean())
    den = ((G[..., 0] * M) ** 2).sum(0)
    slope = np.clip((G[..., 0] * np.where(M, an, 0)).sum(0) / den.clip(1e-4), -1.2, 3.0)                # K per 100 m, bounded
    slope = np.where(den > 0.25, slope, 0.0)                                                            # needs some spread in height (50 m rms)
    a2, _ = idw(an - slope * G[..., 0], M, d); out["hourly-lapse"] = Vbar + a2 + slope * gi[:, 0]
    if beta is not None:
        res = an - np.einsum("skp,p->sk", design(G, S, D, dTw), beta)
        a3, _ = idw(res, M, d); out["physical"] = Vbar + Xi @ beta + a3
        c0 = prior_coef(beta, S, D, dTw)
        for lam in lams:
            c = hourly_coef(G, an, M, c0, lam, dTw)
            a4, _ = idw(an - np.einsum("skp,kp->sk", G, c), M, d); out["physical+hourly@%g" % lam] = Vbar + (gi * c).sum(1) + a4
    hrs = N["C"]["hrs"][K]
    with np.errstate(all="ignore"):
        sd = np.nanstd(np.where(M, Vs, NAN), 0)
    feats = np.column_stack([Xi, S, D, dTw, a0, nv - Vbar, np.nan_to_num(nd, nan=99.0), slope, sd, np.sin(2 * np.pi * hrs / 24), np.cos(2 * np.pi * hrs / 24),
                             np.broadcast_to(P["extra"], (len(K), 2)), np.broadcast_to(P["desc"], (len(K), 4))])
    return out, dict(X=Xi, Vbar=Vbar, feats=feats, ok=ok & (cnt >= 3))


def trees_reg():
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.08, max_iter=200, min_samples_leaf=60, l2_regularization=1.0, random_state=0)


def fit_field(N, var, stations, K, learned=True):
    """Fit the field for `var` on hours K using only `stations`: each one in turn is a practice target estimated from the
    rest (at most PRACTICE of them, drawn at random, in a large network). Returns beta (ridge), lam (the prior weight with
    the lowest practice error) and the trees."""
    Xs, ys = [], []
    targets = stations if len(stations) <= PRACTICE else np.sort(np.random.default_rng(0).choice(stations, PRACTICE, replace=False))
    for j in targets:
        _, e = estimates(N, var, j, stations[stations != j], K); y = N[var][j, K] - e["Vbar"]; m = e["ok"] & np.isfinite(y)
        Xs.append(e["X"][m]); ys.append(y[m])
    X = np.concatenate(Xs); y = np.concatenate(ys); ok = np.isfinite(X).all(1)
    A = X[ok].T @ X[ok] + RIDGE * np.eye(X.shape[1]); L = np.linalg.cholesky(A)                         # least squares within the physical bounds, on the normal equations
    beta = lsq_linear(L.T, np.linalg.solve(L, X[ok].T @ y[ok]), bounds=BOUNDS[var]).x
    err = {lam: [] for lam in LAMS}; Fs = {lam: [] for lam in LAMS}; ys = []
    for j in targets:
        out, e = estimates(N, var, j, stations[stations != j], K, beta, LAMS); y = N[var][j, K]; m = e["ok"] & np.isfinite(y); ys.append((y - e["Vbar"])[m])
        for lam in LAMS:
            p = out["physical+hourly@%g" % lam]; err[lam].append(np.abs(p - y)[m]); Fs[lam].append(np.column_stack([e["feats"], p - e["Vbar"]])[m])
    lam = min(LAMS, key=lambda q: float(np.concatenate(err[q]).mean()))
    gb = trees_reg().fit(np.concatenate(Fs[lam]), np.concatenate(ys)) if learned else None
    return dict(beta=beta, lam=lam, gb=gb, practice_mae={("%g" % q): round(float(np.concatenate(err[q]).mean()), 3) for q in LAMS})


def apply_field(N, var, i, src, K, fit):
    """All estimates of station i from src at hours K with a fitted field; 'physical+hourly' and 'learned' named plainly."""
    out, e = estimates(N, var, i, src, K, fit["beta"], (fit["lam"],))
    out["physical+hourly"] = out.pop("physical+hourly@%g" % fit["lam"])
    if fit.get("gb") is not None:
        out["learned"] = e["Vbar"] + fit["gb"].predict(np.column_stack([e["feats"], out["physical+hourly"] - e["Vbar"]]))
    return out, e


def evaluate(N, max_train=300000):
    """Leave one station out. Returns the scores and each fold's fitted field."""
    n = len(N["ids"]); Ktr = np.where(N["train"])[0]; Kte = np.where(N["test"])[0]
    if len(Ktr) * (n - 1) > max_train:
        Ktr = np.sort(np.random.default_rng(0).choice(Ktr, max_train // (n - 1), replace=False))
    pred = {v: {} for v in ("T", "Td")}; fits = {v: [None] * n for v in ("T", "Td")}
    groups = [[i] for i in range(n)] if n <= LOO_MAX else [list(g) for g in np.array_split(np.random.default_rng(1).permutation(n), 10)]   # a large network: ten groups
    for gi, grp in enumerate(groups):
        others = np.array([j for j in range(n) if j not in grp])
        for var in ("T", "Td"):
            fit = fit_field(N, var, others, Ktr)
            for i in grp:                                         # each left-out station is asked from the stations outside its group only
                fits[var][i] = fit; out, e = apply_field(N, var, i, others, Kte, fit)
                for k, v in out.items():
                    pred[var].setdefault(k, np.full((n, len(Kte)), NAN))[i] = np.where(e["ok"], v, NAN)
        print("  left out %s (%d of %d); prior weight T %g, Td %g" % (" ".join(N["ids"][i] for i in grp)[:60], gi + 1, len(groups), fits["T"][grp[0]]["lam"], fits["Td"][grp[0]]["lam"]), flush=True)
    res = {}
    T, Td = N["T"][:, Kte], N["Td"][:, Kte]
    with np.errstate(all="ignore"):
        for var, truth in (("T", T), ("Td", Td)):
            res[var] = {k: dict(mae=round(float(np.nanmean(np.abs(p - truth))), 3), bias=round(float(np.nanmean(p - truth)), 3),
                                rmse=round(float(np.sqrt(np.nanmean((p - truth) ** 2))), 3)) for k, p in pred[var].items()}
        res["T-Td"] = {}; sat = (T - Td) <= 1.0
        for k in pred["Td"]:
            if k not in pred["T"]:
                continue
            d = pred["T"][k] - pred["Td"][k]; truth = T - Td; m = np.isfinite(d) & np.isfinite(truth)
            o = dict(mae=round(float(np.mean(np.abs(d - truth)[m])), 3), bias=round(float(np.mean((d - truth)[m])), 3))
            if sat[m].sum() >= 20:
                y = sat[m].astype(float); o["saturation_base_rate"] = round(float(y.mean()), 3); o["saturation_roc_auc"] = round(float(roc_auc_score(y, -d[m])), 3)
                al = d[m] <= 1.0                                   # the natural alert: the field itself says within 1 C of saturation
                o["saturation_alert_at_1C"] = {kk: vv for kk, vv in V.scores(*V.contingency(al, y)).items() if kk in ("pod", "precision", "precision_lift", "bias", "ets", "peirce", "sedi")}
            res["T-Td"][k] = o
        by = {}
        for i, sid in enumerate(N["ids"]):
            if np.isfinite(N["T"][i, Kte]).sum() < 24:
                continue
            by[sid] = dict(z=round(float(N["z"][i]), 0), valley=round(float(N["desc"][i, 1] * 20), 0), water2=round(float(N["desc"][i, 2]), 2),
                           **{var: {k: round(float(np.nanmean(np.abs(pred[var][k][i] - N[var][i, Kte]))), 2) for k in ("idw", "hourly-lapse", "physical", "physical+hourly", "learned")}
                              for var in ("T", "Td")})
    res["mae_by_station"] = by
    for var in ("T", "Td"):
        wins = {k: int(sum(o[var][k] < o[var]["idw"] - 0.005 for o in by.values())) for k in ("hourly-lapse", "physical", "physical+hourly", "learned")}
        res[var]["stations_better_than_idw"] = dict(of=len(by), **wins)
    B = {var: np.array([f["beta"] for f in fits[var]]) for var in fits}
    res["beta_mean"] = {var: dict(zip(FEATS, np.round(B[var].mean(0), 3).tolist())) for var in B}
    res["beta_sd_across_folds"] = {var: dict(zip(FEATS, np.round(B[var].std(0), 3).tolist())) for var in B}
    res["prior_weight_chosen"] = {var: [f["lam"] for f in fits[var]] for var in fits}
    res["hours"] = dict(train=int(len(Ktr)), test=int(len(Kte)), stations=n, left_out="one at a time" if n <= LOO_MAX else "ten groups of stations")
    return res, dict(Kte=Kte, fits=fits)


# ---------------------------------------------------------------- cloud base and fog where there is no sensor (region)
def base_est(N, i, src, K):
    """Cloud base above the place i (a station number or a point) from the ceilings at src: interpolated as heights above
    ground (naive), and as a level deck (above sea level, minus the place's own height). Metres; 3600 = no ceiling."""
    P = place(N, i, src); z = N["z"]; c = np.minimum(N["ceil"][src][:, K], 3600.0); M = np.isfinite(c); d = P["d"]
    agl, ok = idw(c, M, d); msl, _ = idw(c + z[src][:, None], M & (c < 3600), d)
    has = (M & (c < 3600)).sum(0) > 0; share = (np.where(M, c < 3600, 0)).sum(0) / M.sum(0).clip(1)
    over = np.where(has, np.clip(msl - P["z"], 0, 3600), 3600.0)
    return agl, np.where(share >= 0.5, over, np.maximum(over, agl)), ok                        # a deck only where at least half report one


def fog_feats(N, i, src, K, fit):
    """What the field says about fog at the place i (no sensor there) at hours K: fog reported around it and its change,
    the nearest fog, the cloud base above the place, wind, the regime, the place's terrain, and T - Td there (from the
    physical field if `fit` is given, else distance-weighted) with its 2 h change. Also returns the nearby-fog share."""
    P = place(N, i, src); fog = N["fog"]; d = P["d"]; M = np.isfinite(fog[src][:, K]); fs, _ = idw(np.nan_to_num(fog[src][:, K]), M, d)
    f1, _ = idw(np.nan_to_num(fog[src][:, K - 1]), np.isfinite(fog[src][:, K - 1]), d)
    dn = np.where((fog[src][:, K] == 1), d[:, None], 999.0).min(0)
    agl, msl, _ = base_est(N, i, src, K); agl1, msl1, _ = base_est(N, i, src, K - 2)
    Uh, _ = idw(np.nan_to_num(N["U"][src][:, K]), np.isfinite(N["U"][src][:, K]), d)
    S, D, dTw = weather(N, src, K)
    cols = [fs, fs - f1, np.log10(dn + 1), np.log10(agl + 10), np.log10(msl + 10), msl - msl1, Uh, S, D,
            np.sin(2 * np.pi * N["C"]["hrs"][K] / 24), np.cos(2 * np.pi * N["C"]["hrs"][K] / 24), np.sin(2 * np.pi * N["C"]["doy"][K] / 365.25), np.cos(2 * np.pi * N["C"]["doy"][K] / 365.25)]
    cols += list(np.broadcast_to(np.r_[P["desc"], P["extra"]], (len(K), 6)).T)
    dp = []
    for kk in (K, K - 2):
        if fit:
            eT, _ = apply_field(N, "T", i, src, kk, fit["T"]); eD, _ = apply_field(N, "Td", i, src, kk, fit["Td"]); dp.append(eT["physical+hourly"] - eD["physical+hourly"])
        else:
            eT, _ = estimates(N, "T", i, src, kk); eD, _ = estimates(N, "Td", i, src, kk); dp.append(eT["idw"] - eD["idw"])
    return np.column_stack(cols + [dp[0], dp[0] - dp[1]]), fs


def fog_trees():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=200, min_samples_leaf=80, l2_regularization=1.0, random_state=0)


def cloud_and_fog(N, keep):
    n = len(N["ids"]); Kte = keep["Kte"]; Ktr = np.where(N["train"])[0]; res = {}
    ceil, fog, z = N["ceil"], N["fog"], N["z"]


    # cloud base: above ground (naive) against above sea level (level deck)
    A = np.full((n, len(Kte)), NAN); Mh = A.copy()
    for i in range(n):
        others = np.array([j for j in range(n) if j != i]); a, m, ok = base_est(N, i, others, Kte)
        A[i] = np.where(ok, a, NAN); Mh[i] = np.where(ok, m, NAN)
    truth = np.minimum(ceil[:, Kte], 3600.0); low = truth <= 150.0; o = {}
    for name, p in (("above ground (idw of ceilings)", A), ("above sea level (level deck minus the place's height)", Mh)):
        m = np.isfinite(p) & np.isfinite(truth); mm = m & (truth < 3600)
        y = low[m].astype(float); al = p[m] <= 150.0
        o[name] = dict(mae_m_when_a_ceiling=round(float(np.mean(np.abs(p - truth)[mm])), 0), low_base_rate=round(float(y.mean()), 4), low_roc_auc=round(float(roc_auc_score(y, -p[m])), 3),
                       low_alert_at_150m={k: v for k, v in V.scores(*V.contingency(al, y)).items() if k in ("pod", "precision", "precision_lift", "bias", "ets", "peirce", "sedi")})
        hi = z > 100
        mh = m & hi[:, None]; yh = low[mh].astype(float)
        o[name]["stations_above_100m"] = dict(stations=[N["ids"][j] for j in np.where(hi)[0]], low_base_rate=round(float(yh.mean()), 4), low_roc_auc=round(float(roc_auc_score(yh, -p[mh])), 3),
                                              mae_m=round(float(np.mean(np.abs(p - truth)[mh & (truth < 3600)])), 0),
                                              ets_at_150m=V.scores(*V.contingency(p[mh] <= 150.0, yh))["ets"])
    res["cloud_base_ceiling_at_or_below_150m"] = o

    # fog at a place with no sensor: now and within 2 h

    rng = np.random.default_rng(0); Ktr_s = np.sort(rng.choice(Ktr[Ktr > 3], min(len(Ktr) - 4, 14000), replace=False)); Kte_s = Kte[Kte > 3]
    last = fog.shape[1] - 1
    targets = {"fog now": lambda i, K: fog[i, K],
               "fog within 2 h (none now)": lambda i, K: np.where(fog[i, K] == 0, np.fmax(fog[i, np.minimum(K + 1, last)], fog[i, np.minimum(K + 2, last)]), NAN)}
    names = ("near", "field-raw", "field")
    P = {t: {m: [] for m in names} for t in targets}; Y = {t: [] for t in targets}; NODE = {t: [] for t in targets}; HR = {t: [] for t in targets}
    Ptu = {t: {m: [] for m in names} for t in targets}; Ytu = {t: [] for t in targets}
    Ktu_s = np.where((N["C"]["t_utc"] >= F.TRAIN_END) & (N["C"]["t_utc"] < F.TUNE_END) & N["C"]["season"])[0]
    for i in range(n):
        others = np.array([j for j in range(n) if j != i])
        fit = {var: dict(keep["fits"][var][i], gb=None) for var in ("T", "Td")}                   # this fold's field: never saw station i
        tr = {False: [], True: []}
        for j in others:
            src = others[others != j]
            for use in (False, True):
                tr[use].append(fog_feats(N, j, src, Ktr_s, fit if use else None)[0])
        te = {use: fog_feats(N, i, others, Kte_s, fit if use else None) for use in (False, True)}
        tu = {use: fog_feats(N, i, others, Ktu_s, fit if use else None) for use in (False, True)}
        for t, fn in targets.items():
            ytr = np.concatenate([fn(j, Ktr_s) for j in others]); yte = fn(i, Kte_s); ytu = fn(i, Ktu_s); ok = np.isfinite(yte); oku = np.isfinite(ytu)
            for use, name in ((False, "field-raw"), (True, "field")):
                Xtr = np.concatenate(tr[use]); m = np.isfinite(ytr)
                g = fog_trees().fit(Xtr[m], ytr[m]); P[t][name].append(g.predict_proba(te[use][0][ok])[:, 1]); Ptu[t][name].append(g.predict_proba(tu[use][0][oku])[:, 1])
            P[t]["near"].append(te[True][1][ok]); Ptu[t]["near"].append(tu[True][1][oku])
            Y[t].append(yte[ok]); Ytu[t].append(ytu[oku]); NODE[t].append(np.full(int(ok.sum()), i)); HR[t].append(Kte_s[ok])
        print("  fog with no sensor: left out %s" % N["ids"][i], flush=True)
    for t in targets:
        y = np.concatenate(Y[t]); node = np.concatenate(NODE[t]); hr = np.concatenate(HR[t]); ytu = np.concatenate(Ytu[t])
        r = V.report({m: np.concatenate(v) for m, v in Ptu[t].items()}, ytu, {m: np.concatenate(v) for m, v in P[t].items()}, y, np.full(len(y), float(ytu.mean())), node, hr, (hr - 8) // 24,
                     lead_hours=2, y1_test=None, n_boot=200)
        for m in r:
            r[m].pop("reliability_table", None)
        res["no sensor at the place: " + t] = r
    return res


# ---------------------------------------------------------------- a picture of the field
def field_map(N, when, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = int((when - F.T0).total_seconds() // 3600); K = np.array([k]); n = len(N["ids"]); src = np.arange(n)
    Kfit = np.where(N["train"] | N["test"])[0]
    T = TR.load(); s, w, nn, e = T["bounds"]; ny, nx = T["z"].shape
    la0, la1, lo0, lo1 = N["lat"].min() - 0.02, N["lat"].max() + 0.02, N["lon"].min() - 0.03, N["lon"].max() + 0.03
    i0, i1 = int((nn - la1) / (nn - s) * ny), int((nn - la0) / (nn - s) * ny); j0, j1 = int((lo0 - w) / (e - w) * nx), int((lo1 - w) / (e - w) * nx)
    glat = nn - (np.arange(i0, i1) + 0.5) * (nn - s) / ny; glon = w + (np.arange(j0, j1) + 0.5) * (e - w) / nx
    G = {kk: T[kk][i0:i1, j0:j1] for kk in TR.LAYERS}
    gdesc = np.stack([G["z"] / 100.0, -G["tpi2"] / 20.0, G["wat2"], G["wat10"]], -1).reshape(-1, 4)
    gx = (glon[None, None, :] - N["lon"][:, None, None]) * 111.2 * math.cos(math.radians(47.5)); gy = (glat[None, :, None] - N["lat"][:, None, None]) * 111.2
    gd = np.hypot(gx, gy).reshape(n, -1)
    out = {}; coef = {}; S, D, _ = weather(N, src, K)
    for var in ("T", "Td"):
        fit = fit_field(N, var, src, Kfit, learned=False); _, _, dTw = weather(N, src, K, var)
        Vs = N[var][:, K]; M = np.isfinite(Vs); Vbar = Vs[M].mean(); an = Vs - Vbar
        mean = N["desc"][M[:, 0]].mean(0); Gs = (N["desc"] - mean)[:, None, :]
        c = hourly_coef(Gs, an, M, prior_coef(fit["beta"], S, D, dTw), fit["lam"], dTw)[0]; coef[var] = c
        res = np.where(M[:, 0], an[:, 0] - (N["desc"] - mean) @ c, 0.0); wgt = (1.0 / (gd ** 2 + KM0 ** 2)) * M
        out[var] = (Vbar + (gdesc - mean) @ c + (wgt * res[:, None]).sum(0) / wgt.sum(0).clip(1e-12)).reshape(len(glat), len(glon))
    dpd = np.clip(out["T"] - out["Td"], 0, None)
    fig, ax = plt.subplots(1, 3, figsize=(15, 6.2), constrained_layout=True); ext = [glon[0], glon[-1], glat[-1], glat[0]]
    local = when.replace(tzinfo=timezone.utc).astimezone(PT).strftime("%Y-%m-%d %H:%M"); Mv = np.isfinite(N["T"][:, k]) & np.isfinite(N["Td"][:, k])
    for a, (title, img, cmap, lab, vals) in zip(ax, (("Ground height", np.clip(G["z"], 0, np.percentile(G["z"], 98)), "Greys_r", "m", None),
                                                     ("Temperature field", out["T"], "RdYlBu_r", "deg C", N["T"][Mv, k]),
                                                     ("T minus dew point (near 0: saturated air)", dpd, "viridis", "deg C", (N["T"] - N["Td"])[Mv, k]))):
        im = a.imshow(img, extent=ext, aspect=1 / math.cos(math.radians(47.6)), cmap=cmap)
        a.contour(glon, glat, G["water"], levels=[0.5], colors="k", linewidths=0.8)
        if vals is None:
            a.scatter(N["lon"][Mv], N["lat"][Mv], c="tab:red", edgecolors="k", s=40, linewidths=0.8)
        else:
            a.scatter(N["lon"][Mv], N["lat"][Mv], c=vals, cmap=cmap, norm=im.norm, edgecolors="k", s=46, linewidths=1.0)
        a.set_title(title); fig.colorbar(im, ax=a, shrink=0.75, label=lab); a.set_xlabel("longitude"); a.set_ylabel("latitude")
    fig.suptitle("The field between the weather stations, %s local (dots: the stations' own readings; black line: water)" % local)
    fig.savefig(path, dpi=110); plt.close(fig)
    return dict(hour_local=local, stations=int(Mv.sum()), S=round(float(S[0]), 2), D=round(float(D[0]), 2), water_minus_dewpoint=round(float(dTw[0]), 1),
                coef_T=dict(zip(("per 100 m", "per 20 m of valley", "water 2 km", "water 10 km"), np.round(coef["T"], 2).tolist())), dpd_min=round(float(dpd.min()), 2), dpd_max=round(float(dpd.max()), 2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="all"); ap.add_argument("--map", default=""); ap.add_argument("--no-fog", action="store_true"); ap.add_argument("--min-hours", type=int, default=200)
    a = ap.parse_args()
    out_p = os.path.join(OUT, "field_interp.json")

    def save(key, value):                                         # re-read first: another run may have written another network meanwhile
        cur = json.load(open(out_p)) if os.path.exists(out_p) else {}
        cur[key] = value; json.dump(cur, open(out_p, "w"), indent=1)
    R, reg = region(); geometry(R)
    if a.set in ("region", "both", "all"):
        print("region: %d airports" % len(R["ids"]), flush=True)
        r, keep = evaluate(R); print(json.dumps({k: r[k] for k in ("T", "Td", "T-Td")}, indent=0)[:3000], flush=True)
        save("region", r)
        if not a.no_fog:
            r.update(cloud_and_fog(R, keep)); save("region", r)
    if a.set in ("homes", "both", "all"):
        H = homes(reg, a.min_hours)
        if H is None:
            print("homes: not enough station history yet (need %d hours with 20 stations)" % a.min_hours); save("homes", dict(status="not enough history yet"))
        else:
            geometry(H); print("homes: %d stations (%d dropped as off), %d training hours, %d test hours" % (len(H["ids"]), H["dropped"], int(H["train"].sum()), int(H["test"].sum())), flush=True)
            r, _ = evaluate(H); print(json.dumps({k: r[k] for k in ("T", "Td", "T-Td")}, indent=0)[:3000])
            r["period"] = dict(train=[str(H["C"]["t_utc"][np.where(H["train"])[0][j]]) for j in (0, -1)], test=[str(H["C"]["t_utc"][np.where(H["test"])[0][j]]) for j in (0, -1)])
            save("homes", r)
    if a.set in ("lake", "both", "all") or a.map:
        L = geometry(lake(reg)); print("lake: %d stations, %d training hours, %d test hours" % (len(L["ids"]), int(L["train"].sum()), int(L["test"].sum())), flush=True)
        if a.set in ("lake", "both", "all"):
            r, _ = evaluate(L); print(json.dumps({k: r[k] for k in ("T", "Td", "T-Td")}, indent=0)[:3000])
            r["period"] = dict(train=[str(L["C"]["t_utc"][np.where(L["train"])[0][j]]) for j in (0, -1)], test=[str(L["C"]["t_utc"][np.where(L["test"])[0][j]]) for j in (0, -1)])
            save("lake", r)
        if a.map:
            when = datetime.strptime(a.map, "%Y-%m-%dT%H")
            print(field_map(L, when, os.path.join(OUT, "field_map_%s.png" % a.map.replace(":", ""))))


if __name__ == "__main__":
    main()
