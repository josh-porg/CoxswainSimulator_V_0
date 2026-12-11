"""Traffic cameras as fog sensors: each camera's fog reading, and fog at one camera forecast from the others.

    .venv/Scripts/python.exe research/lakes/camnet/camera_nodes.py [--data DIR] [--force]

Why (user, 2026-12-08): if some cameras report drops in visibility, can a drop be forecast at other cameras, by
machine learning rather than a rule? The record starts 2026-12-08 (site repo relay/cam_network.py, ~530 cameras every
10 minutes, numbers only; copied to data/local/camnet/net by sammamish/sync_cameras.py), so this script first says how
much there is and fits the models only when there is enough (READY); the automatic driver (auto_analyse.py) runs it
as the record grows.

A camera's reading (as camera_label.py reads the lake's WSDOT cameras): fog takes the far view's contrast toward
zero while the near road stays sharp (Koschmieder), so the measure is the far-to-near sharpness ratio (band 1 over
band 5), read against the camera's own clear reference: the 80th percentile of that ratio over the previous 21 days in
the same light (day: within 2 h of the hour; night: any hour), needing 20 frames. rel = ratio / reference; fog under
REL_FOG, clear over REL_CLEAR, otherwise unknown; twilight unknown. Per camera and hour: fog if at least half the
labelled frames say fog, clear if none does. Times in the files are Pacific clock time (the recorder writes local
HH:MM; the file's name is the Pacific date). Provisional thresholds, as in camera_label.py: no fitted threshold yet.

Forecast (when READY): for a camera clear now, fog there within 1, 2, 3 h. Split by day: first 60% fit, next 20% tune
(alert threshold), last 20% test. Models (boosted trees, as fog_network_ml.py):
  clim       the fitting days' rate at this hour of day
  near       the share of cameras within 15 km in fog now (the simple rule to beat)
  own        the camera's own reading and its trend, light, hour, its terrain (terrain.py)
  net        own + the nearest 8 cameras with a reading (fog, rel, trend, distance, bearing, height difference) + how much
             fog within 5/15/40 km, among cameras higher and lower, the nearest foggy camera, and the change in an hour
  net+field  net + the physical field's T - Td at the camera and its 2 h change (field_interp.py on the region's
             stations), wind, and the night-cooling index
  hop        a modern Hopfield network on net's inputs (hopfield.py): the forecast is the fog rate among the stored
             camera-hours most like this one, with learned keys; hop-grow = the same with the tuning days added to
             the memory without refitting (--no-hop skips both)
Scores: verify.py (base rate, ROC area, average precision and its lift, Brier parts, alert scores with day-block
intervals). Writes data/local/camnet/camera_nodes.json.
"""
import argparse, csv, glob, gzip, json, math, os, sys
from datetime import datetime, timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, os.path.join(CODE, "..", "sammamish"))
import impairment as IM                                      # noqa: E402
import lake_fog_data as LD                                   # noqa: E402
import terrain as TR                                         # noqa: E402
import verify as V                                           # noqa: E402

ROOT = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet")
REL_FOG, REL_CLEAR, REF_Q, REF_DAYS, REF_MIN = 0.35, 0.70, 80, 21, 20          # camera_label.py's values
READY = dict(days=28, fog_nights=8, onsets=150)              # before this the models are not fitted (too few events to split three ways)
NEAR, LEADS = 8, (1, 2, 3)
T0 = datetime(2026, 12, 1)


def frames(data):
    """{camera: (hours since T0 [float], ratio)} from net/<date>.csv[.gz]."""
    acc = {}
    for p in sorted(glob.glob(os.path.join(data, "net", "????-??-??.csv*"))):
        day = datetime.strptime(os.path.basename(p)[:10], "%Y-%m-%d"); d0 = (day - T0).total_seconds() / 3600
        with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as fh:
            for r in csv.DictReader(fh):
                try:
                    h = d0 + int(r["t"][:2]) + int(r["t"][3:5]) / 60.0; v = (float(r["s1"]) + 1.0) / (float(r["s5"]) + 1.0)
                except (ValueError, KeyError, TypeError):
                    continue
                a = acc.setdefault(r["cam"], ([], [])); a[0].append(h); a[1].append(v)
    return {c: (np.array(t), np.array(v)) for c, (t, v) in acc.items()}


def light_of(hours):
    """Per whole hour since T0: 'day' (1), 'night' (-1) or twilight (0), from the sun's height at the lake."""
    out = {}
    for h in hours:
        el = LD.sun(T0 + timedelta(hours=float(h) + 0.5))[0]; out[int(h)] = 1 if el > 0 else (-1 if el < -6 else 0)
    return out


def readings(FR):
    """Hourly per camera: rel (mean of the labelled frames' ratio over reference), fog (1, 0, NaN) and soft: the
    hour's highest practice impairment held over two consecutive frames (10 minutes), each frame's rel read as a
    visibility by Koschmieder's law (impairment.py; the 200 m between far and near bands is assumed until calibrated)."""
    hmax = int(max(t.max() for t, _ in FR.values())) + 1; L = light_of(range(hmax + 1)); lt = np.array([L[h] for h in range(hmax + 1)])
    cams = sorted(FR); rel = np.full((len(cams), hmax + 1), np.nan); fog = rel.copy(); soft = rel.copy()
    for ci, c in enumerate(cams):
        t, v = FR[c]; o = np.argsort(t); t, v = t[o], v[o]; hr = t.astype(int); day = hr // 24; hod = t % 24; li = lt[hr]; rf = np.full(len(t), np.nan)
        for d in np.unique(day):
            past = (day < d) & (day >= d - REF_DAYS)
            if past.sum() < REF_MIN:
                continue
            today = day == d
            for h in np.unique(hr[today]):
                if lt[h] == 0:
                    continue
                m = past & (li == lt[h])
                if lt[h] == 1:
                    m &= np.abs(hod - (h % 24 + 0.5)) <= 2
                if m.sum() < REF_MIN:
                    continue
                r = v[today & (hr == h)] / max(np.percentile(v[m], REF_Q), 1e-6); rf[today & (hr == h)] = r
                lab = np.where(r < REL_FOG, 1.0, np.where(r > REL_CLEAR, 0.0, np.nan)); rel[ci, h] = r.mean()
                if np.isfinite(lab).any():
                    sh = np.nanmean(lab); fog[ci, h] = 1.0 if sh >= 0.5 else (0.0 if sh == 0 else np.nan)
        if np.isfinite(rf).sum() >= 2:                                # soft label: each frame with the one before it, if they are 5-15 minutes apart
            I = np.where(np.isfinite(rf), IM.impairment(IM.camera_visibility(np.nan_to_num(rf, nan=1.0))), np.nan)
            prev = np.r_[np.nan, I[:-1]]; gap = np.r_[np.inf, np.diff(t)]; pair = np.where((gap > 0.07) & (gap < 0.26), np.stack([I, prev]), np.nan)
            J = np.mean(np.maximum(pair, 1e-3) ** IM.SOFT_P, 0) ** (1.0 / IM.SOFT_P); J = np.where(J <= 1.2e-3, 0.0, J)
            for h in np.unique(hr[np.isfinite(J)]):
                soft[ci, h] = np.nanmax(J[hr == h])
    return cams, rel, fog, lt, soft


def lag(x, k):
    out = np.full_like(x, np.nan); out[..., k:] = x[..., :-k]; return out


def readiness(cams, rel, fog, n_days):
    onset = (fog == 1) & (lag(fog, 1) == 0); nH = fog.shape[1]; nights = set()
    cnt = np.nansum(fog == 1, 0)
    for h in np.where(cnt >= 5)[0]:
        nights.add(int((h - 12) // 24))
    r = dict(days_recorded=int(n_days), cameras=len(cams), cameras_with_a_reading=int(np.isfinite(fog).any(1).sum()), camera_hours_labelled=int(np.isfinite(fog).sum()),
             fog_camera_hours=int((fog == 1).sum()), onsets=int(onset.sum()), fog_nights=len(nights), hours=int(nH), needs=READY)
    r["ready"] = bool(r["days_recorded"] >= READY["days"] and r["fog_nights"] >= READY["fog_nights"] and r["onsets"] >= READY["onsets"])
    return r


def field_at_cameras(P, hours_abs):
    """T - Td at each camera from the physical field on the region's stations (field_interp.homes), and its 2 h change, wind and
    the night-cooling index; NaN where the stations' record does not reach. hours_abs: datetimes (Pacific clock) per column."""
    import field_interp as FI
    import fog_network_ml as F
    reg = FI.region()[1]; H = FI.homes(reg, min_hours=100)
    n = len(P["lat"]); nH = len(hours_abs); out = dict(dpd=np.full((n, nH), np.nan), ddpd=np.full((n, nH), np.nan), wind=np.full((n, nH), np.nan), S=np.full(nH, np.nan))
    if H is None:
        return out
    FI.geometry(H); src = np.arange(len(H["ids"]))
    k_utc = np.array([int(((t + timedelta(hours=8)) - F.T0).total_seconds() // 3600) for t in hours_abs])       # Pacific standard time to the stations' UTC hour (season Sep-Mar; one hour off in PDT weeks)
    ok = (k_utc >= 2) & (k_utc < H["T"].shape[1]) & (np.isfinite(H["T"][:, np.clip(k_utc, 0, H["T"].shape[1] - 1)]).sum(0) >= 20)
    if ok.sum() < 24:
        return out
    K = k_utc[ok]; Kfit = np.where(H["train"] | H["test"])[0]
    fit = {var: FI.fit_field(H, var, src, Kfit if len(Kfit) < 3000 else Kfit[:: len(Kfit) // 3000 + 1], learned=False) for var in ("T", "Td")}
    S, _, _ = FI.weather(H, src, K); out["S"][ok] = S
    for c in range(n):
        pt = dict(lat=float(P["lat"][c]), lon=float(P["lon"][c]), z=float(P["z"][c])); dp = []
        for kk in (K, K - 2):
            eT, _ = FI.apply_field(H, "T", pt, src, kk, fit["T"]); eD, _ = FI.apply_field(H, "Td", pt, src, kk, fit["Td"]); dp.append(eT["physical+hourly"] - eD["physical+hourly"])
        out["dpd"][c, ok] = dp[0]; out["ddpd"][c, ok] = dp[0] - dp[1]
        d = FI.place(H, pt, src)["d"]; out["wind"][c, ok] = FI.idw(np.nan_to_num(H["U"][:, K]), np.isfinite(H["U"][:, K]), d)[0]
    return out


def build(cams, rel, fog, lt, cat, with_field=True):
    """Samples: camera clear now. Returns dict of feature blocks, labels per lead, camera index, hour index."""
    pos = {c["id"]: c for c in cat["cameras"]}; keep = [i for i, c in enumerate(cams) if c in pos and np.isfinite(fog[i]).sum() >= 24]
    cams = [cams[i] for i in keep]; rel, fog = rel[keep], fog[keep]; n, nH = fog.shape
    lat = np.array([pos[c]["lat"] for c in cams]); lon = np.array([pos[c]["lon"] for c in cams]); z = np.array([pos[c].get("elev_m") or 0.0 for c in cams], float)
    d = TR.descriptors(lat, lon, z); terr = np.column_stack([z / 100.0, -d["tpi2"] / 20.0, d["wat2"], d["wat10"], d["floor2"] / 20.0, np.log1p(d["dwater"])])
    dx = (lon[None] - lon[:, None]) * 111.2 * math.cos(math.radians(47.5)); dy = (lat[None] - lat[:, None]) * 111.2; dist = np.hypot(dx, dy); np.fill_diagonal(dist, 1e6)
    f1 = lag(fog, 1); r1 = lag(rel, 1); has = np.isfinite(fog); f0 = np.nan_to_num(fog)
    hours_abs = [T0 + timedelta(hours=int(h)) for h in range(nH)]; hod = np.arange(nH) % 24
    FLD = field_at_cameras(dict(lat=lat, lon=lon, z=z), hours_abs) if with_field else None
    rows = dict(own=[], net=[], fld=[], near=[], cam=[], hour=[], y={ld: [] for ld in LEADS})
    fut = {ld: np.fmax.reduce([np.roll(fog, -k, 1) for k in range(1, ld + 1)]) for ld in LEADS}
    for ld in LEADS:
        fut[ld][:, nH - ld:] = np.nan
    order = np.argsort(dist, 1)
    for i in range(n):
        K = np.where((fog[i] == 0) & np.isfinite(fut[LEADS[-1]][i]))[0]
        if not len(K):
            continue
        own = np.column_stack([rel[i, K], rel[i, K] - r1[i, K], np.fmin(rel[i, K], np.fmin(r1[i, K], lag(rel, 2)[i, K])), lt[K], np.sin(2 * np.pi * hod[K] / 24), np.cos(2 * np.pi * hod[K] / 24),
                               np.broadcast_to(terr[i], (len(K), 6))])
        nb = np.full((len(K), NEAR, 7), np.nan); filled = np.zeros(len(K), int)
        for j in order[i, :60]:
            m = has[j, K] & (filled < NEAR)
            if not m.any():
                continue
            idx = np.where(m)[0]; slot = filled[idx]
            nb[idx, slot] = np.column_stack([fog[j, K[idx]], rel[j, K[idx]], rel[j, K[idx]] - r1[j, K[idx]], np.full(len(idx), np.log10(dist[i, j] + 0.3)),
                                             np.full(len(idx), dx[i, j] / dist[i, j]), np.full(len(idx), dy[i, j] / dist[i, j]), np.full(len(idx), (z[j] - z[i]) / 100.0)])
            filled[idx] += 1
        summ = []
        for sel in (dist[i] < 5, dist[i] < 15, dist[i] < 40, (dist[i] < 25) & (z > z[i] + 50), (dist[i] < 25) & (z < z[i] - 30)):
            w = has[sel][:, K].sum(0); sh = np.where(w > 0, f0[sel][:, K].sum(0) / np.maximum(w, 1), np.nan); summ.append(sh)
            if len(summ) == 2:
                near = np.nan_to_num(sh); w1 = np.isfinite(f1[sel][:, K]).sum(0); summ.append(sh - np.where(w1 > 0, np.nan_to_num(f1[sel][:, K]).sum(0) / np.maximum(w1, 1), np.nan))
        dn = np.where(fog[:, K] == 1, dist[i][:, None], 999.0).min(0); summ.append(np.log10(dn + 1))
        rows["own"].append(own); rows["net"].append(np.column_stack([nb.reshape(len(K), -1)] + summ)); rows["near"].append(near)
        rows["fld"].append(np.column_stack([FLD["dpd"][i, K], FLD["ddpd"][i, K], FLD["wind"][i, K], FLD["S"][K]]) if FLD else np.zeros((len(K), 0)))
        rows["cam"].append(np.full(len(K), i)); rows["hour"].append(K)
        for ld in LEADS:
            rows["y"][ld].append(fut[ld][i, K])
    D = {k: np.concatenate(v) for k, v in rows.items() if k != "y"}; D["y"] = {ld: np.concatenate(v) for ld, v in rows["y"].items()}
    return D, cams


def trees():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=200, min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def fit_and_score(D, with_field=True, hop=True):
    day = (D["hour"] - 12) // 24; days = np.unique(day); a, b = days[int(len(days) * 0.6)], days[int(len(days) * 0.8)]
    hod = D["hour"] % 24; res = {}
    X = {"own": D["own"], "net": np.column_stack([D["own"], D["net"]])}
    if with_field and np.isfinite(D["fld"]).any():
        X["net+field"] = np.column_stack([D["own"], D["net"], D["fld"]])
    for ld in LEADS:
        y = D["y"][ld]; ok = np.isfinite(y); tr, tu, te = ok & (day < a), ok & (day >= a) & (day < b), ok & (day >= b)   # an hour whose next hours were not all read is left out
        if y[tr].sum() < 30 or y[te].sum() < 15 or y[tu].sum() < 10:
            res["%d h" % ld] = dict(status="too few fog onsets in a split", fit=int(y[tr].sum()), tune=int(y[tu].sum()), test=int(y[te].sum())); continue
        clim = np.array([y[tr][hod[tr] == h].mean() if (hod[tr] == h).any() else y[tr].mean() for h in range(24)])[hod]
        Ptu, Pte = {"clim": clim[tu], "near": D["near"][tu]}, {"clim": clim[te], "near": D["near"][te]}
        for name, x in X.items():
            g = trees().fit(x[tr], y[tr]); Ptu[name] = g.predict_proba(x[tu])[:, 1]; Pte[name] = g.predict_proba(x[te])[:, 1]
        if hop:                                                          # a memory of past camera-hours (hopfield.py), on the net inputs
            from hopfield import HopfieldNowcast
            x = X["net"].astype(np.float32); Y1 = y[:, None].astype(np.float32); t = D["hour"].astype(np.int64)
            m = HopfieldNowcast("hop", epochs=6, mem_neg=60000, log=lambda s: None).fit(x[tr], Y1[tr], t[tr], x[tu], Y1[tu])
            Ptu["hop"] = m.predict(x[tu])[:, 0]; Pte["hop"] = m.predict(x[te])[:, 0]
            past = tr | tu; m.set_memory(x[past], Y1[past], t[past]); Ptu["hop-grow"] = Ptu["hop"]; Pte["hop-grow"] = m.predict(x[te])[:, 0]      # the tuning days added to the memory, no refit
        r = V.report(Ptu, y[tu], Pte, y[te], clim[te], D["cam"][te], D["hour"][te], day[te], lead_hours=ld, y1_test=np.nan_to_num(D["y"][1][te]), n_boot=200)
        for m in r:
            r[m].pop("reliability_table", None)
        res["%d h" % ld] = dict(samples=dict(fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum())), models=r)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=OUT); ap.add_argument("--force", action="store_true", help="fit even before READY (to test the mechanics)")
    ap.add_argument("--no-field", action="store_true"); ap.add_argument("--no-hop", action="store_true"); a = ap.parse_args()
    FR = frames(a.data)
    if not FR:
        print("no camera record yet"); return
    n_days = len(glob.glob(os.path.join(a.data, "net", "????-??-??.csv*")))
    cams, rel, fog, lt, soft = readings(FR); R = readiness(cams, rel, fog, n_days)
    ok = np.isfinite(soft); out = dict(made=datetime.now().isoformat(timespec="minutes"), readiness=R)
    out["soft_label"] = dict(camera_hours=int(ok.sum()), mean=round(float(np.nanmean(soft)), 4) if ok.any() else None,
                             **{"share_%s_or_more" % str(q).replace(".", "p"): round(float((soft[ok] >= q).mean()), 4) if ok.any() else None for q in (0.05, 0.2, 0.4, 0.7)},
                             note="practice impairment held 10 min; visibility from the camera by Koschmieder with an assumed 200 m span: not calibrated")
    print("soft label:", out["soft_label"])
    print("camera record: %(days_recorded)d days, %(cameras)d cameras (%(cameras_with_a_reading)d with a reading), %(camera_hours_labelled)d labelled camera-hours, "
          "%(fog_camera_hours)d in fog, %(onsets)d onsets, %(fog_nights)d fog nights; ready: %(ready)s" % R)
    if R["ready"] or a.force:
        cat = json.load(open(os.path.join(a.data, "cameras.json"), encoding="utf-8"))
        D, used = build(cams, rel, fog, lt, cat, with_field=not a.no_field); out["cameras_used"] = len(used); out["samples"] = int(len(D["cam"]))
        out["forecast"] = fit_and_score(D, with_field=not a.no_field, hop=not a.no_hop)
        for ld, r in out["forecast"].items():
            if "models" in r:
                print(ld, {m: (o["roc_auc"], o["avg_precision"], o.get("alert", {}).get("ets")) for m, o in r["models"].items()})
            else:
                print(ld, r)
    json.dump(out, open(os.path.join(a.data if a.data != OUT else OUT, "camera_nodes.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
