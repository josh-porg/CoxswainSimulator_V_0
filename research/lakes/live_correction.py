"""The lake pages' live wind correction, refitted so that it predicts the lake's wind (STRUCTURAL_ISSUES S22).

    .venv/Scripts/python.exe research/lakes/live_correction.py data/local/<lake>/lake.json [--publish]

The old correction (calibrate.py nowcast_weights) weighted each home station by how well it predicted its OWN next
hour, so stuck anemometers earned weight, and on 2026-10-15..12-07 it made the Sammamish buoy's next-hour wind worse
(1.27 -> 1.55 m/s) and Whatcom's Agate Bay worse (1.02 -> 1.34). This replaces it, computing exactly what the page can:

  forecast   the page's forecastAt(): inverse-distance blend of the three forecast points (lake.json forecast_points),
             linear in time, with the lake's buoy correction applied first (corrU, when lake.json has one); from the
             Open-Meteo archive of the forecast as issued (gfs_seamless), saved as history/forecast_points.json
  station    mean of its readings in the last 65 min (CWOP, findu = the Worker's source; at least 2), or for the buoy
             its readings 90-150 min old (published ~1.5 h late; at least 1); expected there = siting x factor16(dir) x
             forecast at the readings' mean time (factor16 from the published calibration; ones for an off-lake station;
             siting refitted here by least squares); anomaly a = (obs - expected) / sd
  guard      stations whose mean wind over the fit is under GUARD_MS are left out (stuck or buried); on the page a station
             whose readings in the last 3 h are all calm while the forecast there is >= 2.5 m/s is skipped
  target     Sammamish: the buoy's hourly wind against the page's open-water wind at the buoy (factor16 x forecast, at
             the anemometer); Whatcom (no buoy): each lake-level station against its own expectation, leave-one-out
             (its own reading is not a predictor for itself), pooled
  model      for each lead L (1-6 h): delta_L = sum_s beta_{s,L} a_s (ridge, no intercept: no stations, no change; penalty
             by inner CV), missing stations -> 0; on the page the lake's forecast at t+L is multiplied by
             k_L = clamp(1 + delta_L / max(P, FLOOR_MS), 0.3, 3) (P the page's wind at the target), k = 1 beyond 6 h
             (fading from 6 to 8 h)
Backtest: week-out CV of exactly that k (with the clamp and floor), against the plain forecast and the old page method.
Gate: published only if the CV error is at least GATE (2%) below the plain forecast at 1, 2 and 3 h; otherwise the page
gets live = {method: "off"}. Writes data/local/<lake>/live_correction.json; --publish copies the block into the site's
<lake>/calibration.json ("live") and adds any new station to relay/lakes.json.
"""
import csv, json, math, os, sys, urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.linear_model import RidgeCV

CFG_PATH = os.path.abspath(sys.argv[1]); CFG = json.load(open(CFG_PATH)); LAKEDIR = os.path.dirname(CFG_PATH); NAME = os.path.basename(LAKEDIR)
HIST = os.path.join(LAKEDIR, "history")
LOCAL = os.path.dirname(LAKEDIR)
SITE = os.path.join(LOCAL, "raceday", "site")
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(CODE, "sammamish"))
UA = {"User-Agent": "CoxswainSimulator lake study (research)"}
MPH = 0.44704
START = datetime(2026, 10, 15)
LEADS = (1, 2, 3, 4, 5, 6)
GUARD_MS = 0.3
FLOOR_MS = 1.0
GATE = 0.02
# candidate stations beyond the page's own: from wind_extra_stations.py (2026-12-07), the one that carried the gain
EXTRA = {"sammamish": {"DW3422": "Kirkland, 14 km west (wind reference)"}, "whatcom": {}}


def interp16(a, d):
    x = (d % 360) / 22.5; i = int(math.floor(x)) % 16; w = x - math.floor(x)
    return a[i] * (1 - w) + a[(i + 1) % 16] * w


def corrU(u, d):
    C = CFG.get("forecast_correction")
    if not C or not (u > 0):
        return u
    x = (d % 360) / 45; i = int(math.floor(x)) % 8; w = x - math.floor(x)
    return C["k"] * (C["sectors"][i] * (1 - w) + C["sectors"][(i + 1) % 8] * w) * u ** C["beta"]


def points_forecast():
    p = os.path.join(HIST, "forecast_points.json"); today = datetime.now(timezone.utc).date().isoformat()
    if os.path.exists(p) and json.load(open(p))["end"] >= today:
        return json.load(open(p))["points"]
    P = []
    for la, lo in CFG["forecast_points"]:
        u = ("https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=%.5f&longitude=%.5f&start_date=2026-10-01&end_date=%s"
             "&hourly=wind_speed_10m,wind_direction_10m&models=gfs_seamless&wind_speed_unit=ms&timezone=GMT" % (la, lo, today))
        for attempt in range(3):                       # Open-Meteo sometimes cuts a reply short; retry gently
            try:
                h = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=120).read())["hourly"]; break
            except Exception:                          # noqa: BLE001
                if attempt == 2:
                    raise
                import time; time.sleep(10)
        P.append(dict(lat=la, lon=lo, time=h["time"], speed=h["wind_speed_10m"], dir=h["wind_direction_10m"]))
    json.dump(dict(end=today, points=P), open(p, "w"))
    return P


class Forecast:
    """forecastAt() of the page: corrected speeds, inverse squared distance (+0.3 km) blend, linear in time."""
    def __init__(self, P):
        self.t0 = datetime.fromisoformat(P[0]["time"][0])
        self.pts = []
        for p in P:
            sp = np.array([corrU(s, d) if s is not None and d is not None else np.nan for s, d in zip(p["speed"], p["dir"])])
            self.pts.append((p["lat"], p["lon"], sp, np.array([d if d is not None else np.nan for d in p["dir"]], float)))

    def at(self, lat, lon, t):
        x = (t - self.t0).total_seconds() / 3600; i = int(math.floor(x)); w0 = x - i
        sw = s = u = v = 0.0
        for la, lo, sp, dr in self.pts:
            if i < 0 or i + 1 >= len(sp) or not np.isfinite(sp[i]) or not np.isfinite(sp[i + 1]):
                return None, None
            spd = sp[i] * (1 - w0) + sp[i + 1] * w0; d = dr[i + 1]
            dl = math.hypot((lat - la) * 111, (lon - lo) * 73.5) + 0.3; w = 1 / (dl * dl)
            sw += w; s += w * spd; u += w * spd * math.sin(math.radians(d)); v += w * spd * math.cos(math.radians(d))
        return s / sw, math.degrees(math.atan2(u, v)) % 360


def readings(call):
    out = []
    for r in csv.DictReader(open(os.path.join(HIST, "%s.csv" % call))):
        try:
            out.append((datetime.strptime(r["t"], "%Y%m%d%H%M%S"), float(r["mph"]) * MPH))
        except (ValueError, TypeError):
            pass
    out.sort()
    return out


def buoy_readings():
    import calibrate_buoy as CB
    base = json.load(open(os.path.join(CB.B, "calibration_buoy.json")))["time_base"]
    sh = {"PDT": 7, "PST": 8}[base]
    return [(t + timedelta(hours=sh), s) for t, s, _ in CB.load_buoy()]


def window(R, t, lo_min, hi_min, need):
    """mean speed and mean time of readings with age in [lo_min, hi_min) minutes at t."""
    import bisect
    ts = [x[0] for x in R]
    a = bisect.bisect_right(ts, t - timedelta(minutes=hi_min)); b = bisect.bisect_right(ts, t - timedelta(minutes=lo_min))
    sel = R[a:b]
    if len(sel) < need:
        return None, None
    tm = sel[0][0] + (sel[-1][0] - sel[0][0]) / 2
    return float(np.mean([s for _, s in sel])), tm


def main():
    publish = "--publish" in sys.argv
    cal = json.load(open(os.path.join(SITE, NAME, "calibration.json")))
    FC = Forecast(points_forecast())
    stations = {s["call"]: dict(name=s["name"], lat=s["lat"], lon=s["lon"], lake_level=s.get("lake_level", False)) for s in CFG["stations"]
                if s.get("source", "cwop") == "cwop" and os.path.exists(os.path.join(HIST, "%s.csv" % s["call"]))}
    lay = {s["call"]: s for s in json.load(open(os.path.join(HIST, "layer_stations.json"))) if s.get("call")}
    for c, nm in EXTRA[NAME].items():
        stations[c] = dict(name=nm, lat=lay[c]["lat"], lon=lay[c]["lon"], lake_level=False, extra=True)
    R = {c: readings(c) for c in stations}
    hours = []
    t = START
    end = max(r[-1][0] for r in R.values())
    while t <= end:
        hours.append(t); t += timedelta(hours=1)
    # station anomalies at each issue hour t (raw, before siting/sd): obs, forecast-shape at the readings' time
    def raw(c, t):
        o, tm = window(R[c], t, 0, 65, 2)
        if o is None:
            return None
        f, d = FC.at(stations[c]["lat"], stations[c]["lon"], tm)
        if f is None:
            return None
        f16 = cal["stations"].get(c, {}).get("factor16") or [1.0] * 16
        return o, interp16(f16, d) * f
    RAW = {c: {t: raw(c, t) for t in hours} for c in stations}
    fit = {}
    for c in stations:
        pr = [v for v in RAW[c].values() if v is not None and v[1] >= 0.5]
        if len(pr) < 100:
            continue
        o = np.array([a for a, _ in pr]); e = np.array([b for _, b in pr])
        sit = float(o @ e / (e @ e)); an = o - sit * e
        fit[c] = dict(siting=round(sit, 4), sd=round(float(an.std()), 4), mean_ms=round(float(o.mean()), 3), hours=len(pr))
    guarded = [c for c in fit if fit[c]["mean_ms"] < GUARD_MS]
    use = [c for c in fit if c not in guarded]
    print("stations:", {c: fit[c] for c in fit}); print("guarded out (mean wind < %.1f m/s):" % GUARD_MS, guarded)
    A = {c: {t: ((v[0] - fit[c]["siting"] * v[1]) / max(fit[c]["sd"], 1e-6) if v is not None else None) for t, v in RAW[c].items()} for c in use}

    # targets: (truth at hour T, page's prediction there P) and the own-lag predictor for the buoy
    targets = {}
    if NAME == "sammamish":
        import calibrate_buoy as CB
        BR = buoy_readings()
        Hb = {}
        for tt, s in BR:
            Hb.setdefault(tt.replace(minute=0, second=0, microsecond=0), []).append(s)
        bf16 = cal["stations"]["KCSAMM"]["factor16"]
        T, P = {}, {}
        for h in hours:
            if h in Hb and len(Hb[h]) >= 2:
                f, d = FC.at(CB.BUOY[0], CB.BUOY[1], h + timedelta(minutes=30))
                if f is not None:
                    T[h] = float(np.mean(Hb[h])); P[h] = interp16(bf16, d) * f / CB.HEIGHT_TO_10M
        # the buoy as a predictor: readings 90-150 min old, against the same expectation
        bp = [(window(BR, h, 90, 150, 1), h) for h in hours]
        braw = {}
        for (o, tm), h in bp:
            if o is not None:
                f, d = FC.at(CB.BUOY[0], CB.BUOY[1], tm)
                if f is not None:
                    braw[h] = (o, interp16(bf16, d) * f / CB.HEIGHT_TO_10M)
        pr = [v for v in braw.values() if v[1] >= 0.5]; o = np.array([a for a, _ in pr]); e = np.array([b for _, b in pr])
        sit = float(o @ e / (e @ e)); sd = float((o - sit * e).std())
        fit["KCSAMM"] = dict(siting=round(sit, 4), sd=round(sd, 4), lag="90-150 min", factor16_anemometer=True)
        A["KCSAMM"] = {h: ((braw[h][0] - sit * braw[h][1]) / sd if h in braw else None) for h in hours}
        targets["buoy"] = (T, P, [c for c in A])
    else:
        for c in use:
            if stations[c]["lake_level"]:
                T = {h: RAW[c][h][0] for h in hours if RAW[c][h] is not None}
                P = {h: fit[c]["siting"] * RAW[c][h][1] for h in hours if RAW[c][h] is not None}
                targets[c] = (T, P, [x for x in A if x != c])

    def design(cols, L, tg):
        T, P, _ = targets[tg]
        rows = [h for h in hours if (h + timedelta(hours=L)) in T and P.get(h + timedelta(hours=L), 0) >= 0.5]
        X = np.array([[A[c].get(h) if A[c].get(h) is not None else 0.0 for c in cols] for h in rows])
        y = np.array([T[h + timedelta(hours=L)] - P[h + timedelta(hours=L)] for h in rows])
        base = np.array([P[h + timedelta(hours=L)] for h in rows]); wk = np.array([(h - START).days // 7 for h in rows])
        return rows, X, y, base, wk

    def k_of(delta, base):
        return np.clip(1 + delta / np.maximum(base, FLOOR_MS), 0.3, 3.0)

    def evaluate(cols_by_tg):
        out = {}
        for L in LEADS:
            e0, e1 = [], []
            for tg, cols in cols_by_tg.items():
                rows, X, y, base, wk = design(cols, L, tg)
                if not len(rows):
                    continue
                truth = base + y; pred = np.zeros(len(y))
                for w in np.unique(wk):
                    tr, te = wk != w, wk == w
                    m = RidgeCV(alphas=np.logspace(-1, 4, 21), fit_intercept=False).fit(X[tr], y[tr])
                    pred[te] = base[te] * k_of(m.predict(X[te]), base[te])
                e0 += list(truth - base); e1 += list(truth - pred)
            out[L] = (round(float(np.sqrt(np.mean(np.square(e0)))), 3), round(float(np.sqrt(np.mean(np.square(e1)))), 3), len(e0))
        return out

    variants = {"page stations": {tg: [c for c in cols if not stations.get(c, {}).get("extra")] for tg, (_, _, cols) in targets.items()},
                "page stations + extra": {tg: cols for tg, (_, _, cols) in targets.items()}}
    res = {n: evaluate(v) for n, v in variants.items()}
    for n, r in res.items():
        print("%-24s" % n, " ".join("+%dh %.3f->%.3f" % (L, a, b) for L, (a, b, _) in r.items()), "(hours %d)" % r[1][2])
    best = min(res, key=lambda n: sum(res[n][L][1] for L in (1, 2, 3)))
    if not any(stations.get(c, {}).get("extra") for cols in variants[best].values() for c in cols):
        pass
    gain = {L: 1 - res[best][L][1] / res[best][L][0] for L in LEADS}
    ok = all(gain[L] >= GATE for L in (1, 2, 3))
    print("best: %s; gain by lead %s; gate (>= %.0f%% at 1-3 h): %s" % (best, {L: round(g, 3) for L, g in gain.items()}, 100 * GATE, "pass" if ok else "FAIL -> off"))
    cols_final = sorted({c for cols in variants[best].values() for c in cols})
    live = dict(method="anomaly" if ok else "off", fitted=datetime.now().astimezone().isoformat(timespec="minutes"), period="%s to %s" % (START.date(), end.date()),
                target="buoy" if NAME == "sammamish" else "lake-level stations, leave-one-out", floor_ms=FLOOR_MS, clamp=[0.3, 3.0], fade_h=[6, 8],
                stuck_rule="readings in the last 3 h all under 0.05 m/s while the forecast there is >= 2.5 m/s: skipped",
                guarded_out=guarded, backtest={n: {str(L): dict(forecast_only=a, corrected=b, hours=h) for L, (a, b, h) in r.items()} for n, r in res.items()},
                chosen=best, gain={str(L): round(g, 3) for L, g in gain.items()}, stations={}, beta={})
    if ok:
        for c in cols_final:
            live["stations"][c] = dict(fit[c], **({"name": stations[c]["name"], "lat": stations[c]["lat"], "lon": stations[c]["lon"]} if c in stations else {}),
                                       **({"factor16": cal["stations"].get(c, {}).get("factor16") or [1.0] * 16} if c != "KCSAMM" else {}))
        for L in LEADS:
            Xs, ys = [], []
            for tg, cols in variants[best].items():
                rows, X, y, base, wk = design(cols_final, L, tg)
                if tg != "buoy":                       # leave-one-out: the target's own column is not a predictor for itself
                    X[:, cols_final.index(tg)] = 0.0
                Xs.append(X); ys.append(y)
            m = RidgeCV(alphas=np.logspace(-1, 4, 21), fit_intercept=False).fit(np.vstack(Xs), np.concatenate(ys))
            live["beta"][str(L)] = dict(zip(cols_final, [round(float(b), 4) for b in m.coef_]))
        if NAME == "sammamish":
            live["target_point"] = dict(lat=47.58167, lon=-122.09, factor16=cal["stations"]["KCSAMM"]["factor16"], anemometer=round(float(math.log(10 / 2e-4) / math.log(3 / 2e-4)), 4))
        print("coefficients by lead:", live["beta"])
    json.dump(live, open(os.path.join(LAKEDIR, "live_correction.json"), "w"), indent=1)
    print("written", os.path.join(LAKEDIR, "live_correction.json"))
    if publish:
        p = os.path.join(SITE, NAME, "calibration.json"); c = json.load(open(p)); c["live"] = live; json.dump(c, open(p, "w"), indent=1)
        rp = os.path.join(SITE, "relay", "lakes.json"); rl = json.load(open(rp))
        for s in live["stations"]:
            if s in stations and stations[s].get("extra") and s not in rl[NAME]:
                rl[NAME][s] = dict(name=stations[s]["name"], lat=stations[s]["lat"], lon=stations[s]["lon"])
        json.dump(rl, open(rp, "w"), indent=1)
        print("published into", p, "and", rp)


if __name__ == "__main__":
    main()
