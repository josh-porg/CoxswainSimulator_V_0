"""Do the extra weather stations around a lake improve its wind (and so chop) forecast for the next hours?

    .venv/Scripts/python.exe research/lakes/wind_extra_stations.py data/local/sammamish/lake.json
    .venv/Scripts/python.exe research/lakes/wind_extra_stations.py data/local/whatcom/lake.json

Stations: the ones the page uses (lake.json) and the extra CWOP/APRS stations from WSDOT's map layer
(wind_stations.py; findu keeps ~7 weeks, so 2026-10-15 onward), plus the airport's ASOS speed (fog/obs_<airport>.csv).

Truth:
  Sammamish  King County's buoy on open water (hourly mean of its 15-min wind, PDT all year as calibrate_buoy found).
             Baseline: the page's forecast correction at the buoy (M3: c f(dir) U^beta s(sector), from lake.json,
             in the buoy anemometer's units).
  Whatcom    no open-water record: the lake-level home stations (lake.json lake_level), each against its own siting
             constant times the forecast (c_s U, least squares by fold).
Live signal of a station at the issue hour t: its anomaly a_s(t) = obs - c_s U_s (U_s the forecast as issued at the
station; c_s fitted on the training weeks), in units of its own anomaly spread. The buoy's own anomaly enters 2 h
late (King County publishes ~1.5 h late); a lake-level target's own anomaly enters at t (live on findu).
Model for the target's anomaly at t + L (L = 1, 2, 3, 6 h): ridge regression on the live signals (missing -> 0),
penalty chosen by inner cross-validation. Cross-validated by week (fit on the other weeks). Sets compared:
  forecast only | own lag (buoy 2 h late, or the station's own reading) | + the page's stations | + all extra stations |
  + each extra station alone (ranking) | + the airport.
Scored by RMS (m/s) over hours with a forecast of at least 1 m/s, over practice hours (5-10 local) and over windy hours
(forecast or truth >= 4 m/s). Chop: the model's chop is linear in the wind (Hs = kH U, build_lake.py), so the percentage
cut in wind error is the cut in chop error. Writes <lake>/history/wind_extra_stations.json.
"""
import csv, glob, json, math, os, sys, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import RidgeCV

CFG_PATH = os.path.abspath(sys.argv[1]); CFG = json.load(open(CFG_PATH)); LAKE = os.path.dirname(CFG_PATH)
HIST = os.path.join(LAKE, "history")
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(CODE, "sammamish"))
UA = {"User-Agent": "CoxswainSimulator lake study (research)"}
MPH, KT = 0.44704, 0.514444
LEADS = (1, 2, 3, 6)
START = "2026-10-15T00:00"
TZ = ZoneInfo("America/Los_Angeles")


def key(dt):
    return dt.strftime("%Y-%m-%dT%H:00")


def station_hourly(call):
    acc = {}
    for r in csv.DictReader(open(os.path.join(HIST, "%s.csv" % call))):
        try:
            t = datetime.strptime(r["t"], "%Y%m%d%H%M%S"); s = float(r["mph"]) * MPH
        except (ValueError, TypeError):
            continue
        if not 0 <= s < 45:
            continue
        acc.setdefault(key(t), []).append(s)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def station_forecast(call):
    F = {}
    for r in csv.DictReader(open(os.path.join(HIST, "forecast_%s.csv" % call))):
        try:
            F[r["t"]] = float(r["speed_ms"])
        except (ValueError, TypeError):
            pass
    return F


def airport_hourly():
    ap = CFG.get("fog", {}).get("airport")
    p = os.path.join(LAKE, "fog", "obs_%s.csv" % ap)
    if not ap or not os.path.exists(p):
        return None, {}
    acc = {}
    for r in csv.DictReader(open(p)):
        try:
            t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=TZ).astimezone(timezone.utc).replace(tzinfo=None)
            s = float(r["sknt"]) * KT
        except (ValueError, TypeError, KeyError):
            continue
        acc.setdefault(key(t), []).append(s)
    return ap, {k: float(np.mean(v)) for k, v in acc.items()}


def buoy_forecast():
    """forecast_buoy.json (the archive calibrate_buoy.py used, which ended 2026-10-19), extended to today. Units checked on
    the overlap: the archive's request is not saved, so the first refetched day is compared before appending."""
    import calibrate_buoy as CB
    p = os.path.join(CB.B, "forecast_buoy.json"); d = json.load(open(p)); h = d["hourly"]
    last = h["time"][-1][:10]; today = datetime.now(timezone.utc).date().isoformat()
    if last < today:
        u = ("https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=%.5f&longitude=%.5f&start_date=%s&end_date=%s"
             "&hourly=wind_speed_10m,wind_direction_10m,wind_gusts_10m&models=gfs_seamless&wind_speed_unit=ms&timezone=GMT" % (CB.BUOY[0], CB.BUOY[1], last, today))
        n = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=120).read())["hourly"]
        old = {t: s for t, s in zip(h["time"], h["wind_speed_10m"])}
        ov = [(old[t], s) for t, s in zip(n["time"], n["wind_speed_10m"]) if t in old and old[t] is not None and s is not None]
        ratio = sum(a for a, _ in ov) / max(sum(b for _, b in ov), 1e-9)
        if not 0.97 < ratio < 1.03:
            raise ValueError("forecast_buoy.json units differ from m/s (overlap ratio %.3f): not extended" % ratio)
        keep = [i for i, t in enumerate(n["time"]) if t > h["time"][-1]]
        for k in h:
            h[k] = h[k] + [n[k][i] for i in keep]
        json.dump(d, open(p, "w"))
        print("forecast at the buoy extended to %s (overlap ratio %.3f on %d hours)" % (h["time"][-1], ratio, len(ov)))
    return h


def sammamish_truth():
    import calibrate_buoy as CB
    h = buoy_forecast()
    H = CB.hourly(CB.load_buoy(), json.load(open(os.path.join(CB.B, "calibration_buoy.json")))["time_base"])
    fcor = CFG["forecast_correction"]; alpha = CFG["alpha"]
    C = np.load(os.path.join(LAKE, "components.npz"))
    cell = int(np.argmin(np.hypot((C["lat"] - CB.BUOY[0]) * 111000, (C["lon"] - CB.BUOY[1]) * 75000)))
    f16 = C["f_shore"][:, cell] * (1 - alpha * np.clip(C["sx"][:, cell] / 12.0, 0, 1))
    T, P = {}, {}
    for t, s, d in zip(h["time"], h["wind_speed_10m"], h["wind_direction_10m"]):
        if s is None or t < START or t not in H:
            continue
        sec = int(round(d / 45.0)) % 8
        P[t] = fcor["k"] / CB.HEIGHT_TO_10M * CB.interp16(f16, d) * (s ** fcor["beta"]) * fcor["sectors"][sec]
        T[t] = H[t][0]
    return {"buoy": (T, P)}, 2                               # truth series per target; own-lag latency (h)


def page_method(rows, P, T, L):
    """the page's own live correction (index.html nowcast()) at the buoy: each station's ratio to the calibrated expectation,
    clamped to [0.3, 3], log-averaged with the published weights (the buoy 2 h late), faded with tau_h; times P."""
    cal = json.load(open(os.path.join(LAKE, "..", "raceday", "site", os.path.basename(LAKE), "calibration.json")))
    W = cal.get("weights") or {}; tau = cal["tau_h"]; mn = cal["min_forecast_ms"]
    O = {c: station_hourly(c) for c in W if c != "KCSAMM" and os.path.exists(os.path.join(HIST, "%s.csv" % c))}
    Fd = {}
    for c in O:
        for r in csv.DictReader(open(os.path.join(HIST, "forecast_%s.csv" % c))):
            try:
                Fd.setdefault(c, {})[r["t"]] = (float(r["speed_ms"]), float(r["dir"]))
            except (ValueError, TypeError):
                pass
    import calibrate_buoy as CB
    out = []
    for r in rows:
        lw = ls = 0.0
        for c, w in W.items():
            if not w:
                continue
            if c == "KCSAMM":
                k0 = r["own"]
                if k0 not in T or P.get(k0) is None:
                    continue
                o, e = T[k0], P[k0]                 # the buoy against the page's corrected forecast there
            else:
                k0 = r["t"]
                if c not in O or k0 not in O[c] or k0 not in Fd.get(c, {}) or Fd[c][k0][0] < mn:
                    continue
                st = cal["stations"][c]; o = O[c][k0]; e = st["siting"] * CB.interp16(st["factor16"], Fd[c][k0][1]) * Fd[c][k0][0]
            rr = min(3, max(0.3, o / max(e, 0.2))); lw += w; ls += w * math.log(rr)
        R = math.exp(ls / lw) if lw >= 0.2 else 1.0
        out.append(P[r["k"]] * (1 + (R - 1) * math.exp(-L / tau)))
    return np.array(out)


def wk(k):
    return (datetime.fromisoformat(k) - datetime(2026, 10, 15)).days // 7


def main():
    page = [s["call"] for s in CFG["stations"] if s.get("source", "cwop") == "cwop"]
    layer = json.load(open(os.path.join(HIST, "layer_stations.json")))
    extra = sorted(s["call"] for s in layer if s["cwop"] and s["call"] not in page and os.path.exists(os.path.join(HIST, "forecast_%s.csv" % s["call"])))
    pos = {s["call"]: (s["lat"], s["lon"]) for s in layer if s["cwop"]}
    pos.update({s["call"]: (s["lat"], s["lon"]) for s in CFG["stations"]})
    O, Fc = {}, {}
    for c in page + extra:
        O[c], Fc[c] = station_hourly(c), station_forecast(c)
    ap, A = airport_hourly()
    if os.path.basename(LAKE) == "sammamish":
        targets, lag = sammamish_truth()
    else:                                                    # lake-level home stations as truth: siting constant x forecast
        targets, lag = {}, 0
        for s in CFG["stations"]:
            if s.get("lake_level") and s["call"] in O:
                T = {k: v for k, v in O[s["call"]].items() if k >= START and Fc[s["call"]].get(k) is not None}
                c = sum(T[k] * Fc[s["call"]][k] for k in T) / sum(Fc[s["call"]][k] ** 2 for k in T)
                targets[s["call"]] = (T, {k: c * Fc[s["call"]][k] for k in T})
    lat0, lon0 = CFG["origin"]
    dist = {c: round(math.hypot((pos[c][0] - lat0) * 111.2, (pos[c][1] - lon0) * 111.2 * math.cos(math.radians(lat0))), 1) for c in pos}
    res = dict(page_stations=page, extra_stations=extra, airport=ap, km_from_lake_centre={c: dist.get(c) for c in page + extra}, targets={})
    for tname, (T, P) in targets.items():
        hours = sorted(k for k in T if P.get(k) is not None and P[k] >= 0.5)
        weeks = np.array([wk(k) for k in hours])
        if len(set(weeks)) < 3:
            print("%s: only %d weeks of hours since %s, skipped (refresh history with fetch_history.py)" % (tname, len(set(weeks)), START)); continue

        out = {}
        for L in LEADS:
            rows = []
            for k in hours:
                t = key(datetime.fromisoformat(k) - timedelta(hours=L))
                own = key(datetime.fromisoformat(t) - timedelta(hours=lag))
                rows.append(dict(k=k, t=t, own=own))
            y = np.array([T[r["k"]] - P[r["k"]] for r in rows])
            base = np.array([P[r["k"]] for r in rows]); truth = base + y
            local = np.array([datetime.fromisoformat(r["k"]).replace(tzinfo=timezone.utc).astimezone(TZ).hour for r in rows])
            windy = (base >= 4) | (truth >= 4); practice = (local >= 5) & (local <= 10)

            def feats(cols, tr):
                """matrix of live anomalies; constants fitted on rows tr only."""
                X = np.zeros((len(rows), len(cols)))
                for j, c in enumerate(cols):
                    if c == "__own__":
                        src_o, src_p, when = T, P, "own"
                        a = np.array([(src_o[r[when]] - src_p[r[when]]) if (r[when] in src_o and src_p.get(r[when]) is not None) else np.nan for r in rows])
                    else:
                        if c == "__airport__":
                            o, f = A, (Fc[page[0]] if page else {})     # the airport against the regional forecast at the first page station
                        else:
                            o, f = O[c], Fc[c]
                        ob = np.array([o.get(r["t"], np.nan) for r in rows]); fc = np.array([f.get(r["t"], np.nan) if f.get(r["t"]) is not None else np.nan for r in rows])
                        ok = tr & np.isfinite(ob) & np.isfinite(fc)
                        cs = (ob[ok] @ fc[ok]) / max(fc[ok] @ fc[ok], 1e-9) if ok.sum() > 20 else 0.0
                        a = ob - cs * fc
                    okt = tr & np.isfinite(a)
                    sd = np.std(a[okt]) if okt.sum() > 20 else 1.0
                    X[:, j] = np.where(np.isfinite(a), a / max(sd, 1e-6), 0.0)
                return X

            def cv(cols):
                if not cols:
                    return np.zeros(len(y))
                pred = np.zeros(len(y))
                for w in np.unique(weeks):
                    tr, te = weeks != w, weeks == w
                    X = feats(cols, tr)
                    m = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(X[tr], y[tr])
                    pred[te] = m.predict(X[te])
                return pred

            def score(pr):
                e = truth - np.maximum(base + pr, 0)
                rm = lambda m: round(float(np.sqrt(np.mean(e[m] ** 2))), 3) if m.any() else None   # noqa: E731
                return dict(all=rm(np.ones(len(e), bool)), practice=rm(practice), windy=rm(windy))

            own = ["__own__"]
            others = [c for c in page if c != tname]
            sets = {"forecast only": [], "own lag": own, "+ page stations": own + others, "+ all extra": own + others + extra}
            if A:
                sets["+ page + airport"] = own + others + ["__airport__"]
            R = {n: score(cv(c)) for n, c in sets.items()}
            if os.path.basename(LAKE) == "sammamish":
                R["page's live method (published weights)"] = score(page_method(rows, P, T, L) - base)
            single = {c: score(cv(own + others + [c]))["all"] for c in extra}
            R["each extra alone (with page stations)"] = dict(sorted(single.items(), key=lambda x: x[1]))
            best = [c for c, _ in sorted(single.items(), key=lambda x: x[1])[:3]]
            R["+ best 3 extra (chosen on all weeks: optimistic)"] = score(cv(own + others + best)) | dict(stations=best)
            out[L] = dict(hours=len(y), mean_truth=round(float(truth.mean()), 2), **R)
            print("%s L=%dh n=%d | %s" % (tname, L, len(y), " | ".join("%s %s" % (n, R[n]["all"]) for n in sets)))
            if "page's live method (published weights)" in R:
                print("      page's live method:", R["page's live method (published weights)"])
            print("      practice:", {n: R[n]["practice"] for n in sets}, " windy:", {n: R[n]["windy"] for n in sets})
            print("      best single extras:", list(R["each extra alone (with page stations)"].items())[:5], " page+own:", R["+ page stations"]["all"])
        res["targets"][tname] = out
    json.dump(res, open(os.path.join(HIST, "wind_extra_stations.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
