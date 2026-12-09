"""Does pooling lakes help? A small-scale test of the 'foundation model' idea on the lakeshore dataset.

    .venv/Scripts/python.exe research/lakes/lakeshore/pooled_model.py

Checks as for Sammamish (the use case: read shortly before practice): issued each hour 4-9 local, October-March,
fog at the airport at some point in the next 3 hours (visibility under 1 km or a WMO fog code 40-49, dry hours).
Features known at the issue hour, all relative or physical where possible:
  now, lvis, dpd, d_T3, d_dpd3, wind     the airport now and its last 3 hours
  gap, sx_now, sx_ahead, sat_margin      the lake: water minus air; Saunders' supersaturation now and projected 1-3 h
                                         (physics_nowcast.project); the radiation-fog margin
  fvis, low, inv925, lblh                the model forecast at t+2: visibility, low cloud, 925 hPa minus 2 m, mixing height
  static (pooled models only)            log lake area, shore distance, height above the lake, relief at 5 and 10 km
Models, each scored on every site (Brier; skill against persistence):
  site-only          logistic on the dynamic features, fitted on the site alone, cross-validated by week
  zero-shot          logistic (and shallow boosted trees) on all OTHER sites with the static features: a lake never seen
  pooled + tune      the zero-shot logit plus the site's own intercept and slope, fitted by week on the site
  pooled in-domain   all other sites plus the site's other weeks
Small-data case (Sammamish has ~8 weeks): each site's first 8 weeks of checks (October-November 2023) train site-only
and the fine-tune; all later checks test both. Writes data/local/lakeshore/pooled_results.json.
"""
import csv, glob, json, math, os, sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, ".."))
import lake_fog_data as LD                               # noqa: E402
import physics_nowcast as PN                             # noqa: E402
OUT = os.path.abspath(os.path.join(CODE, "..", "..", "..", "data", "local", "lakeshore"))
H = timedelta(hours=1)
DYN = ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "gap", "sx_now", "sx_ahead", "sat_margin", "fvis", "low", "inv925", "lblh"]
STATIC = ["l_area", "shore_km", "above_lake", "relief5", "relief10"]
FOG_VIS_M = 1000.0
FORWARD = "2025-07-01"                                  # forward test: train before, score after


def load(icao):
    d = os.path.join(OUT, icao)
    S = json.load(open(os.path.join(d, "site.json"))); F = json.load(open(os.path.join(d, "forecast.json")))
    tz = ZoneInfo(F["timezone"])
    Fh = {datetime.fromisoformat(t): {k: F["hourly"][k][i] for k in F["hourly"] if k != "time"} for i, t in enumerate(F["hourly"]["time"])}
    A = {}
    reports = list(csv.DictReader(open(os.path.join(d, "airport.csv"))))
    if os.path.exists(os.path.join(d, "airport_iem.csv")):          # iem_gentle.py: IEM's reports after NCEI's feed stops
        last = max(r["time_utc"] for r in reports)
        reports += [r for r in csv.DictReader(open(os.path.join(d, "airport_iem.csv"))) if r["time_utc"] > last]
    for r in reports:
        t = datetime.fromisoformat(r["time_utc"]).replace(tzinfo=timezone.utc).astimezone(tz).replace(tzinfo=None)
        k = (t + timedelta(minutes=30)).replace(minute=0, second=0)
        f = lambda x: float(x) if x not in ("", "None") else None          # noqa: E731
        vis, T, Td, w = f(r["vis_m"]), f(r["t_c"]), f(r["td_c"]), f(r["wind_ms"])
        codes = [int(c) for c in r["mw_codes"].split() if c.isdigit()]
        fog = (vis is not None and vis < FOG_VIS_M) or any(40 <= c <= 49 for c in codes)
        rain = any(50 <= c <= 99 for c in codes) or (f(r["precip_mm"]) or 0) > 0
        cur = A.setdefault(k, dict(fog=False, rain=False, vis=None, T=None, Td=None, wind=None))
        cur["fog"] |= fog; cur["rain"] |= rain
        if vis is not None:
            cur["vis"] = vis if cur["vis"] is None else min(cur["vis"], vis)
        if T is not None and Td is not None and (cur["T"] is None or r["report_type"] == "FM-15"):
            cur["T"], cur["Td"] = T, Td
        if w is not None:
            cur["wind"] = w
    Wt = {}
    for r in csv.DictReader(open(os.path.join(d, "water.csv"))):
        try:
            v = float(r["water_c"])
        except ValueError:
            continue
        if not -2 < v < 35:
            continue
        s = r["time"]
        t = datetime.fromisoformat(s.replace("Z", "+00:00")) if ("Z" in s or "+" in s[10:] or "-" in s[10:]) else datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
        Wt.setdefault(t.astimezone(tz).replace(tzinfo=None, minute=0, second=0, microsecond=0), []).append(v)
    W = {k: float(np.median(v)) for k, v in Wt.items()}
    return S, Fh, A, W


def water_at(W, keys, t):
    i = np.searchsorted(keys, t) - 1
    return W[keys[i]] if i >= 0 and (t - keys[i]) <= timedelta(hours=48) else float("nan")


def checks(icao):
    S, F, A, W = load(icao)
    LD.LAT, LD.LON = S["lat"], S["lon"]                           # the sun at this site
    St = {k: dict(T=v["T"], Td=v["Td"]) for k, v in A.items() if v["T"] is not None}
    keys = sorted(W)
    rows = []
    for t in sorted(A):
        if t.hour not in range(4, 10) or t.month not in (10, 11, 12, 1, 2, 3):
            continue
        a, a1, a3 = A.get(t), A.get(t - H), A.get(t - 3 * H)
        nxt = [A.get(t + k * H) for k in (1, 2, 3)]
        if not a or not a3 or not a1 or any(x is None for x in nxt) or a["T"] is None or a3["T"] is None or a["rain"] or sum(x["rain"] for x in nxt) > 1:
            continue
        Tw = water_at(W, keys, t)
        if not np.isfinite(Tw):
            continue
        ph = PN.phys_features(St, F, Tw, t)
        fc = F.get(t + 2 * H, {})
        if ph is None or fc.get("visibility") is None or fc.get("temperature_925hPa") is None or fc.get("temperature_2m") is None:
            continue
        rows.append(dict(site=icao, t=t.isoformat(), y=int(any(x["fog"] for x in nxt if not x["rain"])), now=int(a["fog"]),
                         lvis=math.log(max(min(a["vis"] or 16000, 16000), 50)), dpd=a["T"] - a["Td"], d_T3=a3["T"] - a["T"],
                         d_dpd3=(a3["T"] - a3["Td"]) - (a["T"] - a["Td"]), wind=a["wind"] if a["wind"] is not None else 0.0, gap=Tw - a["T"],
                         sx_now=ph["sx_now"], sx_ahead=ph["sx_max"], sat_margin=ph["sat_margin"], fvis=math.log(max(min(fc["visibility"], 24000), 50)),
                         low=(fc.get("cloud_cover_low") or 0) / 100, inv925=fc["temperature_925hPa"] - fc["temperature_2m"],
                         lblh=math.log(max(fc.get("boundary_layer_height") or 50, 10)),
                         l_area=math.log(S["lake_area_km2"]), shore_km=S["shore_km"], above_lake=S["above_lake_m"], relief5=S["relief_5km_m"],
                         relief10=S["relief_10km_m"], week=(t.date() - date(2023, 1, 1)).days // 7))
    return rows


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


class Std:
    def fit(self, X):
        self.m, self.s = X.mean(0), X.std(0) + 1e-9; return self

    def __call__(self, X):
        return (X - self.m) / self.s


def logit_fit(X, y, C=1.0):
    return LogisticRegression(C=C, max_iter=5000).fit(X, y)


def mat(R, cols):
    return np.array([[r[c] for c in cols] for r in R], dtype=float)


def main():
    sites = sorted(os.path.basename(p) for p in glob.glob(os.path.join(OUT, "K*")) if all(os.path.exists(os.path.join(p, f)) for f in ("airport.csv", "water.csv", "forecast.json", "site.json")))
    data = {}
    for s in sites:
        try:
            data[s] = checks(s)
            print("%s: %d checks, fog in next 3 h %.1f%%" % (s, len(data[s]), 100 * np.mean([r["y"] for r in data[s]]) if data[s] else 0))
        except Exception as e:
            print("%s: failed (%s)" % (s, str(e)[:120]))
    data = {s: R for s, R in data.items() if len(R) > 300 and sum(r["y"] for r in R) >= 15}
    res = {}
    for s, R in data.items():
        y = np.array([r["y"] for r in R]); wk = np.array([r["week"] for r in R])
        other = [r for o, Ro in data.items() if o != s for r in Ro]
        yo = np.array([r["y"] for r in other])
        out = dict(checks=len(R), fog=round(float(y.mean()), 3), persistence=round(brier([r["now"] for r in R], y), 4),
                   climatology=round(brier([y[wk != k].mean() for k in wk], y), 4))
        # site-only, week CV
        Xs = mat(R, DYN); sd = Std().fit(Xs); p = np.zeros(len(y))
        for k in np.unique(wk):
            tr, te = wk != k, wk == k
            p[te] = logit_fit(sd(Xs[tr]), y[tr]).predict_proba(sd(Xs[te]))[:, 1] if len(set(y[tr])) > 1 else y[tr].mean()
        out["site_only"] = round(brier(p, y), 4)
        # zero-shot: other sites only (dynamic + static)
        cols = DYN + STATIC
        Xo = mat(other, cols); so = Std().fit(Xo); m0 = logit_fit(so(Xo), yo)
        Xt = so(mat(R, cols)); pz = m0.predict_proba(Xt)[:, 1]; lz = m0.decision_function(Xt)
        out["zero_shot"] = round(brier(pz, y), 4)
        gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=40, l2_regularization=1.0).fit(Xo, yo)
        out["zero_shot_trees"] = round(brier(gb.predict_proba(mat(R, cols))[:, 1], y), 4)
        # pooled + tune: site intercept and slope on the zero-shot logit, week CV
        pt = np.zeros(len(y))
        for k in np.unique(wk):
            tr, te = wk != k, wk == k
            pt[te] = logit_fit(lz[tr][:, None], y[tr], C=10).predict_proba(lz[te][:, None])[:, 1] if len(set(y[tr])) > 1 else y[tr].mean()
        out["pooled_tuned"] = round(brier(pt, y), 4)
        # pooled in-domain: other sites + this site's other weeks
        pi = np.zeros(len(y)); Xa = mat(R, cols)
        for k in np.unique(wk):
            tr, te = wk != k, wk == k
            X = np.vstack([Xo, Xa[tr]]); Y = np.concatenate([yo, y[tr]]); sa = Std().fit(X)
            pi[te] = logit_fit(sa(X), Y).predict_proba(sa(Xa[te]))[:, 1]
        out["pooled_in_domain"] = round(brier(pi, y), 4)
        # small-data case: the first 8 weeks of checks (Oct-Nov 2023) train, the rest test
        w0 = sorted(set(wk))[:8]; tr = np.isin(wk, w0); te = ~tr
        if len(set(y[tr])) > 1 and te.sum() > 100:
            ps = logit_fit(sd(Xs[tr]), y[tr], C=0.3).predict_proba(sd(Xs[te]))[:, 1]
            pf = logit_fit(lz[tr][:, None], y[tr], C=10).predict_proba(lz[te][:, None])[:, 1]
            out["small_data_8_weeks"] = dict(train_checks=int(tr.sum()), train_fog=int(y[tr].sum()), test_checks=int(te.sum()),
                                             persistence=round(brier(np.array([r["now"] for r in R])[te], y[te]), 4),
                                             site_only=round(brier(ps, y[te]), 4), zero_shot=round(brier(pz[te], y[te]), 4), pooled_tuned=round(brier(pf, y[te]), 4))
        # forward test: fit only on checks before FORWARD (the 2023-24 and 2024-25 seasons, NCEI), score every later check
        # (2025-26 and autumn 2026, IEM): a season none of the models saw, and a change of archive for the airport reports
        old = np.array([r["t"] < FORWARD for r in R]); new = ~old
        if new.sum() > 100 and len(set(y[new])) > 1:
            other_old = [r for r in other if r["t"] < FORWARD]; yoo = np.array([r["y"] for r in other_old])
            fw = dict(test_checks=int(new.sum()), test_fog=round(float(y[new].mean()), 3), train_fog=round(float(y[old].mean()), 3),
                      persistence=round(brier(np.array([r["now"] for r in R])[new], y[new]), 4),
                      climatology=round(brier(np.full(new.sum(), y[old].mean()), y[new]), 4))
            fw["site_only"] = round(brier(logit_fit(sd(Xs[old]), y[old]).predict_proba(sd(Xs[new]))[:, 1], y[new]), 4)
            for name, cc in (("zero_shot", DYN + STATIC), ("zero_shot_no_geo", DYN)):
                Xq = mat(other_old, cc); sq = Std().fit(Xq)
                fw[name] = round(brier(logit_fit(sq(Xq), yoo).predict_proba(sq(mat(R, cc)[new]))[:, 1], y[new]), 4)
            X = np.vstack([mat(other_old, DYN), Xs[old]]); Y = np.concatenate([yoo, y[old]]); sa = Std().fit(X)
            fw["pooled_in_domain_no_geo"] = round(brier(logit_fit(sa(X), Y).predict_proba(sa(Xs[new]))[:, 1], y[new]), 4)
            out["forward"] = fw
        res[s] = out
        sm = out.get("small_data_8_weeks", {})
        print("%s n=%5d fog %4.1f%% | persist %.4f clim %.4f | site-only %.4f | zero-shot %.4f trees %.4f | tuned %.4f | in-domain %.4f || 8 weeks: site %s tuned %s zero %s persist %s" % (
            s, out["checks"], 100 * out["fog"], out["persistence"], out["climatology"], out["site_only"], out["zero_shot"], out["zero_shot_trees"],
            out["pooled_tuned"], out["pooled_in_domain"], sm.get("site_only"), sm.get("pooled_tuned"), sm.get("zero_shot"), sm.get("persistence")))
        if "forward" in out:
            print("    forward:", out["forward"])
    json.dump(dict(features=dict(dynamic=DYN, static=STATIC), sites=res), open(os.path.join(OUT, "pooled_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
