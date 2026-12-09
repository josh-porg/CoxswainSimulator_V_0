"""A second opinion for the Sammamish north end from the pooled lakeshore model, trained on real fog at other lakes.

    .venv/Scripts/python.exe research/lakes/lakeshore/apply_sammamish.py

GW8062 (by the river, 800 m north of the lake) has no visibility sensor, so this variant of the pooled model leaves
out the airport's visibility and its fog-now flag; everything else is as pooled_model.py (temperature, dew point,
wind and their 3-h changes; the lake gap, Saunders now and projected, the radiation margin; the forecast's visibility,
low cloud, inversion, mixing height; the site's geography). Trained on all the lakeshore sites (fog seen at airports),
then applied to every Sammamish practice-hour check since 2026-10-12, with the forecast at Renton (fog_history.py's
'airport' point, 10 km away) and King County's Sammamish buoy for the water. Compared with the river-station proxy
label and the field camera's mornings. Also: how much the two left-out inputs cost at the airports themselves
(Renton, with and without them). Writes data/local/lakeshore/sammamish_second_opinion.json.
"""
import json, math, os, sys
from datetime import date, datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, os.path.join(CODE, "..", "sammamish"))
import pooled_model as PM                                # noqa: E402
LD, PN = PM.LD, PM.PN
NOVIS = [c for c in PM.DYN if c not in ("now", "lvis")]
# No geography: with six training lakes the static features act as site labels and wreck transfer (Renton zero-shot
# without visibility: 0.074 with them, 0.024 without; usual rate 0.049). Kept for when there are many more lakes.
COLS = NOVIS
SAM = os.path.abspath(os.path.join(CODE, "..", "..", "..", "data", "local", "sammamish"))
GW = (47.66067, -122.10567)
H = timedelta(hours=1)


def sammamish_rows():
    sys.argv = ["x", os.path.join(SAM, "lake.json")]
    import north_end as NE
    N = NE.north_hourly(); F = LD.forecast(SAM, "airport"); W = LD.water(SAM)
    LD.LAT, LD.LON = GW
    St = {k: dict(T=v["T"], Td=PN.td_from_rh(v["T"], v["rh"])) for k, v in N.items()}
    el = json.loads(PM.__dict__.get("_elev", "null") or "null")
    import urllib.request
    pts = [GW, (47.62, -122.09)]
    for r in (2.0, 5.0, 10.0):
        for k in range(16):
            a = 2 * math.pi * k / 16
            pts.append((GW[0] + r / 111.2 * math.cos(a), GW[1] + r / (111.2 * math.cos(math.radians(GW[0]))) * math.sin(a)))
    e = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.open-meteo.com/v1/elevation?latitude=%s&longitude=%s" % (
        ",".join("%.5f" % a for a, _ in pts), ",".join("%.5f" % b for _, b in pts)), headers={"User-Agent": "CoxswainSimulator lake study (research)"}), timeout=60).read())["elevation"]
    ring = {2: e[2:18], 5: e[18:34], 10: e[34:50]}
    static = dict(l_area=math.log(19.8), shore_km=0.8, above_lake=e[0] - e[1], relief5=max(ring[5]) - min(ring[5]), relief10=max(ring[10]) - min(ring[10]))
    rows = []
    for t in sorted(N):
        if t < datetime(2026, 10, 12) or t.hour not in range(4, 10):
            continue
        n, n3 = N[t], N.get(t - 3 * H)
        nxt = [N.get(t + k * H) for k in (1, 2, 3)]
        if n3 is None or n["rain"] or any(x is None for x in nxt):
            continue
        Tw = LD.water_at(W, t)
        ph = PN.phys_features(St, F, Tw, t); fc = F.get(t + 2 * H, {})
        if ph is None or fc.get("visibility") is None:
            continue
        a, a3 = St[t], St[t - 3 * H]
        r = dict(t=t.isoformat(), proxy=int(any(NE.fog(x) for x in nxt if not x["rain"])), proxy_now=int(NE.fog(n)),
                 dpd=a["T"] - a["Td"], d_T3=a3["T"] - a["T"], d_dpd3=(a3["T"] - a3["Td"]) - (a["T"] - a["Td"]), wind=n["mph"] * 0.44704, gap=Tw - a["T"],
                 sx_now=ph["sx_now"], sx_ahead=ph["sx_max"], sat_margin=ph["sat_margin"], fvis=math.log(max(min(fc["visibility"], 24000), 50)),
                 low=(fc.get("cloud_cover_low") or 0) / 100, inv925=fc["temperature_925hPa"] - fc["temperature_2m"],
                 lblh=math.log(max(fc.get("boundary_layer_height") or 50, 10)))
        r.update(static); rows.append(r)
    return rows, static


def main():
    sites = [s for s in sorted(os.listdir(PM.OUT)) if s.startswith("K") and os.path.exists(os.path.join(PM.OUT, s, "site.json"))]
    data = {s: PM.checks(s) for s in sites}
    data = {s: R for s, R in data.items() if len(R) > 300 and sum(r["y"] for r in R) >= 15}
    allr = [r for R in data.values() for r in R]
    X = PM.mat(allr, COLS); y = np.array([r["y"] for r in allr]); sd = PM.Std().fit(X)
    m = LogisticRegression(C=1.0, max_iter=5000).fit(sd(X), y)
    # what dropping visibility and fog-now costs, zero-shot at Renton
    oth = [r for s, R in data.items() if s != "KRNT" for r in R]; R = data["KRNT"]; yr = np.array([r["y"] for r in R])
    cost = {}
    for name, cols in (("with visibility and fog-now", PM.DYN + PM.STATIC), ("without, with geography", NOVIS + PM.STATIC), ("without (as at GW8062)", COLS)):
        Xo = PM.mat(oth, cols); so = PM.Std().fit(Xo); mo = LogisticRegression(C=1.0, max_iter=5000).fit(so(Xo), np.array([r["y"] for r in oth]))
        cost[name] = round(PM.brier(mo.predict_proba(so(PM.mat(R, cols)))[:, 1], yr), 4)
    cost["persistence"] = round(PM.brier([r["now"] for r in R], yr), 4)
    print("Renton zero-shot:", cost)
    rows, static = sammamish_rows()
    p = m.predict_proba(sd(PM.mat(rows, COLS)))[:, 1]
    for r, pp in zip(rows, p):
        r["pooled_p"] = round(float(pp), 3)
    yp = np.array([r["proxy"] for r in rows])
    out = dict(trained_on=sorted(data), static_sammamish=static, renton_cost_of_missing_inputs=cost, checks=len(rows),
               against_proxy=dict(pooled=round(PM.brier(p, yp), 4), proxy_persistence=round(PM.brier([r["proxy_now"] for r in rows], yp), 4),
                                  mean_pooled=round(float(p.mean()), 3), proxy_rate=round(float(yp.mean()), 3)),
               coef=dict(zip(COLS, m.coef_[0].round(3).tolist())), rows=rows)
    json.dump(out, open(os.path.join(PM.OUT, "sammamish_second_opinion.json"), "w"), indent=1)
    print("Sammamish checks %d: pooled vs proxy Brier %.4f (proxy persistence %.4f); mean chance %.2f vs proxy rate %.2f" % (
        len(rows), out["against_proxy"]["pooled"], out["against_proxy"]["proxy_persistence"], out["against_proxy"]["mean_pooled"], out["against_proxy"]["proxy_rate"]))
    for d in ("2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"):
        print(d, " ".join("%s:%2.0f%%" % (r["t"][11:13], 100 * r["pooled_p"]) for r in rows if r["t"].startswith(d)), "| proxy next 3 h:", "".join(str(r["proxy"]) for r in rows if r["t"].startswith(d)))


if __name__ == "__main__":
    main()
