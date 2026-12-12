"""The fog network model live, for the Lake Sammamish page: P(fog within 1, 2, 3 h) at the north end, every hour.

    .venv/Scripts/python.exe research/lakes/camnet/network_live.py train <site repo>/sammamish/network_model.pkl
    python3 research/lakes/camnet/network_live.py live <model .pkl> <out .json>          (the site's fog-network-live.yml)

Why (user, 2026-12-11): show the network model beside the page's own fog models. It is net-gbt as lake_apply.py uses it
(regime B: the place's own weather and memory, the HRRR/GFS sky over it, the 13 airports' fog, visibility, cloud base and
weather with distance, bearing and height; inputs.py VERSION), fitted on every airport sample up to now.
train (laptop): fit the three leads, save them with the airport list and the library versions.
live (cloud, hourly): the last 72 h of the airports (IEM, one request), the river station GW8062 (findu.com, the
relay's source; dew point from temperature and humidity), the model sky at the airports and the lake (Open-Meteo,
gfs_seamless as fetch_column.py, one request), then the same feature code (fog_network_ml.target_rows, inputs.net_gbt)
on that window. Writes {updated, hours: [{t, p1, p2, p3}], latest, version}. Out of season (April-August) or with the
river station silent for 3 h there is no row for that hour.
Scored at the airports (verify.py; a place never seen: ROC 0.93, precision-recall area 0.26 at 2 h); at the lake only a
first look against the camera (lake_apply.json).
"""
import csv, gzip, io, json, math, os, pickle, sys, tempfile, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import fog_network_ml as F                                                   # noqa: E402
import inputs as I                                                           # noqa: E402

STATION, LAT, LON, ELEV = "GW8062", 47.66067, -122.10567, 10.0              # as lake_apply.py (MADIS calls it G8062)
WINDOW_H = 72
UA = {"User-Agent": "lake fog page (hourly, one request per source)"}
FIELDS = "vsby wxcodes tmpf dwpf sknt drct skyc1 skyl1 skyc2 skyl2 skyc3 skyl3 metar".split()


def train(out):
    import sklearn
    S, ids, A, nT = F.load(); D, _ = F.build(S, ids, A, nT)
    X = I.net_gbt(D, "B", I.sky(D, A, ids, nT), I.network(D))
    models = [F.gbt(X, D["y"][:, li]) for li in range(len(F.LEADS))]
    pickle.dump(dict(models=models, ids=ids, stations={i: S[i] for i in ids}, n_features=X.shape[1], inputs=I.VERSION, leads=list(F.LEADS),
                     sklearn=sklearn.__version__, numpy=np.__version__, fitted=datetime.now(timezone.utc).isoformat(timespec="minutes"),
                     samples=int(len(X)), base_rate=[round(float(D["y"][:, li].mean()), 4) for li in range(len(F.LEADS))]), open(out, "wb"))
    print("saved %s: %d samples, %d inputs" % (out, len(X), X.shape[1]))


def get(url, timeout=120):
    import time
    for attempt in range(3):                                                 # a busy service answers 429: wait and ask again
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503) or attempt == 2:
                raise
            time.sleep(60 * (attempt + 1))


def findu(nT):
    """GW8062's last reports -> hourly T, Td (F), wind (kt), direction, latest report in each hour (as lake_station)."""
    a = {k: np.full(nT, np.nan) for k in ("T", "Td", "w", "d", "vis", "ceil", "fog")}
    import re
    html = get("http://www.findu.com/cgi-bin/wx.cgi?call=%s&last=%d&units=english" % (STATION, WINDOW_H))
    last = {}
    for line in re.sub(r"<[^>]+>", " ", html).split("\n"):
        f = line.split()
        if len(f) < 9 or not re.fullmatch(r"\d{14}", f[0]):
            continue
        t = datetime.strptime(f[0], "%Y%m%d%H%M%S"); k = int((t - F.T0).total_seconds() // 3600)
        try:
            tf, rh, dr, mph = float(f[1]), float(f[8]), float(f[2]), float(f[3])
        except ValueError:
            continue
        if not (0 <= k < nT) or last.get(k, t) > t or not 0 < rh <= 100:
            continue
        last[k] = t; tc = (tf - 32) / 1.8; g = math.log(rh / 100) + 17.625 * tc / (243.04 + tc); tdc = 243.04 * g / (17.625 - g)
        a["T"][k], a["Td"][k], a["w"][k], a["d"][k] = tf, tdc * 1.8 + 32, mph * 0.868976, dr
    return a


def live(model_path, out):
    B = pickle.load(open(model_path, "rb"))
    now = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    F.T0 = now - timedelta(hours=WINDOW_H - 1); nT = WINDOW_H
    tmp = tempfile.mkdtemp(); os.makedirs(os.path.join(tmp, "airports")); os.makedirs(os.path.join(tmp, "column"))
    json.dump(B["stations"], open(os.path.join(tmp, "airports", "stations.json"), "w"))
    t0, t1 = F.T0 - timedelta(hours=1), now + timedelta(hours=1)
    url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?%s&%s&year1=%d&month1=%d&day1=%d&hour1=%d&year2=%d&month2=%d&day2=%d&hour2=%d"
           "&tz=Etc%%2FUTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4"
           % ("&".join("station=" + s for s in B["ids"]), "&".join("data=" + f for f in FIELDS), t0.year, t0.month, t0.day, t0.hour, t1.year, t1.month, t1.day, t1.hour))
    rows = list(csv.DictReader(io.StringIO(get(url, 300))))
    for sid in B["ids"]:
        mine = [r for r in rows if r["station"] == sid]
        if mine:
            with gzip.open(os.path.join(tmp, "airports", sid + "_live.csv.gz"), "wt", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(mine[0])); w.writeheader(); w.writerows(mine)
    places = B["ids"] + ["LAKE"]; pos = [(B["stations"][s]["lat"], B["stations"][s]["lon"]) for s in B["ids"]] + [(LAT, LON)]
    from fetch_column import VARS
    q = dict(latitude=",".join("%.4f" % p[0] for p in pos), longitude=",".join("%.4f" % p[1] for p in pos), hourly=",".join(VARS), models="gfs_seamless",
             timezone="GMT", wind_speed_unit="ms", past_days=4, forecast_days=1)
    J = json.loads(get("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q), 180)); J = J if isinstance(J, list) else [J]
    for sid, j in zip(places, J):
        h = j["hourly"]; names = [v for v in VARS if v in h]
        with gzip.open(os.path.join(tmp, "column", sid + "_live.csv.gz"), "wt", newline="") as fh:
            w = csv.writer(fh); w.writerow(["time"] + names)
            for i, t in enumerate(h["time"]):
                w.writerow([t] + ["" if h[v][i] is None else h[v][i] for v in names])
    F.OUT, F.AIRPORTS, F.MIN_COVER, F.MIN_FOG_HOURS = tmp, "airports", 0.0, 0; I.COL = os.path.join(tmp, "column")
    S, ids, A, nT2 = F.load()
    assert nT2 >= nT and len(ids) >= F.NEAR + 1, "too few airports reporting: %s" % ids
    nT = nT2; C = F.context(S, ids, A, nT); a = findu(nT)
    r = F.target_rows(C, a, np.full(nT, np.nan), LAT, LON, ELEV, list(range(len(ids))), need_label=False)
    res = dict(updated=datetime.now(timezone.utc).isoformat(timespec="minutes"), model="network trees (net-gbt, regime B)", inputs=B["inputs"],
               fitted=B["fitted"], airports_reporting=ids, river_station=STATION, leads_h=B["leads"], hours=[], latest=None,
               note="P(fog within 1/2/3 h) at the north end; fitted at 13 Puget Sound airports, first look only at the lake")
    if r is not None:
        L = F.finish({k: [v] for k, v in r.items()}, C); L["j"] = np.zeros(len(L["k"]), int)
        X = I.net_gbt(L, "B", I.sky(L, {"LAKE": a}, ["LAKE"], nT), I.network(L))
        assert X.shape[1] == B["n_features"], "input count changed: %d against %d" % (X.shape[1], B["n_features"])
        P = np.column_stack([m.predict_proba(X)[:, 1] for m in B["models"]])
        res["hours"] = [dict(t=L["t"][i].strftime("%Y-%m-%dT%H:00Z"), p=[round(float(x), 3) for x in P[i]]) for i in range(len(P)) if L["t"][i] > now - timedelta(hours=24)]
        res["latest"] = res["hours"][-1] if res["hours"] else None
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("latest:", res["latest"], "| airports:", len(ids))


if __name__ == "__main__":
    (train if sys.argv[1] == "train" else lambda p: live(p, sys.argv[3]))(sys.argv[2])
