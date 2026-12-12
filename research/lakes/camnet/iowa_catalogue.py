"""Iowa as a second test bed for the fog network: airports with visibility and archived road and TV cameras, positions only.

    .venv/Scripts/python.exe research/lakes/camnet/iowa_catalogue.py

Why (user, 2026-12-11): the Puget Sound camera record has to wait for fog nights; the Iowa Environmental Mesonet keeps
every Iowa DOT road-weather camera view and some TV tower cameras, one frame every ~13 minutes, since at least 2016,
next to Iowa's airport visibility network. So the camera test and the station-spacing test can run on past seasons.
Writes
  data/local/iowa/airports/stations.json   every ASOS/AWOS in Iowa and within ~100 km of it (IEM state networks)
  data/local/iowa/cameras.json             every camera view IEM served at any of the sampled times, with position
  research/lakes/camnet/iowa_cameras.json  the views the cloud pull reads (iowa_cams.py): camera sites within MAXKM of an
                                           airport, at most VIEWS views per site (public camera ids and positions only)
Requests are paced GAP seconds apart (IEM went unreachable after ~1400 fast requests in 2026-12).
"""
import json, math, os, time, urllib.request
from datetime import datetime, timedelta

CODE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "iowa")
GAP = 3
UA = {"User-Agent": "fog nowcast research catalogue; paced"}
BOX = (39.5, 44.4, -97.9, -89.0)                   # lat0, lat1, lon0, lon1: Iowa plus ~100 km
STATES = ("IA", "MN", "WI", "IL", "MO", "NE", "SD")
NETS = ("IDOT", "KCRG", "KCCI", "ISUC")
MAXKM, VIEWS = 12.0, 2


def get(url):
    time.sleep(GAP)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return json.load(r)


def km(a, b):
    return math.hypot((a[1] - b[1]) * 111.2 * math.cos(math.radians(42)), (a[0] - b[0]) * 111.2)


def main():
    os.makedirs(os.path.join(OUT, "airports"), exist_ok=True)
    fs, fc = os.path.join(OUT, "airports", "stations.json"), os.path.join(OUT, "cameras.json")
    if os.path.exists(fs) and os.path.exists(fc):                  # already fetched: only redo the selection
        return select(json.load(open(fs)), json.load(open(fc)))
    S = {}
    for st in STATES:
        for f in get("https://mesonet.agron.iastate.edu/geojson/network/%s_ASOS.geojson" % st)["features"]:
            p = f["properties"]; lon, lat = f["geometry"]["coordinates"]
            if BOX[0] <= lat <= BOX[1] and BOX[2] <= lon <= BOX[3] and (p.get("archive_begin") or "9999") < "2018-01-01" and p.get("online", True):
                S[p["sid"]] = dict(name=p.get("sname"), lat=lat, lon=lon, elev_m=p.get("elevation"), state=st)
    json.dump(S, open(os.path.join(OUT, "airports", "stations.json"), "w"), indent=1)
    print("%d airports (%d in Iowa)" % (len(S), sum(v["state"] == "IA" for v in S.values())))
    C = {}
    t = datetime(2025, 12, 1, 0, 0)
    for k in range(12):                             # a view only appears if it served a frame at that time: sample several
        v = (t + timedelta(hours=2 * k + 0.5)).strftime("%Y-%m-%dT%H:%M:00Z")
        for net in NETS:
            for f in get("https://mesonet.agron.iastate.edu/geojson/webcam.geojson?network=%s&valid=%s" % (net, v))["features"]:
                p = f["properties"]; lon, lat = f["geometry"]["coordinates"]
                C[p["cid"]] = dict(name=p.get("name"), lat=lat, lon=lon, angle=p.get("angle"), net=net)
        print("  %s: %d views so far" % (v, len(C)), flush=True)
    json.dump(C, open(os.path.join(OUT, "cameras.json"), "w"), indent=1)
    select(S, C)


def select(S, C):
    ia = {k: v for k, v in S.items() if v["state"] == "IA"}
    sites = {}
    for cid, c in C.items():
        if c["lat"] is None or c["lon"] is None:
            continue
        site = cid.rsplit("-", 1)[0] if cid.startswith("IDOT") else cid
        d, sid = min((km((c["lat"], c["lon"]), (a["lat"], a["lon"])), s) for s, a in ia.items())
        if d <= MAXKM:
            sites.setdefault(site, []).append(dict(cid=cid, lat=c["lat"], lon=c["lon"], airport=sid, km=round(d, 1), net=cid.split("-")[0]))
    sel = [v for s in sorted(sites) for v in sorted(sites[s], key=lambda x: x["cid"])[:VIEWS]]
    json.dump(dict(note="Iowa camera views within %.0f km of an Iowa airport, %d per site at most (iowa_catalogue.py)" % (MAXKM, VIEWS), views=sel),
              open(os.path.join(CODE, "iowa_cameras.json"), "w"), indent=1)
    print("%d views at %d sites near %d airports" % (len(sel), len(sites), len({v["airport"] for v in sel})))


if __name__ == "__main__":
    main()
