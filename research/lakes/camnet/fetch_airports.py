"""Airport weather reports around Puget Sound, 2018 on, for the fog-network study (IEM ASOS archive, paced gently).

    .venv/Scripts/python.exe research/lakes/camnet/fetch_airports.py

Why: the camera network has no history yet (recording began 2026-12-08), but the airports' visibility sensors do. They are
the long record on which to test whether fog at one place can be forecast from visibility drops at others.
Stations: every WA_ASOS site in 46.9-48.3 N, 123.2-121.6 W (Olympia to Arlington, Bremerton/Shelton to the foothills).
One request per station per 3 years, GAP seconds apart (IEM went unreachable after ~1400 fast requests in 2026-12;
this makes ~50). Routine reports and specials, times in UTC. Writes data/local/camnet/airports/<id>_<year>.csv.gz and
stations.json.
Stops on a file named STOP in that folder; skips station-periods already saved.
"""
import gzip, json, os, sys, time, urllib.request
from datetime import date

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet", "airports")
BOX = (46.9, 48.3, -123.2, -121.6)
GAP = 6
UA = {"User-Agent": "lake fog research; ~50 requests, 6 s apart"}
FIELDS = "vsby wxcodes tmpf dwpf sknt drct skyc1 skyl1 skyc2 skyl2 skyc3 skyl3".split()


def get(url, timeout=300):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read().decode()


def main():
    os.makedirs(OUT, exist_ok=True)
    net = json.loads(get("https://mesonet.agron.iastate.edu/geojson/network/WA_ASOS.geojson"))
    S = {}
    for f in net["features"]:
        lon, lat = f["geometry"]["coordinates"][:2]; p = f["properties"]
        if BOX[0] <= lat <= BOX[1] and BOX[2] <= lon <= BOX[3]:
            S[p["sid"]] = dict(name=p.get("sname"), lat=round(lat, 4), lon=round(lon, 4), elev_m=p.get("elevation"))
    json.dump(S, open(os.path.join(OUT, "stations.json"), "w"), indent=1)
    print(len(S), "stations:", " ".join(sorted(S)))
    end = date.today().year + 1
    for sid in sorted(S):
        for y0 in range(2018, end, 3):
            path = os.path.join(OUT, "%s_%d.csv.gz" % (sid, y0))
            if os.path.exists(os.path.join(OUT, "STOP")):
                print("STOP file: stopping"); return
            if os.path.exists(path) and y0 + 3 < end:
                continue
            url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=%s&%s&year1=%d&month1=1&day1=1&year2=%d&month2=1&day2=1"
                   "&tz=Etc%%2FUTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4"
                   % (sid, "&".join("data=" + f for f in FIELDS), y0, min(y0 + 3, end)))
            for attempt in range(3):
                try:
                    txt = get(url); break
                except Exception as e:
                    print(sid, y0, "failed:", str(e)[:80]); txt = None; time.sleep(60 * (attempt + 1))
            if txt is None:
                print("giving up for now"); return 1
            gzip.open(path, "wt").write(txt); print("%s %d: %d reports" % (sid, y0, txt.count("\n") - 1), flush=True)
            time.sleep(GAP)


if __name__ == "__main__":
    sys.exit(main())
