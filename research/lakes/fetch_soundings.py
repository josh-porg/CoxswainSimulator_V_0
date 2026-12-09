"""Soundings for the lakes: model soundings at each lake every hour, and the nearest balloon soundings.

    .venv/Scripts/python.exe research/lakes/fetch_soundings.py [START END]

No radiosonde goes up near Lake Sammamish or Lake Washington; the nearest are Quillayute (KUIL, on the coast,
200 km west) and Salem OR (KSLE), at 00 and 12 UTC (12 UTC = 4:00 PST, just before morning practice). So:

1. Model soundings: Open-Meteo's archive of past forecasts (gfs_seamless: HRRR at 3 km for the US first day, GFS after),
   temperature, humidity and wind at 1000, 975, 950, 925, 900 and 850 hPa plus 2 m and the boundary-layer height,
   hourly, for the points in POINTS -> data/local/soundings/model_<point>.csv. These resolve the regional inversion,
   not the valley's own cold pool (3 km grid; the lakes are 1.5-6 km wide).
2. Balloons: Iowa Environmental Mesonet's RAOB archive for KUIL at 12 UTC -> data/local/soundings/raob_KUIL.csv
   (pressure, height, temperature, dew point, wind per level).

Both free, no key. Requests are a few per month of data, a second apart.
"""
import csv, json, os, sys, time, urllib.request
from datetime import date, datetime, timedelta

CODE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(CODE, "..", "..", "data", "local", "soundings"))
POINTS = {"sammamish_north": (47.655, -122.108), "washington_south": (47.495, -122.215)}   # the launch; Renton (KRNT)
LEVELS = (1000, 975, 950, 925, 900, 850)
UA = {"User-Agent": "CoxswainSimulator lake study (research)"}


def get(url):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read())


def model(name, lat, lon, a, b):
    vars_ = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "boundary_layer_height"] + \
            ["%s_%dhPa" % (v, p) for p in LEVELS for v in ("temperature", "relative_humidity", "wind_speed", "geopotential_height")]
    rows, d = {}, a
    while d <= b:
        e = min(d + timedelta(days=30), b)
        url = ("https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f&models=gfs_seamless&timezone=America%%2FLos_Angeles"
               "&start_date=%s&end_date=%s&hourly=%s" % (lat, lon, d, e, ",".join(vars_)))
        try:
            h = get(url)["hourly"]
            for i, t in enumerate(h["time"]):
                rows[t] = [h.get(v, [None] * len(h["time"]))[i] for v in vars_]
        except Exception as ex:
            print("  %s %s: %s" % (name, d, str(ex)[:150]))
        d = e + timedelta(days=1); time.sleep(1.0)
    p = os.path.join(OUT, "model_%s.csv" % name)
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["time_local"] + vars_)
        for t in sorted(rows):
            w.writerow([t] + rows[t])
    print(name, len(rows), "hours ->", p)


def raob(station, a, b):
    p = os.path.join(OUT, "raob_%s.csv" % station)
    have = set()
    if os.path.exists(p):
        have = {r["valid_utc"] for r in csv.DictReader(open(p))}
    new = []
    d = a
    while d <= b:
        ts = "%sT12:00:00Z" % d
        if ts not in have:
            try:
                j = get("https://mesonet.agron.iastate.edu/json/raob.py?ts=%s&station=%s" % (d.strftime("%Y%m%d1200"), station))
                for prof in j.get("profiles", []):
                    for L in prof.get("profile", []):
                        new.append([ts, L.get("pres"), L.get("hght"), L.get("tmpc"), L.get("dwpc"), L.get("sknt"), L.get("drct")])
            except Exception as ex:
                print("  raob %s: %s" % (d, str(ex)[:120]))
            time.sleep(0.5)
        d += timedelta(days=1)
    exists = os.path.exists(p)
    with open(p, "a", newline="") as fh:
        w = csv.writer(fh)
        if not exists:
            w.writerow(["valid_utc", "pres_hpa", "hght_m", "tmpc", "dwpc", "sknt", "drct"])
        w.writerows(new)
    print(station, len(new), "new levels ->", p)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    a = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2023, 1, 1)
    b = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today()
    for n, (la, lo) in POINTS.items():
        model(n, la, lo, a, b)
    raob("KUIL", a, b)
