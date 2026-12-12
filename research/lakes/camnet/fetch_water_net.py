"""Water-side stations around Puget Sound for the fog network: NOAA NDBC standard meteorological records, hourly-ish.

    .venv/Scripts/python.exe research/lakes/camnet/fetch_water_net.py

Why (user, 2026-12-11, via a side chat): add mixed sensor types to the fog network, starting with water temperature, to
see whether water near the coast helps the forecast. NDBC keeps one file format for its buoys and for the NOS tide and
C-MAN stations (wind, air temperature, water temperature WTMP, pressure), so one reader serves all of them.
Stations (positions from NDBC's activestations.xml, 2026-12-11): buoys New Dungeness 46088, Angeles Point 46267, and the
UW buoys Point Wells 46120, Carr Inlet 46121, Hansville 46125; shore stations Seattle ebsw1, Tacoma tcnw1, Port Townsend
ptww1, Friday Harbor frdw1, Port Angeles ptaw1, Bremerton bmtw1, Smith Island sisw1, West Point wpow1. NDBC holds no
history for Seattle (ebsw1); NOAA CO-OPS 9447130 (fetched too, hourly csv) has Seattle's water temperature only for 2018
and early 2019, so Seattle is not a water node (fog_water.py drops nodes without data).
Files: data/historical/stdmet/<id>h<year>.txt.gz for finished years, data/stdmet/<Mon>/<id><m><year>.txt.gz for months
of the current year. Saved raw to data/local/camnet/water/<id>_<year|yyyymm>.txt.gz with stations.json; a missing file
(404) is noted and skipped. One request at a time, GAP s apart; skips files already saved; stops on water/STOP.
"""
import json, os, time, urllib.error, urllib.request
from datetime import date

CODE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet", "water")
GAP = 2
UA = {"User-Agent": "fog nowcast research; paced"}
STATIONS = {"46088": ("New Dungeness buoy", 48.332, -123.179), "46267": ("Angeles Point buoy", 48.171, -123.600),
            "46120": ("Point Wells buoy", 47.761, -122.397), "46121": ("Carr Inlet buoy", 47.280, -122.730), "46125": ("Hansville buoy", 47.907, -122.627),
            "ebsw1": ("Seattle", 47.602, -122.338), "tcnw1": ("Tacoma", 47.267, -122.413), "ptww1": ("Port Townsend", 48.111, -122.760),
            "frdw1": ("Friday Harbor", 48.545, -123.012), "ptaw1": ("Port Angeles", 48.125, -123.441), "bmtw1": ("Bremerton", 47.562, -122.626),
            "sisw1": ("Smith Island", 48.321, -122.831), "wpow1": ("West Point", 47.662, -122.435)}
COOPS = {"9447130": ("Seattle (NOAA CO-OPS; NDBC holds no history for ebsw1)", 47.602, -122.338)}
COOPS_URL = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=%s&station=%s&begin_date=%d0101&end_date=%d1231"
             "&interval=h&units=metric&time_zone=gmt&format=csv&application=fog_nowcast_research")
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def main():
    os.makedirs(OUT, exist_ok=True)
    json.dump({k: dict(name=v[0], lat=v[1], lon=v[2]) for k, v in {**STATIONS, **COOPS}.items()}, open(os.path.join(OUT, "stations.json"), "w"), indent=1)
    today = date.today(); jobs = []
    for sid in STATIONS:
        jobs += [(sid, str(y), "https://www.ndbc.noaa.gov/data/historical/stdmet/%sh%d.txt.gz" % (sid, y)) for y in range(2018, today.year)]
        jobs += [(sid, "%d%02d" % (today.year, m), "https://www.ndbc.noaa.gov/data/stdmet/%s/%s%d%d.txt.gz" % (MON[m - 1], sid, m, today.year)) for m in range(1, today.month)]
    for sid in COOPS:                                          # CO-OPS: hourly csv per product and year -> <id>_<product>_<year>.csv
        jobs += [(sid, "%s_%d" % (pr, y), COOPS_URL % (pr, sid, y, y)) for y in range(2018, today.year + 1) for pr in ("water_temperature", "air_temperature", "wind")]
    missing = os.path.join(OUT, "missing.txt"); miss = set(open(missing).read().split()) if os.path.exists(missing) else set()
    for sid, tag, url in jobs:
        fn = os.path.join(OUT, "%s_%s.%s" % (sid, tag, "csv" if sid in COOPS else "txt.gz"))
        if os.path.exists(os.path.join(OUT, "STOP")):
            print("STOP"); return
        if os.path.exists(fn) or "%s_%s" % (sid, tag) in miss:
            continue
        time.sleep(GAP)
        try:
            raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
            open(fn, "wb").write(raw); print(sid, tag, len(raw), "bytes", flush=True)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                miss.add("%s_%s" % (sid, tag)); open(missing, "w").write("\n".join(sorted(miss)))
            print(sid, tag, "HTTP", e.code, flush=True)
        except Exception as e:                                                   # noqa: BLE001
            print(sid, tag, "failed:", e, flush=True)


if __name__ == "__main__":
    main()
