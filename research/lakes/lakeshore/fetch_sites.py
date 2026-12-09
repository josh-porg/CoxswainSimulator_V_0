"""Fetch the lakeshore fog dataset: for each site, the airport's hourly reports, the lake's water temperature, the
model forecast and sounding at the airport, and static geography.

    .venv/Scripts/python.exe research/lakes/lakeshore/fetch_sites.py [ICAO ...]

Sites chosen from find_sites.py's candidates (2026-12-06): the airport near the shore of the lake whose temperature
is measured (river sites, salt ponds and airports on plateaus left out). Lake areas are public figures (km2);
shore_km is the airport's approximate distance to the lake's nearest shore, read off a map: both approximate.

Sources, all free and without a key, requested gently (one request per site and year, a second apart):
  airport   NCEI Global Hourly (ISD): visibility, temperature, dew point, wind, present weather (2023-01 to 2025-08,
            where NCEI's feed for many airports stops; IEM's ASOS archive can extend it when reachable)
  water     USGS instantaneous values (00010), NOAA CO-OPS hourly water temperature, or King County's buoy (Renton)
  forecast  Open-Meteo archived forecasts (gfs_seamless: HRRR first day, GFS after) at the airport: visibility, 2 m
            temperature and dew point, low cloud, wind, 925 hPa temperature, boundary-layer height
  terrain   Open-Meteo elevation (Copernicus 90 m) at the airport, the water sensor (about the lake's level) and rings
            of 16 points at 2, 5 and 10 km (relief: how deep a basin cold air can pool in)
Writes data/local/lakeshore/<ICAO>/{airport.csv, water.csv, forecast.json, site.json}.
"""
import csv, io, json, math, os, sys, time, urllib.request
from datetime import date, datetime, timedelta, timezone

CODE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(CODE, "..", "..", "..", "data", "local", "lakeshore"))
UA = {"User-Agent": "CoxswainSimulator lake study (research)"}
START, END = date(2023, 1, 1), date.today()
# airport.csv stays NCEI 2023-01 to 2025-08 (its feed stops); iem_gentle.py adds airport_iem.csv from 2025-08-25.
# Water and forecast files already saved are extended to END (2026-12-07: the 2025-26 season added).

SITES = {   # icao: (isd id, lat, lon, water source, water id, water lat, water lon, lake, lake area km2, shore km)
    "KRNT": ("72793494248", 47.495, -122.214, "kingcounty", "Washington", 47.61, -122.25, "Lake Washington", 87.6, 0.2),
    "KBTV": ("72617014742", 44.468, -73.150, "usgs", "04294500", 44.4762, -73.2215, "Lake Champlain", 1269.0, 5.0),
    "KLCI": ("72615554736", 43.567, -71.433, "usgs", "01080000", 43.6076, -71.4590, "Lake Winnipesaukee", 186.0, 1.5),
    "KSLB": ("72549604976", 42.597, -95.241, "usgs", "05482140", 42.6241, -95.1753, "Storm Lake", 12.6, 3.0),
    "KMSN": ("72641014837", 43.141, -89.345, "usgs", "05429000", 43.0633, -89.3971, "Lake Monona / Mendota", 39.4, 1.5),
    "KFFC": ("72219753819", 33.354, -84.569, "usgs", "02344671", 33.3844, -84.5736, "Lake Peachtree", 1.0, 2.5),
    "KGYY": ("72533704807", 41.617, -87.417, "usgs", "04092788", 41.6519, -87.4314, "Lake Michigan", 58000.0, 1.5),
    "KBKL": ("72524504853", 41.526, -81.669, "coops", "9063063", 41.5409, -81.6355, "Lake Erie", 25700.0, 0.1),
    "KDYT": ("72745604919", 46.722, -92.043, "coops", "9099064", 46.7758, -92.0920, "Lake Superior", 82100.0, 0.2),
    "KMNM": ("72648794896", 45.117, -87.633, "coops", "9087088", 45.0959, -87.5899, "Green Bay (Lake Michigan)", 58000.0, 1.5),
    "KNEW": ("72231553917", 30.049, -90.029, "usgs", "300138090064700", 30.0272, -90.1132, "Lake Pontchartrain", 1630.0, 0.1),
}


def get(url, timeout=180):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read().decode("utf-8", "replace")


def airport(icao, isd, d):
    p = os.path.join(d, "airport.csv")
    if os.path.exists(p):
        return
    rows = []
    for y in range(START.year, END.year + 1):
        a, b = max(START, date(y, 1, 1)), min(END, date(y, 12, 31))
        txt = get("https://www.ncei.noaa.gov/access/services/data/v1?dataset=global-hourly&stations=%s&startDate=%s&endDate=%s"
                  "&format=csv&dataTypes=VIS,TMP,DEW,WND,MW1,MW2,AA1&units=metric" % (isd, a, b))
        rd = list(csv.DictReader(io.StringIO(txt)))
        for r in rd:
            def num(f, i=0, scale=1.0, missing=("9999", "+9999", "999999", "99999")):
                try:
                    v = (r.get(f) or "").split(",")[i]
                    return None if v in missing or v == "" else float(v) / scale
                except (ValueError, IndexError):
                    return None
            wx = " ".join((r.get(k) or "").split(",")[0] for k in ("MW1", "MW2") if r.get(k))
            rows.append([r["DATE"], num("VIS"), num("TMP", scale=10), num("DEW", scale=10), num("WND", 3, scale=10, missing=("9999",)), wx,
                         num("AA1", 1, scale=10, missing=("9999",)), r.get("REPORT_TYPE", "").strip()])
        print("  %s %d: %d reports" % (icao, y, len(rd))); time.sleep(1.0)
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["time_utc", "vis_m", "t_c", "td_c", "wind_ms", "mw_codes", "precip_mm", "report_type"]); w.writerows(rows)


def water(src, wid, d):
    p = os.path.join(d, "water.csv")
    start, old = START, []
    if os.path.exists(p):
        old = list(csv.reader(open(p)))[1:]
        last = max(r[0] for r in old)[:10]
        if src == "kingcounty" or last >= (END - timedelta(days=2)).isoformat():
            return
        start = date.fromisoformat(last)            # re-fetch the last day; duplicates are dropped below
    rows = []
    if src == "usgs":
        for y in range(start.year, END.year + 1):
            a, b = max(start, date(y, 1, 1)), min(END, date(y, 12, 31))
            try:
                j = json.loads(get("https://waterservices.usgs.gov/nwis/iv/?format=json&sites=%s&parameterCd=00010&startDT=%s&endDT=%s&siteStatus=all" % (wid, a, b), 300))
                for ts in j["value"]["timeSeries"]:
                    # several sensors (depths) may report: keep each, labelled by its method; the shallowest is chosen later
                    for vs in ts["values"]:
                        meth = (vs.get("method") or [{}])[0].get("methodDescription", "") or ""
                        for v in vs["value"]:
                            rows.append([v["dateTime"], v["value"], meth])
            except Exception as e:
                print("  water %s %d: %s; nothing saved, rerun to retry" % (wid, y, str(e)[:100]))
                return                              # a hole would not be refilled: the next run starts at the last reading
            time.sleep(1.0)
    elif src == "coops":
        for y in range(start.year, END.year + 1):
            a, b = max(start, date(y, 1, 1)), min(END, date(y, 12, 31))
            try:
                j = json.loads(get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=water_temperature&station=%s&begin_date=%s&end_date=%s"
                                   "&time_zone=gmt&units=metric&format=json&interval=h&application=lake_fog_research" % (wid, a.strftime("%Y%m%d"), b.strftime("%Y%m%d"))))
                rows += [[v["t"].replace(" ", "T") + "Z", v["v"], ""] for v in j.get("data", [])]
            except Exception as e:
                print("  water %s %d: %s; nothing saved, rerun to retry" % (wid, y, str(e)[:100]))
                return                              # a hole would not be refilled: the next run starts at the last reading
            time.sleep(1.0)
    elif src == "kingcounty":        # the Sammamish study's own download (fetch_buoy.py BUOY=Washington): hourly at 1 m
        import glob
        for f in sorted(glob.glob(os.path.join(OUT, "..", "washington", "buoy", "hourly_*.csv"))):
            for r in list(csv.reader(open(f, encoding="utf-8", errors="replace"), delimiter="\t"))[1:]:
                try:
                    t = datetime.strptime(r[0], "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=timezone(timedelta(hours=-7)))   # PDT all year
                    rows.append([t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), r[2], "buoy parked depth"])
                except (ValueError, IndexError):
                    pass
    seen = {(r[0], r[2]) for r in old}
    new = [r for r in rows if (r[0], r[2]) not in seen]
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["time", "water_c", "method"]); w.writerows(old + new)
    print("  water %s: %d new readings (%d in all)" % (wid, len(new), len(old) + len(new)))


def forecast(lat, lon, d):
    p = os.path.join(d, "forecast.json")
    start, old = START, None
    if os.path.exists(p):
        old = json.load(open(p))
        last = date.fromisoformat(old["hourly"]["time"][-1][:10])
        if last >= END - timedelta(days=1):
            return
        start = last + timedelta(days=1)
    v = "visibility,temperature_2m,dew_point_2m,relative_humidity_2m,cloud_cover_low,cloud_cover,wind_speed_10m,temperature_925hPa,boundary_layer_height"
    j = json.loads(get("https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f&start_date=%s&end_date=%s"
                       "&hourly=%s&models=gfs_seamless&timezone=auto" % (lat, lon, start, END, v), 300))
    if old is not None:
        if j.get("timezone") != old.get("timezone"):
            raise ValueError("time zone changed: %s vs %s" % (j.get("timezone"), old.get("timezone")))
        j["hourly"] = {k: old["hourly"][k] + j["hourly"][k] for k in old["hourly"]}
    json.dump(dict(timezone=j.get("timezone"), utc_offset_seconds=j.get("utc_offset_seconds"), hourly=j["hourly"]), open(p, "w"))
    print("  forecast: %d hours, zone %s" % (len(j["hourly"]["time"]), j.get("timezone")))
    time.sleep(1.0)


def terrain(icao, s, d):
    p = os.path.join(d, "site.json")
    if os.path.exists(p):
        return
    isd, lat, lon, src, wid, wlat, wlon, lake, area, shore = s
    pts = [(lat, lon), (wlat, wlon)]
    for r in (2.0, 5.0, 10.0):
        for k in range(16):
            a = 2 * math.pi * k / 16
            pts.append((lat + r / 111.2 * math.cos(a), lon + r / (111.2 * math.cos(math.radians(lat))) * math.sin(a)))
    j = json.loads(get("https://api.open-meteo.com/v1/elevation?latitude=%s&longitude=%s" % (",".join("%.5f" % a for a, _ in pts), ",".join("%.5f" % b for _, b in pts))))
    e = j["elevation"]; ring = {2: e[2:18], 5: e[18:34], 10: e[34:50]}
    site = dict(icao=icao, lat=lat, lon=lon, lake=lake, lake_area_km2=area, shore_km=shore, water_source=src, water_id=wid, water_lat=wlat, water_lon=wlon,
                elev_airport_m=e[0], elev_water_m=e[1], above_lake_m=e[0] - e[1],
                relief_2km_m=max(ring[2]) - min(ring[2]), relief_5km_m=max(ring[5]) - min(ring[5]), relief_10km_m=max(ring[10]) - min(ring[10]),
                rise_10km_m=sorted(ring[10])[-3] - e[1], note="lake_area_km2 public figure; shore_km read off a map (approximate)")
    json.dump(site, open(p, "w"), indent=1)
    print("  terrain: above lake %.0f m, relief 5 km %.0f m, 10 km %.0f m" % (site["above_lake_m"], site["relief_5km_m"], site["relief_10km_m"]))
    time.sleep(1.0)


def main(which):
    for icao, s in SITES.items():
        if which and icao not in which:
            continue
        d = os.path.join(OUT, icao); os.makedirs(d, exist_ok=True)
        print(icao, s[7])
        for f in (lambda: airport(icao, s[0], d), lambda: water(s[3], s[4], d), lambda: forecast(s[1], s[2], d), lambda: terrain(icao, s, d)):
            try:
                f()
            except Exception as e:
                print("  failed: %s" % str(e)[:150])


if __name__ == "__main__":
    main(sys.argv[1:])
