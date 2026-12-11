"""What the surface network cannot see: the air column and the sky over each airport, from archived model output.

    .venv/Scripts/python.exe research/lakes/camnet/fetch_column.py [--gap 40] [--since 2018]

Why (user, 2026-12-10): the diagnosis (fog_diagnose.py) says the surface readings cannot tell which saturated hours
fog; what decides it is cloud cover, the depth of the cold layer and the wind just above. The user: take it from
published forecast output. Source: Open-Meteo's Historical Forecast API (free for non-commercial use, no key, CC BY
4.0; for the US it serves NOAA's HRRR and GFS, the first hours of each run joined into one hourly series). Per airport
of the network (airports/stations.json) and fog season (September-March), hourly, UTC:
  2 m temperature, dew point and humidity; low/mid/high cloud cover; boundary-layer height; the model's own visibility;
  temperature and humidity at 1000/975/950/925/850 hPa; wind at 10 m, 80 m and 925 hPa; sunshine; pressure; rain; CAPE
One request per airport and season, saved as data/local/camnet/column/<airport>_<season start year>.csv.gz and never
asked for again (the current season is refetched when older than a day). Rerun to resume.
Politeness: one request at a time, --gap seconds apart (default 40: the free tier counts a request by its days and
variables, about 40 units each here, against 5,000 an hour and 10,000 a day); a refusal waits 5 minutes; three in a row
stop the run. Kill switch: a file data/local/camnet/column/STOP. Only the airports' coordinates are sent, and those of
any --point (the lake: --point LAKE:47.6607:-122.1057, a public place, for lake_apply.py).
Caution for forecasting: a model hour is known about an hour (HRRR) to a few hours (GFS) after its run starts, so a
forecast made at hour t may use the column only up to about t-1; fog_soft.py lags it by an hour.
"""
import argparse, csv, gzip, io, json, os, sys, time, urllib.parse, urllib.request
from datetime import date, datetime, timedelta

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet", "column"); STOP = os.path.join(OUT, "STOP")
API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LEVELS = (1000, 975, 950, 925, 850)
VARS = (["temperature_2m", "dew_point_2m", "relative_humidity_2m", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "boundary_layer_height", "visibility"]
        + ["temperature_%dhPa" % p for p in LEVELS] + ["relative_humidity_%dhPa" % p for p in LEVELS]
        + ["wind_speed_10m", "wind_speed_80m", "wind_speed_925hPa", "wind_direction_925hPa", "shortwave_radiation", "surface_pressure", "precipitation", "cape"])


def seasons(since):
    today = date.today(); y = since
    while date(y, 9, 1) <= today:
        yield y, date(y, 9, 1), min(date(y + 1, 3, 31), today - timedelta(days=1))
        y += 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gap", type=float, default=40.0); ap.add_argument("--since", type=int, default=2018)
    ap.add_argument("--model", default="gfs_seamless")
    ap.add_argument("--point", action="append", default=[], help="NAME:lat:lon, an extra place (saved as column/NAME_<year>.csv.gz)")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    S = json.load(open(os.path.join(ROOT, "data", "local", "camnet", "airports", "stations.json")))
    have = {os.path.basename(p)[:3] for p in os.listdir(os.path.join(ROOT, "data", "local", "camnet", "airports")) if p.endswith(".csv.gz")}
    for pt in a.point:
        name, la, lo = pt.split(":"); S[name] = dict(lat=float(la), lon=float(lo)); have.add(name)
    todo = []
    for sid in sorted(S):
        if sid not in have:
            continue
        for y, d0, d1 in seasons(a.since):
            p = os.path.join(OUT, "%s_%d.csv.gz" % (sid, y)); current = d1 < date(y + 1, 3, 31)
            if os.path.exists(p) and not (current and time.time() - os.path.getmtime(p) > 86400):
                continue
            todo.append((sid, y, d0, d1, p))
    print("%d requests to make, %g s apart; kill switch %s" % (len(todo), a.gap, STOP), flush=True); fails = 0
    for n, (sid, y, d0, d1, p) in enumerate(todo):
        if os.path.exists(STOP):
            print("STOP file found: exiting"); return 1
        q = dict(latitude="%.4f" % S[sid]["lat"], longitude="%.4f" % S[sid]["lon"], start_date=d0.isoformat(), end_date=d1.isoformat(), hourly=",".join(VARS),
                 models=a.model, timezone="GMT", wind_speed_unit="ms", format="csv")
        try:
            txt = urllib.request.urlopen(urllib.request.Request(API + "?" + urllib.parse.urlencode(q), headers={"User-Agent": "lake fog study (research; low-rate)"}), timeout=180).read().decode("utf-8")
            rows = list(csv.reader(io.StringIO(txt))); i0 = next(i for i, r in enumerate(rows) if r and r[0] == "time")
            body = rows[i0:]; assert len(body) > 24 * 20, "short reply"
            filled = {h: sum(1 for r in body[1:] if r[j] not in ("", "NaN")) / (len(body) - 1) for j, h in enumerate(body[0]) if j}
            tmp = p + ".tmp"
            with gzip.open(tmp, "wt", newline="") as fh:
                csv.writer(fh).writerows(body)
            os.replace(tmp, p); fails = 0
            empty = [h.split(" ")[0] for h, f in filled.items() if f < 0.5]
            print("%s %d/%d %s %d: %d hours%s" % (datetime.now().strftime("%H:%M:%S"), n + 1, len(todo), sid, y, len(body) - 1, ("; mostly empty: " + ", ".join(empty)) if empty else ""), flush=True)
        except Exception as e:                                       # noqa: BLE001
            fails += 1; print("%s %s %d failed (%s), %d in a row" % (datetime.now().strftime("%H:%M:%S"), sid, y, str(e)[:120], fails), flush=True)
            if fails >= 3:
                print("three failures in a row: stopping; rerun later to resume"); return 2
            time.sleep(300); continue
        time.sleep(a.gap)
    print("finished"); return 0


if __name__ == "__main__":
    sys.exit(main())
