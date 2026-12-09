"""The north end of Lake Sammamish against the buoy: how often the air saturates by the river, and what the page said.

    .venv/Scripts/python.exe research/lakes/sammamish/north_end.py

The buoy (south half, open water) labels the page's lake fog model; crews launch at the north end, where the
Sammamish River valley drains cold air onto the lake. CWOP station GW8062 (Redmond, by the river, 800 m north of
the lake) reports humidity every 5 minutes; findu.com keeps about seven weeks of it (from 2026-10-11 when first
read). This parses that history into north/GW8062.csv, then compares each practice morning (04-10 h): hours with the
north end saturated (humidity >= 98% and wind <= 2 mph), the buoy's fog detector, and the page's model.
"""
import csv, glob, json, math, os, re, sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.abspath(os.path.join(CODE, "..", "..", "..", "data", "local", "sammamish"))
PT = ZoneInfo("America/Los_Angeles")
sys.path.insert(0, os.path.join(CODE, ".."))
import lake_fog_data as LD                                                       # noqa: E402

# The north end's fog label needs the air colder than the lake, not just saturated (2026-12-05). GW8062 reads 99% at
# most and does so on more than half of calm nights, so "saturated" alone cannot tell fog from damp air: on the four
# mornings with the field camera (2-5 Dec) it was saturated on all four and fog came on one, the only one with the
# river air 6 C or more colder than the water (7.0-7.7 C; the clear mornings 4.1-5.5 C). Steam fog needs mixing
# with water-saturated air to supersaturate (Saunders 1964); visible steaming starts at about 5-15 C for moist air.
# 6 C is the low end of that range at 98-99% humidity. Provisional: replace with the camera's fog when its record allows.
MIN_GAP_C = 6.0


def parse(raws, out):
    """findu's table pages (each holds about seven weeks; saved as fetched, never overwritten) -> one de-duplicated CSV."""
    rows = []
    text = "\n".join(re.sub(r"<[^>]+>", " ", open(raw, encoding="utf-8", errors="replace").read()) for raw in raws)
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 9 and re.fullmatch(r"\d{14}", f[0]):
            try:
                t = datetime.strptime(f[0], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                rows.append((t, float(f[1]), float(f[3]), float(f[8]), float(f[5])))
            except ValueError:
                pass
    rows = sorted({r[0]: r for r in rows}.values())
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["t_utc", "temp_f", "mph", "rh", "rain_1h_in"])
        for t, T, v, rh, rn in rows:
            w.writerow([t.strftime("%Y-%m-%dT%H:%M:%SZ"), T, v, rh, rn])
    return rows


def north_hourly():
    """GW8062 by local clock hour: mean temperature (C), wind (mph), humidity, and whether it rained that hour."""
    rows = parse(sorted(glob.glob(os.path.join(HERE, "north", "findu_GW8062_raw*.html"))), os.path.join(HERE, "north", "GW8062.csv"))
    hourly = {}
    for t, T, v, rh, rn in rows:
        k = t.astimezone(PT).replace(tzinfo=None, minute=0, second=0, microsecond=0)
        hourly.setdefault(k, []).append((T, v, rh, rn))
    W = LD.water(HERE)
    out = {}
    for k, h in hourly.items():
        T = (np.mean([x[0] for x in h]) - 32) / 1.8
        out[k] = dict(T=T, mph=float(np.mean([x[1] for x in h])), rh=float(np.mean([x[2] for x in h])), rain=max(x[3] for x in h) > 0,
                      gap=LD.water_at(W, k) - T)                    # lake surface (buoy, latest known) minus the river air
    return out


def saturated(n):
    """Air saturated (>= 98%), calm (<= 2 mph) and no rain that hour (rain saturates the air too). Not fog by itself."""
    return n["rh"] >= 98 and n["mph"] <= 2 and not n["rain"]


def fog(n):
    """The north end's fog label: saturated, calm and dry, and the river air at least MIN_GAP_C colder than the lake."""
    return saturated(n) and n["gap"] >= MIN_GAP_C


def main():
    hourly = north_hourly()
    sys.argv = ["x", os.path.join(HERE, "lake.json")]
    sys.path.insert(0, os.path.join(CODE, ".."))
    import lake_fog as LF
    M = LF.CFG["lake_fog_model"]; A = json.load(open(os.path.join(LF.D, "lake_fog_model.json")))["test"]["stage_A"]
    R = [r for r in LF.LD.table(LF.CFG_PATH) if r["t"] >= datetime(2026, 10, 11) and 4 <= r["t"].hour <= 10]
    days = {}
    for r in R:
        h = hourly.get(r["t"])
        if not h:
            continue
        if h["rain"] or any(v.get("rain") for v in r["a"].values()):
            continue
        rh, v, T = h["rh"], h["mph"], h["T"]
        x = LF.model_x(M, r, LF.sunrise(r["t"]))
        p = 1 / (1 + math.exp(-(M["intercept"] + sum(c * (a - mu) / sd for c, a, mu, sd in zip(M["coef"], x, M["mean"], M["sd"])))))
        det = float("nan")
        if r["b"]:
            b = r["b"]; y = [max(A["saturation_rh"].get(str(r["t"].year), 98.0) - b["rh"], 0.0), b["wind"], r["tw"] - b["tair"]]
            det = 1 / (1 + math.exp(-(A["intercept"] + sum(c * (a - mu) / sd for c, a, mu, sd in zip(A["coef"], y, A["mean"], A["sd"])))))
        d = days.setdefault(r["t"].date(), [])
        d.append(dict(h=r["t"].hour, sat=fog(h), rh=rh, T=T, Tfc=r["f"]["temperature_2m"], Tdfc=r["f"]["dew_point_2m"], p=p, det=det))
    print("date        north saturated hours   buoy detector>=50%   page max   north T - forecast T (mean)")
    tot = dict(n=0, north=0, buoy=0, both=0, page_hi=0)
    for d in sorted(days):
        H = days[d]
        ns = [x["h"] for x in H if x["sat"]]; bs = [x["h"] for x in H if x["det"] >= 0.5]
        pm = max(x["p"] for x in H); dT = np.mean([x["T"] - x["Tfc"] for x in H])
        tot["n"] += 1; tot["north"] += bool(ns); tot["buoy"] += bool(bs); tot["both"] += bool(ns) and bool(bs); tot["page_hi"] += pm >= 0.3
        print("%s   %-22s  %-18s  %4.0f%%   %+.1f C" % (d, ",".join(map(str, ns)) or "-", ",".join(map(str, bs)) or "-", 100 * pm, dT))
    print("mornings %(n)d: north end saturated on %(north)d, buoy fog on %(buoy)d, both %(both)d; page max >= 30%% on %(page_hi)d" % tot)
    sat = [x for H in days.values() for x in H if x["sat"]]
    if sat:
        print("saturated north-end hours: forecast was %.1f C too warm and its dew-point depression %.1f C (mean); page's p %.0f%% (mean)"
              % (np.mean([x["Tfc"] - x["T"] for x in sat]), np.mean([x["Tfc"] - x["Tdfc"] for x in sat]), 100 * np.mean([x["p"] for x in sat])))


if __name__ == "__main__":
    main()
