"""Every public surface station across greater Seattle, hourly, with its position, from NOAA MADIS's archive (slowly).

    .venv/Scripts/python.exe research/lakes/camnet/madis_region.py [--gap 15] [--days N] [--since 2023-10-01]

Why (user, 2026-12-09): the fog network needs the home weather stations as points with known positions, and the gaps
between points filled physically. MADIS publishes each station's latitude, longitude and elevation as selectable
variables (LAT, LON, ELEV), and visibility (VIS) where a station measures it: besides the airports, WSDOT's road
weather stations do (Tiger Mountain summit, Monroe, Kent, Auburn, Lynnwood...), which is fog ground truth at more places.
Source: the public Text/XML viewer (madisXmlPublicDir; MADIS Support 2026-12-07: public anonymous access), one request
per 2 hours of data (the most the viewer returns, whatever window is asked) for the box of the camera network (relay/cameras.json: 47.25-47.90 N, 122.45-121.85 W), all records,
variables T, TD, RH, DD, FF, FFGUST, VIS, SST, SOLRAD, SKYCVLB, LAT, LON, ELEV (K, %, deg, m/s, m, W/m2).
Saved thinned to one row per station per hour (UTC; the hour a report falls in, a report on the hour counted with the
hour before, as the airports' :53 reports are): the last temperature, dew point, humidity and wind, the highest gust,
the lowest and the last visibility, the lowest cloud base, the last water temperature and sunshine. Values MADIS's
checks rejected or questioned (X, Q, B) are left blank.
  data/local/camnet/madis/<YYYY-MM>.csv      station, hour_utc, provider, t_c, td_c, rh, dd, ff_ms, gust_ms, vis_min_m,
                                             vis_m, base_m, sst_c, solrad, n (reports in the hour)
  data/local/camnet/madis/stations_meta.json station -> provider, sub-provider, lat, lon, elev_m, first and last hour
Order: newest first, September-March only, back to --since. Politeness and kill switch as madis_archive.py: one request
at a time, --gap seconds apart (default 15: the lake's own pull may be running too), a failure waits 60 s, three in a
row stop the run; a file data/local/camnet/madis/STOP stops it. It resumes from progress.json. Since 2026-12-10 it runs
in the cloud (madis_cloud.py, the site repository's madis-pull.yml) in --minutes slices; sync_madis.py brings it back.
"""
import argparse, csv, json, os, re, sys, time, urllib.request
from datetime import datetime, timedelta, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet", "madis")
STOP = os.path.join(OUT, "STOP"); LOG = os.path.join(OUT, "log.txt"); META = os.path.join(OUT, "stations_meta.json")
CGI = "https://madis-data.ncep.noaa.gov/madisPublic1/cgi-bin/madisXmlPublicDir"
UA = {"User-Agent": "CoxswainSimulator lake fog study (research; low-rate)"}
BOX = (47.25, 47.90, -122.45, -121.85)
VARS = ["T", "TD", "RH", "DD", "FF", "FFGUST", "VIS", "SST", "SOLRAD", "SKYCVLB", "LAT", "LON", "ELEV"]
STEP_H = 2
COLS = ["station", "hour_utc", "provider", "t_c", "td_c", "rh", "dd", "ff_ms", "gust_ms", "vis_min_m", "vis_m", "base_m", "sst_c", "solrad", "n"]


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    line = "%s %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True); open(LOG, "a", encoding="utf-8").write(line + "\n")


def parse(txt):
    """The viewer's CSV (xml=5) -> list of dicts by variable name, bad values dropped."""
    lines = [l for l in re.sub(r"<[^>]+>", chr(10), txt).splitlines() if l.strip()]
    hdr = next((l for l in lines if "STAID" in l), None)
    if hdr is None:
        raise ValueError("no table in the reply (%d bytes)" % len(txt))
    names = [h.strip() for h in hdr.split(",")]
    out = []
    for l in lines:
        f = [x.strip() for x in l.split(",")]
        if len(f) < 6 or not re.fullmatch(r"\d\d/\d\d/\d{4}", f[1] or "") or not re.fullmatch(r"\d\d:\d\d", f[2] or ""):
            continue
        r = dict(station=f[0], t=datetime.strptime(f[1] + " " + f[2], "%m/%d/%Y %H:%M"), provider=f[3], sub=f[4])
        for i in range(5, min(len(f), len(names)) - 1, 2):
            v, q = f[i], f[i + 1]
            if v and not v.startswith("-99999") and q not in ("X", "Q", "B"):
                try:
                    r[names[i]] = float(v)
                except ValueError:
                    pass
        out.append(r)
    return out


def query(t, box=BOX, minutes=STEP_H * 60 - 1):
    q = ("?rdr=&time=%s&minbck=-%d&minfwd=0&recwin=4&timefilter=0&dfltrsel=1&state=WA&latll=%.3f&lonll=%.3f&latur=%.3f&lonur=%.3f"
         "&stanam=&stasel=0&pvdrsel=0&varsel=1&qctype=0&qcsel=0&xml=5&csvmiss=0" % (t.strftime("%Y%m%d_%H%M"), minutes, box[0], box[2], box[1], box[3]))
    q += "".join("&nvars=" + v for v in VARS)
    return parse(urllib.request.urlopen(urllib.request.Request(CGI + q, headers=UA), timeout=180).read().decode("latin-1"))


def hourly(recs):
    """One row per station per hour; meta = positions seen."""
    H, meta = {}, {}
    for r in sorted(recs, key=lambda r: r["t"]):
        hr = (r["t"] - timedelta(minutes=1)).replace(minute=0)
        if "LAT" in r and "LON" in r:
            meta[r["station"]] = dict(provider=r["provider"], sub=r["sub"], lat=round(r["LAT"], 5), lon=round(r["LON"], 5), elev_m=round(r.get("ELEV", float("nan")), 1))
        h = H.setdefault((r["station"], hr), dict(provider=r["provider"], n=0))
        h["n"] += 1
        for k in ("T", "TD", "RH", "DD", "FF", "SST", "SOLRAD"):
            if k in r:
                h[k] = r[k]
        if "FFGUST" in r:
            h["G"] = max(h.get("G", 0.0), r["FFGUST"])
        if "VIS" in r:
            h["VMIN"] = min(h.get("VMIN", 1e9), r["VIS"]); h["VIS"] = r["VIS"]
        b = [r[k] for k in r if k.startswith("SKYCVLB")]
        if b:
            h["BASE"] = min([h["BASE"]] + b) if "BASE" in h else min(b)
    rows = []
    for (s, hr), h in H.items():
        g = lambda k, off=0.0, nd=1: "" if k not in h else round(h[k] - off, nd)          # noqa: E731
        rows.append([s, hr.strftime("%Y-%m-%dT%H:00"), h["provider"], g("T", 273.15), g("TD", 273.15), g("RH", 0, 0), g("DD", 0, 0), g("FF"), g("G"),
                     g("VMIN", 0, 0), g("VIS", 0, 0), g("BASE", 0, 0), g("SST", 273.15), g("SOLRAD", 0, 0), h["n"]])
    return rows, meta


def save_meta(meta, hours):
    old = json.load(open(META)) if os.path.exists(META) else {}
    for s, m in meta.items():
        o = old.get(s, {}); m["first"] = min([o.get("first", "9")] + hours.get(s, [])); m["last"] = max([o.get("last", "0")] + hours.get(s, []))
        old[s] = m
    tmp = META + ".tmp"; json.dump(old, open(tmp, "w"), indent=0, sort_keys=True); os.replace(tmp, META)


def windows(since, days):
    end = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0) - timedelta(hours=1)
    end -= timedelta(hours=end.hour % STEP_H)
    start = end - timedelta(days=days) if days else since
    t = end
    while t > start:
        if t.month in (9, 10, 11, 12, 1, 2, 3):
            yield t
        t -= timedelta(hours=STEP_H)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gap", type=float, default=15.0); ap.add_argument("--days", type=int, default=0)
    ap.add_argument("--since", default="2023-10-01")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this long with exit code 3 (the cloud run's slices); 0 = no limit")
    a = ap.parse_args(); t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    pp = os.path.join(OUT, "progress.json"); done = set(json.load(open(pp))) if os.path.exists(pp) else set()
    todo = [t for t in windows(datetime.strptime(a.since, "%Y-%m-%d"), a.days) if t.strftime("%Y%m%d_%H%M") not in done]
    log("start: %d windows of %d h to fetch (%d done before), %g s apart; kill switch %s" % (len(todo), STEP_H, len(done), a.gap, STOP))
    fails = 0; n = 0
    for t in todo:
        if os.path.exists(STOP):
            log("STOP file found: exiting"); return 1
        if a.minutes and time.time() - t_start > a.minutes * 60:
            log("%g minutes used: %d windows this run, %d left" % (a.minutes, n, len(todo) - n)); return 3
        try:
            rows, meta = hourly(query(t)); fails = 0
        except Exception as e:                                       # noqa: BLE001
            fails += 1; log("%s failed (%s), %d in a row" % (t, str(e)[:80], fails))
            if fails >= 3:
                log("three failures in a row: stopping; rerun later to resume"); return 2
            time.sleep(60); continue
        by = {}; hours = {}
        for r in rows:
            by.setdefault(r[1][:7], []).append(r); hours.setdefault(r[0], []).append(r[1])
        for m, rs in by.items():
            p = os.path.join(OUT, "%s.csv" % m); new = not os.path.exists(p)
            with open(p, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(COLS)
                w.writerows(rs)
        save_meta(meta, hours)
        done.add(t.strftime("%Y%m%d_%H%M")); n += 1
        tmp = pp + ".tmp"; json.dump(sorted(done), open(tmp, "w")); os.replace(tmp, pp)
        if n % 20 == 0 or n == 1:
            log("%d/%d windows; last %s: %d station-hours, %d stations with a position" % (n, len(todo), t, len(rows), len(meta)))
        time.sleep(a.gap)
    log("finished: %d windows" % n); return 0


if __name__ == "__main__":
    sys.exit(main())
