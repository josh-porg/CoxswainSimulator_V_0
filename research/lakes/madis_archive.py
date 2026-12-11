"""Surface-station history around a lake from NOAA MADIS's public archive, slowly: every CWOP/APRS home station, WSDOT
road station (via MesoWest), airport and other public network in the lake's box, all reports, 2023 to now.

    .venv/Scripts/python.exe research/lakes/madis_archive.py data/local/<lake>/lake.json [--seasons] [--gap 5] [--days N]

Source (MADIS Support, 2026-12-07: public anonymous access, no account): the public Text/XML viewer's CGI
madisPublic1/cgi-bin/madisXmlPublicDir with a nominal time, a window of minbck..0 minutes (the server returns at most
the last 120 minutes whatever is asked: found 2026-12-09, until then each 3-hour window lost its first hour), all
records in the window (recwin=4), the latitude/longitude box (dfltrsel=1), the standard variables (TD, RH, T, DD, FF,
FFGUST, ALTSE; K, %, deg, m/s, Pa) as CSV with QC descriptors (xml=5). Two requests per 3-hour window (its last two
hours, then its first hour), about 40 KB together. Windows fetched before 2026-12-09 get their missing first hour
filled first (filled.json lists the windows that are whole).
The archive's hourly netCDF files hold the whole country (~25 MB each), so a box query is far lighter for MADIS.

Politeness and kill switch (IEM went quiet after a burst, memory iem-request-pacing): one request at a time, --gap
seconds apart (default 5); a failure waits 60 s; three failures in a row stop the run. Create the file
data/local/madis/STOP to stop it (checked before every request). It resumes where it stopped (data/local/madis/<lake>/
progress.json). Nothing is scheduled here; since 2026-12-10 the pull runs in the cloud (camnet/madis_cloud.py, the site
repository's madis-pull.yml), in --minutes slices, and camnet/sync_madis.py brings the result back.
Order: newest first. --seasons: October-March only (fog and the autumn-winter wind; default all months).
--days N: only the last N days (a test). Output: data/local/madis/<lake>/<YYYY-MM>.csv (station, UTC time, provider,
sub-provider, then each variable and its QC flag), duplicates on window edges dropped. Log: data/local/madis/log.txt.
"""
import argparse, csv, json, os, re, sys, time, urllib.request
from datetime import datetime, timedelta, timezone

CFG_PATH = os.path.abspath(sys.argv[1]); CFG = json.load(open(CFG_PATH)); NAME = os.path.basename(os.path.dirname(CFG_PATH))
LOCAL = os.path.dirname(os.path.dirname(CFG_PATH))
DIR = os.path.join(LOCAL, "madis"); OUT = os.path.join(DIR, NAME); STOP = os.path.join(DIR, "STOP"); LOG = os.path.join(DIR, "log.txt")
UA = {"User-Agent": "CoxswainSimulator lake study (research; low-rate)"}
CGI = "https://madis-data.ncep.noaa.gov/madisPublic1/cgi-bin/madisXmlPublicDir"
FIRST = datetime(2023, 1, 1)
STEP_H = 3
PAD = (0.06, 0.08)
COLS = ["station", "time_utc", "provider", "subprovider", "td_k", "td_q", "rh", "rh_q", "t_k", "t_q", "dd", "dd_q", "ff_ms", "ff_q", "gust_ms", "gust_q", "altse_pa", "altse_q"]


def log(msg):
    os.makedirs(DIR, exist_ok=True)
    line = "%s [%s] %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), NAME, msg)
    print(line, flush=True); open(LOG, "a", encoding="utf-8").write(line + "\n")


def query(t, minutes=119):
    la0, lo0, la1, lo1 = CFG["dem_bounds"]
    q = ("?rdr=&time=%s&minbck=-%d&minfwd=0&recwin=4&timefilter=0&dfltrsel=1&state=WA&latll=%.3f&lonll=%.3f&latur=%.3f&lonur=%.3f"
         "&stanam=&stasel=0&pvdrsel=0&varsel=2&qctype=0&qcsel=0&xml=5&csvmiss=0&nvars=0"
         % (t.strftime("%Y%m%d_%H%M"), minutes, la0 - PAD[0], lo0 - PAD[1], la1 + PAD[0], lo1 + PAD[1]))
    txt = urllib.request.urlopen(urllib.request.Request(CGI + q, headers=UA), timeout=120).read().decode("latin-1")
    body = re.sub(r"<[^>]+>", "\n", txt)
    rows = []
    for line in body.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 18 and re.fullmatch(r"\d\d/\d\d/\d{4}", f[1] or "") and re.fullmatch(r"\d\d:\d\d", f[2] or ""):
            ts = datetime.strptime(f[1] + " " + f[2], "%m/%d/%Y %H:%M").strftime("%Y-%m-%dT%H:%M")
            vals = [None if v.startswith("-99999") else v for v in f[5:19]]
            rows.append([f[0], ts, f[3], f[4]] + vals)
    if "STAID" not in txt and not rows:
        raise ValueError("no table in the reply (%d bytes)" % len(txt))
    return rows


def windows(seasons, days):
    end = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    end -= timedelta(hours=end.hour % STEP_H)
    start = end - timedelta(days=days) if days else FIRST
    t = end
    while t > start:
        if not seasons or t.month in (10, 11, 12, 1, 2, 3):
            yield t
        t -= timedelta(hours=STEP_H)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("lake"); ap.add_argument("--seasons", action="store_true")
    ap.add_argument("--gap", type=float, default=5.0); ap.add_argument("--days", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this long with exit code 3 (the cloud run's slices); 0 = no limit")
    a = ap.parse_args(); t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    pp = os.path.join(OUT, "progress.json"); done = set(json.load(open(pp))) if os.path.exists(pp) else set()
    fp = os.path.join(OUT, "filled.json"); filled = set(json.load(open(fp))) if os.path.exists(fp) else set()
    key = lambda t: t.strftime("%Y%m%d_%H%M")                      # noqa: E731
    fills = [(datetime.strptime(k, "%Y%m%d_%H%M"), True) for k in sorted(done - filled, reverse=True)]
    todo = fills + [(t, False) for t in windows(a.seasons, a.days) if key(t) not in done]
    log("start: %d first hours to fill, then %d windows of %d h to fetch (%d done before), %g s apart; kill switch %s"
        % (len(fills), len(todo) - len(fills), STEP_H, len(done), a.gap, STOP))
    fails = 0; n = 0
    for t, fill in todo:
        if os.path.exists(STOP):
            json.dump(sorted(done), open(pp, "w")); json.dump(sorted(filled), open(fp, "w"))     # or the windows since the last save are fetched twice
            log("STOP file found: exiting"); return 1
        if a.minutes and time.time() - t_start > a.minutes * 60:
            json.dump(sorted(done), open(pp, "w")); json.dump(sorted(filled), open(fp, "w"))
            log("%g minutes used: %d windows this run, %d left" % (a.minutes, n, len(todo) - n)); return 3
        try:
            rows = query(t - timedelta(hours=2), 59)                 # the window's first hour
            if not fill:
                time.sleep(a.gap); rows = rows + query(t)            # its last two hours
            fails = 0
        except Exception as e:                                       # noqa: BLE001
            fails += 1; log("%s failed (%s), %d in a row" % (t, str(e)[:80], fails))
            if fails >= 3:
                log("three failures in a row: stopping; rerun later to resume"); return 2
            time.sleep(60); continue
        by_month = {}
        for r in rows:
            by_month.setdefault(r[1][:7], []).append(r)
        for m, rs in by_month.items():
            p = os.path.join(OUT, "%s.csv" % m); new = not os.path.exists(p)
            with open(p, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(COLS)
                w.writerows(rs)
        done.add(key(t)); filled.add(key(t)); n += 1
        if n % 20 == 0 or n == len(todo):
            json.dump(sorted(done), open(pp, "w")); json.dump(sorted(filled), open(fp, "w"))
            log("%d/%d windows; last %s: %d records" % (n, len(todo), t, len(rows)))
        time.sleep(a.gap)
    json.dump(sorted(done), open(pp, "w")); json.dump(sorted(filled), open(fp, "w"))
    log("done: %d windows" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
