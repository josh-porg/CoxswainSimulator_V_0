"""Fetch from the Iowa Environmental Mesonet slowly, after a cooling-off period: extend the lakeshore airports'
hourly reports from August 2025 (where NCEI's Global Hourly feed stops) to today.

    .venv/Scripts/python.exe research/lakes/iem_gentle.py [--not-before 2026-12-07T02:00] [--gap 30]

Why gentle: on 2026-12-05 fetch_soundings.py sent ~1400 requests to IEM about half a second apart; on 2026-12-06 IEM
stopped answering this machine (an outage or a block, unknown which). So:
  * nothing is sent before --not-before (local time; default 02:00 on 2026-12-07, ~14 h after the last failed try
    and ~30 h after the burst);
  * then ONE small probe (one airport, one day). No answer: wait 3 h, 6 h, 12 h, 12 h ... between probes, and give up
    after 3 days. A probe is the only request sent until IEM answers;
  * once it answers: one request per airport and calendar year (14 in all), --gap seconds apart (default 30), and
    any failure stops the run rather than retrying.
Kill switch: create the file data/local/iem/STOP (any content). The script checks it every minute while waiting and
before every request, and exits. Or end the python process. It never reschedules itself; nothing runs after it exits.
Log: data/local/iem/log.txt. Output: data/local/lakeshore/<ICAO>/airport_iem.csv in airport.csv's columns (METAR
weather codes mapped to WMO present-weather numbers: fog 45, freezing fog 49, mist 10, drizzle 51, rain 61, snow 71,
showers 80, thunder 95, other precipitation 79). pooled_model.load reads it after airport.csv's last report.
"""
import argparse, csv, io, os, sys, time, urllib.request
from datetime import date, datetime, timedelta

CODE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.abspath(os.path.join(CODE, "..", "..", "data", "local"))
SHORE = os.path.join(LOCAL, "lakeshore")
DIR = os.path.join(LOCAL, "iem"); STOP = os.path.join(DIR, "STOP"); LOG = os.path.join(DIR, "log.txt")
UA = {"User-Agent": "CoxswainSimulator lake study (research; low-rate)"}
BASE = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
START = date(2025, 8, 25)                 # a week of overlap with NCEI's last month
BACKOFF_H = (3, 6, 12)                    # then 12 h each time
GIVE_UP_H = 72


def log(msg):
    os.makedirs(DIR, exist_ok=True)
    line = "%s %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def stopped():
    if os.path.exists(STOP):
        log("STOP file found: exiting without sending anything more")
        return True
    return False


def wait_until(t):
    """Sleep in one-minute steps (so the kill switch and a laptop's sleep are both handled) until local time t."""
    while datetime.now() < t:
        if stopped():
            return False
        time.sleep(min(60, max(1, (t - datetime.now()).total_seconds())))
    return not stopped()


def url(station, a, b):
    b = b + timedelta(days=1)                                                 # IEM's end date is exclusive
    return (BASE + "?station=%s&data=tmpc&data=dwpc&data=sknt&data=vsby&data=wxcodes&data=p01m"
            "&year1=%d&month1=%d&day1=%d&year2=%d&month2=%d&day2=%d&tz=Etc%%2FUTC&format=onlycomma&latlon=no"
            "&missing=M&trace=T&direct=no&report_type=3&report_type=4" % (station, a.year, a.month, a.day, b.year, b.month, b.day))


def get(u, timeout):
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=timeout).read().decode("utf-8", "replace")


def ww(codes):
    out = []
    for c in codes.split():
        c = c.lstrip("+-")
        if c.startswith("VC"):
            continue
        if "FZFG" in c:
            out.append(49)
        elif "FG" in c and not c.startswith(("MI", "BC", "PR")):
            out.append(45)
        elif c == "BR":
            out.append(10)
        if "TS" in c:
            out.append(95)
        elif c.startswith("SH"):
            out.append(80)
        elif "DZ" in c:
            out.append(51)
        elif "RA" in c:
            out.append(61)
        elif "SN" in c or "SG" in c:
            out.append(71)
        elif any(p in c for p in ("PL", "GR", "GS", "IC", "UP")):
            out.append(79)
    return " ".join(str(x) for x in out)


def convert(txt):
    rows = []
    for r in csv.DictReader(io.StringIO(txt)):
        f = lambda k: None if r.get(k) in (None, "", "M") else float(r[k])   # noqa: E731
        try:
            t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").strftime("%Y-%m-%dT%H:%M:%S")
        except (KeyError, ValueError):
            continue
        vis, kt = f("vsby"), f("sknt")
        p = 0.0 if r.get("p01m") == "T" else f("p01m")
        # IEM does not label routine vs special per row; treat :45-:59 and :00 reports as routine (Renton's METARs are at :53)
        rt = "FM-15" if t[14:16] in ("00", "45", "46", "47", "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59") else "FM-16"
        rows.append([t, None if vis is None else round(vis * 1609.344), f("tmpc"), f("dwpc"), None if kt is None else round(kt * 0.514444, 2),
                     ww(r.get("wxcodes") or ""), p, rt])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--not-before", default="2026-12-07T02:00")
    ap.add_argument("--gap", type=float, default=30.0)
    a = ap.parse_args()
    sites = sorted(s for s in os.listdir(SHORE) if s.startswith("K") and os.path.exists(os.path.join(SHORE, s, "airport.csv")))
    log("started: %d airports %s; first probe not before %s; %g s between requests; kill switch %s" % (len(sites), " ".join(sites), a.not_before, a.gap, STOP))
    t0 = datetime.fromisoformat(a.not_before); deadline = t0 + timedelta(hours=GIVE_UP_H)
    if not wait_until(t0):
        return 1
    k = 0
    while True:
        day = date.today() - timedelta(days=1)
        try:
            txt = get(url(sites[0][1:], day, day), 60)
            log("probe answered (%s, %d lines)" % (sites[0], txt.count("\n")))
            break
        except Exception as e:                                                 # noqa: BLE001
            h = BACKOFF_H[min(k, len(BACKOFF_H) - 1)]; k += 1
            nxt = datetime.now() + timedelta(hours=h)
            if nxt > deadline:
                log("probe %d failed (%s); next would pass the 3-day limit: giving up" % (k, str(e)[:80]))
                return 2
            log("probe %d failed (%s); next probe in %d h at %s" % (k, str(e)[:80], h, nxt.strftime("%Y-%m-%d %H:%M")))
            if not wait_until(nxt):
                return 1
    today = date.today()
    for s in sites:
        if os.path.exists(os.path.join(SHORE, s, "airport_iem.csv")):
            log("%s: already fetched, skipped" % s); continue
        rows = []
        for y in range(START.year, today.year + 1):
            if not wait_until(datetime.now() + timedelta(seconds=a.gap)):
                return 1
            lo, hi = max(START, date(y, 1, 1)), min(today, date(y, 12, 31))
            try:
                got = convert(get(url(s[1:], lo, hi), 300))
            except Exception as e:                                             # noqa: BLE001
                log("%s %d failed (%s): stopping, no retries; rerun later to continue (finished airports are kept)" % (s, y, str(e)[:80]))
                return 3
            rows += got
            log("%s %s..%s: %d reports" % (s, lo, hi, len(got)))
        p = os.path.join(SHORE, s, "airport_iem.csv")
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["time_utc", "vis_m", "t_c", "td_c", "wind_ms", "mw_codes", "precip_mm", "report_type"]); w.writerows(rows)
    log("done: all airports fetched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
