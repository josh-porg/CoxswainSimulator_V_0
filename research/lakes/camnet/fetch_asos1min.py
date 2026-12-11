"""Pull the airports' one-minute visibility sensor record (ASOS one-minute data, via the Iowa Environmental Mesonet).

    .venv/Scripts/python.exe -u research/lakes/camnet/fetch_asos1min.py [--since 2018-09] [--gap 2]

Why (user, 2026-12-11, "pull it"): hourly airport reports stop at "under 1/4 mile" (about 400 m) at 11 of 13 airports,
so the 30-400 m range that decides whether a crew can practise (impairment.py) is invisible in them. The sensor behind
those reports measures the air's extinction coefficient every minute, with no 1/4-mile floor.
Which airports: of the 13 in fog_network_ml.py, only the full ASOS sites have it (checked 2026-12-11 for Nov 2018 and
Nov 2025): BFI, OLM, PAE, RNT, SEA, SHN, TIW. 0S9, AWO, GRF, PLU, PWT, TCM return nothing.
Per station and fog-season month (Sep-Mar) since --since: data/local/camnet/asos1min/<sid>_<YYYY-MM>.csv.gz with the
minute (UTC), the extinction coefficient and day/night flag of sensors 1 and 2 (SEA has two). Existing months are
skipped; the latest two months are fetched again after a day (the service lags about a day). An empty month is saved
as an empty file so it is not asked for again. Paced --gap seconds apart (IEM went unreachable after ~1400 fast
requests in October); a failure waits 2 min, three in a row stop. Kill switch: a file named STOP in the folder.
Network only: no heavy memory use, so it does not take the heavy-job lock.
"""
import argparse, csv, gzip, io, os, sys, time, urllib.request
from datetime import datetime, timedelta

CODE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(CODE, "..", "..", "..", "data", "local", "camnet", "asos1min"); OUT = os.path.abspath(OUT)
STATIONS = ["SEA", "BFI", "RNT", "PAE", "OLM", "SHN", "TIW"]
MONTHS = (9, 10, 11, 12, 1, 2, 3)
URL = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos1min.py?station=%s&vars=vis1_coeff&vars=vis1_nd&vars=vis2_coeff&vars=vis2_nd"
       "&sts=%sT00:00Z&ets=%sT00:00Z&sample=1min&what=download&delim=comma&gis=no")


def months(since):
    y, m = map(int, since.split("-")); now = datetime.utcnow()
    while (y, m) <= (now.year, now.month):
        if m in MONTHS:
            yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch(sid, y, m):
    a = datetime(y, m, 1); b = (a + timedelta(days=32)).replace(day=1)
    raw = urllib.request.urlopen(urllib.request.Request(URL % (sid, a.date(), b.date()), headers={"User-Agent": "lake-fog-research"}), timeout=300).read().decode()
    rows = list(csv.reader(io.StringIO(raw)))
    if not rows or rows[0][:3] != ["station", "station_name", "valid(UTC)"]:
        raise RuntimeError("unexpected reply: %r" % raw[:200])
    keep = [[r[2]] + r[3:7] for r in rows[1:] if len(r) >= 7 and (r[3] not in ("M", "") or r[5] not in ("M", ""))]
    return keep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--since", default="2018-09"); ap.add_argument("--gap", type=float, default=2.0)
    ap.add_argument("--stations", default=",".join(STATIONS)); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); now = datetime.utcnow(); recent = {(now.year, now.month), ((now - timedelta(days=31)).year, (now - timedelta(days=31)).month)}
    todo = []
    for sid in a.stations.split(","):
        for y, m in months(a.since):
            p = os.path.join(OUT, "%s_%04d-%02d.csv.gz" % (sid, y, m))
            if os.path.exists(p) and not ((y, m) in recent and time.time() - os.path.getmtime(p) > 86400):
                continue
            todo.append((sid, y, m, p))
    print("%d months to fetch, %g s apart; kill switch %s" % (len(todo), a.gap, os.path.join(OUT, "STOP")), flush=True)
    fails = 0
    for i, (sid, y, m, p) in enumerate(todo):
        if os.path.exists(os.path.join(OUT, "STOP")):
            print("STOP file found: exiting"); return 1
        try:
            rows = fetch(sid, y, m); fails = 0
        except Exception as e:                                           # noqa: BLE001
            fails += 1; print("  %s %04d-%02d failed (%s)" % (sid, y, m, e), flush=True)
            if fails >= 3:
                print("three failures in a row: stopping; rerun to resume"); return 2
            time.sleep(120); continue
        tmp = p + ".part"
        with gzip.open(tmp, "wt", newline="") as fh:
            w = csv.writer(fh); w.writerow(["valid", "c1", "nd1", "c2", "nd2"]); w.writerows(rows)
        os.replace(tmp, p)
        print("%s %d/%d %s %04d-%02d: %d minutes" % (datetime.now().strftime("%H:%M:%S"), i + 1, len(todo), sid, y, m, len(rows)), flush=True)
        time.sleep(a.gap)
    print("finished"); return 0


if __name__ == "__main__":
    sys.exit(main())
