"""Order the Iowa camera pull's days so the foggy ones come first.

The pull is limited by its request rate (one a second, kept for the archive's sake), not by
compute, so the way to get the useful part sooner is to fetch it first. For each day of the
season this reads the visibility at the airports the cameras sit beside (iowa_cameras.json)
over the pull's window, 00-18 UTC, and ranks the day:

    0  fog: some camera airport at or below 1 statute mile
    1  mist: at or below 3 miles
    2  the rest

Days keep the bit-reversed order within each rank, so a pull stopped early still spreads over
the season. Writes iowa_dates_<season>.txt beside this file (one ISO date per line), which
iowa_cams.py follows when it is present.

    python iowa_dates.py --season 2024
"""
import argparse, csv, glob, gzip, json, os
from datetime import date, timedelta

from iowa_cams import bitrev_order                     # the pull's own order, one definition

CODE = os.path.dirname(os.path.abspath(__file__))
AIR = os.path.join(CODE, "..", "..", "..", "data", "local", "iowa", "airports")
END_UTC = 18


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args()
    sids = sorted({v["airport"] for v in json.load(open(os.path.join(CODE, "iowa_cameras.json")))["views"]})
    d0, d1 = date(a.season, 10, 1), date(a.season + 1, 3, 31)
    vmin = {}
    for sid in sids:
        for f in glob.glob(os.path.join(AIR, sid + "_*.csv.gz")):
            for r in csv.DictReader(gzip.open(f, "rt")):
                try:
                    v = float(r["vsby"]); day = date.fromisoformat(r["valid"][:10]); hr = int(r["valid"][11:13])
                except (ValueError, KeyError):
                    continue
                if d0 <= day <= d1 and hr < END_UTC:
                    vmin[day] = min(vmin.get(day, 99.0), v)
    days = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]
    days = [days[i] for i in bitrev_order(len(days))]
    rank = lambda d: 0 if vmin.get(d, 99) <= 1 else 1 if vmin.get(d, 99) <= 3 else 2   # noqa: E731
    days.sort(key=rank)                                  # stable: bit-reversed within each rank
    out = os.path.join(CODE, "iowa_dates_%d.txt" % a.season)
    open(out, "w", newline="\n").write("\n".join(d.isoformat() for d in days) + "\n")
    n = [sum(rank(d) == k for d in days) for k in range(3)]
    print("%d airports, %d days with readings: fog %d, mist %d, rest %d -> %s"
          % (len(sids), len(vmin), n[0], n[1], n[2], out))


if __name__ == "__main__":
    main()
