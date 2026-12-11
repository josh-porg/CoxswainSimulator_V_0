"""Airport reports for any list of stations from the IEM archive, paced, resumable: the input to the benchmark reruns.

    .venv/Scripts/python.exe research/lakes/camnet/fetch_metar.py --stations LTAC,LTAB --start 2005 --end 2026 --out benchmarks/ltac

Same request as fetch_airports.py (routine reports and specials, UTC, the fields the fog studies use, plus the raw
report text), in 4-year pieces, GAP seconds apart (IEM went unreachable after ~1400 fast requests in 2026-12).
Writes data/local/<out>/<id>_<y0>-<y1>.csv.gz; skips pieces already saved; stops on a file named STOP in that folder.
"""
import argparse, gzip, os, time, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
GAP = 6
UA = {"User-Agent": "fog nowcast benchmark rerun; paced 6 s"}
FIELDS = "vsby wxcodes tmpf dwpf sknt drct skyc1 skyl1 skyc2 skyl2 skyc3 skyl3 metar".split()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stations", required=True); ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True, help="last year included"); ap.add_argument("--out", required=True); ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--fields", default=" ".join(FIELDS), help="IEM field names, space separated (default: the fog studies' set)")
    a = ap.parse_args(); out = os.path.join(ROOT, "data", "local", a.out); os.makedirs(out, exist_ok=True); fails = 0
    for sid in a.stations.split(","):
        for y0 in range(a.start, a.end + 1, a.chunk):
            y1 = min(y0 + a.chunk - 1, a.end); fn = os.path.join(out, "%s_%d-%d.csv.gz" % (sid, y0, y1))
            if os.path.exists(os.path.join(out, "STOP")):
                print("STOP file found"); return
            if os.path.exists(fn):
                continue
            url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=%s&%s&year1=%d&month1=1&day1=1&year2=%d&month2=1&day2=1"
                   "&tz=Etc%%2FUTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4"
                   % (sid, "&".join("data=" + f for f in a.fields.split()), y0, y1 + 1))
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r:
                    txt = r.read().decode()
                with gzip.open(fn + ".tmp", "wt", encoding="utf-8") as f:
                    f.write(txt)
                os.replace(fn + ".tmp", fn); fails = 0
                print("%s %d-%d: %d rows" % (sid, y0, y1, txt.count("\n") - 1), flush=True)
            except Exception as e:                                       # noqa: BLE001
                fails += 1; print("%s %d-%d failed: %s" % (sid, y0, y1, e), flush=True)
                if fails >= 3:
                    print("three failures in a row: stopping"); return
                time.sleep(120)
            time.sleep(GAP)
    print("finished")


if __name__ == "__main__":
    main()
