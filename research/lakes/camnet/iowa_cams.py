"""Measure archived Iowa camera frames for past fog seasons, in the cloud, keeping numbers only (no images).

    python3 research/lakes/camnet/iowa_cams.py --season 2024 --branch <data branch folder> --relay <site repo>/relay \
        --minutes 330 --publish "<command>"

Why (user, 2026-12-11, "Yes, both"): the camera half of the fog-network test without waiting for new fog nights. The
Iowa Environmental Mesonet archives each Iowa DOT camera view every ~13 min (archive/data/YYYY/MM/DD/camera/<cid>/).
For the views in iowa_cameras.json (sites within 12 km of an airport; iowa_catalogue.py) and each UTC date of the
season (1 Oct - 31 Mar), list the day's frames, take the first frame in each half hour from 00:00 to 18:00 UTC
(18:00-12:00 CST: the fog hours and the morning it lifts; unlit views are dark at night, so most of the signal is dawn on), measure it exactly as the Puget Sound camera network does (the site repository's relay/wsdot_cam.measure:
six bands from sky to road, median, sharpness, spread) and drop the image.
Dates are taken in bit-reversed order, so a pull stopped early still samples the whole season evenly;
when iowa_dates_<season>.txt is present (iowa_dates.py) its order is used instead: foggy days first.
Rows: date, t (UTC HH:MM), cam, lum, sat, lamps, m0..m5, s0..s5, d0..d5, bytes -> <branch>/<season>/chunks/<stamp>.csv.gz,
with the finished (date, view) pairs in <branch>/<season>/done.txt. One request at a time, GAP s apart.
Exit: 0 season finished (more.txt says no), 3 time up, 1 a STOP file on the branch.
Kill switch: disable "Iowa camera pull" in the site repository's Actions tab, or commit STOP to the iowa-cams branch.
"""
import argparse, csv, gzip, io, json, os, re, subprocess, sys, time, urllib.error, urllib.request
from datetime import date, datetime, timedelta, timezone

CODE = os.path.dirname(os.path.abspath(__file__))
GAP = 1.0
UA = {"User-Agent": "fog nowcast research (numbers only, paced 1 request/s)"}
BASE = "https://mesonet.agron.iastate.edu/archive/data/%s/camera/%s/"
FLUSH_MIN = 20
END_UTC = 18


def bitrev_order(n):
    bits = max(1, (n - 1).bit_length())
    return sorted(range(n), key=lambda i: int(format(i, "0%db" % bits)[::-1], 2))


def get(url):
    time.sleep(GAP)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True, help="year the season starts (October)")
    ap.add_argument("--branch", required=True); ap.add_argument("--relay", required=True)
    ap.add_argument("--minutes", type=float, default=330); ap.add_argument("--publish", default="")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.relay))
    import cv2, numpy as np                                                   # noqa: E401
    from wsdot_cam import measure, NB                                         # the Puget Sound network's measurement
    views = [v["cid"] for v in json.load(open(os.path.join(CODE, "iowa_cameras.json")))["views"]]
    d0, d1 = date(a.season, 10, 1), date(a.season + 1, 3, 31)
    days = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]
    days = [days[i] for i in bitrev_order(len(days))]
    fdates = os.path.join(CODE, "iowa_dates_%d.txt" % a.season)               # foggy days first (iowa_dates.py)
    if os.path.exists(fdates):
        order = [date.fromisoformat(s) for s in open(fdates).read().split()]
        days = [d for d in order if d0 <= d <= d1] + [d for d in days if d not in set(order)]
    dest = os.path.join(os.path.abspath(a.branch), str(a.season)); os.makedirs(os.path.join(dest, "chunks"), exist_ok=True)
    fdone = os.path.join(dest, "done.txt")
    done = set(open(fdone).read().split("\n")) if os.path.exists(fdone) else set()
    t0 = time.time(); rows = []; last_flush = time.time(); fails = 0; more = "no"; code = 0
    head = ["date", "t", "cam", "lum", "sat", "lamps"] + ["m%d" % i for i in range(NB)] + ["s%d" % i for i in range(NB)] + ["d%d" % i for i in range(NB)] + ["bytes"]

    def flush():
        nonlocal rows, last_flush
        if rows:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(head); w.writerows(rows)
            with gzip.open(os.path.join(dest, "chunks", "%s.csv.gz" % stamp), "wt", encoding="utf-8") as f:
                f.write(buf.getvalue())
        open(fdone, "w").write("\n".join(sorted(x for x in done if x)))
        rows = []; last_flush = time.time()
        if a.publish:
            subprocess.run(a.publish, shell=True)

    for d in days:
        for cid in views:
            key = "%s %s" % (d.isoformat(), cid)
            if key in done:
                continue
            if os.path.exists(os.path.join(a.branch, "STOP")):
                print("STOP file on the data branch", flush=True); flush(); open("more.txt", "w").write("no"); sys.exit(1)
            if time.time() - t0 > (a.minutes - 4) * 60:
                flush(); open("more.txt", "w").write("yes"); print("time up: %d pairs done" % len(done), flush=True); sys.exit(3)
            if time.time() - last_flush > FLUSH_MIN * 60:
                flush()
            try:
                html = get(BASE % (d.strftime("%Y/%m/%d"), cid)).decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    done.add(key); continue
                fails += 1; print("%s listing failed: %s" % (key, e), flush=True); time.sleep(60 * min(fails, 10)); continue
            except Exception as e:                                           # noqa: BLE001
                fails += 1; print("%s listing failed: %s" % (key, e), flush=True); time.sleep(60 * min(fails, 10)); continue
            names = sorted(set(re.findall(r'href="(%s_(\d{12})\.jpg)"' % re.escape(cid), html)))
            pick = {}                                                          # first frame in each half hour, 00:00-18:00 UTC
            for n, s in names:                                                 # (the cadence varies by camera and year: 3-13 min)
                hh, mm = int(s[8:10]), int(s[10:12])
                if hh < END_UTC:
                    pick.setdefault((hh, mm // 30), (n, s))
            names = [pick[k] for k in sorted(pick)]
            for n, s in names:
                try:
                    raw = get(BASE % (d.strftime("%Y/%m/%d"), cid) + n); fails = 0
                except Exception as e:                                       # noqa: BLE001
                    fails += 1; print("%s %s failed: %s" % (key, s, e), flush=True); time.sleep(30 * min(fails, 10)); continue
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                m = measure(img)
                rows.append([d.isoformat(), "%s:%s" % (s[8:10], s[10:12]), cid, m["lum"], m["sat"], m["lamps"]]
                            + [round(m["b%d_med" % i]) for i in range(NB)] + [min(round(m["b%d_sharp" % i]), 999999) for i in range(NB)]
                            + [round(m["b%d_sd" % i], 1) for i in range(NB)] + [len(raw)])
            done.add(key)
    flush(); open("more.txt", "w").write(more); print("season %d finished" % a.season, flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
