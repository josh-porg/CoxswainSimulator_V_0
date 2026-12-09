"""Replay the page's fog outlook for one day, as it would have read at several issue hours, beside what happened.

    .venv/Scripts/python.exe research/lakes/fog_replay_day.py data/local/sammamish/lake.json 2026-12-02

For each practice window: the chance of fog at some point in it and hour by hour, read from the forecast alone
(the page with no live start) and from each issue hour with the live start (open water: the filter on the buoy an
hour old and Renton; north end: the river station's saturation now, the page's hard start). Beside it, hour by hour,
the buoy's fog detector, the river station, and the field camera's treeline contrast.

The forecast is Open-Meteo's historical-forecast archive (the first hours of each run), so it is the forecast close
to the hour, not the one read the evening before. Writes data/local/<lake>/fog/replay_<date>.json.
"""
import csv, glob, json, math, os, sys
from datetime import date, datetime, timedelta

import fog_filter as FF                                   # reads lake.json from sys.argv[1]

LF, FW, NE = FF.LF, FF.FW, FF.NE
H = timedelta(hours=1)
OPEN_LIVE = ["buoy_air_1h", "airport", "buoy_rh_1h"]      # what the page uses once the Worker serves the buoy's humidity


def through(C, T, t0, p0, hours, zkey):
    """From P(fog at t0) = p0: P(fog at some point in the window's hours at or after t0) and P(fog) each hour of it."""
    d = t0.date(); pf = p0; clear = None; each = {}
    t = t0
    end = datetime(d.year, d.month, d.day, hours[-1])
    if t.hour in hours:
        clear = 1 - pf; each[t.hour] = pf
    while t < end:
        t += H
        q = T.get(t)
        if q is None:
            return None
        a, b = FW.step(C, q[zkey], q["hs"], 1.0), FW.step(C, q[zkey], q["hs"], 0.0)
        if t.hour in hours:
            clear = (pf * (1 - a) + (1 - pf) * (1 - b)) if clear is None else clear * (1 - b)
        pf = pf * a + (1 - pf) * b
        if t.hour in hours:
            each[t.hour] = pf
    return (None if clear is None else 1 - clear), each


def adjusted(T, N, t0):
    """The page's north-end adjustments at issue time t0 (lake.json north_fog): in practice hours the next 3 h shifted by
    the river air's last 3 h (nowcast_shift, tapered to 0 by 6 h); in the evening and night the next morning's 4-10 h
    from the gap (evening_gap)."""
    nf = LF.CFG["north_fog"]; NS, EG = nf.get("nowcast_shift"), nf.get("evening_gap")
    n, n3 = N.get(t0), N.get(t0 - 3 * H)
    if n is None:
        return T
    T2 = dict(T)
    if NS and n3 is not None and NS["issue_hours"][0] <= t0.hour <= NS["issue_hours"][1]:
        sh = NS["s0"] + NS["s1"] * (n["gap"] - 5) + NS["s2"] * (n["gap"] - n3["gap"])
        for k in range(1, NS["taper_to_h"]):
            t = t0 + k * H
            if t in T:
                w = 1.0 if k <= NS["hours"] else (NS["taper_to_h"] - k) / (NS["taper_to_h"] - NS["hours"])
                T2[t] = dict(T[t], zn=T[t]["zn"] + w * sh)
    elif EG and t0.hour in EG["issue_hours"]:
        for k in range(1, 17):
            t = t0 + k * H
            if t in T and EG["target_hours"][0] <= t.hour <= EG["target_hours"][1]:
                T2[t] = dict(T[t], zn=EG["k0"] + EG["k1"] * T[t]["zn"] + EG["k2"] * n["gap"])
    return T2


def camera(d):
    """Hourly mean treeline contrast from the field camera's saved measures (lower = whiter, fog)."""
    out = {}
    for p in glob.glob(os.path.join(LF.D, "..", "marymoor_cam", "camera", d.isoformat() + ".csv")):
        rows = [r for r in csv.reader(l for l in open(p) if not l.startswith("#"))]
        hd = rows[0]; it, ic = hd.index("t_local"), hd.index("c_tree")
        for r in rows[1:]:
            t = datetime.fromisoformat(r[it]); out.setdefault(t.hour, []).append(float(r[ic]))
    return {h: sum(v) / len(v) for h, v in out.items()}


def main(d):
    T = FF.table()
    C = LF.CFG["fog_chain"]; S = LF.CFG["fog_filter"]["sensors"]
    N = NE.north_hourly(); cam = camera(d)
    day = lambda h: datetime(d.year, d.month, d.day) + h * H                  # noqa: E731
    hourly = []
    for h in range(0, 13):
        t = day(h); q = T.get(t); n = N.get(t)
        if q is None:
            continue
        hourly.append(dict(hour=h, open_model=round(FW.sig(q["z"]), 3), north_model=round(FW.sig(q["zn"]), 3),
                           buoy_detector=None if q["det"] is None else round(q["det"], 3),
                           river_rh=None if n is None else round(n["rh"], 1), river_mph=None if n is None else round(n["mph"], 1),
                           river_saturated=None if n is None else bool(NE.fog(n)),
                           camera_contrast=None if h not in cam else round(cam[h], 3)))
    windows = {}
    for name, hours in FW.WINDOWS.items():
        if hours[0] > 12:
            continue
        w = {}
        for zkey, side in (("z", "open water"), ("zn", "north end")):
            fo = FW.window_probs(C, T, d, hours, zkey)
            t_spin = day(hours[0] - FW.SPIN_UP_H)
            ev = through(C, T, t_spin, FW.sig(T[t_spin][zkey]), hours, zkey) if t_spin in T else None
            rows = {"forecast alone": dict(any=None if fo is None else round(fo[0], 3),
                                           each=None if ev is None else {h: round(p, 3) for h, p in ev[1].items()})}
            for h0 in range(max(2, hours[0] - 3), hours[-1] + 1):
                t0 = day(h0)
                if t0 not in T:
                    continue
                if zkey == "z":
                    p0 = FF.filtered(C, T, t0, "z", OPEN_LIVE, S)
                else:
                    n = N.get(t0)                    # the page: saturated air in rain says nothing, so the chain from the forecast
                    p0 = None if n is None else (FF.filtered(C, T, t0, "zn", [], S) if n["rain"] else (1.0 if NE.fog(n) else 0.0))
                if p0 is None:
                    continue
                Tz = T if zkey == "z" else adjusted(T, N, t0)
                r = through(C, Tz, t0, p0, hours, zkey)
                if r and r[0] is not None:
                    rows["live at %d:00" % h0] = dict(now=round(p0, 3), any=round(r[0], 3), each={h: round(p, 3) for h, p in r[1].items()})
            w[side] = rows
        windows[name] = w
    out = dict(day=d.isoformat(), hourly=hourly, windows=windows,
               note=("any = chance of fog at some point in the window (from the issue hour on, if it is inside it); each = chance of fog that hour. "
                     "Open water's truth: the buoy's fog detector >= 50%. North end's truth: the river station saturated and calm. "
                     "Camera: treeline contrast, about 0.7 clear and below 0.2 washed out."))
    json.dump(out, open(os.path.join(LF.D, "replay_%s.json" % d.isoformat()), "w"), indent=1)
    print("hour  open  north | buoy det | river RH mph sat | camera")
    for r in hourly:
        print("%4d %5.0f%% %5.0f%% | %7s | %5s %4s %5s | %s" % (r["hour"], 100 * r["open_model"], 100 * r["north_model"],
              "-" if r["buoy_detector"] is None else "%.0f%%" % (100 * r["buoy_detector"]), r["river_rh"], r["river_mph"], r["river_saturated"], r["camera_contrast"]))
    for name, w in windows.items():
        for side, rows in w.items():
            print("\n%s, %s" % (name, side))
            for k, v in rows.items():
                print("  %-16s now %5s  any %5s  each %s" % (k, v.get("now", ""), v["any"], v["each"]))


if __name__ == "__main__":
    main(date.fromisoformat(sys.argv[2]))
