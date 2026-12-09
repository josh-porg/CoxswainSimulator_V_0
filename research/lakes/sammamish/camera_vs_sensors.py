"""The cameras as the fog reference: where the proxy labels agree with them, and how the page's fog lines score on them.

    .venv/Scripts/python.exe research/lakes/sammamish/camera_vs_sensors.py data/local/sammamish/lake.json [--sync]

Why (user, 2026-12-08): the fog label comes from the cameras (camera_label.py: the Marymoor RC field camera and WSDOT's
SR 520 cameras at Marymoor Park and W Lake Sammamish Pkwy); the buoy can lie. The cameras keep no archive, so the
record starts 2026-12-02 (field) and 2026-12-08 (WSDOT) and grows a day at a time. Until it is long enough to train on:
1. Audit, hour by hour, the two proxy labels the models were fitted to, against the combined camera label (mixed hours
   left out):
     open   the buoy's fog detector >= 50% (open water, south half; humidity, wind, water minus air)
     north  GW8062 by the river saturated, calm, dry, and colder than the lake (north_end.fog)
2. Score the page's fog lines on the camera label: P(fog at some point in the next 3 h) issued each hour 4-9 h, against
   the camera label (fog in any of the next 3 hours; issues whose 3 hours are all known). Lines: the open-water model
   alone and its live filter (buoy air 1 h old, Renton), the north end's hard start (the river flag now) and its live
   filter (river, buoy air 1 h old, Renton). Sensor fits use only hours before the camera record (no overlap).
The cameras see the north end (~1-2.5 km from the boathouse), not the buoy's water.
Writes data/local/sammamish/fog/camera_vs_sensors.json.
"""
import json, os, sys
from datetime import datetime, timedelta

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, CODE)
import fog_filter as FF                                    # noqa: E402  (reads lake.json from sys.argv[1])
import camera_label as CL                                  # noqa: E402
LF = FF.LF
H = timedelta(hours=1)
CAM_START = datetime(2026, 12, 2)


def main():
    if "--sync" in sys.argv:
        import sync_cameras
        sync_cameras.sync()
    C = CL.hourly(); T = FF.table()
    hours, conf = [], {p: {"both fog": 0, "camera fog, proxy clear": 0, "camera clear, proxy fog": 0, "both clear": 0, "proxy missing": 0} for p in ("open", "north")}
    for t, v in sorted(C.items()):
        q = T.get(t, {}); cam = v["combined"]
        row = dict(t=t.isoformat(), camera=cam, sites={s: x["share"] for s, x in v["sites"].items()},
                   buoy_detector=None if q.get("det") is None else round(q["det"], 2), open=q.get("open"), north=q.get("north"))
        hours.append(row)
        if cam == "mixed":
            continue
        for p in ("open", "north"):
            if row[p] is None:
                conf[p]["proxy missing"] += 1
            else:
                conf[p][("both fog" if row[p] else "camera fog, proxy clear") if cam == "fog" else ("camera clear, proxy fog" if row[p] else "both clear")] += 1
    print(json.dumps(conf, indent=1))

    # 2. the page's lines on the camera label
    before = lambda t: t < CAM_START                                                    # noqa: E731
    since = datetime(2026, 10, 11)
    rows_for = lambda s, lab, keep: [(q["x"][s], q["z" if lab == "open" else "zn"], q[lab]) for t, q in T.items()   # noqa: E731
                                     if keep(t) and q["x"][s] is not None and q[lab] is not None]
    S_open = {s: FF.fit_sensor(rows_for(s, "open", lambda t: t.year <= 2024)) for s in ("buoy_air_1h", "airport")}
    S_north = {"river": FF.fit_sensor(rows_for("river", "north", lambda t: since <= t < CAM_START))}
    S_north.update({s: FF.fit_sensor(rows_for(s, "north", lambda t: since <= t < CAM_START)) for s in ("buoy_air_1h", "airport")})
    C_all = LF.CFG["fog_chain"]
    P = {k: [] for k in ("open: model alone", "open: live filter", "north: hard start", "north: live filter", "camera persistence (1 h old)")}; Y = []; issued = []
    for t0 in sorted(C):
        if not 4 <= t0.hour <= 9 or t0 not in T:
            continue
        nxt = [C.get(t0 + k * H, {}).get("combined") for k in (1, 2, 3)]
        if any(x in (None, "mixed") for x in nxt):
            continue
        res = {}
        m0 = FF.filtered(C_all, T, t0, "z", [], S_open)
        res["open: model alone"] = FF.ahead(C_all, T, t0, "z", m0, FF.LEADS) if m0 is not None else None
        p = FF.filtered(C_all, T, t0, "z", ["buoy_air_1h", "airport"], S_open)
        res["open: live filter"] = FF.ahead(C_all, T, t0, "z", p, FF.LEADS) if p is not None else None
        x = T[t0]["x"]["river"]
        p0 = (1.0 if x[2] else 0.0) if x is not None else FF.filtered(C_all, T, t0, "zn", [], S_north)
        res["north: hard start"] = FF.ahead(C_all, T, t0, "zn", p0, FF.LEADS) if p0 is not None else None
        p = FF.filtered(C_all, T, t0, "zn", ["river", "buoy_air_1h", "airport"], S_north)
        res["north: live filter"] = FF.ahead(C_all, T, t0, "zn", p, FF.LEADS) if p is not None else None
        prev = C.get(t0 - H, {}).get("combined")
        res["camera persistence (1 h old)"] = None if prev in (None, "mixed") else {"any3": float(prev == "fog")}
        if any(v is None for v in res.values()):
            continue
        for k, v in res.items():
            P[k].append(v["any3"])
        Y.append(int("fog" in nxt)); issued.append(t0.isoformat())
    y = np.array(Y, float)
    scores = dict(issues=len(Y), foggy=int(y.sum()), days=len({s[:10] for s in issued}),
                  brier={k: round(FF.brier(v, y), 4) for k, v in P.items()} if len(Y) else {},
                  climatology_in_sample=round(FF.brier(np.full(len(y), y.mean()), y), 4) if len(Y) else None)
    print(json.dumps(scores, indent=1))
    json.dump(dict(confusion=conf, page_lines_on_camera=scores, hours=hours, note=__doc__.split("\n\n")[1]),
              open(os.path.join(LF.D, "camera_vs_sensors.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
