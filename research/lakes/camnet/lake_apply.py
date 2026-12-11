"""The fog network model at the place we need it: the north end of Lake Sammamish, scored against the camera.

    .venv/Scripts/python.exe research/lakes/camnet/lake_apply.py

The lake has no visibility sensor with a history, only a home weather station by the river (CWOP GW8062; NOAA MADIS
archive, research/lakes/madis_archive.py) and, since 2026-12-02, the camera fog label (sammamish/camera_label.py).
So the model cannot be trained there. It is trained on the airports as places that have only a weather station
(fog_network_ml.py regime B: the target's own visibility is never an input) and then asked about the lake as one more
such place: its own temperature, dew point and wind, plus every airport's visibility, fog, cloud base and weather with
its distance, bearing and height relative to the lake.
Models (boosted trees, fitted on every airport sample up to now): own (the place's weather alone), net (+ network),
phys (+ the physics terms). Output for every hour the river station reported:
  data/local/camnet/lake_network_pred.csv   UTC and local hour, P(fog within 1, 2, 3 h) by model, the camera's answer
  data/local/camnet/lake_apply.json         Brier scores on hours the camera called clear with the next 3 h labelled
The camera record is days long, so the score is a first look, not a validation; rerun as camera days accrue.
"""
import csv, glob, json, os, sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "..", "sammamish"))
import fog_network_ml as F                                   # noqa: E402
import camera_label as CL                                    # noqa: E402
import inputs as I                                           # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
MADIS = os.path.join(F.ROOT, "data", "local", "madis", "sammamish")
STATION, LAT, LON, ELEV = "G8062", 47.66067, -122.10567, 10.0    # lake.json stations[0]: Redmond, by the river 800 m north of the lake


def lake_station(nT):
    a = {k: np.full(nT, np.nan) for k in ("T", "Td", "w", "d", "vis", "ceil", "fog")}
    last = {}
    for p in sorted(glob.glob(os.path.join(MADIS, "*.csv"))):
        for r in csv.DictReader(open(p)):
            if r["station"] != STATION or r["t_q"] in ("X", "Q", "B"):
                continue
            t = datetime.strptime(r["time_utc"], "%Y-%m-%dT%H:%M"); k = int((t - F.T0).total_seconds() // 3600)
            if not 0 <= k < nT or last.get(k, t) > t:
                continue
            last[k] = t
            try:
                a["T"][k] = (float(r["t_k"]) - 273.15) * 1.8 + 32; a["Td"][k] = (float(r["td_k"]) - 273.15) * 1.8 + 32
            except ValueError:
                continue
            a["w"][k] = F.f(r["ff_ms"]) * 1.944; a["d"][k] = F.f(r["dd"])
    return a


def camera(nT):
    fj = np.full(nT, np.nan)
    for h, v in CL.hourly().items():
        k = int((h.replace(tzinfo=PT).astimezone(timezone.utc).replace(tzinfo=None) - F.T0).total_seconds() // 3600)
        if 0 <= k < nT and v["combined"] in ("fog", "clear"):
            fj[k] = float(v["combined"] == "fog")
    return fj


def main():
    S, ids, A, nT = F.load(); C = F.context(S, ids, A, nT)
    D, _ = F.build(S, ids, A, nT); N = len(D["y"])
    a = lake_station(nT); fj = camera(nT)
    print("river station hours:", int(np.isfinite(a["T"]).sum()), "| camera hours: fog %d, clear %d" % (int((fj == 1).sum()), int((fj == 0).sum())))
    r = F.target_rows(C, a, fj, LAT, LON, ELEV, list(range(len(ids))), need_label=False)
    L = F.finish({k: [v] for k, v in r.items()}, C); nl = len(L["k"]); L["j"] = np.zeros(nl, int)
    skD = I.sky(D, A, ids, nT); skL = I.sky(L, {"LAKE": a}, ["LAKE"], nT)                         # the model sky over the lake: fetch_column.py --point LAKE:...
    print("lake hours with the model sky: %d of %d" % (int(np.isfinite(skL[:, 0]).sum()), nl))
    XD, XL = I.net_gbt(D, "B", skD, I.network(D)), I.net_gbt(L, "B", skL, I.network(L))             # net-gbt's default inputs (inputs.py)
    sets = {"own": (I.own(D, "B"), I.own(L, "B")), "net": (XD, XL),
            "phys": (np.concatenate([XD, D["phys"][:, :7]], 1), np.concatenate([XL, L["phys"][:, :7]], 1))}
    P = {}
    for name, (X, XL) in sets.items():
        P[name] = np.column_stack([F.gbt(X, D["y"][:, li]).predict_proba(XL)[:, 1] for li in range(len(F.LEADS))]); print("fitted", name, flush=True)
    clear_now = fj[L["k"]] == 0
    out = os.path.join(F.OUT, "lake_network_pred.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["utc", "local", "camera_now"] + ["%s_%dh" % (m, h) for m in P for h in F.LEADS] + ["fog_within_%dh" % h for h in F.LEADS])
        for i in range(nl):
            t = L["t"][i]; c = fj[L["k"][i]]
            w.writerow([t.strftime("%Y-%m-%dT%H:%M"), t.replace(tzinfo=timezone.utc).astimezone(PT).strftime("%Y-%m-%d %H:%M"), "" if c != c else int(c)]
                       + [round(float(P[m][i, li]), 4) for m in P for li in range(len(F.LEADS))] + ["" if y != y else int(y) for y in L["y"][i]])
    res = {}
    for li, h in enumerate(F.LEADS):
        m = clear_now & np.isfinite(L["y"][:, li]); y = L["y"][m, li]
        if m.sum() < 10:
            continue
        base = float(D["y"][:, li].mean())
        o = dict(hours=int(m.sum()), fog_followed=int(y.sum()), days=len({(t - timedelta(hours=8)).date() for t in L["t"][m]}),
                 brier={"airport base rate %.3f" % base: round(F.brier(np.full(len(y), base), y), 4), "camera's own rate (in sample)": round(F.brier(np.full(len(y), y.mean()), y), 4)})
        for name in P:
            o["brier"][name] = round(F.brier(P[name][m, li], y), 4)
            o.setdefault("mean_p_when_fog_followed", {})[name] = round(float(P[name][m, li][y == 1].mean()), 3) if y.sum() else None
            o.setdefault("mean_p_when_not", {})[name] = round(float(P[name][m, li][y == 0].mean()), 3)
        res["fog within %d h" % h] = o; print("fog within %d h:" % h, json.dumps(o))
    json.dump(dict(station=STATION, lat=LAT, lon=LON, nodes=ids, fitted_samples=int(N), lake_hours=int(nl), camera_check=res,
                   note="first look: the camera record is days long"), open(os.path.join(F.OUT, "lake_apply.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
