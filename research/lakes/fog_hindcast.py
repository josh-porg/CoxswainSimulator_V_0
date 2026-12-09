"""Replay the page's lake fog model for given mornings, beside what the buoy and the airports saw.

    .venv/Scripts/python.exe research/lakes/fog_hindcast.py data/local/sammamish/lake.json 2026-12-02 [more dates]

The forecast is Open-Meteo's historical-forecast archive (gfs_seamless, the first hours of each run), so it is
the forecast close to the hour, not the one a crew read the evening before. The water is as known the evening before.
"""
import json, math, sys
from datetime import date, datetime

import numpy as np

import lake_fog as LF                                   # reads lake.json from sys.argv[1]
LD = LF.LD


def page_p(x, M):
    z = M["intercept"] + sum(c * (v - mu) / sd for c, v, mu, sd in zip(M["coef"], x, M["mean"], M["sd"]))
    return 1 / (1 + math.exp(-z))


def main(days):
    M = LF.CFG["lake_fog_model"]; A = M.get("stage_A") or json.load(open(LF.os.path.join(LF.D, "lake_fog_model.json")))["test"]["stage_A"]
    R = [r for r in LD.table(LF.CFG_PATH) if r["t"].date() in days and 3 <= r["t"].hour <= 11]
    for r in R:
        sr = LF.sunrise(r["t"]); x = LF.model_x(M, r, sr); f = r["f"]; b = r["b"] or {}
        det = float("nan")
        if r["b"]:
            sat = A["saturation_rh"].get(str(r["t"].year), 98.0)
            y = [max(sat - b["rh"], 0.0), b["wind"], r["tw"] - b["tair"]]
            det = 1 / (1 + math.exp(-(A["intercept"] + sum(c * (v - mu) / sd for c, v, mu, sd in zip(A["coef"], y, A["mean"], A["sd"])))))
        ap = " ".join("%s v%.1f%s" % (k, v["vis"], " FG" if v["fog"] else "") for k, v in r["a"].items())
        el, ghi = LD.sun(r["t"])
        print("%s page %3.0f%% | detector %3.0f%% | buoy RH %4.1f T %4.1f wind %3.1f solar %4.0f/%4.0f | fc T %4.1f Td %4.1f RH %3.0f vis %5.0f low %3s wind %3.1f | Tw %4.1f mix %5.2f inv925 %4.1f | %s"
              % (r["t"].strftime("%m-%d %H:00"), 100 * page_p(x, M), 100 * det, b.get("rh", np.nan), b.get("tair", np.nan), b.get("wind", np.nan), b.get("solar", np.nan), ghi,
                 f["temperature_2m"], f["dew_point_2m"], f["relative_humidity_2m"], f["visibility"], f["cloud_cover_low"], (f["wind_speed_10m"] or 0) / 3.6, r["tw"], x[1], x[M["features"].index("inv925")], ap))


if __name__ == "__main__":
    main({date.fromisoformat(d) for d in sys.argv[2:]})
