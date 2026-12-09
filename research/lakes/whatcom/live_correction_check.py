"""Backtest of the live page's lake-wide live correction, as the page computes it, with and without each station.

    .venv/Scripts/python.exe research/lakes/whatcom/live_correction_check.py [lake]      (whatcom by default)

The page (index.html nowcast()) takes each live station's last hour against what the calibrated model expected there,
r = obs / (siting x factor16(dir) x forecast), clamped to [0.3, 3], and averages log r with the published weights
into ONE ratio for the whole lake, faded with tau_h over the hours ahead. calibrate.py sets each weight from how well a
station's ratio predicts ITS OWN next hour, which rewards a stuck anemometer (always near 0, so always predicts itself).
Here the combined ratio is scored on the OTHER stations' wind 1, 2 and 3 h later (leave-one-out: the target station's
own ratio is left out of the combination), using the published calibration (site repo) and history/ since START.
Variants: the published weights; each station dropped; equal weights. Prints RMS (m/s) by target and lead.
"""
import csv, json, math, os, sys
from datetime import datetime, timedelta

import numpy as np

LAKE = sys.argv[1] if len(sys.argv) > 1 else "whatcom"
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "local"))
HIST = os.path.join(ROOT, LAKE, "history")
CAL = json.load(open(os.path.join(ROOT, "raceday", "site", LAKE, "calibration.json")))
START = "2026-10-15T00:00"
MPH = 0.44704


def interp16(a, d):
    x = (d % 360) / 22.5; i = int(math.floor(x)) % 16; w = x - math.floor(x)
    return a[i] * (1 - w) + a[(i + 1) % 16] * w


def hourly(call):
    acc = {}
    for r in csv.DictReader(open(os.path.join(HIST, "%s.csv" % call))):
        try:
            acc.setdefault(datetime.strptime(r["t"], "%Y%m%d%H%M%S").strftime("%Y-%m-%dT%H:00"), []).append(float(r["mph"]) * MPH)
        except (ValueError, TypeError):
            pass
    return {k: float(np.mean(v)) for k, v in acc.items() if len(v) >= 2 and k >= START}


def forecast(call):
    F = {}
    for r in csv.DictReader(open(os.path.join(HIST, "forecast_%s.csv" % call))):
        try:
            F[r["t"]] = (float(r["speed_ms"]), float(r["dir"]))
        except (ValueError, TypeError):
            pass
    return F


def main():
    W = CAL.get("weights") or CAL.get("nowcast_weights") or {}
    calls = [c for c in W if c in CAL["stations"] and os.path.exists(os.path.join(HIST, "%s.csv" % c))]
    O = {c: hourly(c) for c in calls}; F = {c: forecast(c) for c in calls}
    expct = lambda c, k: CAL["stations"][c]["siting"] * interp16(CAL["stations"][c]["factor16"], F[c][k][1]) * F[c][k][0]   # noqa: E731
    variants = {"published weights": dict(W)}
    for c in calls:
        variants["without %s" % c] = {k: (0 if k == c else v) for k, v in W.items()}
    variants["equal weights"] = {k: 1.0 for k in W}
    print("published weights:", W, "| tau %.1f h, min forecast %.1f m/s" % (CAL["tau_h"], CAL["min_forecast_ms"]))
    for c in calls:
        v = list(O[c].values()); print("  %s since %s: mean %.2f m/s, hours %d" % (c, START[:10], np.mean(v), len(v)))
    out = {}
    for tgt in calls:
        for L in (1, 2, 3):
            rows = {n: [] for n in variants}; none = []
            for k in sorted(O[tgt]):
                k0 = (datetime.fromisoformat(k) - timedelta(hours=L)).strftime("%Y-%m-%dT%H:00")
                if k not in F[tgt] or F[tgt][k][0] < CAL["min_forecast_ms"]:
                    continue
                e2 = expct(tgt, k)
                rs = {}
                for c in calls:
                    if c == tgt or k0 not in O[c] or k0 not in F[c] or F[c][k0][0] < CAL["min_forecast_ms"]:
                        continue
                    rs[c] = min(3, max(0.3, O[c][k0] / max(expct(c, k0), 0.2)))
                none.append(O[tgt][k] - e2)
                for n, w in variants.items():
                    lw = sum(w[c] for c in rs); R = math.exp(sum(w[c] * math.log(rs[c]) for c in rs) / lw) if lw >= 0.2 else 1.0
                    rows[n].append(O[tgt][k] - e2 * (1 + (R - 1) * math.exp(-L / CAL["tau_h"])))
            if not none:
                continue
            res = {"no live correction": round(float(np.sqrt(np.mean(np.square(none)))), 3)}
            res.update({n: round(float(np.sqrt(np.mean(np.square(v)))), 3) for n, v in rows.items()})
            out["%s +%dh" % (tgt, L)] = dict(hours=len(none), **res)
            print("%s +%dh n=%d: %s" % (tgt, L, len(none), "  ".join("%s %.3f" % (n, x) for n, x in res.items())))
    json.dump(out, open(os.path.join(HIST, "live_correction_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
