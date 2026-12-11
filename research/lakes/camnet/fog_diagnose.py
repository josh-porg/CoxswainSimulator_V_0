"""What limits the airport fog forecast: the model, the record, the inputs, the label or the question?

    .venv/Scripts/python.exe research/lakes/camnet/fog_diagnose.py

Why (user, 2026-12-10): before showing the work to anyone, say why the scores are what they are and what would raise
them. No model is fitted here: the saved test forecasts of net-gbt (regime B, fog within 2 h; fog_network_pred.npz) are
cut by what the network could see at the time, and the fog record itself is asked how far fog reaches.
  1 network state   was fog already reported anywhere, and how near: share of onsets, and the forecast's score in each
  2 saturation      of hours already saturated at the place, how many fog: what the surface readings cannot separate
  3 episode length  one-hour fog against long episodes: hit rate at the alert threshold
  4 reach of fog    P(fog at B | fog at A) by distance between airports: the spacing a network needs
  5 by place        precision-recall area per airport against its base rate
Writes data/local/camnet/fog_diagnose.json.
"""
import json, os, sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import fog_network_ml as F  # noqa: E402

OUT = F.OUT


def score(p, y, thr):
    n, e = int(len(y)), int(y.sum())
    if e < 10 or e == n:
        return dict(hours=n, fog_followed=e)
    a = p >= thr; hit = int((a & (y == 1)).sum())
    return dict(hours=n, fog_followed=e, base_rate=round(e / n, 4), roc_auc=round(float(roc_auc_score(y, p)), 3), avg_precision=round(float(average_precision_score(y, p)), 3),
                lift=round(float(average_precision_score(y, p)) / (e / n), 1), pod=round(hit / e, 3), precision=round(hit / max(int(a.sum()), 1), 3))


def main():
    S, ids, A, nT = F.load(); D, G = F.build(S, ids, A, nT); del D["nb"]
    tu = (D["t"] >= F.TRAIN_END) & (D["t"] < F.TUNE_END); te = D["t"] >= F.TUNE_END; keep = tu | te
    z = np.load(os.path.join(OUT, "fog_network_pred.npz"), allow_pickle=True)
    assert len(z["y"]) == keep.sum() and np.array_equal(z["hour"], D["k"][keep]), "saved forecasts are of other samples"
    thr = json.load(open(os.path.join(OUT, "fog_network_verify.json")))["regime B (weather station only), fog within 2 h"]["net-gbt"]["alert"]["threshold"]
    P = np.full(len(D["y"]), np.nan); P[keep] = z["B/net-gbt"][:, 1]
    p, y = P[te], D["y"][te, 1]; j, k = D["j"][te], D["k"][te]; dfog = 10 ** D["summ"][te, 2] - 1; dpd = D["own_wx"][te, 0]; wind = D["own_wx"][te, 4]; hour = D["hour"][te]
    out = dict(threshold=thr, all=score(p, y, thr)); print("all test hours", out["all"])

    # 1 what the network could see
    cuts = {"no fog reported anywhere": dfog > 900, "nearest fog over 30 km": (dfog <= 900) & (dfog > 30), "nearest fog 15-30 km": (dfog <= 30) & (dfog > 15), "nearest fog within 15 km": dfog <= 15}
    out["network state"] = {n: dict(share_of_onset_hours=round(float(y[m].sum() / y.sum()), 3), **score(p[m], y[m], thr)) for n, m in cuts.items()}
    for n, v in out["network state"].items():
        print("  %-28s" % n, v)

    # 2 saturation at the place (dew-point depression in deg F; calm = under 4 kt)
    night = (hour >= 19) | (hour <= 8)
    cuts = {"dew-point depression 0-1 F": dpd <= 1, "0-1 F, night, under 4 kt": (dpd <= 1) & night & (wind < 4), "1-3 F": (dpd > 1) & (dpd <= 3), "3-6 F": (dpd > 3) & (dpd <= 6), "over 6 F": dpd > 6}
    out["saturation"] = {n: dict(share_of_onset_hours=round(float(y[m].sum() / y.sum()), 3), **score(p[m], y[m], thr)) for n, m in cuts.items()}
    for n, v in out["saturation"].items():
        print("  %-28s" % n, v)

    # 3 length of the episode that follows (hours of unbroken fog from its first hour)
    dur = np.zeros(len(y), int)
    for i in np.where(y == 1)[0]:
        f = A[ids[j[i]]]["fog"]; s = k[i] + 1 if f[k[i] + 1] == 1 else k[i] + 2; e = s
        while e < nT and f[e] == 1:
            e += 1
        dur[i] = e - s
    out["episode length"] = {}
    for n, m in (("1 hour", dur == 1), ("2-3 hours", (dur >= 2) & (dur <= 3)), ("4 hours or more", dur >= 4)):
        out["episode length"][n] = dict(onset_hours=int(m.sum()), share=round(float(m.sum() / y.sum()), 3), pod=round(float((p[m] >= thr).mean()), 3), median_forecast=round(float(np.median(p[m])), 3))
        print("  episode %-16s" % n, out["episode length"][n])

    # 4 how far fog reaches: all season hours 2018 on, both airports reporting
    fog = np.stack([A[i]["fog"] for i in ids]); C = F.context(S, ids, A, nT); season = C["season"]; dist = np.array(G["dist"]); rows = []
    for a in range(len(ids)):
        for b in range(len(ids)):
            if a == b:
                continue
            ok = season & np.isfinite(fog[a]) & np.isfinite(fog[b]); fa = fog[a][ok] == 1; fb = fog[b][ok] == 1
            if fa.sum() >= 50:
                rows.append((dist[a, b], fb[fa].mean(), fb.mean(), abs(C["el"][a] - C["el"][b])))
    rows = np.array(rows); out["reach of fog"] = {}
    for lo, hi in ((0, 15), (15, 30), (30, 50), (50, 80), (80, 200)):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if m.sum():
            out["reach of fog"]["%d-%d km" % (lo, hi)] = dict(pairs=int(m.sum()), p_fog_given_fog=round(float(rows[m, 1].mean()), 3), base_rate=round(float(rows[m, 2].mean()), 3))
            print("  pairs %3d-%3d km: %2d ordered pairs, P(fog at B | fog at A) %.2f, base rate %.3f" % (lo, hi, m.sum(), rows[m, 1].mean(), rows[m, 2].mean()))
    near = dist + np.eye(len(ids)) * 1e6; out["nearest neighbour km"] = dict(median=round(float(np.median(near.min(1))), 1), min=round(float(near.min()), 1), max=round(float(near.min(1).max()), 1))
    print("  nearest other airport: median %.0f km (%.0f-%.0f)" % (np.median(near.min(1)), near.min(), near.min(1).max()))

    # 5 by place
    out["by place"] = {ids[q]: score(p[j == q], y[j == q], thr) for q in range(len(ids))}
    for sid, v in out["by place"].items():
        print("  %-4s" % sid, v)
    json.dump(out, open(os.path.join(OUT, "fog_diagnose.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
