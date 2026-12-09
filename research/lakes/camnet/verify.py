"""Verification of rare-event (fog) forecasts: scores that mean something next to the base rate.

    .venv/Scripts/python.exe research/lakes/camnet/verify.py            (re-scores data/local/camnet/fog_network_pred.npz)

Why (user, 2026-12-09): "64% of onsets caught" says nothing without the base rate. Fog follows about 3% of hours, so a
forecast is judged against that, against chance, and by what an alert is worth. For every model:
  threshold-free   base rate; Brier skill against the node-month-hour climatology; ROC area (0.5 = chance);
                   average precision and its lift (AP / base rate: 1 = chance); Brier reliability and resolution
                   (Murphy's decomposition, 10 equal-count bins: how honest the probabilities are, how much they vary)
  at an alert      threshold chosen on the tuning year (highest equitable threat score), then on the test period:
                   hits, false alarms, misses, correct negatives; POD (share of fog hours caught); precision (share of
                   alerts followed by fog) and its lift over the base rate; POFD (false-alarm rate on the no-fog hours);
                   frequency bias (alerts / events); ETS (threat score with the hits expected by chance removed;
                   0 = chance, 1 = perfect); Peirce skill (POD - POFD); Heidke; SEDI (Ferro & Stephenson 2011: built
                   for rare events, does not fall to zero as the base rate shrinks)
  by event         hours are not independent, so also by fog onset and by alert episode (a run of consecutive alert
                   hours at one place): share of onsets warned within the forecast's lead, their median lead (hours
                   before the onset the alert was already up, capped at the lead), share of episodes followed by fog within the lead, episodes per 100
                   place-nights, and the same for an alert that never looks (chance at the same alert rate)
Intervals: 95% from resampling whole days (500 draws).
"""
import json, math, os, sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "local", "camnet"))


def contingency(alert, y):
    a = int((alert & (y == 1)).sum()); b = int((alert & (y == 0)).sum()); c = int((~alert & (y == 1)).sum()); d = int((~alert & (y == 0)).sum())
    return a, b, c, d


def scores(a, b, c, d):
    n = a + b + c + d; base = (a + c) / max(n, 1)
    H = a / max(a + c, 1); F = b / max(b + d, 1); prec = a / max(a + b, 1)
    ar = (a + b) * (a + c) / max(n, 1); ets = (a - ar) / max(a + b + c - ar, 1e-9)
    exp_ok = ((a + b) * (a + c) + (c + d) * (b + d)) / max(n * n, 1); hss = ((a + d) / max(n, 1) - exp_ok) / max(1 - exp_ok, 1e-9)
    sedi = None
    if 0 < H < 1 and 0 < F < 1:
        num = math.log(F) - math.log(H) - math.log(1 - F) + math.log(1 - H); den = math.log(F) + math.log(H) + math.log(1 - F) + math.log(1 - H)
        sedi = num / den
    r = lambda x: None if x is None else round(float(x), 3)         # noqa: E731
    return dict(hits=a, false_alarms=b, misses=c, correct_negatives=d, base_rate=round(base, 4), pod=r(H), precision=r(prec), precision_lift=r(prec / base if base else None),
                pofd=round(F, 4), bias=r((a + b) / max(a + c, 1)), csi=r(a / max(a + b + c, 1)), ets=r(ets), peirce=r(H - F), heidke=r(hss), sedi=r(sedi))


def best_threshold(p, y, metric="ets"):
    best = (-1, 0.5)
    for q in np.unique(np.quantile(p, np.linspace(0.5, 0.999, 120))):
        s = scores(*contingency(p >= q, y))[metric]
        if s is not None and s > best[0]:
            best = (s, float(q))
    return best[1]


def brier_parts(p, y, bins=10):
    """Murphy (1973): Brier = reliability - resolution + uncertainty."""
    o = y.mean(); edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1))); k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rel = res = 0.0; table = []
    for b in range(len(edges) - 1):
        m = k == b
        if m.any():
            pb, ob, w = p[m].mean(), y[m].mean(), m.mean(); rel += w * (pb - ob) ** 2; res += w * (ob - o) ** 2
            table.append([round(float(pb), 4), round(float(ob), 4), int(m.sum())])
    return dict(reliability=round(float(rel), 5), resolution=round(float(res), 5), uncertainty=round(float(o * (1 - o)), 5), table_forecast_observed_n=table)


def threshold_free(p, y, clim=None):
    base = float(y.mean()); ap = float(average_precision_score(y, p)); b = float(np.mean((p - y) ** 2))
    ref = float(np.mean((clim - y) ** 2)) if clim is not None else base * (1 - base)
    return dict(base_rate=round(base, 4), brier=round(b, 5), brier_skill=round(1 - b / ref, 3), roc_auc=round(float(roc_auc_score(y, p)), 3),
                avg_precision=round(ap, 3), avg_precision_lift=round(ap / base, 1), **brier_parts(p, y))


def by_event(alert, y1, node, hour, lead):
    """Onsets and alert episodes. alert, y1 (fog in the next hour), node, hour (integer hours) for samples = hours not in fog."""
    order = np.lexsort((hour, node)); a, y, nd, hr = alert[order], y1[order], node[order], hour[order]
    newrun = np.r_[True, (nd[1:] != nd[:-1]) | (hr[1:] != hr[:-1] + 1)]                 # a break in consecutive hours at a place
    idx = np.arange(len(a)); onsets = np.where(y == 1)[0]                               # sample just before fog begins
    warned = 0; leads = []
    for i in onsets:
        L = 0
        for h in range(lead):                                                             # this hour and up to lead-1 hours before, consecutive
            k = i - h
            if k < 0 or nd[k] != nd[i] or hr[k] != hr[i] - h:
                break
            if a[k]:
                L = h + 1
        if L:
            warned += 1; leads.append(L)
    # alert episodes: runs of consecutive alert hours
    start = a & (newrun | ~np.r_[False, a[:-1]]); ep = np.cumsum(start) * a                # episode id per alert sample, 0 elsewhere
    n_ep = int(start.sum()); good = 0
    if n_ep:
        # an episode is good if fog begins within `lead` hours of any of its hours
        fut = np.zeros(len(a), bool)
        for h in range(lead):
            sh = np.r_[y[h:], np.zeros(h)] == 1; same = np.r_[(nd[h:] == nd[:len(a) - h]) & (hr[h:] == hr[:len(a) - h] + h), np.zeros(h, bool)] if h else np.ones(len(a), bool)
            fut |= sh & same
        good = len(np.unique(ep[a & fut]))
    nights = len({(int(n), int(h - 8 - 12) // 24) for n, h in zip(nd, hr)})                 # place-nights (local noon to noon)
    return dict(onsets=int(len(onsets)), onsets_warned=int(warned), share_warned=round(warned / max(len(onsets), 1), 3),
                median_lead_h=float(np.median(leads)) if leads else None, alert_episodes=n_ep, episodes_followed_by_fog=int(good),
                episode_precision=round(good / max(n_ep, 1), 3), episodes_per_100_place_nights=round(100 * n_ep / max(nights, 1), 1),
                onsets_per_100_place_nights=round(100 * len(onsets) / max(nights, 1), 1), alert_hours_share=round(float(a.mean()), 4))


def boot(fn, days, n=500, seed=0):
    """95% interval of fn(index array) over resampled days."""
    rng = np.random.default_rng(seed); ud, inv = np.unique(days, return_inverse=True); groups = [np.where(inv == i)[0] for i in range(len(ud))]
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(ud), len(ud))])
        try:
            vals.append(fn(idx))
        except ValueError:
            pass
    vals = [v for v in vals if v is not None]
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)] if vals else None


def report(P_tune, y_tune, P_test, y_test, clim_test, node, hour, days, lead_index=1, lead_hours=2, y1_test=None, n_boot=300):
    """Full table for one lead. P_*: {model: probabilities}. y1_test: fog in the next hour (for the event view)."""
    out = {}
    for name, p in P_test.items():
        o = threshold_free(p, y_test, clim_test)
        o["roc_auc_ci"] = boot(lambda i: roc_auc_score(y_test[i], p[i]), days, n_boot); o["avg_precision_ci"] = boot(lambda i: average_precision_score(y_test[i], p[i]), days, n_boot)
        if name in P_tune:
            thr = best_threshold(P_tune[name], y_tune); al = p >= thr
            o["alert"] = dict(threshold=round(thr, 3), chosen="highest ETS in the tuning year", **scores(*contingency(al, y_test)))
            o["alert"]["ets_ci"] = boot(lambda i: scores(*contingency(al[i], y_test[i]))["ets"], days, n_boot)
            if y1_test is not None:
                o["events"] = by_event(al, y1_test, node, hour, lead_hours)
                rng = np.random.default_rng(1); rnd = rng.random(len(al)) < al.mean()
                o["events_chance_same_alert_rate"] = by_event(rnd, y1_test, node, hour, lead_hours)
        out[name] = o
    return out


def main():
    z = np.load(os.path.join(OUT, "fog_network_pred.npz"), allow_pickle=True)
    models = json.loads(str(z["models"])); res = {}
    te = z["is_test"]; y = z["y"]; node = z["node"]; hour = z["hour"]; days = (hour[te] - 8) // 24
    names = {"A": "A (own visibility sensor)", "B": "B (weather station only)", "U": "U (weather station only, place never seen)"}
    for regime in [r for r in ("A", "B", "U") if r in models]:
        P = {m: z["%s/%s" % (regime, m)] for m in models[regime]}; ok = np.isfinite(P["clim"][:, 0]) if regime == "U" else np.ones(len(te), bool)
        for li, L in enumerate((1, 2, 3)):
            r = report({m: v[~te & ok, li] for m, v in P.items() if m != "clim"}, y[~te & ok, li], {m: v[te & ok, li] for m, v in P.items()}, y[te & ok, li],
                       P["clim"][te & ok, li], node[te & ok], hour[te & ok], (hour[te & ok] - 8) // 24, li, L, y[te & ok, 0] if L == 2 else None, n_boot=300 if L == 2 else 0)
            res["regime %s, fog within %d h" % (names[regime], L)] = r
        r = res["regime %s, fog within 2 h" % names[regime]]
        print("regime %s, fog within 2 h (base rate %.3f)" % (names[regime], r["clim"]["base_rate"]))
        print("  %-10s %6s %6s %7s %7s | %5s %5s %6s %6s %6s %6s | %7s %8s %6s" % ("model", "BSS", "AUC", "AP", "APlift", "POD", "prec", "lift", "ETS", "Peirce", "SEDI", "warned", "ep.prec", "lead"))
        for m, o in r.items():
            a = o.get("alert"); e = o.get("events")
            print("  %-10s %+6.3f %6.3f %7.3f %7.1f | " % (m, o["brier_skill"], o["roc_auc"], o["avg_precision"], o["avg_precision_lift"])
                  + ("%5.2f %5.2f %6.1f %6.3f %6.3f %6s | %7.2f %8.2f %6s" % (a["pod"], a["precision"], a["precision_lift"], a["ets"], a["peirce"], a["sedi"], e["share_warned"], e["episode_precision"], e["median_lead_h"]) if a and e else ""))
    json.dump(res, open(os.path.join(OUT, "fog_network_verify.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
