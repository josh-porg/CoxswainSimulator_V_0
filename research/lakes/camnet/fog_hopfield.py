"""Modern Hopfield networks for the fog nowcast, against the trees and the transformer, on the airport network.

    .venv/Scripts/python.exe research/lakes/camnet/fog_hopfield.py [--regimes B[,A][,S][,U]] [--epochs 6] [--quick]

Why (user, 2026-12-10): see what modern Hopfield networks give for nowcasting on the data and the street cameras.
The cameras' record is days long, so, as fog_network_ml.py, this runs on the airports (same samples, same split, same
inputs as net-gbt: the place's own readings, the network summaries, its 8 nearest neighbours) and the model
(hopfield.py) is then offered to the cameras by camera_nodes.py when their record is ready.

Models added to those of fog_network_ml.py (regime B: the place has a weather station only; A: its own visibility too):
  hop-raw      the network with nothing learned: stored patterns are the standardised readings, one update step,
               beta chosen on the tuning year (a soft nearest-analog forecast)
  mlp          the Hopfield model's encoder with a read-out and NO memory (what the memory adds is hop+mlp - mlp)
  hop          learned keys, forecast read only from the memory (the fitting period's hours)
  hop+mlp      memory plus the read-out
  hop-grow     hop, never refitted, with the memory extended at the start of each test month by everything observed
               before it (what a growing record would do for it)
  net-gbt+hop  the trees given the look-up as extra inputs (retrieved rates per head, how many memories it used),
               computed for the fitting hours with their own night hidden
  U/hop        (--regimes U) regime B fitted and stored without the place: fog at a place never seen (13 refits)
  S            (--regimes S) regime B with a record only weeks long, as the cameras' is: trees and hop fitted to a
               window of 4, 8, 16 weeks, 1, 2 seasons; and hop with keys from all years but only the window in memory
Scores: verify.py, as every other model. Day-block bootstrap of the differences to net-gbt at 2 h.
Each regime is its own run if wished (about 1.5 h of laptop time each): the results file is re-read and added to.
Writes data/local/camnet/fog_hopfield.json and fog_hopfield_pred_<regime>.npz.
"""
import argparse, json, os, sys, time
from datetime import datetime, timedelta

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import fog_network_ml as F                                   # noqa: E402
import inputs as I                                           # noqa: E402
import verify as V                                           # noqa: E402
from hopfield import HopfieldNowcast, raw_lookup             # noqa: E402
import resources as R  # noqa: E402

OUT = F.OUT; LEADS = F.LEADS
BETAS = (2.0, 4.0, 8.0, 16.0, 32.0)
SHORT = (("4 weeks", datetime(2023, 10, 1), datetime(2023, 10, 29)), ("8 weeks", datetime(2023, 10, 1), datetime(2023, 11, 26)), ("16 weeks", datetime(2023, 10, 1), datetime(2024, 1, 21)),
         ("1 season", datetime(2023, 9, 1), datetime(2024, 4, 1)), ("2 seasons", datetime(2022, 9, 1), datetime(2024, 4, 1)), ("all (6 seasons)", datetime(2018, 1, 1), datetime(2024, 7, 1)))


def climatology(D, tr):
    N = len(D["y"]); clim = np.zeros((N, len(LEADS))); key = D["j"] * 10000 + D["month"] * 100 + D["hour"]; u, inv = np.unique(key, return_inverse=True)
    for li in range(len(LEADS)):
        y = D["y"][:, li]; base = y[tr].mean(); s = np.bincount(inv[tr], weights=y[tr], minlength=len(u)); c = np.bincount(inv[tr], minlength=len(u))
        clim[:, li] = ((s + 5 * base) / (c + 5))[inv]
    return clim


def gbt3(X, Y, fit):
    ms = [F.gbt(X[fit], Y[fit, li]) for li in range(len(LEADS))]
    return np.column_stack([m.predict_proba(X)[:, 1] for m in ms]).astype(np.float32)


def month_starts(t, te):
    """Hour index of the first hour of each calendar month (UTC) in the test period."""
    a = F.T0 + timedelta(hours=int(t[te].min())); b = F.T0 + timedelta(hours=int(t[te].max())); out = []; y, m = a.year, a.month
    while datetime(y, m, 1) <= b:
        out.append(int((datetime(y, m, 1) - F.T0).total_seconds() // 3600)); y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def leave_out(a, D, X, Y, t, tr, tu, te, keep, ids, old, clim, write, cp):
    """Regime U: the Hopfield model fitted and its memory stored without the place, then asked about it."""
    N = len(Y); U = np.full((N, len(LEADS)), np.nan, np.float32)
    for j, sid in enumerate(ids):
        fit = tr & (D["j"] != j); q = keep & (D["j"] == j); tune = tu & (D["j"] != j); t0 = time.time()

        def one():
            m = HopfieldNowcast("hop", epochs=max(2, a.epochs - 3), log=lambda s: None)             # the full fit is best at epoch 3 of 6
            m.fit(X[fit], Y[fit], t[fit], X[tune], Y[tune]); return m.predict(X[q])
        U[q] = cp.get("U/" + sid, one)                                                              # each place is saved as it finishes
        print("  leave out %s: hop fitted (%.0f s)" % (sid, time.time() - t0), flush=True)
    PU = {"hop": U}; ok = np.isfinite(U[:, 0])
    if old is not None:
        for m in ("clim", "near-lr", "own-gbt", "net-gbt"):
            PU[m] = np.full((N, len(LEADS)), np.nan, np.float32); PU[m][keep] = old["U/" + m]
        ok &= np.isfinite(PU["clim"][:, 0])
    cu = PU.get("clim", clim); o = {}
    for li, L in enumerate(LEADS):
        o["fog within %d h" % L] = V.report({m: v[tu & ok, li] for m, v in PU.items() if m != "clim"}, Y[tu & ok, li], {m: v[te & ok, li] for m, v in PU.items()}, Y[te & ok, li],
                                            cu[te & ok, li], D["j"][te & ok], t[te & ok], (t[te & ok] - 8) // 24, li, L, Y[te & ok, 0] if L == 2 else None, n_boot=300 if L == 2 else 0)
    for m, v in o["fog within 2 h"].items():
        print("  U %-10s BSS %+.3f AUC %.3f AP %.3f ETS %s" % (m, v["brier_skill"], v["roc_auc"], v["avg_precision"], (v.get("alert") or {}).get("ets")), flush=True)
    write("regime U (place never seen)", o)
    if not a.quick:
        np.savez_compressed(os.path.join(OUT, "fog_hopfield_pred_U.npz"), y=Y[keep], node=D["j"][keep], hour=D["k"][keep], is_test=te[keep], hop=U[keep])


def short_record(a, D, X, Y, t, tr, tu, te, clim, write, cp):
    """Regime S: what if the record were weeks long, as the cameras' is? Regime B's inputs; fit only to a window of the
    fitting period, test on the usual test period. Per window: the trees fitted to it; the Hopfield model fitted to it
    (enough passes for ~1500 steps, epoch chosen on the tuning year, which a young network would not have: in its favour);
    and the Hopfield model with keys learned on all the fitting years but only the window in its memory (how much
    memory the look-up needs once "alike" is known)."""
    import math
    out = {}; full = None
    for name, d0, d1 in SHORT:
        w = tr & (D["t"] >= d0) & (D["t"] < d1); n = int(w.sum()); t0 = time.time()
        if cp.has("S/" + name):                                                                     # this window was finished by an earlier run
            out[name] = cp.load("S/" + name); write("regime S (short record)", out); print("  S %s: from an earlier run" % name, flush=True); continue
        if full is None:
            full = HopfieldNowcast("hop", epochs=3, log=lambda s: None).fit(X[tr], Y[tr], t[tr], X[tu], Y[tu]); print("  S: keys fitted on all years", flush=True)
        if Y[w, 1].sum() < 20:
            out[name] = dict(hours=n, fog_followed_2h=int(Y[w, 1].sum()), status="too few fog hours"); continue
        P = {"net-gbt": gbt3(np.concatenate([X[w], X[te]]), np.concatenate([Y[w], Y[te]]), np.r_[np.ones(n, bool), np.zeros(int(te.sum()), bool)])[n:]}
        m = HopfieldNowcast("hop", epochs=int(np.clip(math.ceil(1500 / max(n / 512, 1)), 3, 40)), log=lambda s: None).fit(X[w], Y[w], t[w], X[tu], Y[tu]); P["hop"] = m.predict(X[te])
        full.set_memory(X[w], Y[w], t[w]); P["hop, keys from all years"] = full.predict(X[te])
        out[name] = dict(hours=n, fog_followed_2h=int(Y[w, 1].sum()), memory=int(len(full.mem_index)),
                         **{k: {"%d h" % L: {q: r[q] for q in ("brier_skill", "roc_auc", "avg_precision", "reliability", "resolution")} for li, L in enumerate(LEADS)
                                for r in [V.threshold_free(p[:, li], Y[te, li], clim[te, li])]} for k, p in P.items()})
        print("  S %-10s %6d hours, %4d fog-followed: " % (name, n, Y[w, 1].sum()) + "; ".join("%s ROC %.3f AP %.3f BSS %+.3f" % (k, v["2 h"]["roc_auc"], v["2 h"]["avg_precision"], v["2 h"]["brier_skill"])
                                                                                  for k, v in out[name].items() if isinstance(v, dict)) + " (%.0f s)" % (time.time() - t0), flush=True)
        cp.save("S/" + name, out[name]); write("regime S (short record)", out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--regimes", default="B", help="B, A, S and/or U (S: B on a short record; U: B with each place left out, 13 refits)")
    ap.add_argument("--quick", action="store_true", help="every 6th hour, 2 epochs: mechanics only")
    a = ap.parse_args(); t00 = time.time(); R.start("fog_hopfield", need_gb=2.5)
    S, ids, A, nT = F.load(); print(len(ids), "nodes:", " ".join(ids), flush=True)
    D, G = F.build(S, ids, A, nT); N = len(D["y"]); Y = D["y"].astype(np.float32); t = D["k"].astype(np.int64)
    tr = D["t"] < F.TRAIN_END; tu = (D["t"] >= F.TRAIN_END) & (D["t"] < F.TUNE_END); te = D["t"] >= F.TUNE_END; keep = tu | te
    if a.quick:
        thin = np.arange(N) % 6 == 0; tr &= thin; tu &= thin; te &= thin; keep = tu | te; a.epochs = 2
    print("samples %d: fit %d, tune %d, test %d (%.0f s)" % (N, tr.sum(), tu.sum(), te.sum(), time.time() - t00), flush=True)
    net = I.network(D); del D["nb"]; clim = climatology(D, tr); sk = I.sky(D, A, ids, nT)                     # the full neighbour block is 0.5 GB and not needed here
    old = None; p_old = os.path.join(OUT, "fog_network_pred.npz")
    if os.path.exists(p_old):
        z = np.load(p_old, allow_pickle=True)
        if len(z["y"]) == keep.sum() and np.array_equal(z["y"], Y[keep]) and np.array_equal(z["hour"], D["k"][keep]) and "inputs" in z.files and str(z["inputs"]) == I.VERSION:
            old = z
        else:
            print("  fog_network_pred.npz is of other samples or inputs: the transformer is left out of the table")
    path = os.path.join(OUT, "fog_hopfield.json" if not a.quick else "fog_hopfield_quick.json")
    cp = R.Checkpoint("fog_hopfield", dict(samples=N, fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum()), last_hour=int(t.max()), epochs=a.epochs, quick=a.quick, near=F.NEAR, inputs=I.VERSION))

    def write(key, value):                                       # re-read first: another regime's run may have written since (STRUCTURAL_ISSUES S26)
        r = json.load(open(path)) if os.path.exists(path) else {}
        r.setdefault("results", {})[key] = value; r.setdefault("runs", {})[key] = dict(made=datetime.now().isoformat(timespec="minutes"), epochs=a.epochs, quick=a.quick)
        r["samples"] = dict(fit=int(tr.sum()), tune=int(tu.sum()), test=int(te.sum())); json.dump(r, open(path, "w"), indent=1)

    for regime in a.regimes.split(","):
        X = I.net_gbt(D, "A" if regime == "A" else "B", sk, net); P = {"clim": clim}                            # net-gbt's default inputs (inputs.py)
        if regime == "U":
            leave_out(a, D, X, Y, t, tr, tu, te, keep, ids, old, clim, write, cp); continue
        if regime == "S":
            short_record(a, D, X, Y, t, tr, tu, te, clim, write, cp); continue
        if old is not None and not a.quick:
            for m in ("own-gbt", "net-gbt", "net-attn"):
                if "%s/%s" % (regime, m) in old.files:
                    P[m] = np.zeros((N, len(LEADS)), np.float32); P[m][keep] = old["%s/%s" % (regime, m)]
        if "net-gbt" not in P:
            P["net-gbt"] = cp.get(regime + "/net-gbt", lambda: gbt3(X, Y, tr))
        fits = {}; itr = np.where(tr)[0]

        def fitted(mode):                                            # every finished model's forecasts are saved; a model is refitted only if a later piece needs it
            if mode not in fits:
                t0 = time.time(); fits[mode] = HopfieldNowcast(mode, epochs=a.epochs).fit(X[tr], Y[tr], t[tr], X[tu], Y[tu]); print("  %s %s fitted (%.0f s)" % (regime, mode, time.time() - t0), flush=True)
            return fits[mode]

        def full(v):
            z = np.zeros((N, len(LEADS)), np.float32); z[keep] = v; return z
        for mode in ("mlp", "hop", "hop+mlp"):
            P[mode] = full(cp.get("%s/%s" % (regime, mode), lambda: fitted(mode).predict(X[keep])))
        # nothing learned: raw patterns, beta on the tuning year
        def raw():
            hop = fitted("hop"); mi = hop.mem_index; t0 = time.time()
            Rw = raw_lookup(X[keep], X[itr][mi], Y[itr][mi], hop.lw.numpy(), hop.mu, hop.sd, BETAS); tuk = tu[keep]
            bb = min(BETAS, key=lambda b: float(np.mean((Rw[b][tuk] - Y[keep][tuk]) ** 2))); print("  %s hop-raw: beta %.0f (%.0f s)" % (regime, bb, time.time() - t0), flush=True)
            return Rw[bb]
        P["hop-raw"] = full(cp.get(regime + "/hop-raw", raw))

        def grow():                                                  # memory that grows, no refit
            hop = fitted("hop"); g = P["hop"].copy(); starts = month_starts(t, te)
            for i, h0 in enumerate(starts):
                h1 = starts[i + 1] if i + 1 < len(starts) else int(t.max()) + 1; q = te & (t >= h0) & (t < h1)
                if not q.any():
                    continue
                past = (t < h0 - max(LEADS)) & (tr | tu | te)
                hop.set_memory(X[past], Y[past], t[past]); g[q] = hop.predict(X[q])
            hop.set_memory(X[tr], Y[tr], t[tr]); return g[keep]
        P["hop-grow"] = full(cp.get(regime + "/hop-grow", grow))

        def with_trees():                                            # trees + the look-up
            hop = fitted("hop"); t0 = time.time(); extra = np.zeros((N, len(LEADS) + hop.heads * (len(LEADS) + 1)), np.float32)
            p_, f_ = hop.predict(X[tr], t=t[tr], features=True); extra[tr] = np.column_stack([p_, f_])
            p_, f_ = hop.predict(X[keep], features=True); extra[keep] = np.column_stack([p_, f_])
            g = gbt3(np.concatenate([X, extra], 1), Y, tr); print("  %s net-gbt+hop fitted (%.0f s)" % (regime, time.time() - t0), flush=True); return g[keep]
        P["net-gbt+hop"] = full(cp.get(regime + "/net-gbt+hop", with_trees))
        # scores
        days = (t[te] - 8) // 24; out = {}
        for li, L in enumerate(LEADS):
            out["fog within %d h" % L] = V.report({m: v[tu, li] for m, v in P.items() if m != "clim"}, Y[tu, li], {m: v[te, li] for m, v in P.items()}, Y[te, li], clim[te, li],
                                                  D["j"][te], t[te], days, li, L, Y[te, 0] if L == 2 else None, n_boot=300 if L == 2 else 0)
        y2 = Y[te, 1]; diff = {}
        for m in P:
            if m in ("clim", "net-gbt"):
                continue
            pm, pg = P[m][te, 1], P["net-gbt"][te, 1]
            diff[m] = dict(avg_precision=V.boot(lambda i: average_precision_score(y2[i], pm[i]) - average_precision_score(y2[i], pg[i]), days, 300),
                           roc_auc=V.boot(lambda i: roc_auc_score(y2[i], pm[i]) - roc_auc_score(y2[i], pg[i]), days, 300),
                           brier=V.boot(lambda i: float(np.mean((pm[i] - y2[i]) ** 2) - np.mean((pg[i] - y2[i]) ** 2)), days, 300))
        out["minus_net-gbt_2h_ci95"] = diff
        # what one forecast rests on: the test hour the memory was surest of
        k = np.where(te)[0][int(np.argmax(P["hop"][te, 1]))]
        out["example"] = cp.get(regime + "/example", lambda: dict(place=ids[int(D["j"][k])], utc=str(D["t"][k]), forecast_2h=round(float(P["hop"][k, 1]), 3), fog_followed=bool(Y[k, 1]),
                                leans_on=[dict(place=ids[int(D["j"][itr[i]])], utc=str(D["t"][itr[i]]), fog_followed_2h=bool(Y[itr[i], 1]), weight=round(w, 3)) for i, w in fitted("hop").neighbours(X[k], 6)]))
        r = out["fog within 2 h"]; print("regime %s, fog within 2 h (base rate %.3f)" % (regime, r["clim"]["base_rate"]))
        print("  %-12s %6s %6s %7s %7s | %5s %5s %6s | %7s %8s" % ("model", "BSS", "AUC", "AP", "APlift", "POD", "prec", "ETS", "warned", "ep.prec"))
        for m, o in r.items():
            al = o.get("alert"); e = o.get("events")
            print("  %-12s %+6.3f %6.3f %7.3f %7.1f | " % (m, o["brier_skill"], o["roc_auc"], o["avg_precision"], o["avg_precision_lift"])
                  + ("%5.2f %5.2f %6.3f | %7.2f %8.2f" % (al["pod"], al["precision"], al["ets"], e["share_warned"], e["episode_precision"]) if al and e else ""), flush=True)
        write("regime " + regime, out)
        if not a.quick:
            np.savez_compressed(os.path.join(OUT, "fog_hopfield_pred_%s.npz" % regime), models=json.dumps(list(P)), y=Y[keep], node=D["j"][keep], hour=D["k"][keep], is_test=te[keep], ids=np.array(ids),
                                **{m: p[keep].astype(np.float32) for m, p in P.items()})
    print("done in %.0f min" % ((time.time() - t00) / 60))


if __name__ == "__main__":
    main()
