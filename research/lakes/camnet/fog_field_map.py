"""A picture of the interpolated fog field: the chance of fog at every point between the airports, on one night.

    .venv/Scripts/python.exe research/lakes/camnet/fog_field_map.py [--night 2026-11-20] [--check] [--replot]

Why (user, 2026-12-09): show what the interpolated fog field looks like.
The field: field_interp.py's 'fog at a place with no sensor' model (boosted trees on what the network says about a
point: fog reported around it and its change, the nearest fog, the cloud deck's height above the point's own ground,
wind, the night-cooling index, and T - Td there from the physical temperature and dew-point fields), fitted on the
13 Puget Sound airports' hours to 2024-06, each airport estimated from the other twelve. Here it is asked at every
point of a 2 km grid (terrain.py gives each point's height, valley depth and water), using all thirteen airports.
The point's own terrain numbers are NOT given to the trees for the map (STATIC = False): with thirteen training places
they would only memorise the airports; terrain enters through the physics (the level cloud deck against the ground,
the lapse and pooling terms of the T and Td fields). --check compares the two by leaving each airport out.
Not a validated map: the model was scored only at airports (field_interp.json), all on similar flat ground; hills and
valleys between them are the physics' extrapolation. Dots are what the airports themselves reported that hour.
The night: --night (the local date of the evening), or the recent night with the most airport fog.
Writes data/local/camnet/fog_field_<night>.png (and .npz, which --replot draws again without recomputing).
"""
import argparse, math, os, sys
from datetime import datetime, timedelta

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import field_interp as FI                                    # noqa: E402
import fog_network_ml as F                                   # noqa: E402
import terrain as TR                                         # noqa: E402

OUT = F.OUT
BOX = (46.95, 48.10, -122.95, -121.75)                       # south, north, west, east
STEP_KM = 2.0
DYN = list(range(13)) + [19, 20]                             # fog_feats' columns without the place's own terrain numbers (13..18)
PLACES = {"Lake Sammamish": (47.60, -122.045, "left"), "Seattle": (47.61, -122.37, "right")}      # label anchor, which side the text hangs


def pick_night(R, since):
    """The local evening date (and the three hours shown) of the night with the most airport fog."""
    C = R["C"]; fog = R["fog"]; best = None
    k0 = int((since - F.T0).total_seconds() // 3600)
    for k in range(k0, fog.shape[1] - 20, 24):
        d = C["t_utc"][k] - timedelta(hours=8); start = k + (18 - d.hour) % 24; K = np.arange(start, start + 16)       # 18:00 to 10:00 local
        if K[-1] >= fog.shape[1] or np.isfinite(fog[:, K]).sum(0).min() < 10:
            continue
        n = np.nansum(fog[:, K], 0)
        if n[0] > 1 or n[1] > 2:                                  # a night that starts clear, so the picture shows the fog forming
            continue
        score = n.sum() + 3 * (np.nanmax(fog[:, K], 1) > 0).sum()
        if best is None or score > best[0]:
            best = (score, start, K, n)
    return best


def fit_all(R, hours=12000):
    """The T and Td fields and the fog trees, fitted on the training hours with every airport as a practice target."""
    n = len(R["ids"]); src = np.arange(n); Ktr = np.where(R["train"])[0]; Ktr = np.sort(np.random.default_rng(0).choice(Ktr[Ktr > 3], hours, replace=False))
    fit = {var: FI.fit_field(R, var, src, Ktr, learned=False) for var in ("T", "Td")}
    X = np.concatenate([FI.fog_feats(R, j, src[src != j], Ktr, fit)[0] for j in src]); y = np.concatenate([R["fog"][j, Ktr] for j in src]); m = np.isfinite(y)
    return fit, X[m], y[m]


def check(R):
    """Leave each airport out: fog now, with and without the place's own terrain numbers among the features."""
    n = len(R["ids"]); Ktr = np.where(R["train"])[0]; Ktr = np.sort(np.random.default_rng(0).choice(Ktr[Ktr > 3], 6000, replace=False)); Kte = np.where(R["test"])[0]
    P = {"with": [], "without": []}; Y = []
    for i in range(n):
        others = np.array([j for j in range(n) if j != i]); fit = {var: FI.fit_field(R, var, others, Ktr, learned=False) for var in ("T", "Td")}
        X = np.concatenate([FI.fog_feats(R, j, others[others != j], Ktr, fit)[0] for j in others]); y = np.concatenate([R["fog"][j, Ktr] for j in others]); m = np.isfinite(y)
        Xt = FI.fog_feats(R, i, others, Kte, fit)[0]; yt = R["fog"][i, Kte]; ok = np.isfinite(yt); Y.append(yt[ok])
        P["with"].append(FI.fog_trees().fit(X[m], y[m]).predict_proba(Xt[ok])[:, 1]); P["without"].append(FI.fog_trees().fit(X[m][:, DYN], y[m]).predict_proba(Xt[ok][:, DYN])[:, 1])
        print("  left out", R["ids"][i], flush=True)
    y = np.concatenate(Y)
    for k, v in P.items():
        p = np.concatenate(v); print("fog now, %s the place's terrain numbers: base rate %.3f, ROC area %.3f, precision-recall area %.3f, Brier %.5f" % (k, y.mean(), roc_auc_score(y, p), average_precision_score(y, p), np.mean((p - y) ** 2)))


def compute(R, night):
    C = R["C"]
    if night:
        d = datetime.strptime(night, "%Y-%m-%d"); start = int((d + timedelta(hours=18 + 8) - F.T0).total_seconds() // 3600); K16 = np.arange(start, start + 16); nfog = np.nansum(R["fog"][:, K16], 0)
    else:
        _, start, K16, nfog = pick_night(R, datetime(2026, 10, 1))
    peak = int(np.argmax(nfog)); first = int(np.argmax(nfog >= 2)) if (nfog >= 2).any() else 0; first = min(first, max(peak - 2, 0)); mid = (first + peak) // 2      # fog starting, spreading, at its widest
    sel = [first, mid, peak]; K = K16[sel]
    print("night of %s; hours shown (local):" % (C["t_utc"][K16[0]] - timedelta(hours=8)).date(), [str((C["t_utc"][k] - timedelta(hours=8)).time())[:5] for k in K], "airports in fog:", nfog[sel], "all night:", nfog)
    fit, X, y = fit_all(R); g = FI.fog_trees().fit(X[:, DYN], y)
    s, n, w, e = BOX; dlat = STEP_KM / 111.2; dlon = STEP_KM / (111.2 * math.cos(math.radians(47.5)))
    glat = np.arange(n, s, -dlat); glon = np.arange(w, e, dlon); src = np.arange(len(R["ids"]))
    Pm = np.full((len(K), len(glat), len(glon)), np.nan); DPD = Pm.copy(); BASE = Pm.copy()
    for a_ in range(len(glat)):
        for b_ in range(len(glon)):
            pt = dict(lat=float(glat[a_]), lon=float(glon[b_])); Xp = FI.fog_feats(R, pt, src, K, fit)[0]
            Pm[:, a_, b_] = g.predict_proba(Xp[:, DYN])[:, 1]; DPD[:, a_, b_] = Xp[:, 19]; BASE[:, a_, b_] = 10 ** Xp[:, 4] - 10
        if a_ % 10 == 0:
            print("  row %d of %d" % (a_, len(glat)), flush=True)
    night_s = str((C["t_utc"][K16[0]] - timedelta(hours=8)).date())
    np.savez_compressed(os.path.join(OUT, "fog_field_%s.npz" % night_s), P=Pm, dpd=DPD, base=BASE, glat=glat, glon=glon, K=K, fog=R["fog"][:, K], lat=R["lat"], lon=R["lon"], ids=np.array(R["ids"]),
                        local=np.array([str(C["t_utc"][k] - timedelta(hours=8))[:16] for k in K]))
    return night_s


def plot(night_s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    z = np.load(os.path.join(OUT, "fog_field_%s.npz" % night_s), allow_pickle=True); P, glat, glon = z["P"], z["glat"], z["glon"]
    T = TR.load(); s, w, n, e = T["bounds"]; ny, nx = T["z"].shape
    i0, i1 = int((n - BOX[1]) / (n - s) * ny), int((n - BOX[0]) / (n - s) * ny); j0, j1 = int((BOX[2] - w) / (e - w) * nx), int((BOX[3] - w) / (e - w) * nx)
    tz = T["z"][i0:i1, j0:j1]; tw = T["water"][i0:i1, j0:j1]; tlat = n - (np.arange(i0, i1) + 0.5) * (n - s) / ny; tlon = w + (np.arange(j0, j1) + 0.5) * (e - w) / nx
    INK, INK2, AXIS, FOG, SURF = "#191919", "#666666", "#c2c2c2", "#f47230", "#ffffff"
    cmap = LinearSegmentedColormap.from_list("fog", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])     # one hue, light to dark
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 8.0), sharey=True, facecolor=SURF); ext = [glon[0], glon[-1] + (glon[1] - glon[0]), glat[-1] - (glat[0] - glat[1]), glat[0]]
    vmax = max(0.5, float(np.ceil(np.nanmax(P) * 10) / 10))
    for a, ax in enumerate(axes):
        im = ax.imshow(P[a], extent=ext, cmap=cmap, vmin=0, vmax=vmax, aspect=1 / math.cos(math.radians(47.5)), interpolation="bilinear")
        ax.contour(tlon, tlat, tz, levels=[150, 300, 600, 1000], colors=INK2, linewidths=0.35, alpha=0.55)                   # the ground: recessive
        ax.contour(tlon, tlat, tw, levels=[0.5], colors=INK, linewidths=0.7)
        fog = z["fog"][:, a]
        for st, face, lab in ((0.0, SURF, None), (1.0, FOG, None)):
            m = fog == st; ax.scatter(z["lon"][m], z["lat"][m], s=70, marker="o" if st == 0 else "s", facecolor=face, edgecolor=INK if st == 0 else SURF, linewidths=1.4, zorder=5)
        for sid, la, lo in zip(z["ids"], z["lat"], z["lon"]):
            ax.annotate(str(sid), (lo, la), xytext=(6, 5), textcoords="offset points", fontsize=8, color=INK, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground=SURF)])
        for name, (la, lo, side) in PLACES.items():
            ax.text(lo, la, name, fontsize=8, color=INK2, ha=side, va="center", style="italic", path_effects=[pe.withStroke(linewidth=2.2, foreground=SURF)], zorder=6)
        t = datetime.strptime(str(z["local"][a]), "%Y-%m-%d %H:%M")
        ax.set_title("%s   %d of %d airports report fog" % (t.strftime("%a %d %b, %H:%M"), int(np.nansum(fog)), int(np.isfinite(fog).sum())), fontsize=10.5, loc="left", color=INK)
        ax.set_xlim(BOX[2], BOX[3]); ax.set_ylim(BOX[0], BOX[1]); ax.set_xlabel("longitude"); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
    axes[0].set_ylabel("latitude")
    fig.subplots_adjust(left=0.05, right=0.905, top=0.845, bottom=0.115, wspace=0.03)
    cax = fig.add_axes([0.92, 0.22, 0.011, 0.5]); cb = fig.colorbar(im, cax=cax); cb.set_label("chance of fog at the point, from the airports around it", color=INK2); cb.outline.set_linewidth(0.4)
    fig.legend(handles=[Line2D([], [], marker="s", ls="", markerfacecolor=FOG, markeredgecolor=SURF, markersize=9, label="airport reports fog"),
                        Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK, markersize=9, label="airport reports no fog"),
                        Line2D([], [], color=INK, lw=0.8, label="shoreline"), Line2D([], [], color=INK2, lw=0.5, alpha=0.7, label="ground at 150, 300, 600, 1000 m")],
               loc="lower left", bbox_to_anchor=(0.045, 0.01), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Interpolated fog field over Puget Sound, night of %s" % datetime.strptime(night_s, "%Y-%m-%d").strftime("%d %B %Y"), x=0.05, ha="left", fontsize=14, color=INK, y=0.972)
    fig.text(0.05, 0.895, "Chance of fog at each point of a 2 km grid, estimated from the 13 airports' reports, the cloud deck against the terrain,\n"
             "and the temperature and dew-point fields. Scored at airports only; between them it is the model's extrapolation.", fontsize=9.5, color=INK2, linespacing=1.4)
    path = os.path.join(OUT, "fog_field_%s.png" % night_s); fig.savefig(path, dpi=120, facecolor=SURF); plt.close(fig); print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--night", default=""); ap.add_argument("--check", action="store_true"); ap.add_argument("--replot", action="store_true"); a = ap.parse_args()
    if a.replot:
        plot(a.night)
    else:
        R, _ = FI.region(); FI.geometry(R)
        if a.check:
            check(R)
        else:
            plot(compute(R, a.night))
