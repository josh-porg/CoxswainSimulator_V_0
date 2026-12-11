"""Figures for the model reference (docs/model/). Each figure is drawn from the code's own functions or from a committed
or regenerable result, so a figure changes when the model does: rerun after any change it depicts.

    PYTHONPATH=. .venv/Scripts/python.exe research/docs/model_figures.py [--only muscles]

Writes PNGs to docs/figures/. Inputs from data/local are model outputs (derived numbers), never athlete recordings.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "research", "crew"), os.path.join(ROOT, "research", "biorow"),
                os.path.join(ROOT, "research", "blade")]
OUT = os.path.join(ROOT, "docs", "figures")
LOCAL = os.path.join(ROOT, "data", "local", "crew")

# one categorical order everywhere (validated reference palette, slots 1-3); text in ink, never in series colour
CR06, BR24, THIRD = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f1f1f1"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2.0, "savefig.dpi": 160, "savefig.bbox": "tight",
    "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("->", os.path.relpath(path, ROOT))


def label_end(ax, x, y, text, color=INK):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=color, fontsize=8.5)


# --------------------------------------------------------------------------------------------------- muscles
def fig_strength():
    """Anderson et al. (2007): the torque-angle and torque-velocity factors, with the tested angle range."""
    from coxswain.crew import joint_muscles as J
    import muscle_capacity as MC
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.0))
    th = np.linspace(-0.6, 2.4, 300)
    for ex, col, lab in (("HE", CR06, "hip extension"), ("KE", BR24, "knee extension")):
        jt = J.anderson(ex, "M18-25", 75.0, 1.80, passive=False)
        ax[0].plot(np.degrees(th), jt.angle_factor(th), color=col)
        label_end(ax[0], np.degrees(th), jt.angle_factor(th), lab)
    for joint, y in (("hip", 1.13), ("knee", 1.07)):
        lo, hi = MC.TESTED[joint]
        ax[0].plot([np.degrees(lo), np.degrees(hi)], [y, y], color=INK2, lw=4, solid_capstyle="butt", alpha=0.45)
        ax[0].text(np.degrees(hi) + 3, y, "%s: angles tested" % joint, color=INK2, fontsize=7.5, va="center")
    ax[0].set(xlabel="joint flexion, deg (0 = anatomical)", ylabel="cos C₂(θ − C₃), floored at 0", ylim=(0, 1.2),
              xlim=(-35, 205), title="Torque–angle factor (men 18–25)")
    w = np.linspace(-3, 8, 300)
    for ex, col in (("HE", CR06), ("KE", BR24)):
        jt = J.anderson(ex, "M18-25", 75.0, 1.80, passive=False)
        ax[1].plot(w, jt.velocity_factor(w), color=col)
        label_end(ax[1], w, jt.velocity_factor(w), {"HE": "hip ext.", "KE": "knee ext."}[ex])
    ax[1].axvline(0, color=INK2, lw=0.8)
    ax[1].text(-2.9, 0.08, "eccentric", color=INK2, fontsize=7.5)
    ax[1].text(0.2, 0.08, "concentric", color=INK2, fontsize=7.5)
    ax[1].set(xlabel="joint speed ω, rad/s (+ shortening)", ylabel="f(ω)", ylim=(0, 1.2), xlim=(-3, 10),
              title="Torque–velocity factor (eqs 8–9)")
    save(fig, "muscles_strength_factors.png")


def fig_passive():
    """The three sourced passive moments: Silder's hip, Dolan's lumbar spine, Chen's elbow end range."""
    import rung2_trunk_modules as TM
    import csv
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.1))
    fig.subplots_adjust(wspace=0.38)
    hm, hx = np.radians(np.linspace(30, 100, 150)), np.radians(np.linspace(100, 125, 60))
    for kdeg, col, lab in ((30.0, CR06, "knee 30°"), (120.0, BR24, "knee 120°")):
        m = TM.silder_passive_hip_extension(hm, np.radians(kdeg))
        ax[0].plot(np.degrees(hm), m, color=col)
        mx = TM.silder_passive_hip_extension(hx, np.radians(kdeg))
        ax[0].plot(np.degrees(hx), mx, color=col, ls=":")
        label_end(ax[0], np.degrees(hx), np.minimum(mx, 290), lab)
    ax[0].axvspan(100, 125, color=BAND, lw=0)
    ax[0].text(101, 280, "fit\nextrapolated", color=INK2, fontsize=7.5, va="top")
    ax[0].set(xlabel="anatomical hip flexion, deg", ylabel="N·m, extensor +, both legs", xlim=(30, 150),
              ylim=(-40, 300), title="Hip (Silder et al. 2007)")
    f = np.linspace(0, 1, 200)
    for sex, col, lab in (("M", BR24, "men"), ("F", CR06, "women")):
        full = TM.DOLAN1994_FULL_FLEXION_NM[sex]
        m = 25.0 + (full - 25.0) * (np.exp(TM.DOLAN_K * f) - 1.0) / (np.exp(TM.DOLAN_K) - 1.0)
        ax[1].plot(100 * f, m, color=col)
        label_end(ax[1], 100 * f, m, lab)
    ax[1].axvspan(100 * TM.LUMBAR_FRACTION_FINISH, 100 * TM.LUMBAR_FRACTION_CATCH, color=BAND, lw=0)
    ax[1].text(42, 105, "the stroke's\nrange (catch 90 %)", color=INK2, fontsize=7.5, va="top")
    ax[1].set(xlabel="lumbar flexion, % of full", ylabel="N·m, extensor +", xlim=(0, 118), ylim=(0, 130),
              title="Lumbar spine (Dolan et al. 1994)")
    rows = [r for r in csv.DictReader(l for l in open(os.path.join(ROOT, "data", "literature",
                                                                    "chen1986_elbow_hyperextension.csv"),
                                                       encoding="utf-8") if not l.startswith("#"))]
    a = np.linspace(0, 20, 100)
    P = np.vstack([np.ones_like(a), a, a ** 2, a ** 3])
    subj = np.array([[float(r[k]) for k in ("c1", "c2", "c3", "c4")] for r in rows if r["subject"].isdigit()])
    curves = subj @ P
    ax[2].fill_between(a, curves.min(0), curves.max(0), color=CR06, alpha=0.15, lw=0)
    mean = np.array([float(rows[-2][k]) for k in ("c1", "c2", "c3", "c4")]) @ P
    ax[2].plot(a, mean, color=CR06)
    ax[2].annotate("mean of 10 men", (a[60], mean[60]), xytext=(-70, 22), textcoords="offset points", color=INK,
                   fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax[2].annotate("subjects' range", (a[85], curves.max(0)[85]), xytext=(-85, 6), textcoords="offset points",
                   color=INK2, fontsize=8)
    ax[2].set(xlabel="angle past full extension α, deg", ylabel="N·m, flexor +", xlim=(0, 20), ylim=(0, 35),
              title="Elbow end range (Chen 1986)")
    save(fig, "muscles_passive_moments.png")


def fig_hip_stroke(path=os.path.join(LOCAL, "muscle_capacity_ladder_footseat.json")):
    """The hip on the ladder's own stroke: the demand, the passive hip, and what passive plus full activation gives."""
    if not os.path.exists(path):
        print("skip hip stroke (no %s; run muscle_capacity.py --ladder)" % path)
        return
    d = json.load(open(path, encoding="utf-8"))
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.1), sharey=True)
    for i, (name, col, title) in enumerate((("cr06", CR06, "[CR06], single sculler"),
                                            ("br24", BR24, "[BR24], stronger athlete"))):
        s = d[name]["series"]
        t = np.asarray(s["t"], float)
        x = (t - t[0]) / (t[-1] - t[0])
        M, Ph, a = (np.asarray(s[k], float) for k in ("hip_ext", "hip_passive", "a_hip"))
        with np.errstate(divide="ignore", invalid="ignore"):
            C = np.where(np.abs(a) > 1e-6, (M - Ph) / a, np.nan)
        ok = np.isfinite(C)
        C = np.interp(np.arange(len(C)), np.flatnonzero(ok), C[ok])
        A = ax[i]
        A.plot(x, Ph + C, color=INK2, lw=1.2, ls="--")
        A.plot(x, M, color=col)
        A.plot(x, Ph, color=THIRD, lw=1.5)
        over = M > Ph + C
        A.fill_between(x, Ph + C, M, where=over, color=col, alpha=0.25, lw=0)
        A.axhline(0, color=INK2, lw=0.8)
        A.set(title=title, xlabel="fraction of the stroke cycle (from the catch)", xlim=(0, 1))
        k = int(np.argmax(M))
        A.annotate("demand M", (x[k], M[k]), xytext=(-62, 2), textcoords="offset points", fontsize=8.5, color=INK)
        j = int(np.argmin(np.abs(x - 0.75)))
        A.annotate("passive hip", (x[j], Ph[j]), xytext=(0, 8), textcoords="offset points", fontsize=8, color=INK)
        j = int(np.argmin(np.abs(x - 0.62)))
        A.annotate("passive + full activation", (x[j], (Ph + C)[j]), xytext=(-20, 10), textcoords="offset points",
                   fontsize=8, color=INK2)
        hip = d[name]["hip"]
        A.text(0.98, 0.04, "peak activation %.2f" % hip["peak_activation"], transform=A.transAxes, ha="right",
               color=INK, fontsize=8)
    ax[0].set_ylabel("hip extensor moment, N·m (both sides)")
    save(fig, "muscles_hip_on_ladder_stroke.png")


# ------------------------------------------------------------------------------------------------------- blade
def fig_blade_law():
    """The research blade's normal coefficient against attack angle, beside the laws it replaced; Helmbold's slope."""
    from coxswain.crew.liftdrag import LiftDragBlade
    from coxswain.hydro.appendages import polhamus_helmbold_slope
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1), gridspec_kw=dict(width_ratios=[1.5, 1]))
    fig.subplots_adjust(wspace=0.3)
    a = np.radians(np.linspace(0.5, 90, 300))
    blades = (("cross-flow, normal only (research, §201)",
               LiftDragBlade.crossflow(1.9, 0.0779, 0.43, 2.2, tangential=False), CR06, "-"),
              ("tier 2 flat plate, [CG07] flume (§163)", LiftDragBlade.big_blade(1.9, 0.0779), BR24, "-"))
    for lab, b, col, ls in blades:
        cn = np.array([b.coefficients(x)[0] for x in a])
        ct = np.array([b.coefficients(x)[1] for x in a])
        ax[0].plot(np.degrees(a), cn, color=col, ls=ls)
        ax[0].plot(np.degrees(a), ct, color=col, ls=":", lw=1.5)
        label_end(ax[0], np.degrees(a), cn, lab.split(",")[0] if "cross" in lab else "tier 2 flat plate")
    ax[0].plot(np.degrees(a), 2.2 * np.sin(a) ** 2, color=INK2, lw=1.2, ls="--")
    ax[0].annotate("slip law's form, C_N ∝ sin²α (retired)", (60, 2.2 * np.sin(np.radians(60)) ** 2),
                   xytext=(8, -70), textcoords="offset points", fontsize=7.5, color=INK2,
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax[0].annotate("dotted: tangential C_T", (40, -0.25), fontsize=7.5, color=INK2)
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].set(xlabel="attack angle α, deg (90 = face-on)", ylabel="coefficient on the blade's area",
              xlim=(0, 112), ylim=(-0.5, 2.6), title="Blade force coefficients, scull Big Blade (0.0779 m²)")
    AR = np.linspace(0.1, 3, 200)
    ax[1].plot(AR, [polhamus_helmbold_slope(x) for x in AR], color=CR06)
    ar = 0.0779 / 0.43 ** 2
    ax[1].plot([ar], [polhamus_helmbold_slope(ar)], "o", color=CR06, ms=8, mec="white", mew=2)
    ax[1].annotate("scull blade, AR = A/L² = %.2f" % ar, (ar, polhamus_helmbold_slope(ar)), xytext=(10, -4),
                   textcoords="offset points", fontsize=8, color=INK)
    ax[1].set(xlabel="aspect ratio (along-shaft flow)", ylabel="C_Lα, per rad",
              title="Helmbold's low-AR lift slope", xlim=(0, 3), ylim=(0, 3.2))
    save(fig, "blade_force_coefficients.png")

# -------------------------------------------------------------------------------------------------------- body
def fig_generated_stroke(path=os.path.join(LOCAL, "rung2_population_s291b.json")):
    """Rung 2's generated stroke, last stroke of the ladder run: the clock's rate and the boat's speed (model only)."""
    if not os.path.exists(path):
        print("skip generated stroke (no %s; run research/validation/run_ladder.sh)" % path)
        return
    d = json.load(open(path, encoding="utf-8"))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.0))
    fig.subplots_adjust(wspace=0.28)
    for name, col, lab in (("cr06", CR06, "[CR06]"), ("br24", BR24, "[BR24]")):
        r2 = d[name]["rung2"]
        t, td = np.asarray(r2["trace"]["t"], float), np.asarray(r2["trace"]["tau_dot"], float)
        ax[0].plot((t - t[0]) / (t[-1] - t[0]), td, color=col)
        label_end(ax[0], (t - t[0]) / (t[-1] - t[0]), td, lab)
        st = r2["speed_trace"]
        ts, v = np.asarray(st["t"], float), np.asarray(st["v"], float)
        x = (ts - ts[0]) / (ts[-1] - ts[0])
        ax[1].plot(x, v, color=col)
        label_end(ax[1], x, v, "%s, mean %.2f m/s" % (lab, r2["speed"]))
    ax[0].axhline(1.0, color=INK2, lw=0.8, ls="--")
    ax[0].text(0.01, 1.005, "planned rate (τ′ = 1)", color=INK2, fontsize=7.5, va="bottom")
    ax[0].set(xlabel="fraction of the traced drive", ylabel="clock rate τ′", xlim=(0, 1.25),
              title="The stroke clock's rate through the drive")
    ax[1].set(xlabel="fraction of the stroke cycle", ylabel="boat speed, m/s", xlim=(0, 1.45),
              title="Boat speed over the last stroke (model)")
    save(fig, "body_generated_stroke.png")


def fig_trunk_taper(n_harmonics=24):
    """The trunk's sourced clock (Pitto et al. 2024, T6) through a 24-harmonic series, plain and Lanczos-tapered:
    the course barely moves; the ringing in its acceleration goes (SOURCES §287, §290)."""
    from coxswain.crew.body_options import SegmentClock
    clk = SegmentClock.pitto2024_trunk()
    n = 4096
    g = np.arange(n) / n
    c = np.asarray(clk.target(g), float)
    spec = np.fft.rfft(c) / n
    k = np.arange(len(spec))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.0))
    fig.subplots_adjust(wspace=0.28)
    for taper, col, lab in ((False, BR24, "24 harmonics"), (True, CR06, "24 harmonics, Lanczos σ")):
        w = np.where(k <= n_harmonics, 1.0, 0.0)
        if taper:
            w = w * np.where(k <= n_harmonics, np.sinc(k / (n_harmonics + 1.0)), 0.0)
        y = np.fft.irfft(spec * w * n, n)
        acc = np.fft.irfft(spec * w * n * -(2 * np.pi * k) ** 2, n)
        ax[0].plot(g, y, color=col, lw=1.6)
        ax[1].plot(g, acc, color=col, lw=1.2)
        label_end(ax[1], g, acc, lab)
    ax[0].plot(g[::64], c[::64], "o", ms=3, color=INK2)
    ax[0].annotate("Pitto et al. 2024 T6 course (dots)", (g[64 * 5], c[64 * 5]), xytext=(10, -14),
                   textcoords="offset points", fontsize=8, color=INK2)
    ax[0].set(xlabel="split clock (0 catch, 0.5 finish)", ylabel="normalised trunk course",
              title="The trunk clock: the course")
    ax[1].set(xlabel="split clock (0 catch, 0.5 finish)", ylabel="d²/dg², normalised", xlim=(0, 1.35),
              title="Its second derivative: the corner's ringing")
    save(fig, "body_trunk_clock_taper.png")


# ------------------------------------------------------------------------------------------------- validation
def band_used(row):
    """How much of its band a criterion uses: 0 at the band's centre (or a perfect score), 1 at its edge. None if the
    band has no scale (> 0)."""
    import re
    num = lambda s: [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", s)]
    v, b, w = row["value"], row["band"], row["what"]
    if b.startswith("±"):
        return abs(num(v)[0]) / num(b)[0]
    if b == "< rigid":
        rig = num(v.split("rigid")[1])[0] if "rigid" in v else num(w.split("rigid")[1])[0]
        return num(v)[0] / rig
    if b.startswith("<"):
        lim = num(b)[0]
        return max(abs(x) for x in num(v)) / lim
    if b == "0 fail":
        return 0.0
    if b.startswith(">"):
        return None
    lo, hi = num(b.replace("-", " "))[:2]
    return abs(num(v)[0] - (lo + hi) / 2) / ((hi - lo) / 2)


def fig_ladder(path=os.path.join(ROOT, "data", "local", "validation", "ladder.json")):
    """Each ladder criterion's use of its band, from the adopted ladder's last run."""
    if not os.path.exists(path):
        print("skip ladder (no %s; run research/validation/run_ladder.sh)" % path)
        return
    d = json.load(open(path, encoding="utf-8"))
    rows = [r for r in d["rows"] if band_used(r) is not None]
    order = "A B C D E".split()
    rows.sort(key=lambda r: (order.index(r["rung"][0]), r["rung"], r["key"]))
    fig, ax = plt.subplots(figsize=(7.6, 0.24 * len(rows) + 0.9))
    y = np.arange(len(rows))[::-1]
    u = np.array([band_used(r) for r in rows])
    cmp_ = np.array([r["band"] == "< rigid" for r in rows])
    ax.barh(y[~cmp_], u[~cmp_], height=0.62, color=CR06)
    ax.barh(y[cmp_], u[cmp_], height=0.62, color=THIRD)
    ax.axvline(1.0, color=INK, lw=1.0)
    ax.text(1.01, y[0] + 0.6, "band edge", color=INK, fontsize=7.5, va="bottom")
    labels = []
    for r in rows:
        who = "[CR06] " if "cr06" in r["key"] else "[BR24] " if "br24" in r["key"] else ""
        what = r["what"].split(" (")[0]
        for tok in ("[CR06] ", "[BR24] ", "cr06 ", "br24 ", "population "):
            what = what.replace(tok, "")
        what = what.split(" vs ")[0] if r["rung"] in ("D1", "D2", "D3") else what
        labels.append("%s  %s%s" % (r["rung"], who, what[:44]))
    ax.set_yticks(y, labels, fontsize=7.2)
    for yy, uu, r in zip(y, u, rows):
        ax.text(uu + 0.015, yy, r["value"], va="center", fontsize=6.8, color=INK2)
    ax.set(xlim=(0, 1.25), xlabel="share of the band used (0 = centre or perfect, 1 = edge; comparative rungs: "
                                   "flexible / rigid)",
           title="Validation ladder: %d criteria, %d fail, %d expected fail (D4 least force > 0 not shown)" % (len(d["rows"]), d["n_fail"],
                                                                                 d["n_xfail"]))
    ax.grid(axis="y", visible=False)
    ax.text(0.99, -0.9, "blue: banded criteria   aqua: comparative (model error ÷ rigid oar's)", ha="right",
            transform=ax.get_yaxis_transform(), fontsize=7, color=INK2)
    save(fig, "validation_ladder_bands.png")


#: the adopted ladder's state at each recorded change (docs/VALIDATION_LADDER.md, History): date, criteria, fail, xfail
LADDER_HISTORY = [("2026-11-09", 23, 2, 0, "first run (§228)"), ("2026-11-10", 25, 0, 0, "D2 band sourced (§233)"),
                  ("2026-11-13", 26, 2, 0, "population re-sourced (§237)"), ("2026-11-17", 26, 1, 0, "input fixes (§240)"),
                  ("2026-11-18", 26, 0, 1, "C1 expected (§241)"), ("2026-11-19", 27, 0, 2, "B2s added (§249)"),
                  ("2026-11-30", 27, 0, 1, "C1 closed (§280)"), ("2026-12-06", 27, 0, 0, "taper; B2s on model (§290)"),
                  ("2026-12-07", 27, 0, 0, "baseline recorded (§291)")]


def fig_ladder_history():
    """The adopted ladder's state over time: passing, expected-failing and failing criteria at each recorded change."""
    import datetime as dt
    t = [dt.date.fromisoformat(h[0]) for h in LADDER_HISTORY]
    n = np.array([h[1] for h in LADDER_HISTORY]); f = np.array([h[2] for h in LADDER_HISTORY])
    x = np.array([h[3] for h in LADDER_HISTORY]); ok = n - f - x
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    ax.step(t, n, where="post", color=INK2, lw=1.2)
    ax.step(t, ok, where="post", color=CR06)
    for i, (ti, oi, fi, xi, h) in enumerate(zip(t, ok, f, x, LADDER_HISTORY)):
        if fi or xi:
            ax.annotate("%s%s" % ("%d fail" % fi if fi else "", ("  " if fi and xi else "") + ("%d expected" % xi if xi else "")),
                        (ti, oi), xytext=(2, -12 - 10 * (i % 3)), textcoords="offset points", fontsize=7,
                        color=INK2)
    ax.annotate("criteria", (t[-1], n[-1]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK2)
    ax.annotate("passing", (t[-1], ok[-1]), xytext=(4, -10), textcoords="offset points", fontsize=8, color=INK)
    ax.set(ylim=(18, 29), ylabel="criteria", title="The adopted ladder over time (every recorded change)")
    fig.autofmt_xdate()
    save(fig, "validation_ladder_history.png")


# --------------------------------------------------------------------------------------------------- overview
def fig_coupled_system():
    """The research model as a coupled system: the subsystems, what passes between them, and the chapter for each."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.set(xlim=(0, 100), ylim=(0, 60))
    ax.axis("off")
    boxes = {  # name: (x, y, w, h, title, lines, chapter)
        "env": (2, 44, 30, 13, "Water, weather, course", "depth h(x, y) · current\nwind at 10 m · temperature", "ch. 6"),
        "hull": (36, 22, 28, 16, "Hull", "rigid body, 6 DOF\nstate: G_h, attitude, v, ω", "ch. 1"),
        "oar": (70, 40, 28, 17, "Oars and blades", "angle φ, rate φ̇ per oar\nshaft bend · blade wetting", "ch. 2"),
        "crew": (70, 3, 28, 17, "Crew", "joint chain on segment clocks\nstroke clock τ, τ′ (rung 2)", "ch. 3"),
        "mus": (36, 3, 28, 13, "Muscles (diagnostic)", "joint demands vs strength\nEMG timing gate", "ch. 4"),
        "val": (2, 3, 30, 13, "Validation ladder", "27 criteria on two athletes\nband use, baseline", "ch. 5"),
    }
    ink = {"env": THIRD, "hull": CR06, "oar": BR24, "crew": INK, "mus": INK2, "val": INK2}
    for k, (x, y, w, h, title, lines, ch) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white",
                                    ec=ink[k], lw=1.6))
        ax.text(x + 1.2, y + h - 2.2, title, fontsize=9.5, fontweight="bold", color=INK, va="top")
        ax.text(x + w - 1.0, y + h - 2.2, ch, fontsize=8, color=INK2, va="top", ha="right")
        ax.text(x + 1.2, y + h - 6.0, lines, fontsize=8, color=INK, va="top", linespacing=1.35)

    def arrow(p, q, text, xy, rad=0.0, ls="-", ha="center"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=INK2, ls=ls,
                                     connectionstyle="arc3,rad=%s" % rad))
        ax.text(*xy, text, fontsize=7.5, color=INK, ha=ha, va="center",
                bbox=dict(fc="white", ec="none", pad=0.6))

    arrow((32, 49), (44, 38.6), "resistance R(u, h), added mass,\ndamping, air on relative wind", (27, 39.5))
    arrow((69.5, 45), (64.5, 34), "oarlock force\n(pin reaction)", (73, 34.5), ha="left")
    arrow((64.5, 30), (69.5, 50), "", (0, 0), rad=-0.35)
    ax.text(57.5, 46.5, "oarlock velocity\nthrough the water", fontsize=7.5, color=INK, ha="center",
            bbox=dict(fc="white", ec="none", pad=0.6))
    arrow((84, 20.5), (84, 39.5), "hands on the handle:\nhandle torque  ↔  φ", (85, 30), ha="left")
    arrow((69.5, 12), (64.5, 24), "stretcher and seat forces,\nsegments' inertial reactions", (57, 19.5), ha="center")
    arrow((32, 52), (69.5, 53), "current at the blade", (51, 55.2))
    arrow((69.5, 8), (64.8, 8), "", (0, 0))
    ax.text(67.2, 0.6, "joint moments", fontsize=7.5, color=INK, ha="center", va="center")
    arrow((37, 24), (24, 16.8), "speed, IVV, power, force:\nmodel outputs, never fitted", (21, 22.5), ls="--")
    ax.set_title("The research model: subsystems, couplings, and where each is described", loc="left")
    save(fig, "overview_coupled_system.png")


# --------------------------------------------------------------------------------------------------- hull
def resistance_breakdown(speeds, depth=float("inf")):
    """The research single's steady resistance terms against speed, at its equilibrium waterline and level trim, by
    the simulator's own ``hull_resistance`` call. Returns a dict of arrays (N) and the boat."""
    from coxswain.boats.catalog import single_scull
    from coxswain.hydro.resistance import hull_resistance
    from coxswain.hydro.shallow import ShallowWaterModel
    from coxswain.physics import resolve

    boat = resolve("research").apply(single_scull())
    props = boat.mesh.submerged(np.array([0.0, 0.0, boat.equilibrium_heave()]), np.zeros(3),
                                rho=boat.water.density, gravity=9.80665, water_level=0.0)
    out = {k: [] for k in ("shape", "viscous", "wave", "depth_factor")}
    for u in speeds:
        _, b = hull_resistance(np.array([float(u), 0.0, 0.0]), props, boat.length, boat.water, boat.resistance,
                               ShallowWaterModel(depth=depth), wave_table=boat.wave_table)
        for k in out:
            out[k].append(b[k])
    return {k: np.asarray(v) for k, v in out.items()}, boat, props


def fig_resistance():
    """Where a single's resistance goes: viscous, wave and shape terms against speed (deep water), the still air the
    hull's build leaves out, and the finite-depth wave term at Charles-like depths."""
    from coxswain.hydro.wind import AIR_DENSITY, AeroModel

    u = np.linspace(1.0, 6.0, 51)
    deep, boat, props = resistance_breakdown(u)
    air = AeroModel.calibrate(boat)
    still_air = 0.5 * AIR_DENSITY * air.total_area * u ** 2
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    layers = [("viscous (ITTC-57, form factor 1.0)", deep["viscous"], CR06),
              ("wave (Sretenskii, deep)", deep["wave"], BR24),
              ("shape (0.01 on the transverse area)", deep["shape"], THIRD)]
    a.stackplot(u, *[l[1] for l in layers], colors=[l[2] for l in layers], alpha=0.85, edgecolor="white",
                linewidth=1.0, labels=[l[0] for l in layers])
    water = sum(l[1] for l in layers)
    a.plot(u, water + still_air, color=INK, lw=1.2, ls="--", label="+ still air ([K13] 13 % at 5.2 m/s)")
    a.axvspan(4.1, 4.8, color=BAND, zorder=0)
    a.text(4.45, a.get_ylim()[1] * 0.97 if a.get_ylim()[1] else 1, "the athletes'\nmean speeds", ha="center",
           va="top", fontsize=7.5, color=INK2)
    a.set(xlabel="hull speed (m/s)", ylabel="steady resistance (N)", xlim=(1, 6),
          title="Single scull, research profile: resistance by term")
    a.legend(loc="upper left", fontsize=7.5)
    i = int(np.argmin(abs(u - 4.5)))
    a.annotate("at 4.5 m/s: viscous %.0f %%, wave %.0f %%, shape %.0f %%"
               % tuple(100 * l[1][i] / water[i] for l in layers), (4.5, water[i]), xytext=(-150, 34),
               textcoords="offset points", fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    for depth, ls in ((5.0, "-"), (3.0, "--"), (2.0, ":")):
        shallow, _, _ = resistance_breakdown(u, depth)
        b.plot(u, shallow["wave"] / np.where(deep["wave"] > 0, deep["wave"], np.nan), color=BR24, ls=ls,
               label="depth %.0f m" % depth)
        crit = np.sqrt(9.80665 * depth)
        if crit < 6.0:
            b.axvline(crit, color=GRID, lw=1.0, zorder=0)
            b.text(crit, 0.02, " $\\sqrt{gh}$ %.0f m" % depth, rotation=90, fontsize=7, color=INK2, va="bottom",
                   transform=b.get_xaxis_transform())
    b.axhline(1.0, color=INK2, lw=0.8)
    b.set(xlabel="hull speed (m/s)", ylabel="wave term / deep-water wave term", xlim=(1, 6),
          title="Finite depth: Sretenskii's wave term")
    b.legend(loc="upper left", fontsize=7.5)
    save(fig, "hull_resistance_breakdown.png")
    print("   wetted %.2f m2, transverse %.4f m2, L %.2f m; at 4.5 m/s water %.1f N, still air %.1f N"
          % (props.wetted_area, props.transverse_area, boat.length, water[i], still_air[i]))


# --------------------------------------------------------------------------------------------------- courses
def fig_charles_reach():
    """The surveyed Charles along the course spine: depth, the depth Froude number of a single and an eight at race
    pace, and the continuity current at October's median and maximum monthly discharge. Bridges marked."""
    from coxswain.river import charles as C
    from coxswain.river.charles import ContinuityFlow

    course = C.charles_course()
    s = np.linspace(0.0, course.length, 600)
    p = course.position_at(s)
    depth = np.array([float(course.depth(x, y)) for x, y in p])
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(9.6, 6.6), sharex=True, gridspec_kw=dict(hspace=0.18))
    a.fill_between(s / 1000, -depth, 0, color=CR06, alpha=0.25, lw=0)
    a.plot(s / 1000, -depth, color=CR06, lw=1.4)
    a.set(ylabel="depth on the spine (m)", title="The surveyed Charles (CRAB / MIT Sea Grant 2016-17) along the "
          "course spine, downstream to the right")
    g = 9.80665
    for speed, col, name in ((4.5, CR06, "single, 4.5 m/s"), (5.5, BR24, "eight, 5.5 m/s")):
        b.plot(s / 1000, speed / np.sqrt(g * depth), color=col, lw=1.4, label=name)
    b.axhspan(0.0, 0.5, color=BAND, zorder=0)
    b.text(0.1, 0.25, "Fr_h ≤ 0.5: as deep water [D11]", fontsize=7.5, color=INK2, va="center")
    b.axhline(1.0, color=INK2, lw=0.8, ls="--")
    b.set(ylabel="depth Froude number", ylim=(0, 1.8))
    b.legend(loc="upper right", fontsize=7.5)
    for month, stat, col, ls in ((10, "median", THIRD, "-"), (10, "max", THIRD, "--"), (3, "median", INK2, ":")):
        q = C.monthly_discharge(month, stat)
        flow = ContinuityFlow(course, discharge=q).as_current_field()
        speed = np.array([float(np.hypot(*flow(x, y))) for x, y in p])
        c.plot(s / 1000, 100 * speed, color=col, ls=ls, lw=1.4,
               label="%s %s, %.1f m³/s" % ({10: "October", 3: "March"}[month], stat, q))
    c.set(ylabel="current on the spine (cm/s)", xlabel="station along the spine (km)", ylim=(0, 40))
    c.legend(loc="upper left", bbox_to_anchor=(0.6, 0.98), fontsize=7.5)
    for name, ll in C.BRIDGES:
        st, _ = C.landmark_station(ll)
        for ax in (a, b, c):
            ax.axvline(st / 1000, color=GRID, lw=1.0, zorder=0)
        a.text(st / 1000, -9.8, name.replace(" Memorial", "").replace(" Footbridge", ""), rotation=90,
               fontsize=7, color=INK2, ha="right", va="bottom")
    save(fig, "courses_charles_reach.png")
    print("   spine %.0f m; depth median %.2f m, 10th pct %.2f m" % (course.length, np.median(depth),
                                                                      np.percentile(depth, 10)))


# --------------------------------------------------------------------------------------------------- coxing
# Power by injection into race 1's design matrix (first paper, 2026-09-21; archived log): probability of detecting a
# true per-unit effect against the race count, false-positive rate checked at 2.0-4.5 % against 5 %.
CALL_POWER_RACES = [1, 3, 6, 12, 24]
CALL_POWER = {0.5: [6, 6, 12, 18, 32], 1.0: [8, 16, 27, 44, 77], 2.0: [18, 46, 71, 98, 100],
              4.0: [62, 98, 100, 100, 100], 8.0: [100, 100, 100, 100, 100]}


def fig_call_power():
    """How many synchronised races a call effect of a given size needs (sequential: effect size is a magnitude)."""
    blues = ["#b3d4f5", "#7fb3ec", "#4a92e3", "#257de0", "#174e8c"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(80, color=INK2, lw=0.9, ls="--")
    ax.annotate("80 % power", (0.85, 80), xytext=(0, 4), textcoords="offset points", va="bottom", fontsize=8,
                color=INK2)
    for p, c in zip(CALL_POWER.values(), blues):
        ax.plot(CALL_POWER_RACES, p, color=c, marker="o", ms=4)
    ax.annotate("0.5 mm/s", (24, 32), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.annotate("1 mm/s", (24, 77), xytext=(4, -7), textcoords="offset points", va="center", fontsize=8)
    ax.annotate("2, 4, 8 mm/s", (24, 100), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    for eff, y, dy in [(8, 100, 0), (4, 62, 0), (2, 18, 3)]:
        ax.annotate("%d" % eff, (1, y), xytext=(-10, dy), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(CALL_POWER_RACES, [str(r) for r in CALL_POWER_RACES])
    ax.minorticks_off()
    ax.set(xlim=(0.8, 45), ylim=(0, 105), xlabel="synchronised races", ylabel="power to detect, %",
           title="Races needed to detect a call's effect on speed (per unit of call intensity)")
    save(fig, "coxing_power_by_races.png")


def fig_push_buildup():
    """An announced push's measured gain against the boat's own step response (SOURCES §197)."""
    n = np.linspace(0, 12, 200)
    plateau = 72.0                                     # mm/s, one amplitude scaled to all 22 announced pushes
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axvspan(3, 5, color=BAND, zorder=0)
    ax.annotate("the 3–5-stroke\nscoring window", (4, 4), ha="center", fontsize=7.5, color=INK2)
    lo, hi = plateau * (1 - np.exp(-n / 3.5)), plateau * (1 - np.exp(-n / 3.7))
    ax.fill_between(n, lo, hi, color=CR06, alpha=0.25, lw=0)
    ax.plot(n, plateau * (1 - np.exp(-n / 3.6)), color=CR06)
    ax.annotate("the boat's step response,\nτ = 3.5–3.7 strokes (simulated)", (12, plateau * (1 - np.exp(-12 / 3.6))),
                xytext=(-4, -26), textcoords="offset points", ha="right", fontsize=8)
    for (a, b), g in zip([(1, 3), (4, 6), (7, 10)], [17, 50, 81]):
        ax.plot([a, b], [g, g], color=BR24, lw=2.6, solid_capstyle="butt")
        ax.plot([(a + b) / 2], [g], "o", color=BR24, ms=5, mec="white", mew=1.5)
    ax.annotate("measured, mean over each bin\n(22 announced pushes, two coxswains)", (8.5, 81), xytext=(-8, 8),
                textcoords="offset points", ha="right", fontsize=8)
    ax.set(xlim=(0, 12), ylim=(0, 100), xlabel="strokes after the first count", ylabel="speed gain, mm/s",
           title="A push builds over about seven strokes: the boat's inertia, not the crew")
    save(fig, "coxing_push_buildup.png")


# --------------------------------------------------------------------------------------------------------- air
def fig_oar_air():
    """The oar-in-air model against measurements and theory: the plate's normal force at the blade's two aspect
    ratios, BEMT on measured rotors, and early squaring's cost against Kleshnev's chart (SOURCES §301-304)."""
    import csv
    from coxswain.hydro.bemt import rotor_hover
    from coxswain.hydro.oar_air import MUELLER_TORRES_STALL, ORTIZ_ALPHA, ORTIZ_CN, TORRES_MUELLER, WINTER_CN, plate_cn
    fig, ax = plt.subplots(2, 2, figsize=(10.0, 7.4))
    fig.subplots_adjust(wspace=0.28, hspace=0.42)
    a = np.linspace(0.2, 90.0, 400)
    tm = {ar: (am, kp) for ar, am, kp, _k in TORRES_MUELLER}
    for k, (ar, ortiz_ar, title, where) in enumerate(
            ((0.5, 0.4, "Plate C_N, AR 0.5 (square blade, flow along the shaft)", (52, 2.05)),
             (2.0, 2.48, "Plate C_N, AR 2 (flow across the blade)", (37, 1.95)))):
        p = ax[0, k]
        am, kp = tm[ar]
        r = np.radians(a)
        law = np.sin(r) * (kp * np.cos(r) + np.pi * np.sin(r))
        p.plot(a, law, color=INK2, lw=1.1, ls=":")
        p.text(*where, "dotted: Torres & Mueller's law\n(fitted up to α_m = %g°)" % am, fontsize=7.5, color=INK2)
        p.plot(a, plate_cn(np.radians(a), ar, "ortiz"), color=BR24, lw=1.4, ls="--", label="bracket: Ortiz from 25°")
        p.plot(a, plate_cn(np.radians(a), ar), color=CR06,
               label="model" + (": law, their data past α_m, then Ortiz" if ar in MUELLER_TORRES_STALL else
                                " (above AR 1.25: the Ortiz join)"))
        if ar in MUELLER_TORRES_STALL:
            al, cl, cd = (np.array(v) for v in MUELLER_TORRES_STALL[ar])
            rr = np.radians(al)
            p.plot(al, cl * np.cos(rr) + cd * np.sin(rr), "o", ms=4, color=CR06, mec="white", mew=0.6,
                   label="Mueller & Torres, AR %g (C_L cos α + C_D sin α)" % ar)
        p.plot(ORTIZ_ALPHA[1:], ORTIZ_CN[ortiz_ar][1:], "s", ms=5, mfc="white", mec=BR24, mew=1.3,
               label="Ortiz et al., AR %g" % ortiz_ar)
        wa, wc = WINTER_CN[ar]
        p.plot(wa, wc, "^", ms=5, color=THIRD, mec="white", mew=0.6, label="Winter (1936), AR %g" % ar)
        p.axvline(am, color=GRID, lw=1.0, zorder=0)
        p.set(xlabel="incidence α, deg", ylabel="C_N", xlim=(0, 90), ylim=(0, 2.3), title=title)
        p.legend(fontsize=7, loc="lower right")
    # BEMT on measured rotors
    p = ax[1, 0]
    rows = [r for r in csv.reader(open(os.path.join(ROOT, "data", "literature", "knight_hefner1937_hover.csv")))
            if r and not r[0].startswith("#") and r[0] != "blades"]
    for blades, col in (("2", CR06), ("3", BR24)):
        pts = [(float(d), float(ct)) for b, _s, d, _k, ct in rows if b == blades]
        deg, ct = zip(*pts)
        p.plot(deg, ct, "o", ms=5, color=col, mec="white", mew=0.8)
        th = np.linspace(1.0, max(deg), 30)
        bem = [rotor_hover(int(blades), 0.762, lambda x: 0.0508, lambda x, t=t: np.radians(t), 100.0,
                           lambda al, x, m: (5.75 * al, 0.01), tip_loss=True, root=5.0 / 30.0).ct for t in th]
        p.plot(th, bem, color=col)
        label_end(p, th, bem, "Knight & Hefner, %s blades" % blades)
    rows = [r for r in csv.reader(open(os.path.join(ROOT, "data", "literature", "caradonna_tung1981_hover.csv")))
            if r and not r[0].startswith("#") and r[0] != "collective_deg"]
    p.plot([float(r[0]) for r in rows], [float(r[2]) for r in rows], "D", ms=5, color=THIRD, mec="white", mew=0.8)
    R = 1.143
    th = np.linspace(2.0, 12.0, 30)
    bem = [rotor_hover(2, R, lambda x: R / 6.0, lambda x, t=t: np.radians(t), 150.0 / R,
                       lambda al, x, m: (5.73 * al, 0.01), tip_loss=True, root=0.2).ct for t in th]
    p.plot(th, bem, color=THIRD)
    label_end(p, th, bem, "Caradonna & Tung")
    p.set(xlabel="collective pitch, deg", ylabel="C_T = T / ρπR²(ΩR)²", xlim=(0, 17),
          title="BEMT (lines) on measured hovering rotors (points)")
    # early squaring
    p = ax[1, 1]
    path = os.path.join(ROOT, "data", "local", "aero", "squaring_loss.json")
    if os.path.exists(path):
        res = json.load(open(path))
        kq, kl = zip(*res["kleshnev"])
        p.plot(np.array(kq) * 100, kl, "o-", color=INK, lw=1.2, ms=5, label="Kleshnev's chart (Southampton calc.)")
        for boat, col in (("eight", CR06), ("single", BR24)):
            for stall, ls in (("measured", "-"), ("ortiz", "--")):
                rows = res[boat]["%s_wind_0" % stall]["rows"]
                x = [100 * r["q"] for r in rows]
                y = [r["loss_pct"] for r in rows]
                p.plot(x, y, color=col, ls=ls, lw=2.0 if ls == "-" else 1.2)
                if stall == "measured":
                    label_end(p, x, y, "model, %s" % ("eight (approx.)" if boat == "eight" else "single [BR24]"))
            rows = res[boat]["measured_wind_5"]["rows"]
            p.plot([100 * r["q"] for r in rows], [r["loss_pct"] for r in rows], color=col, ls=":", lw=1.2)
        p.text(104, 0.15, "dotted: 5 m/s headwind\ndashed: Ortiz bracket", fontsize=7.5, color=INK2)
        p.legend(fontsize=7.5, loc="upper left")
    p.set(xlabel="share of the recovery rowed square, %", ylabel="boat-speed loss, %", xlim=(0, 140), ylim=(0, 4.0),
          title="Early squaring's cost against Kleshnev's chart")
    save(fig, "oar_air_verification.png")


GROUPS = {"coxing": (fig_call_power, fig_push_buildup), "overview": (fig_coupled_system,), "courses": (fig_charles_reach,), "hull": (fig_resistance,), "muscles": (fig_strength, fig_passive, fig_hip_stroke), "blade": (fig_blade_law,), "body": (fig_generated_stroke, fig_trunk_taper), "validation": (fig_ladder, fig_ladder_history), "air": (fig_oar_air,)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", choices=sorted(GROUPS), default=None)
    a = ap.parse_args()
    for g, fns in GROUPS.items():
        if a.only in (None, g):
            for fn in fns:
                fn()


if __name__ == "__main__":
    main()
