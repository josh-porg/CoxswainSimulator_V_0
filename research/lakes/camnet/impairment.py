"""How much a given visibility costs a rowing practice: a soft scale from 0 (none) to 1 (no practice), not a fog yes/no.

    .venv/Scripts/python.exe research/lakes/camnet/impairment.py        (prints the scale, draws practice_impairment.png)

Why (user, 2026-12-10): the target should be fog that impedes visibility for about 10 minutes or longer, as a soft
threshold, shaped by what fog does to shells on a lake: once it is dense, crews steer by GPS, boats risk collision,
and a fleet cannot stay in visual contact; below about 30 m practice is not effective. The WMO fog line (1 km) that the
earlier label used is far above anything that changes a practice.

The scale is a weighted sum of four soft steps in visibility V, one per consequence:
  30 m    weight 0.50  practice is not effective (the user's own floor). Check: two shells closing head-on, each needing
                       v t + v^2/(2a) to stop (t = 3 s to see, call and react; a = 0.25 m/s2, an eight holding water
                       from 5 m/s in about three lengths), can both stop inside 30 m only below about 2 m/s: a paddle.
  110 m   weight 0.20  no room to stop for an oncoming shell at practice speed (4.5 m/s: 2 x (13.5 + 40.5) = 108 m)
  200 m   weight 0.20  boats and the coaching launch lose sight of each other (a fleet spread over a few hundred metres)
  400 m   weight 0.10  shore and landmarks gone from the rowing line: steering by GPS. Club launch rules sit here or
                       above (400 m and 500 m in two clubs' written rules; one guide says 100 yards to shore).
Each step is 1 / (1 + (V/V0)^4): half at V0, 6% at twice V0, 94% at half V0.
ASSUMED, not fitted (calibration register): the weights, t and a, the fleet and shore distances. Change them here.

Duration: `sustained` is a soft minimum (power mean, exponent -4) over a window of at least 10 minutes, so a patch
that lasts one reading counts for little and fog that holds counts in full; nothing switches at exactly 10 minutes.

What the sensors can say: airports' automatic reports stop at "under 1/4 mile" (400 m), so on this scale an airport
can only say 0.06 or more; M14 is the value used for that bin (the mix of finer reports at the one airport with
observers). Cameras: `camera_visibility` turns the far-to-near sharpness ratio (over the camera's clear reference)
into a visibility by Koschmieder's law with an ASSUMED 200 m between the far and near bands, until the cameras are
calibrated against the airports' sensors.
"""
import math, os

import numpy as np

STEPS = ((30.0, 0.50, "practice not effective"), (110.0, 0.20, "cannot stop for an oncoming shell at practice speed"),
         (200.0, 0.20, "fleet and launch out of sight of each other"), (400.0, 0.10, "shore gone: steering by GPS"))
SHARP = 4.0
T_REACT, DECEL = 3.0, 0.25                                   # s, m/s2 (assumed)
WINDOW_MIN, SOFT_P = 10.0, -4.0
MILE = 1609.344
M14 = 0.10                                                   # "under 1/4 mile": mean of the scale over SEA's finer reports below 1/4 mile, 2018-2026


def impairment(v_m):
    """Practice impairment in [0, 1] for visibility in metres (array or number; NaN stays NaN)."""
    v = np.maximum(np.asarray(v_m, float), 1.0)
    return sum(w / (1.0 + (v / v0) ** SHARP) for v0, w, _ in STEPS)


def sight_needed(speed, head_on=True):
    """Metres of sight a shell needs to stop for a hazard (head_on: another shell doing the same)."""
    return (2 if head_on else 1) * (speed * T_REACT + speed ** 2 / (2 * DECEL))


def safe_speed(v_m, head_on=True):
    """The fastest speed at which sight_needed fits inside the visibility."""
    d = np.asarray(v_m, float) / (2 if head_on else 1)
    return DECEL * (-T_REACT + np.sqrt(T_REACT ** 2 + 2 * d / DECEL))


def sustained(I, step_min, window_min=WINDOW_MIN, p=SOFT_P):
    """Soft minimum of a regularly sampled impairment series over the last window_min minutes (last axis).
    NaN anywhere in a window gives NaN. With 10-minute frames this is two consecutive frames."""
    I = np.asarray(I, float); n = max(2, int(round(window_min / step_min)) + 1); x = np.maximum(I, 1e-3) ** p; acc = x.copy()
    for k in range(1, n):
        sh = np.full_like(x, np.nan); sh[..., k:] = x[..., :-k]; acc = acc + sh
    out = (acc / n) ** (1.0 / p)
    return np.where(out <= 1.2e-3, 0.0, out)


def from_miles(vsby, automatic_floor=True):
    """Impairment from an airport report's visibility in statute miles. 0.25 at an automatic station means under 1/4 mile."""
    v = np.asarray(vsby, float); I = impairment(np.where(v <= 0, 50.0, v * MILE))
    return np.where(automatic_floor & (np.abs(v - 0.25) < 0.01), M14, I)


def camera_visibility(rel, span_m=200.0):
    """Koschmieder: the far band's contrast falls as exp(-3.912 d / V); rel = far-to-near sharpness over its clear value."""
    r = np.clip(np.asarray(rel, float), 1e-4, 0.999)
    return 3.912 * span_m / -np.log(r)


def figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = np.logspace(math.log10(8), math.log10(3000), 400); fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
    ax.axvspan(8, 400, color="#f1efe8", lw=0); ax.text(390, 0.93, "shaded: airports' automatic reports cannot\ntell these apart (all read \"under 1/4 mile\")", fontsize=7.5, color="#6b6b6b", va="top", ha="right")
    ax.plot(v, impairment(v), color="#1f5fa8", lw=2)
    for v0, w, name in STEPS:
        y = float(impairment(v0)); ax.plot([v0], [y], "o", color="#1f5fa8", ms=5, mec="white", mew=1.5)
        ax.annotate("%d m: %s" % (v0, name), (v0, y), xytext=(8, 6), textcoords="offset points", fontsize=8, color="#222222")
    for x, xt, lab in ((91, 91, "100 yd\n(one club guide)"), (400, 447, "400-500 m\n(club launch rules)"), (500, None, ""), (1000, 1150, "1 km\n(WMO fog line)")):
        ax.axvline(x, color="#b8b8b8", lw=0.8, ls=(0, (2, 3)))
        if xt:
            ax.text(xt, -0.115, lab, fontsize=7, color="#6b6b6b", ha="center", va="top")
    ax.set_xscale("log"); ax.set_xlim(8, 3000); ax.set_ylim(0, 1.02); ax.set_xticks([10, 30, 100, 300, 1000, 3000]); ax.set_xticklabels(["10 m", "30 m", "100 m", "300 m", "1 km", "3 km"])
    ax.set_ylabel("practice impairment (0 none, 1 no practice)"); ax.set_xlabel("visibility", labelpad=26)
    ax.set_title("What fog costs a rowing practice, by visibility", loc="left", fontsize=11, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    for v in (10, 20, 30, 50, 60, 100, 150, 200, 300, 400, 500, 800, 1000, 1600):
        print("%5d m  impairment %.3f   head-on safe speed %.1f m/s" % (v, impairment(v), safe_speed(v)))
    print("sight needed head-on at 4.5 m/s: %.0f m; at 2.1 m/s: %.0f m" % (sight_needed(4.5), sight_needed(2.1)))
    print("under 1/4 mile ->", M14, "; 1/8 mile ->", round(float(impairment(0.125 * MILE)), 3), "; 1/2 mile ->", round(float(impairment(0.5 * MILE)), 3))
    x = np.array([0, 0, .8, 0, 0, .8, .8, .8, 0, 0.0]); print("sustained (10-min frames):", np.round(sustained(x, 10), 2))
    out = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "local", "camnet", "practice_impairment.png"))
    figure(out); print(out)
