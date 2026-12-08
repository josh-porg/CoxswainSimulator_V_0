"""Bober, Kulig, Burnfield & Pietraszewski (2002), Acta Bioeng Biomech 4(2):49-61: torque against joint angle, from
the figure, because the printed polynomials (their Table 1) do not reproduce their own Fig. 2.

22 men (179 +/- 7 cm, 79 +/- 15 kg), Merac dynamometer, concentric isokinetic at 1 rad/s, each subject normalised to
his own peak, ensemble-averaged, renormalised to peak 100 %.

- Shoulder extension (Fig. 2d): seated, trunk strapped, elbow extended; 0 deg = arm along the trunk, flexion positive;
  data -45 to 120 deg (ends at -60 and 140 excluded as acceleration); peak at 90 deg.
- Hip extension (Fig. 2h): supine, knee flexed 80 deg, pelvis stabilised; 0 deg = neutral, flexion positive;
  data 10 to 90 deg; peak at 70 deg.

The figure is the raster embedded in the PDF (680 x 1063 px). Each panel is calibrated on its own axes: the x-axis
line is 0 %, the "100" tick is 100 %, and the angle labels (read at their centres, +/- 2 px ~ +/- 2 deg) set x. The
curve is the centre of the dark pixels in each column, skipping long vertical runs (the y axis).

    python research/crew/digitise_bober2002.py [fig2.png]

Writes data/literature/bober2002_torque_angle.csv.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "data", "local", "literature", "actabio2002_shoulder_torque", "fig2.png")
OUT = os.path.join(ROOT, "data", "literature", "bober2002_torque_angle.csv")

# panel origin in the figure (px), y of 0 % and 100 %, two angle labels (px, deg), data range (deg)
PANELS = {
    "shoulder_extension": dict(origin=(340, 250), y0=211, y100=92, xa=(160, 0.0), xb=(284, 120.0),
                               data=(-45, 120), printed=(61.41, 0.72, -0.001, -0.00002)),
    # the hip panel's angle labels sit about 20 px left of its curve (read on them the curve spans 1-83 deg against
    # the stated 10-90): x is set from the curve's own ends at the data's 10 and 90 deg, which puts the peak at the
    # stated 70 deg
    "hip_extension_knee80": dict(origin=(340, 780), y0=211, y100=92, ends=True, cols=(119, 300),
                                 data=(10, 90), printed=None),   # Table 1's quartic is garbled in print
}


def trace(img, p):
    g = img[..., :3].mean(axis=2)
    ox, oy = p["origin"]
    sub = g[oy:oy + 280, ox:ox + 340] < 0.45
    pct = lambda py: (p["y0"] - py) * 100.0 / (p["y0"] - p["y100"])
    cols = []
    for c in range(*p.get("cols", (0, sub.shape[1]))):
        rows = np.nonzero(sub[p["y100"] - 12:p["y0"] - 5, c])[0] + p["y100"] - 12
        if 0 < len(rows) <= 12 and rows.max() - rows.min() <= 12:
            cols.append((c, pct(rows.mean())))
    cols = np.array(cols)
    if p.get("ends"):
        lo, hi = cols[:, 0].min(), cols[:, 0].max()
        ang = lambda px: p["data"][0] + (px - lo) * (p["data"][1] - p["data"][0]) / (hi - lo)
    else:
        (xa, aa), (xb, ab) = p["xa"], p["xb"]
        ang = lambda px: aa + (px - xa) * (ab - aa) / (xb - xa)
    a = ang(cols[:, 0])
    keep = (a >= p["data"][0] - 3) & (a <= p["data"][1] + 3)
    return np.column_stack([a[keep], cols[keep, 1]])


def main(path=FIG):
    import matplotlib.image as mpimg
    img = mpimg.imread(path)
    rows = []
    for name, p in PANELS.items():
        pts = trace(img, p)
        coef = np.polyfit(pts[:, 0], pts[:, 1], 4)
        grid = np.arange(p["data"][0], p["data"][1] + 0.1, 5.0)
        fine = np.linspace(*p["data"], 801)
        scale = 100.0 / np.polyval(coef, fine).max()    # the authors' renormalisation: peak 100 % (the trace reads
        fit = np.polyval(coef, grid) * scale            # ~1.4 % high, one pixel at the "100" tick)
        res = pts[:, 1] - np.polyval(coef, pts[:, 0])
        print("%s: %d traced px, angle %.0f..%.0f deg, quartic residual rms %.2f %%; traced peak %.1f %% at %.0f deg"
              % (name, len(pts), pts[:, 0].min(), pts[:, 0].max(), res.std(), 100 / scale,
                 fine[np.argmax(np.polyval(coef, fine))]))
        for a, f in zip(grid, fit):
            line = "  %5.0f deg  %5.1f %%" % (a, f)
            if p["printed"]:
                c0, c1, c2, c3 = p["printed"]
                line += "   printed cubic %5.1f %%" % (c0 + c1 * a + c2 * a ** 2 + c3 * a ** 3)
            print(line)
            rows.append((name, a, round(f, 1)))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# Bober, Kulig, Burnfield & Pietraszewski 2002, Acta Bioeng Biomech 4(2):49-61, Fig. 2d/2h, "
                    "digitised by research/crew/digitise_bober2002.py; % of peak, isokinetic 1 rad/s, 22 men; "
                    "shoulder: 0 = arm along trunk, flexion +; hip: knee flexed 80 deg, pelvis stabilised, flexion +"])
        w.writerow(["motion", "angle_deg", "torque_pct_of_peak"])
        w.writerows(rows)
    print("->", os.path.relpath(OUT, ROOT))


# --- Fig. 1: the measured ensemble means and SDs in N m (one limb), from the box plots -------------------------------
FIG1 = os.path.join(ROOT, "data", "local", "literature", "actabio2002_shoulder_torque", "fig1.png")
OUT1 = os.path.join(ROOT, "data", "literature", "bober2002_measured_torque.csv")
# panel crop in fig1.png (rows as fractions of the height, right-hand column), the frame's top/bottom values, angles
FIG1_PANELS = {
    "shoulder_extension": dict(rows=(0.25, 0.50), top=100.0, bottom=10.0,
                               angles=[-45, -30, -15, 0, 15, 30, 45, 60, 75, 90, 105, 120]),
    "hip_extension_knee80": dict(rows=(0.74, 1.00), top=320.0, bottom=40.0,
                                 angles=[10, 20, 30, 40, 50, 60, 70, 80, 90]),
}


def _runs(idx):
    """Group consecutive integers; return the group means."""
    if len(idx) == 0:
        return []
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 1:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    return [float(np.mean(g)) for g in groups]


def box_plot_means(img, p):
    g = img[..., :3].mean(axis=2)
    H, W = g.shape
    sub = g[int(H * p["rows"][0]):int(H * p["rows"][1]), W // 2:] < 0.5
    # the frame: the longest dark rows (top, bottom) and columns (left, right)
    rs = sub.sum(axis=1); cs = sub.sum(axis=0)
    frows = np.where(rs > 0.5 * rs.max())[0]; fcols = np.where(cs > 0.5 * cs.max())[0]
    top, bottom, left, right = frows.min(), frows.max(), fcols.min(), fcols.max()
    val = lambda r: p["top"] - (r - top) * (p["top"] - p["bottom"]) / (bottom - top)
    inner = sub[top + 3:bottom - 2, left + 3:right - 2]
    # the plots' categorical axis puts the n categories at k / (n + 1) of the frame's width (k = 1..n); in inner
    # coordinates (3 px inside the frame)
    n = len(p["angles"])
    whisk = [(right - left) * k / (n + 1.0) - 3 for k in range(1, n + 1)]
    out = []
    for cx in whisk:
        c0, c1 = int(cx) - 12, int(cx) + 13
        band = inner[:, max(c0, 0):c1]
        edges = _runs(np.where(band.sum(axis=1) >= 11)[0])
        if len(edges) < 4:
            continue
        cap_t, box_t, box_b, cap_b = edges[0], edges[1], edges[-2], edges[-1]
        out.append((val((box_t + box_b) / 2 + top + 3), (val(cap_t + top + 3) - val(cap_b + top + 3)) / 2,
                    (val(box_t + top + 3) - val(box_b + top + 3)) / 2))
    return out


def main_fig1(path=FIG1):
    import matplotlib.image as mpimg
    img = mpimg.imread(path)
    rows = []
    for name, p in FIG1_PANELS.items():
        got = box_plot_means(img, p)
        print("%s: %d bars found (expected %d)" % (name, len(got), len(p["angles"])))
        if len(got) != len(p["angles"]):
            continue
        for a, (m, sd, se) in zip(p["angles"], got):
            print("  %5d deg  mean %6.1f N m  SD %5.1f  SE %4.1f (SE x sqrt(22) = %4.1f)" % (a, m, sd, se, se * 22 ** 0.5))
            rows.append((name, a, round(m, 1), round(sd, 1), round(se, 1)))
    with open(OUT1, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# Bober et al. 2002 Fig. 1d/1h, measured ensemble means, one limb, isokinetic 1 rad/s, 22 men; "
                    "digitised by research/crew/digitise_bober2002.py (box midpoints; SD from the whisker caps)"])
        w.writerow(["motion", "angle_deg", "mean_Nm", "sd_Nm", "se_Nm"])
        w.writerows(rows)
    print("->", os.path.relpath(OUT1, ROOT))


if __name__ == "__main__":
    main(*sys.argv[1:])
    main_fig1()
