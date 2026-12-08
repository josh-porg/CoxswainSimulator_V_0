"""The still-air audit against Day, Campbell, Clelland & Cichowicz (2011), Proc. IMechE Part M 225(3):282-294.

A full-scale single was towed steadily in the Kelvin Hydrodynamics Laboratory tank (water depth 2.15 m) with no
rower: the measured total is water drag plus the bare hull's still air, which is negligible. Their Fig. 11(b) plots
the total resistance coefficient C_T = R_T / (0.5 rho V^2 S) for free transition and with studs at 400 mm, and their
friction line C_F(1+k) with 1+k = 1.012 from a Prohaska test (Fig. 11a). The hull (Table 1): waterline length
7.937 m, wetted area 2.340 m^2, displacement 118.4 kg.

1. Digitise Fig. 11(b) by marker colour (free-transition diamonds, orange; studded hexagons, blue; the friction line,
   red) from the figure image extracted from the PDF.
2. Infer the tank's water viscosity from their friction line (ITTC-1957 with 1+k = 1.012): no temperature is printed.
3. Compare with the research single, by the simulator's own hull_resistance at its equilibrium waterline, at the
   tank's depth and in deep water, as coefficients on each hull's own wetted area.

    python research/hull/day2011_tank_audit.py [path/to/fig11.png]

Writes data/literature/day2011_single_scull_ct.csv (the digitised points) and prints the comparison.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
FIG = os.path.join(ROOT, "data", "local", "literature", "day2011_single_scull", "fig11.png")
OUT = os.path.join(ROOT, "data", "literature", "day2011_single_scull_ct.csv")

L_WL, S_DAY, DISP_DAY, K_DAY, DEPTH = 7.937, 2.340, 118.4, 0.012, 2.15


def calibration(img):
    """Pixel -> data maps for panel (b) from its gridlines: the plot frame and the labelled ticks.

    Panel (b) spans 1.75-4.25 m/s and 0.0025-0.0035. The frame's left/right and top/bottom edges are the longest dark
    runs in the lower half of the image."""
    g = img[..., :3].mean(axis=2)
    h = g.shape[0]
    lower = g[h // 2:]
    dark = lower < 60
    rows = np.where(dark.sum(axis=1) > 0.6 * dark.shape[1])[0] + h // 2
    cols = np.where(dark.sum(axis=0) > 0.25 * dark.shape[0])[0]
    top, bottom = rows.min(), rows.max()
    left, right = cols.min(), cols.max()
    fx = lambda px: 1.75 + (px - left) / (right - left) * 2.5
    fy = lambda py: 0.0035 - (py - top) / (bottom - top) * 0.0010
    return fx, fy, (top, bottom, left, right)


def blobs(mask, min_px=30):
    """Centroids of connected marker outlines (4-connected labelling without scipy)."""
    lab = np.zeros(mask.shape, int)
    out, n = [], 0
    for y, x in zip(*np.nonzero(mask)):
        if lab[y, x]:
            continue
        n += 1
        stack, pts = [(y, x)], []
        lab[y, x] = n
        while stack:
            cy, cx = stack.pop()
            pts.append((cy, cx))
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    yy, xx = cy + dy, cx + dx
                    if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1] and mask[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n
                        stack.append((yy, xx))
        if len(pts) >= min_px:
            p = np.array(pts)
            out.append((p[:, 1].mean(), p[:, 0].mean(), len(pts)))
    return out


def digitise(path=FIG):
    import matplotlib.image as mpimg
    img = mpimg.imread(path)
    if img.dtype != np.uint8:
        img = (img * 255).astype(int)
    fx, fy, (top, bottom, left, right) = calibration(img)
    r, g, b = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    inside = np.zeros(r.shape, bool)
    inside[top + 2:bottom - 1, left + 2:right - 1] = True
    legend_bottom = top + int(0.17 * (bottom - top))            # the legend box across the top of the panel
    inside[:legend_bottom] = False
    orange = inside & (r > 200) & (g > 90) & (g < 190) & (b < 90)
    blue = inside & (b > 120) & (r < 110) & (g < 110)
    red = inside & (r > 180) & (g < 70) & (b < 70)
    pts = []
    for name, m in (("free", orange), ("studs400", blue)):
        for x, y, n in blobs(m):
            pts.append((name, round(fx(x), 3), round(fy(y), 6)))
    # the friction line: mean red row per column
    cols = np.where(red.any(axis=0))[0]
    line = [(round(fx(c), 3), round(fy(np.nonzero(red[:, c])[0].mean()), 6)) for c in cols[::10]]
    return sorted(pts), line


def ittc(re):
    return 0.075 / (np.log10(re) - 2.0) ** 2


def infer_viscosity(line):
    """nu such that ITTC-1957 x 1.012 on L_WL matches their plotted friction line (least squares)."""
    v = np.array([p[0] for p in line]); c = np.array([p[1] for p in line])
    nus = np.linspace(0.9e-6, 1.4e-6, 501)
    err = [np.sum((ittc(v * L_WL / nu) * (1 + K_DAY) - c) ** 2) for nu in nus]
    return nus[int(np.argmin(err))]


def research_ct(speeds, depth):
    sys.path.insert(0, os.path.join(ROOT, "research", "docs"))
    from model_figures import resistance_breakdown
    r, boat, props = resistance_breakdown(speeds, depth=depth)
    q = 0.5 * boat.water.density * np.asarray(speeds) ** 2 * props.wetted_area
    return {k: r[k] / q for k in ("shape", "viscous", "wave")}, boat, props


def main(path=FIG):
    pts, line = digitise(path)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# Day, Campbell, Clelland & Cichowicz 2011, Proc IMechE M 225:282, Fig 11(b), digitised by "
                    "research/hull/day2011_tank_audit.py; C_T on static wetted area 2.340 m^2; tank depth 2.15 m"])
        w.writerow(["series", "speed_m_s", "C_T"])
        w.writerows(pts)
        for v, c in line:
            w.writerow(["friction_line_1.012", v, c])
    free = [(v, c) for s, v, c in pts if s == "free"]
    print("digitised: %d free-transition, %d studded points; friction line %d samples -> %s"
          % (len(free), sum(s == "studs400" for s, _, _ in pts), len(line), os.path.relpath(OUT, ROOT)))
    nu = infer_viscosity(line)
    print("tank viscosity from their friction line: nu = %.3e m^2/s (about %.0f C fresh water)"
          % (nu, np.interp(nu, [1.004e-6, 1.139e-6, 1.307e-6], [20, 15, 10])))
    v = np.array([p[0] for p in free]); ct = np.array([p[1] for p in free])
    cf = ittc(v * L_WL / nu)
    cw_meas = ct - cf * (1 + K_DAY)
    shallow, boat, props = research_ct(v, DEPTH)
    deep, _, _ = research_ct(v, float("inf"))
    print("research single: displacement %.1f kg, wetted %.3f m^2; tank hull %.1f kg, %.3f m^2"
          % (props.volume * boat.water.density, props.wetted_area, DISP_DAY, S_DAY))
    print("\n  V    | measured C_T  C_W(=C_T-C_F(1+k)) | research C_T (h 2.15)  visc  wave  shape | ratio | C_T deep")
    rows = []
    for i in np.argsort(v):
        m = shallow["viscous"][i] + shallow["wave"][i] + shallow["shape"][i]
        d = deep["viscous"][i] + deep["wave"][i] + deep["shape"][i]
        rows.append((v[i], ct[i], m))
        print("  %.2f |  %.5f      %.5f            |  %.5f            %.5f %.5f %.5f | %.3f | %.5f"
              % (v[i], ct[i], cw_meas[i], m, shallow["viscous"][i], shallow["wave"][i], shallow["shape"][i],
                 m / ct[i], d))
    rows = np.array(rows)
    print("\nresearch / measured C_T: mean %.3f, range %.3f-%.3f over %.2f-%.2f m/s"
          % (np.mean(rows[:, 2] / rows[:, 1]), np.min(rows[:, 2] / rows[:, 1]), np.max(rows[:, 2] / rows[:, 1]),
             rows[:, 0].min(), rows[:, 0].max()))


if __name__ == "__main__":
    main(*sys.argv[1:])
