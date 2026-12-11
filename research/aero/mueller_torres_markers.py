"""Every plotted marker of Mueller & Torres's report Fig. A.41 (C_L) and A.42 (C_D) -- thin rectangular plates,
Re 1e5 -- found on the report's own scan by the ``markertrace`` package (template matching and series tracing; its
accuracy is verified on synthetic figures of known data, markertrace/tests/test_synthetic.py). Nothing is read by eye.

* Image: the 1-bit scan embedded in the PDF (2416 x 3316 px, ~300 dpi), at native resolution.
* Axes: each panel's gridlines found on the scan and fitted straight (residual printed, ~0.004 in C, 0.12 deg).
* Templates: the seven legend markers, cut from the figure's own legend.
* Tracing: every series is measured at ~1 deg steps, so each 1-deg column holds at most one of its markers; per
  column the best template-score peaks are candidates, and a second-order Viterbi search picks one per column (or a
  gap) maximising the summed scores minus a capped-curvature and a spacing penalty. The two inverted-triangle series
  (AR 0.5, AR 1.0) are traced jointly and told apart by which is higher at 15 deg (AR 1.0, in both figures). Shapes
  are traced most-distinct first; each traced series' ink is then marked unknown ("explained away") so later series
  neither borrow nor are penalised by it; a second pass fills columns left empty with all other series explained.
* C_D markers are searched within 0.25 deg of the same series' C_L marker (one measurement, one angle) and paired.
* A candidate scoring below 0.30 is never taken: a gap is reported instead of a guess.

The round-marker series (circle AR 1.5, diamond AR 1.75, hexagon AR 2.0) are traced only so that their ink is
explained away, and not written: past their stall the three are drawn on top of each other (C_L) or overlapping
(C_D), and no C_D candidate clears the floor.

    python -I research/aero/mueller_torres_markers.py data/local/literature/mueller_torres_low_ar_wings/paper.pdf

writes data/literature/mueller_torres_rect_markers.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import markertrace as mt

PAGE = 112                                   # 0-based page holding both figures (one embedded 1-bit scan)
LEGEND = (1455, 870, 1565, 1220)            # the marker column of the C_L legend (text excluded)
NAMES = ["down", "square", "down_dup", "up", "circle", "diamond", "hex"]
#: Panels on the page (native px): plot box (x0, y0, x1, y1), regions that are not data (legends), gridline values.
PANELS = {
    "cl": dict(box=(548, 425, 1830, 1295), ignore=[(1440, 875, 1760, 1250)],
               y=[1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5], x=[-10, 0, 10, 20, 30, 40, 50]),
    "cd": dict(box=(540, 1820, 1830, 2688), ignore=[(590, 1825, 905, 2195)],
               y=[1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.0], x=[-10, 0, 10, 20, 30, 40, 50]),
}
ROUND_RIVALS = ("square", "up", "down")      # a round template must out-score these on the same ink
SERIES = [
    mt.Series("AR 1.0", "down", (12, 49), rank=0),
    mt.Series("AR 0.5", "down", (12, 49), rank=1),
    mt.Series("AR 0.75", "square", (12, 49)),
    mt.Series("AR 1.25", "up", (12, 40)),
    mt.Series("AR 1.75", "diamond", (12, 40), must_beat=ROUND_RIVALS),
    mt.Series("AR 1.5", "circle", (12, 40), must_beat=ROUND_RIVALS),
    mt.Series("AR 2.0", "hex", (12, 40), must_beat=ROUND_RIVALS),
]
ORDER = ["down", "square", "up", "diamond", "circle", "hex"]     # most distinct first
WRITTEN = ("AR 0.5", "AR 0.75", "AR 1.0", "AR 1.25")
PARAMS = mt.Params(step=1.0, label_x=15.0)
OUT = Path("data/literature/mueller_torres_rect_markers.csv")


def trace(pdf):
    """``(ink, {panel: (Panel, Result)})`` -- both figures traced, C_D anchored on C_L."""
    ink = mt.pdf_scan(pdf, PAGE)
    tmpls = mt.from_legend(ink, LEGEND, NAMES, size=(12, 30))
    out = {}
    for name, q in PANELS.items():
        axes = mt.Axes.from_gridlines(ink, q["box"], q["x"], q["y"], min_separation=30)
        print("%s: gridline fit residual %.4f (value), %.3f deg" % (name, axes.y.residual, axes.x.residual))
        panel = mt.Panel(ink, q["box"], axes, tmpls, ignore=q["ignore"])
        res = panel.trace(SERIES, ORDER, PARAMS, anchor=out["cl"][1] if "cl" in out else None)
        print(res.summary())
        out[name] = (panel, res)
    return ink, out


def main(pdf):
    _ink, out = trace(pdf)
    cl, cd = out["cl"][1], out["cd"][1]
    rows = []
    for s in WRITTEN:
        for p in cl.points[s]:
            q = min(cd.points[s], key=lambda o: abs(o.x - p.x), default=None)
            if q is None or abs(q.x - p.x) > PARAMS.anchor_tol:
                print("  %s: C_L marker at %.2f deg has no C_D marker within %g deg -- not written"
                      % (s, p.x, PARAMS.anchor_tol))
                continue
            rows.append((float(s[3:]), 0.5 * (p.x + q.x), p.y, q.y, p.score, q.score))
    head = ("# Mueller & Torres (Univ. Notre Dame / NRL report N00173-98-C-2025) Fig. A.41 (C_L) and A.42 (C_D): thin\n"
            "# rectangular plates, Re 1e5. Every plotted marker, found on the report's own scan by template matching\n"
            "# and series tracing (research/aero/mueller_torres_markers.py with the markertrace package; nothing read\n"
            "# by eye); C_L and C_D markers of one series paired within 0.25 deg. Axis fit residual 0.004 in C, 0.12 deg.\n"
            "# score_cl / score_cd: template fit of each marker (1 = a clean marker; never below 0.30).\n"
            "# AR 1.5-2.0 (round markers) not written: drawn on top of each other past stall, no confident C_D.\n")
    rows.sort()
    OUT.write_text(head + "ar,alpha_deg,cl,cd,score_cl,score_cd\n"
                   + "".join("%g,%.2f,%.4f,%.4f,%.2f,%.2f\n" % r for r in rows), encoding="utf-8")
    print("->", OUT, len(rows), "rows")
    return rows


if __name__ == "__main__":
    main(sys.argv[1])
