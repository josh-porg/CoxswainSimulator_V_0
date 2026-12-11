"""Extract Ortiz, Rival & Wood (2015, Energies 8:2438) Fig. 4c -- the free-stream normal coefficient of thin
rectangular plates, AR 0.4-9 -- from the vector graphics of the published PDF, so the table is exact, not read by eye.

Each series is identified by its legend marker: + (AR 0.4), o (0.6), * (1.0, drawn as + and x overlaid), filled
circle (1.6), x (2.5), square (3.6), diamond (6.0), star (9.0). Axes are calibrated on the plot's own tick marks
(0..90 deg, 0..1.2). Points at 0 deg are the authors' set-up offsets (their text: C_L "should be zero") and are kept
as printed.

    python -I research/aero/ortiz_fig4c_extract.py data/local/literature/ortiz2015_flat_plates_small_ar/paper.pdf

writes data/literature/ortiz2015_fig4c_cn.csv.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

ANGLES = (0, 25, 35, 40, 45, 50, 55, 60, 70, 80, 90)
#: Table 2 of the paper: nominal AR in the legend -> the plate's measured AR.
AR_TABLE = {"0.4": 0.4, "0.6": 0.6, "1.0": 1.0, "1.6": 1.66, "2.5": 2.48, "3.6": 3.58, "6.0": 6.0, "9.0": 9.0}
#: Each panel of their Fig. 4 on page 7: the plot frame (pt) and the x of the 0 and 90 deg ticks and y of the 0 and
#: 0.6 ticks (pt), located on the plot's own tick marks.
PANELS = {"c": dict(plot=(89.0, 551.0, 294.0, 713.0), x0=90.36, x90=273.18, y0=692.46, y06=632.16),   # C_N
          "a": dict(plot=(89.0, 350.0, 294.0, 512.0), x0=90.30, x90=272.52, y0=491.04, y06=430.74),   # C_L
          "b": dict(plot=(338.0, 350.0, 543.0, 512.0), x0=339.06, x90=521.70, y0=491.04, y06=430.74)}  # C_D
X0, X90, Y0, Y06 = (PANELS["c"][k] for k in ("x0", "x90", "y0", "y06"))


def deg(x, panel="c"):
    q = PANELS[panel]
    return (x - q["x0"]) / (q["x90"] - q["x0"]) * 90.0


def cn(y, panel="c"):
    q = PANELS[panel]
    return (q["y0"] - y) / (q["y0"] - q["y06"]) * 0.6


def extract(pdf, panel="c"):
    """``{nominal AR: {angle: [values]}}`` read off one panel of Fig. 4 (``c`` C_N, ``a`` C_L, ``b`` C_D)."""
    import fitz
    page = fitz.open(pdf)[6]
    PLOT = PANELS[panel]["plot"]
    strokes = []                                # (orientation, centre) of each short marker stroke
    shapes = collections.defaultdict(list)      # kind -> centres
    for d in page.get_drawings():
        r = d["rect"]
        kinds = "".join(i[0] for i in d["items"])
        if r.x0 < PLOT[0] or r.x1 > PLOT[2] or r.y0 < PLOT[1] or r.y1 > PLOT[3]:
            continue
        c = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        if kinds == "cccc" and d.get("fill") and 1.5 < r.width < 2.0:
            shapes["filled"].append(c)
        if 2.3 < r.width < 3.0 and 2.3 < r.height < 3.6:
            if kinds == "cccc" and not d.get("fill"):
                shapes["circle"].append(c)
            elif kinds == "re":
                shapes["square"].append(c)
            elif kinds == "qu":
                shapes["diamond"].append(c)
            elif kinds == "l" * 10:
                shapes["star"].append(c)
        for it in d["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            dx, dy = b.x - a.x, b.y - a.y
            length = (dx * dx + dy * dy) ** 0.5
            if not 0.3 < length < 3.5 or kinds == "l" * 10:
                continue
            o = "h" if abs(dy) < 0.05 else "v" if abs(dx) < 0.05 else ("D" if abs(dx) > 1.0 else "d")
            strokes.append((o, ((a.x + b.x) / 2, (a.y + b.y) / 2)))
    # A marker's strokes share a centre to ~0.1 pt (markers are 2.8 pt across, so 0.25 pt never joins two of them);
    # '*' is '+' and 'x' drawn at one point.
    near = lambda a, b: abs(a[0] - b[0]) < 0.25 and abs(a[1] - b[1]) < 0.25  # noqa: E731

    def pairs(first, second):
        found = []
        for i, (o1, c1) in enumerate(strokes):
            if o1 != first:
                continue
            for j, (o2, c2) in enumerate(strokes):
                if j != i and o2 == second and near(c1, c2) and not any(near(c1, f) for f in found):
                    found.append(c1)
                    break
        return found

    plus = pairs("h", "v")
    cross = pairs("D", "D")
    for c in plus:
        (shapes["asterisk"] if any(near(c, q) for q in cross) else shapes["plus"]).append(c)
    for c in cross:
        if not any(near(c, q) for q in plus):
            shapes["cross"].append(c)
    names = {"plus": "0.4", "circle": "0.6", "asterisk": "1.0", "filled": "1.6", "cross": "2.5",
             "square": "3.6", "diamond": "6.0", "star": "9.0"}
    out = {}
    for kind, nominal in names.items():
        pts = {}
        for x, y in shapes[kind]:
            a = deg(x, panel)
            k = min(ANGLES, key=lambda t: abs(t - a))
            if abs(k - a) < 0.6:          # legend markers (74-77 deg) are > 0.6 deg from any angle
                pts.setdefault(k, []).append(cn(y, panel))
        out[nominal] = pts
    return out


def main(pdf, dest=Path("data/literature/ortiz2015_fig4c_cn.csv")):
    data = extract(pdf)
    rows = []
    for nominal, pts in data.items():
        for a in ANGLES:
            vals = pts.get(a, [])
            if len(vals) == 1:
                rows.append((AR_TABLE[nominal], a, round(vals[0], 3)))
            elif vals:
                print("AR %s at %d deg: %d markers %s -- check by hand" % (nominal, a, len(vals), vals))
    head = ("# Ortiz, Rival & Wood (2015), Energies 8:2438, Fig. 4c: free-stream normal-force coefficient of thin\n"
            "# rectangular plates (Calgary Environmental Wind Tunnel, 19 m/s, turbulence 3.5 %, Re 1.2-2.1e5 on the\n"
            "# shorter side, t/sqrt(ab) 0.033-0.043, on a NACA 0009 sting of 200 mm chord). Extracted from the PDF's\n"
            "# vector graphics (research/aero/ortiz_fig4c_extract.py); AR is the plate's measured AR (their Table 2).\n"
            "# The 0-deg values are their set-up offsets, kept as printed.\n")
    dest.write_text(head + "ar,alpha_deg,cn\n" + "".join("%g,%d,%.3f\n" % r for r in rows), encoding="utf-8")
    for nominal in data:
        print(nominal, " ".join("%d:%.3f" % (a, data[nominal][a][0]) for a in ANGLES if len(data[nominal].get(a, [])) == 1))
    return rows


if __name__ == "__main__":
    main(sys.argv[1])
