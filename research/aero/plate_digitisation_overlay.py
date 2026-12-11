"""Verification of the digitised flat-plate data: every value the model uses drawn back onto the published figure it
came from, in that figure's own pixels -- its own axes, tick labels and gridlines left as printed -- so a misread
point, a swapped series or a calibration error shows directly against the source.

Each figure is rendered from the PDF held in data/local/literature (the published figures stay out of the public
repo). Data -> pixel uses the figure's own ticks or gridlines (fit residual printed). Rings are the values in the
committed CSVs; the colour key is drawn in the image's corner.

* ortiz_fig4c.png   -- Ortiz, Rival & Wood (2015) Fig. 4c, C_N, vector extraction (ortiz2015_fig4c_cn.csv), plus the
                       table oar_air used before SOURCES sec. 305 (squares), the misreading this check found.
* ortiz_fig4ab.png  -- their Fig. 4a (C_L) and 4b (C_D), extracted the same way: the independent rebuild of 4c.
* winter_fig3.png   -- Winter (1936) NACA TM 798 Fig. 3, c_n, by eye (winter1936_rect_cn.csv).
* mt_a41.png, mt_a42.png -- Mueller & Torres's report Fig. A.41 (C_L) / A.42 (C_D) on the native 1-bit scan: rings
                       = every marker found by template matching (mueller_torres_rect_markers.csv, AR 0.5/0.75/1.0);
                       squares = the by-eye rows for AR 1.25 and 1.5 (mueller_torres_rect_re1e5.csv).

    python -I research/aero/plate_digitisation_overlay.py      -> data/local/aero/overlay/*.png
"""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np

LIT = Path("data/local/literature")
DATA = Path("data/literature")
OUT = Path("data/local/aero/overlay")

#: The table oar_air used before SOURCES sec. 305 (a misreading of Fig. 4c), kept here only to show the misreading.
OLD_ORTIZ = {"old 'AR 0.4'": ((25, 35, 45, 55, 60, 70, 80, 90), (0.66, 0.83, 0.95, 1.00, 1.02, 1.03, 1.05, 1.04)),
             "old 'AR 2.5'": ((25, 35, 45, 50, 55, 60, 70, 80, 90), (0.72, 1.00, 1.20, 1.20, 1.05, 1.05, 1.10, 1.15, 1.14))}

PALETTE = [(215, 25, 28), (253, 141, 60), (44, 123, 182), (26, 150, 65), (123, 50, 148), (1, 102, 94),
           (197, 27, 125), (140, 81, 10)]


def read_csv(path):
    rows = list(csv.reader(line for line in open(path, encoding="utf-8") if not line.startswith("#")))
    return [dict(zip(rows[0], map(float, r))) for r in rows[1:]]


def by_ar(rows, key):
    out = {}
    for r in rows:
        out.setdefault(r["ar"], []).append((r["alpha_deg"], r[key]))
    return out


def font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def page_image(pdf, page, clip_pt, dpi):
    import fitz
    from PIL import Image
    pm = fitz.open(pdf)[page].get_pixmap(clip=fitz.Rect(*clip_pt), dpi=dpi)
    return Image.frombytes("RGB", (pm.w, pm.h), pm.samples)


def draw(img, series, to_px, title, shape="ring", r=11, start=0, key_at=(20, 20)):
    """Rings (or squares) at each data point; a colour key at ``key_at``. ``series``: ``{label: [(x, y)...]}``."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    f = font(max(18, img.width // 70))
    kx, ky = key_at
    d.text((kx, ky), title, fill=(0, 0, 0), font=f)
    ky += int(f.size * 1.5)
    for i, (label, pts) in enumerate(series.items()):
        c = PALETTE[(i + start) % len(PALETTE)]
        for x, y in pts:
            px, py = to_px(x, y)
            box = (px - r, py - r, px + r, py + r)
            (d.ellipse if shape == "ring" else d.rectangle)(box, outline=c, width=3)
        (d.ellipse if shape == "ring" else d.rectangle)((kx, ky, kx + 2 * r, ky + 2 * r), outline=c, width=3)
        d.text((kx + 3 * r, ky - 2), label, fill=c, font=f)
        ky += int(f.size * 1.35)
    return ky


def ortiz(out):
    """Fig. 4 is vector graphics: data -> pt from the plot's own tick marks (pt), then pt -> px exactly."""
    spec = importlib.util.spec_from_file_location("ox", "research/aero/ortiz_fig4c_extract.py")
    ox = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ox)
    pdf = LIT / "ortiz2015_flat_plates_small_ar/paper.pdf"
    dpi = 500
    s = dpi / 72.0
    cn = by_ar(read_csv(DATA / "ortiz2015_fig4c_cn.csv"), "cn")

    def mapper(panel, clip):
        q = ox.PANELS[panel]
        def to_px(a, v):
            x = q["x0"] + a / 90.0 * (q["x90"] - q["x0"])
            y = q["y0"] - v / 0.6 * (q["y0"] - q["y06"])
            return (x - clip[0]) * s, (y - clip[1]) * s
        return to_px

    clip = (50.0, 540.0, 300.0, 740.0)               # Fig. 4c with its tick labels and axis title
    img = page_image(pdf, 6, clip, dpi)
    to_px = mapper("c", clip)
    lab = {"AR %g (extracted)" % k: [p for p in v if p[0] > 0] for k, v in sorted(cn.items())}
    ky = draw(img, lab, to_px, "Ortiz et al. Fig. 4c - rings: extracted C_N", key_at=(int(0.30 * img.width), 20))
    draw(img, {k: list(zip(*v)) for k, v in OLD_ORTIZ.items()}, to_px,
         "squares: table used before sec. 305", shape="square", r=13, start=5, key_at=(int(0.30 * img.width), ky + 10))
    img.save(out / "ortiz_fig4c.png")

    clip = (50.0, 340.0, 548.0, 530.0)               # Fig. 4a and 4b side by side
    img = page_image(pdf, 6, clip, dpi)
    for panel, ext, x0 in (("a", "C_L", 20), ("b", "C_D", int(0.52 * img.width))):
        vals = ox.extract(pdf, panel)
        ser = {"AR %s" % k: [(a, v[0]) for a, v in sorted(pts.items()) if len(v) == 1 and a > 0]
               for k, pts in vals.items()}
        draw(img, ser, mapper(panel, clip), "Fig. 4%s (%s) - rings: extracted" % (panel, ext), r=9, key_at=(x0 + 90, 10))
    img.save(out / "ortiz_fig4ab.png")


def winter(out):
    """Scanned page: data -> px by straight-line fits through the gridlines located on this render."""
    pdf = LIT / "winter1936_short_span_plates/paper.pdf"
    clip, dpi = (315.0, 410.0, 540.0, 735.0), 500
    img = page_image(pdf, 26, clip, dpi)
    # gridlines found on the 500-dpi render of clip (325, 425, ...) pt, shifted to this clip
    dx, dy = (325.0 - clip[0]) * dpi / 72.0, (425.0 - clip[1]) * dpi / 72.0
    xs = np.array([96, 332, 565, 800, 1038, 1275]) + dx
    ys = np.array([1959, 1767, 1581, 1389, 1196, 1007, 820, 628, 439, 253]) + dy
    mx, cx = np.polyfit((0, 10, 20, 30, 40, 50), xs, 1)
    my, cy = np.polyfit((0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8), ys, 1)
    print("Winter gridline fit residual: %.1f px in x, %.1f px in y (1 px = %.3f deg, %.4f c_n)" % (
        np.max(np.abs(mx * np.array((0, 10, 20, 30, 40, 50)) + cx - xs)),
        np.max(np.abs(my * np.arange(0, 1.81, 0.2) + cy - ys)), 1 / mx, -1 / my))
    w = by_ar(read_csv(DATA / "winter1936_rect_cn.csv"), "cn")
    draw(img, {"AR %g (b^2/F; label 1/%g)" % (k, k): v for k, v in sorted(w.items())},
         lambda a, v: (mx * a + cx, my * v + cy), "Winter Fig. 3 - rings: values read", r=12,
         key_at=(int(0.40 * img.width), int(0.62 * img.height)))
    img.save(out / "winter_fig3.png")


#: Close-ups of the dense band: {panel: {tag: (alpha0, alpha1, value0, value1)}}.
BANDS = {"cl": {"a": (11.5, 26.5, 0.55, 1.0), "b": (25.5, 41.0, 0.70, 0.97)},
         "cd": {"a": (11.5, 26.5, 0.12, 0.60), "b": (25.5, 41.0, 0.45, 1.0)}}


def mueller_torres(out):
    """The native 1-bit scan with every traced marker drawn where the tracer placed it, in the series' colour: each
    figure whole at 2x, and the dense band at 5x (a second, inner ring marks a weak marker)."""
    spec = importlib.util.spec_from_file_location("mtm", "research/aero/mueller_torres_markers.py")
    mtm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mtm)
    import markertrace as mt
    ink, per = mtm.trace(LIT / "mueller_torres_low_ar_wings/paper.pdf")
    for panel, name in (("cl", "mt_a41"), ("cd", "mt_a42")):
        p, res = per[panel]
        x0, y0, x1, y1 = p.box
        title = "Fig. A.%s - rings: traced markers" % ("41" if panel == "cl" else "42")
        mt.draw(ink, res, out / (name + ".png"), crop=(x0 - 230, y0 - 40, x1 + 20, y1 + 140), title=title)
        mt.draw(ink, res, out / (name + "_zoom.png"), crop=(int(x0 + (x1 - x0) * 0.38), y0, x1, y1), scale=2,
                title=title)
        for tag, (a0, a1, v0, v1) in BANDS[panel].items():
            (bx0, by1), (bx1, by0) = p.axes.pixel(a0, v0), p.axes.pixel(a1, v1)
            mt.draw(ink, res, out / ("%s_band_%s.png" % (name, tag)),
                    crop=tuple(int(v) for v in (bx0, by0, bx1, by1)), scale=5, title="%s %s" % (name, tag))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ortiz(OUT)
    winter(OUT)
    mueller_torres(OUT)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
