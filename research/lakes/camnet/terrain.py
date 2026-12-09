"""Terrain and water around Puget Sound for the fog field: elevation, valley depth, water nearby (USGS 3DEP).

    .venv/Scripts/python.exe research/lakes/camnet/terrain.py [--fetch]

Why (user, 2026-12-09): fill the gaps between weather stations in a physically appropriate way, with the terrain and
the water. Cold air drains to valley floors and pools there, hills stand in (or above) the cloud, water holds its
temperature and feeds moisture; those need the ground's shape at every point, not only at the stations.
Source: the USGS 3D Elevation Program's bare-earth elevation (tools/fetch_dem.py, public domain), one tile for
46.90-48.30 N, 123.20-121.60 W (every airport and camera of the network) at about 250 m. 3DEP is hydro-flattened: a
lake is exactly level and tide water lies at or just below 0 m, which is how water is found here (lake: at least
four of a cell's eight neighbours at its own level, in patches of at least MIN_WATER cells; sea: at or below 0.3 m in a patch of at least 400 cells).
Layers (data/local/camnet/terrain.npz, 250 m grid, lat descending):
  z          elevation, m
  water      1 on water (sea or lake)
  sea        1 on sea
  tpi2, tpi10   elevation minus the mean elevation within 2 km / 10 km (negative in valleys, positive on ridges)
  floor2     height above the lowest ground within 2 km (0 on a valley floor: the depth of cold pool a place sits under)
  wat2, wat10   share of water within 2 km / 10 km
  sea10      share of sea within 10 km
  dwater     distance to the nearest water, km
sample(lat, lon) reads every layer at points (nearest cell); descriptors(lat, lon, elev) is the vector the field uses.
"""
import argparse, os, sys

import numpy as np
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet")
RAW = os.path.join(OUT, "terrain_dem.npz"); TER = os.path.join(OUT, "terrain.npz")
BOUNDS = (46.90, -123.20, 48.30, -121.60)                    # south, west, north, east
METRES = 250.0
MIN_WATER = 6                                                # cells (~0.4 km2)
LAYERS = ["z", "water", "sea", "tpi2", "tpi10", "floor2", "wat2", "wat10", "sea10", "dwater"]


def fetch():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import fetch_dem
    os.makedirs(OUT, exist_ok=True)
    print("served extent:", fetch_dem.fetch(BOUNDS, RAW, metres=METRES))


def disk(r_cells):
    y, x = np.ogrid[-r_cells:r_cells + 1, -r_cells:r_cells + 1]
    k = (x * x + y * y <= r_cells * r_cells).astype(float); return k / k.sum()


def build():
    d = np.load(RAW); el = d["elevation"]; z = el.astype(np.float32) * float(d["scale"]); nod = el == d["nodata"]
    s, w, n, e = [float(v) for v in d["bounds"]]; ny, nx = z.shape
    dy = (n - s) / ny * 111.32; dx = (e - w) / nx * 111.32 * np.cos(np.radians(0.5 * (s + n)))           # km per cell
    z = np.where(nod, 0.0, z)
    same = np.zeros(z.shape, int)                                 # neighbours at the same level (the tile is stored to 0.1 m)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                same += np.abs(np.roll(np.roll(z, di, 0), dj, 1) - z) < 0.05
    flat = (same >= 4) | nod                                      # a narrow or slanting lake has no fully level 3x3 block
    lab, k = ndimage.label(flat); size = np.bincount(lab.ravel())
    lake = flat & (size[lab] >= MIN_WATER) & (lab > 0)
    level = ndimage.maximum_filter(np.where(lake, z, -1e9), 3)    # the shore cells: next to a level patch and at its level
    lake = lake | ((level > -1e8) & (np.abs(z - level) < 0.15))
    low = z <= 0.3                                                # tide water: 3DEP carries it at or just below 0 m, not level
    lab2, _ = ndimage.label(low); sz2 = np.bincount(lab2.ravel()); sea = low & (sz2[lab2] >= 400)             # the Sound and its inlets, not a ditch at sea level
    water = lake | sea
    r2 = max(1, int(round(2.0 / ((dx + dy) / 2)))); r10 = max(1, int(round(10.0 / ((dx + dy) / 2))))
    zl = z.astype(np.float64)
    mean2 = ndimage.convolve(zl, disk(r2), mode="nearest"); mean10 = ndimage.uniform_filter(zl, 2 * r10 + 1, mode="nearest")
    L = dict(z=z, water=water.astype(np.float32), sea=sea.astype(np.float32), tpi2=(zl - mean2).astype(np.float32), tpi10=(zl - mean10).astype(np.float32),
             floor2=(zl - ndimage.minimum_filter(zl, footprint=disk(r2) > 0, mode="nearest")).astype(np.float32),
             wat2=ndimage.convolve(water.astype(float), disk(r2), mode="nearest").astype(np.float32),
             wat10=ndimage.uniform_filter(water.astype(float), 2 * r10 + 1, mode="nearest").astype(np.float32),
             sea10=ndimage.uniform_filter(sea.astype(float), 2 * r10 + 1, mode="nearest").astype(np.float32),
             dwater=(ndimage.distance_transform_edt(~water, sampling=(dy, dx))).astype(np.float32))
    np.savez_compressed(TER, bounds=np.array([s, w, n, e]), cell_km=np.array([dy, dx]), **L)
    print("grid %d x %d, cell %.2f x %.2f km; water %.1f%%, sea %.1f%%; elevation to %.0f m" % (ny, nx, dy, dx, 100 * water.mean(), 100 * sea.mean(), z.max()))
    return L


_T = None


def load():
    global _T
    if _T is None:
        d = np.load(TER); _T = {k: d[k] for k in d.files}
    return _T


def sample(lat, lon):
    """Every layer at the points (nearest cell); NaN outside the tile."""
    T = load(); s, w, n, e = T["bounds"]; ny, nx = T["z"].shape
    lat = np.atleast_1d(np.asarray(lat, float)); lon = np.atleast_1d(np.asarray(lon, float))
    i = np.floor((n - lat) / (n - s) * ny).astype(int); j = np.floor((lon - w) / (e - w) * nx).astype(int)
    ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx); i = np.clip(i, 0, ny - 1); j = np.clip(j, 0, nx - 1)
    return {k: np.where(ok, T[k][i, j], np.nan) for k in LAYERS}


def descriptors(lat, lon, elev=None):
    """What the field model knows about a place: z (the station's own elevation where given), valley depth and water."""
    S = sample(lat, lon); z = S["z"] if elev is None else np.where(np.isfinite(np.asarray(elev, float)), np.asarray(elev, float), S["z"])
    return dict(z=z, tpi2=S["tpi2"], tpi10=S["tpi10"], floor2=S["floor2"], wat2=S["wat2"], wat10=S["wat10"], sea10=S["sea10"], dwater=S["dwater"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fetch", action="store_true"); a = ap.parse_args()
    if a.fetch or not os.path.exists(RAW):
        fetch()
    build()
    names = {"Lake Sammamish, mid-lake": (47.600, -122.090), "Lake Washington": (47.62, -122.25), "Puget Sound": (47.60, -122.42), "Marymoor Park": (47.662, -122.115),
             "Sammamish plateau": (47.61, -122.035), "Kent valley": (47.38, -122.23), "Snoqualmie valley, Carnation": (47.645, -121.91), "Tiger Mountain": (47.488, -121.947),
             "Sea-Tac airport": (47.45, -122.31), "Renton airport": (47.493, -122.216)}
    for k, (la, lo) in names.items():
        S = sample(la, lo); print("%-30s " % k + "  ".join("%s %.1f" % (n, float(S[n][0])) for n in LAYERS))
