"""net-gbt's inputs: one definition for every study that uses them (docs/STRUCTURAL_ISSUES.md: one path, one name, one key).

Default since 2026-12-11 (user: make the richer inputs and the model sky fields the default; evidence fog_rich.py and
fog_soft.py's column test):
  own      the place's weather (fog_network_ml.node_features: dew-point depression and its 1/3 h change, 3 h cooling,
           wind; time of day and year) + the longer single-station memory (fog_network_ml.rich_features, weather part,
           WITHOUT pressure: it added nothing (fog_rich.json) and the lake's river station does not report it);
           at an airport (regime A) also its visibility block and the visibility part of the memory
  sky      the model's sky over the place at the hour (column_features 'sky': low/mid/high cloud and their 3 h change,
           model visibility, 2 m dew-point depression and its change, 10/80 m wind, sunshine, rain, station minus
           model temperature); Open-Meteo archive, fetch_column.py
  network  the hand-made network summaries + the 8 nearest neighbours' readings with distance, bearing and height
VERSION goes into every cache signature that holds forecasts made from these inputs.
"""
import csv, glob, gzip, os
from datetime import datetime

import numpy as np

import fog_network_ml as F

VERSION = "2026-12-11: own + memory without pressure + sky + network"
COL = os.path.join(F.OUT, "column")
SKY = ["cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "visibility", "temperature_2m", "dew_point_2m", "wind_speed_10m", "wind_speed_80m", "shortwave_radiation", "precipitation"]
PROFILE = ["boundary_layer_height"] + ["temperature_%dhPa" % p for p in (975, 950, 925, 850)] + ["relative_humidity_%dhPa" % p for p in (975, 950, 925, 850)] + ["wind_speed_925hPa"]
PRESSURE = (19, 20, 21)                                   # columns of rich_wx: pressure and its 3 / 12 h change


def column(ids, nT):
    """{variable: [places, hours]} from the fetched model series (NaN where none); ids are airport codes or 'LAKE'."""
    M = {v: np.full((len(ids), nT), np.nan, np.float32) for v in SKY + PROFILE}
    for j, sid in enumerate(ids):
        for p in sorted(glob.glob(os.path.join(COL, sid + "_*.csv.gz"))):
            rows = list(csv.reader(gzip.open(p, "rt"))); head = [h.split(" (")[0] for h in rows[0]]; ix = {v: head.index(v) for v in M if v in head}
            k = np.array([int((datetime.strptime(r[0], "%Y-%m-%dT%H:%M") - F.T0).total_seconds() // 3600) for r in rows[1:]]); ok = (k >= 0) & (k < nT)
            for v, i in ix.items():
                M[v][j, k[ok]] = np.array([float(r[i]) if r[i] not in ("", "NaN") else np.nan for r in rows[1:]], np.float32)[ok]
    return M


def column_features(M, D, A, ids, which):
    """Rows of D -> model features at the row's hour and their 3 h change. which: 'sky' or 'column' (sky + the profile)."""
    j, k = D["j"], D["k"]; g = lambda v, lag=0: M[v][j, np.clip(k - lag, 0, None)]                    # noqa: E731
    t2 = g("temperature_2m"); obs_c = np.array([(A[ids[q]]["T"][kk] - 32) / 1.8 for q, kk in zip(j, k)], np.float32)
    f = [g("cloud_cover_low"), g("cloud_cover_mid"), g("cloud_cover_high"), g("cloud_cover_low") - g("cloud_cover_low", 3), g("cloud_cover_high") - g("cloud_cover_high", 3),
         np.log10(np.clip(g("visibility"), 50, 50000)), t2 - g("dew_point_2m"), (t2 - g("dew_point_2m")) - (g("temperature_2m", 3) - g("dew_point_2m", 3)),
         g("wind_speed_10m"), g("wind_speed_80m"), g("shortwave_radiation"), g("precipitation"), obs_c - t2]
    if which == "column":
        f += [g("boundary_layer_height"), g("boundary_layer_height") - g("boundary_layer_height", 3)] + [g("temperature_%dhPa" % p) - t2 for p in (975, 950, 925, 850)]
        f += [g("relative_humidity_%dhPa" % p) for p in (975, 950, 925, 850)] + [g("wind_speed_925hPa")]
    return np.column_stack(f).astype(np.float32)


def own(D, regime):
    """The place's own block. regime 'A' (with its visibility) or 'B' (weather only)."""
    keep = [i for i in range(D["rich_wx"].shape[1]) if i not in PRESSURE]
    parts = [D["own_wx"]] + ([D["own_vz"]] if regime == "A" else []) + [D["rich_wx"][:, keep]] + ([D["rich_vz"]] if regime == "A" else [])
    return np.concatenate(parts, 1).astype(np.float32)


def sky(D, A, ids, nT, M=None):
    """The sky block for the rows of D (M: column() already loaded, to save reading it twice)."""
    return column_features(M if M is not None else column(ids, nT), D, A, ids, "sky")


def network(D):
    """Summaries + the nearest neighbours' readings (needs D['nb']: call before deleting it)."""
    return np.concatenate([D["summ"], D["nb"][:, :F.NEAR].reshape(len(D["y"]), -1)], 1).astype(np.float32)


def net_gbt(D, regime, sky_block, net_block):
    """The default net-gbt matrix."""
    return np.concatenate([own(D, regime), sky_block, net_block], 1).astype(np.float32)
