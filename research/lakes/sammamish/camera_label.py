"""The fog label for Lake Sammamish's north end, from three camera sites (user, 2026-12-08: the label comes from the
cameras; the buoy can lie).

    .venv/Scripts/python.exe research/lakes/sammamish/camera_label.py [--sync]

Sites (none keeps an archive; the history is what the site's Actions record, copied by sync_cameras.py):
  field     Marymoor RC field camera, ~1 km north of the lake, looking east to a treeline and hills (camera_fog.py:
            thresholds on treeline contrast, set by eye on 2-4 Dec 2026, infrared at night)
  marymoor  WSDOT SR 520 at MP 12.2, Marymoor Park, looking west to buildings and the ridge 1-3 km off
  wlsp      WSDOT SR 520 at MP 11.6/11.8, W Lake Sammamish Pkwy (three cameras pooled), trees a few hundred metres off
High ground (not the label: early-warning inputs for fog_spatial.py; user, 2026-12-08: fog seen coming down the plateau
may warn of valley fog):
  field_hills    the hills behind the field camera's treeline, the plateau's edge (c_hills, daylight, from 2026-12-09)
  plateau_north  City of Sammamish cameras, Sahalee Way at NE 37th and 228th Ave NE at NE 25th, 12th, 4th (~120-150 m)
  plateau_south  228th Ave SE at SE 16th and at Issaquah-Pine Lake Rd
The WSDOT and plateau cameras and the hills have no fitted thresholds yet, so they read relative to themselves (Koschmieder: fog takes the far
view's contrast towards zero; the near road stays sharp): the far-to-near sharpness ratio (wsdot_cam.py
ratio_far_near) against that camera's clear reference, the 80th percentile of the same ratio over the previous 21 days
in the same light (day: sun above 0 deg, within 2 h of the hour; night: sun below -6 deg, any hour), needing 20 frames.
Fog if the ratio is under REL_FOG of the reference, clear if over REL_CLEAR, otherwise unknown; twilight unknown.
Provisional: to be refitted against the field camera and checked on the strips once fog days overlap.
Per hour and site: the share of fog among labelled frames (fog >= 0.5, clear 0, else mixed). Combined (valley sites only): fog if at least
half the sites with a reading say fog, clear if all say clear, otherwise mixed (left out of training and scoring).
Writes data/local/sammamish/fog/camera_label.json.
"""
import csv, glob, json, os, sys
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, CODE)
import lake_fog_data as LD                                 # noqa: E402
import camera_fog as CF                                    # noqa: E402

HERE = CF.HERE
SITES = {"field": "Marymoor RC field camera", "marymoor": "WSDOT SR 520 MP 12.2 Marymoor Park", "wlsp": "WSDOT SR 520 MP 11.6-11.8 W Lake Sammamish Pkwy",
         "field_hills": "the hills behind the field camera's treeline (the plateau's edge; daylight; from 2026-12-09)",
         "plateau_north": "City of Sammamish cameras, north plateau (Sahalee Way at NE 37th; 228th Ave NE at NE 25th, 12th, 4th)",
         "plateau_south": "City of Sammamish cameras, south plateau (228th Ave SE at SE 16th, Issaquah-Pine Lake Rd)"}
VALLEY = ("field", "marymoor", "wlsp")          # the label; the rest are the high ground (early-warning inputs, not the label)
WSDOT = {"520vc01225": ("wsdot_cam", "marymoor"), "520vc01169": ("wsdot_cam", "wlsp"), "520vc01183": ("wsdot_cam", "wlsp"),
         "520vc01184": ("wsdot_cam", "wlsp"), "sahalee": ("plateau_cam", "plateau_north"), "ne25": ("plateau_cam", "plateau_north"),
         "ne12": ("plateau_cam", "plateau_north"), "ne4": ("plateau_cam", "plateau_north"), "se16": ("plateau_cam", "plateau_south"),
         "iplr": ("plateau_cam", "plateau_south")}
REL_FOG, REL_CLEAR, REF_Q, REF_DAYS, REF_MIN = 0.35, 0.70, 80, 21, 20
OUT = os.path.join(HERE, "fog", "camera_label.json")


def field_hills():
    """(t, c_hills) for daylight frames that have the hills measured (2026-12-09 on)."""
    for p in sorted(glob.glob(os.path.join(HERE, "marymoor_cam", "camera", "????-??-??.csv"))):
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            try:
                yield datetime.strptime(r["t_local"], "%Y-%m-%d %H:%M"), float(r["c_hills"])
            except (ValueError, KeyError, TypeError):
                pass


def field_frames():
    for p in sorted(glob.glob(os.path.join(HERE, "marymoor_cam", "camera", "????-??-??.csv"))):
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            try:
                t = datetime.strptime(r["t_local"], "%Y-%m-%d %H:%M"); lab = CF.label(t, float(r["tree"]), float(r["c_tree"]))
            except (ValueError, KeyError):
                continue
            yield t, lab


def light(t):
    el = LD.sun(t)[0]
    return "day" if el > 0 else ("night" if el < -6 else None)


def relative(site, rows, day_only=False):
    """Each frame against the camera's own clear reference in the same light (see the module note)."""
    rows = sorted(rows); lt = [light(t) for t, _ in rows]
    if day_only:
        lt = [x if x == "day" else None for x in lt]
    ts = np.array([t.timestamp() for t, _ in rows]); vs = np.array([v for _, v in rows]); hrs = np.array([t.hour + t.minute / 60 for t, _ in rows])
    for i, (t, v) in enumerate(rows):
        if lt[i] is None:
            yield site, t, None; continue
        m = (ts < ts[i] - 3600) & (ts >= ts[i] - REF_DAYS * 86400) & np.array([x == lt[i] for x in lt])
        if lt[i] == "day":
            m &= np.abs(hrs - hrs[i]) <= 2
        if m.sum() < REF_MIN:
            yield site, t, None; continue
        rel = v / max(np.percentile(vs[m], REF_Q), 1e-6)
        yield site, t, ("fog" if rel < REL_FOG else ("clear" if rel > REL_CLEAR else None))


def wsdot_frames():
    for cam, (folder, site) in WSDOT.items():
        rows = []
        for p in sorted(glob.glob(os.path.join(HERE, folder, cam, "????-??-??.csv"))):
            for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
                try:
                    rows.append((datetime.strptime(r["t_local"], "%Y-%m-%d %H:%M"), float(r["ratio_far_near"])))
                except (ValueError, KeyError):
                    pass
        yield from relative(site, rows)
    yield from relative("field_hills", list(field_hills()), day_only=True)


def state(share):
    return None if share is None else ("fog" if share >= 0.5 else ("clear" if share == 0 else "mixed"))


def hourly():
    """{hour (naive local datetime): dict(combined=..., sites={site: dict(share, frames, state)})}"""
    acc = defaultdict(lambda: defaultdict(list))
    for t, lab in field_frames():
        if lab:
            acc[t.replace(minute=0)]["field"].append(lab == "fog")
    for site, t, lab in wsdot_frames():
        if lab:
            acc[t.replace(minute=0)][site].append(lab == "fog")
    out = {}
    for h, by in sorted(acc.items()):
        sites = {s: dict(share=round(sum(v) / len(v), 2), frames=len(v), state=state(sum(v) / len(v))) for s, v in by.items() if v}
        st = [x["state"] for s, x in sites.items() if s in VALLEY]
        nf = st.count("fog")
        comb = "fog" if nf and nf >= len(st) / 2 else ("clear" if st and all(x == "clear" for x in st) else "mixed")
        out[h] = dict(combined=comb, sites=sites)
    return out


def main():
    if "--sync" in sys.argv:
        import sync_cameras
        print("synced", sync_cameras.sync(), "files")
    H = hourly()
    n = defaultdict(int)
    for v in H.values():
        n[v["combined"]] += 1
        for s, x in v["sites"].items():
            n["%s %s" % (s, x["state"])] += 1
    print(dict(sorted(n.items())))
    json.dump(dict(sites=SITES, rule=dict(rel_fog=REL_FOG, rel_clear=REL_CLEAR, ref_percentile=REF_Q, ref_days=REF_DAYS, ref_min_frames=REF_MIN),
                   hours={h.isoformat(): v for h, v in H.items()}), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
