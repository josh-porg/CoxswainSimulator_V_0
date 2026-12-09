"""Fog from the Marymoor field camera's time-lapse: a label per frame and per practice morning.

    .venv/Scripts/python.exe research/lakes/sammamish/camera_fog.py

The time-lapse summary (marymoor_cam/camera/<date>.csv, from the site's lakes-data branch) gives per frame the
brightness of the tree line ("tree") and its contrast against the sky ("c_tree"). Two regimes:

  night (sun below -6 deg): the camera runs on infrared with its own lamp. Fog scatters the lamp back into the lens, so
  the tree line goes bright and loses its contrast: on 2 Dec (fog) tree 88-97 and c_tree -0.25 to -0.48; on the clear
  nights of 3 and 4 Dec tree 25-30 and c_tree +0.33 to +0.56. Fog if c_tree < 0.10 and tree > 50; clear if c_tree > 0.25
  and tree < 45; otherwise unknown.
  day (sun above 0 deg): fog greys the trees towards the sky, so contrast falls: clear mornings 0.70-0.79; 2 Dec under fog
  0.45-0.49, partly 0.57. Fog if c_tree < 0.55; clear if c_tree > 0.65; otherwise unknown.
  twilight (between): unknown (the camera switches modes and the light changes by the minute).

Thresholds from three mornings: provisional, to be revisited as the record grows. A morning (04-10 h) counts as fog
if at least a third of its labelled frames are fog. Writes marymoor_cam/camera_fog.json: per date the hourly fraction
of fog among labelled frames, and the morning label. Compares with the north-end label (north_end.fog) where both exist.
"""
import csv, glob, json, os, sys
from datetime import datetime

CODE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.abspath(os.path.join(CODE, "..", "..", "..", "data", "local", "sammamish"))
sys.path.insert(0, os.path.join(CODE, "..")); sys.path.insert(0, CODE)
import lake_fog_data as LD                                                       # noqa: E402

NIGHT = dict(fog_c=0.10, fog_tree=50.0, clear_c=0.25, clear_tree=45.0)
DAY = dict(fog_c=0.55, clear_c=0.65)
MORNING = range(4, 11)
FOG_SHARE = 1 / 3


def label(t, tree, c):
    """'fog', 'clear' or None for one frame at local time t."""
    el, _ = LD.sun(t)
    if el < -6:
        if c < NIGHT["fog_c"] and tree > NIGHT["fog_tree"]:
            return "fog"
        if c > NIGHT["clear_c"] and tree < NIGHT["clear_tree"]:
            return "clear"
    elif el > 0:
        if c < DAY["fog_c"]:
            return "fog"
        if c > DAY["clear_c"]:
            return "clear"
    return None


def day(path):
    hours = {}
    for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
        try:
            t = datetime.strptime(r["t_local"], "%Y-%m-%d %H:%M")
            lab = label(t, float(r["tree"]), float(r["c_tree"]))
        except (ValueError, KeyError):
            continue
        if lab:
            hours.setdefault(t.hour, []).append(lab == "fog")
    frac = {h: round(sum(v) / len(v), 2) for h, v in sorted(hours.items())}
    m = [x for h in MORNING for x in hours.get(h, [])]
    return dict(hourly=frac, morning_frames=len(m), morning_fog=(sum(m) / len(m) >= FOG_SHARE) if m else None)


def labels():
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "marymoor_cam", "camera", "????-??-??.csv"))):
        out[os.path.basename(p)[:10]] = day(p)
    return out


def main():
    out = labels()
    json.dump(dict(night=NIGHT, day=DAY, fog_share=FOG_SHARE, days=out), open(os.path.join(HERE, "marymoor_cam", "camera_fog.json"), "w"), indent=1)
    import north_end as NE
    N = NE.north_hourly()
    for d, v in out.items():
        dd = datetime.fromisoformat(d)
        nf = [NE.fog(N[k]) for h in MORNING if (k := dd.replace(hour=h)) in N]
        print(d, "camera:", v["morning_fog"], "(%d frames)" % v["morning_frames"], "| north label:", (sum(nf) / len(nf) >= FOG_SHARE) if nf else None,
              "| hourly fog share:", v["hourly"])


if __name__ == "__main__":
    main()
