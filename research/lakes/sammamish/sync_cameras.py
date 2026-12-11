"""Keep our own copy of the cameras' records: the lakes-data and cams-data branches -> data/local, in the private backup.

    .venv/Scripts/python.exe research/lakes/sammamish/sync_cameras.py [--no-commit]

Neither camera keeps an archive (the Marymoor RC field camera serves only yesterday's time-lapse; WSDOT only the latest
still), so the only history is what the site's Actions record onto the lakes-data branch (marymoor-cam.yml,
wsdot-cam.yml). This copies every new day into data/local (the training history for the camera fog label) and
re-copies the last two days (still growing):
  sammamish/camera/<date>.csv, <date>_horizon.jpg        -> data/local/sammamish/marymoor_cam/camera/
  sammamish/wsdot/<camera>/<date>.csv, <date>_strip.jpg  -> data/local/sammamish/wsdot_cam/<camera>/
  sammamish/plateau/<camera>/...                         -> data/local/sammamish/plateau_cam/<camera>/
and, from the cams-data branch (the regional fog camera network, cam-network.yml: ~500 cameras every 10 minutes and
the region's public weather stations hourly):
  net/<date>.csv[.gz], stations/<UTC date>.csv[.gz], cameras.json -> data/local/camnet/
(a day's .csv is dropped here once its .csv.gz has arrived)
then commits and pushes data/local. Run weekly by the laptop keepalive (data/local/raceday/keepalive_relay.py) and at
the start of the camera label scripts. Uses the local clone of the site repository (data/local/raceday/site).
"""
import os, subprocess, sys
from datetime import date, timedelta

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
LOCAL = os.path.join(ROOT, "data", "local")
SITE = os.path.join(LOCAL, "raceday", "site")
MAP = [("lakes-data", "sammamish/camera/", os.path.join(LOCAL, "sammamish", "marymoor_cam", "camera")),
       ("lakes-data", "sammamish/wsdot/", os.path.join(LOCAL, "sammamish", "wsdot_cam")),
       ("lakes-data", "sammamish/plateau/", os.path.join(LOCAL, "sammamish", "plateau_cam")),
       ("cams-data", "net/", os.path.join(LOCAL, "camnet", "net")),
       ("cams-data", "stations/", os.path.join(LOCAL, "camnet", "stations")),
       ("cams-data", "cameras.json", os.path.join(LOCAL, "camnet", "cameras.json")),
       ("cams-data", "stations_meta.json", os.path.join(LOCAL, "camnet", "stations_meta.json"))]


def git(cwd, *args, binary=False):
    r = subprocess.run(["git", "-C", cwd] + list(args), capture_output=True, timeout=600)
    if r.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(args), r.stderr.decode(errors="replace")[:300]))
    return r.stdout if binary else r.stdout.decode()


def sync():
    have = set()
    for br in sorted({m[0] for m in MAP}):
        try:
            git(SITE, "fetch", "--quiet", "origin", br); have.add(br)
        except RuntimeError:
            pass                                               # the branch does not exist yet
    recent = {(date.today() - timedelta(days=k)).isoformat() for k in range(-1, 4)}
    n = 0
    for br, prefix, dest in MAP:
        if br not in have:
            continue
        try:
            names = git(SITE, "ls-tree", "-r", "--name-only", "origin/" + br, prefix).split()
        except RuntimeError:
            continue
        for name in names:
            out = os.path.join(dest, name[len(prefix):]) if prefix.endswith("/") else dest
            if os.path.exists(out) and prefix.endswith("/") and not any(d in name for d in recent):
                continue
            data = git(SITE, "show", "origin/%s:%s" % (br, name), binary=True)
            if not (os.path.exists(out) and open(out, "rb").read() == data):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                open(out, "wb").write(data); n += 1
            if out.endswith(".csv.gz") and os.path.exists(out[:-3]):
                os.remove(out[:-3])                            # the finished day replaces its growing copy
    return n


def commit():
    paths = ["sammamish/marymoor_cam/camera", "sammamish/wsdot_cam", "sammamish/plateau_cam", "camnet/net", "camnet/stations", "camnet/cameras.json", "camnet/stations_meta.json"]
    git(LOCAL, "add", "-A", "--", *[p for p in paths if os.path.exists(os.path.join(LOCAL, p))])
    if subprocess.run(["git", "-C", LOCAL, "diff", "--cached", "--quiet"]).returncode == 0:
        return "nothing new"
    git(LOCAL, "commit", "--quiet", "-m", "Camera records synced from lakes-data")
    git(LOCAL, "push", "--quiet")
    return "committed and pushed"


if __name__ == "__main__":
    k = sync()
    print("camera files copied:", k)
    if "--no-commit" not in sys.argv:
        print(commit())
    try:                                                           # the station history the cloud pull has fetched since (camnet/sync_madis.py)
        sys.path.insert(0, os.path.join(ROOT, "research", "lakes", "camnet")); import sync_madis
        print("station history:", sync_madis.sync())
        if "--no-commit" not in sys.argv:
            print(sync_madis.commit())
    except Exception as e:                                         # noqa: BLE001
        print("station history not synced:", str(e)[:200])
