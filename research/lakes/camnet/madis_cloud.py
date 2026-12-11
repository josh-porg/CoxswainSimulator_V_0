"""Run a NOAA MADIS station-history pull in the cloud, in slices, saving what each slice fetched.

    python3 research/lakes/camnet/madis_cloud.py region|lake <data branch folder> <minutes> "<publish command>"

Why (user, 2026-12-10): the two archive pulls (camnet/madis_region.py for the camera network's box, madis_archive.py
for the lake's box) take days and kept dying on the laptop when its memory ran out. This runs the SAME scripts on a
GitHub runner (the site repository's .github/workflows/madis-pull.yml), so there is one code path.
Each slice: copy the pull's progress from the data branch into the script's folder, run the script for SLICE minutes
(--minutes: it exits with code 3 when time is up), pack the rows it fetched as a new small file
  <branch>/<which>/chunks/<YYYY-MM>.<UTC stamp>.csv.gz
copy the progress back and run the publish command (commit and push). New small files rather than one growing file per
month, so the branch's history does not hold a copy of each month for every push. sync_madis.py appends the chunks to
data/local's month files.
Exit of the pull script: 0 all windows fetched (more_<which>.txt says no), 3 time up (next slice), 2 MADIS failed three
times in a row (wait 20 minutes, then the next slice), 1 a STOP file (stop).
Kill switch: disable "Station history pull" in the site repository's Actions tab, or commit a file named STOP to the
root of the madis-data branch. When both pulls have finished the workflow disables itself.
"""
import gzip, os, shutil, subprocess, sys, time
from datetime import datetime, timezone

CODE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
SLICE = 25
JOBS = {"region": dict(out=os.path.join(ROOT, "data", "local", "camnet", "madis"), cmd=[os.path.join(CODE, "madis_region.py"), "--gap", "15"],
                       state=["progress.json", "stations_meta.json"], log=os.path.join(ROOT, "data", "local", "camnet", "madis", "log.txt")),
        "lake": dict(out=os.path.join(ROOT, "data", "local", "madis", "sammamish"),
                     cmd=[os.path.join(CODE, "..", "madis_archive.py"), os.path.join(ROOT, "data", "local", "sammamish", "lake.json"), "--seasons", "--gap", "10"],
                     state=["progress.json", "filled.json"], log=os.path.join(ROOT, "data", "local", "madis", "log.txt"))}


def main():
    if not os.environ.get("GITHUB_ACTIONS"):
        sys.exit("cloud only: each slice clears the month files in the pull's folder, which on the laptop is the archive itself")
    which, branch, minutes, publish = sys.argv[1], os.path.abspath(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    J = JOBS[which]; out = J["out"]; dest = os.path.join(branch, which); t0 = time.time(); more = "yes"
    os.makedirs(out, exist_ok=True); os.makedirs(os.path.join(dest, "chunks"), exist_ok=True)
    while time.time() - t0 < (minutes - SLICE - 3) * 60:
        if os.path.exists(os.path.join(branch, "STOP")):
            print("STOP file on the data branch: stopping", flush=True); more = "no"; break
        for f in os.listdir(out):                                    # the script appends to month files: start each slice with none
            if f.endswith(".csv"):
                os.remove(os.path.join(out, f))
        for f in J["state"]:
            if os.path.exists(os.path.join(dest, f)):
                shutil.copy(os.path.join(dest, f), os.path.join(out, f))
        code = subprocess.run([sys.executable] + J["cmd"] + ["--minutes", str(SLICE)]).returncode
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        for f in sorted(os.listdir(out)):
            if f.endswith(".csv"):
                with open(os.path.join(out, f), "rb") as a, gzip.open(os.path.join(dest, "chunks", "%s.%s.csv.gz" % (f[:-4], stamp)), "wb", 9) as b:
                    shutil.copyfileobj(a, b)
        for f in J["state"]:
            if os.path.exists(os.path.join(out, f)):
                shutil.copy(os.path.join(out, f), os.path.join(dest, f))
        if os.path.exists(J["log"]):
            open(os.path.join(dest, "log.txt"), "w", encoding="utf-8").writelines(open(J["log"], encoding="utf-8").readlines()[-200:])
        subprocess.run(publish, shell=True)
        if code == 0:
            more = "no"; break
        if code == 1:
            more = "no"; break
        if code == 2:
            time.sleep(min(20 * 60, max(0.0, (minutes - 3) * 60 - (time.time() - t0))))
    open("more_%s.txt" % which, "w").write(more)                   # read by the workflow: start the next run, or switch itself off
    print("%s: more=%s" % (which, more), flush=True)


if __name__ == "__main__":
    main()
