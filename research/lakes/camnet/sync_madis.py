"""Bring the cloud's station-history pull (the site repository's madis-data branch) into data/local.

    .venv/Scripts/python.exe research/lakes/camnet/sync_madis.py [--no-commit]

The pulls run on GitHub (madis_cloud.py, madis-pull.yml). Each chunk file <which>/chunks/<YYYY-MM>.<stamp>.csv.gz is
appended once to data/local's month file (region -> camnet/madis/<YYYY-MM>.csv, lake -> madis/sammamish/<YYYY-MM>.csv),
the progress lists are joined and the stations' positions merged (earliest first hour, latest last hour). Which chunks
are already in is kept in <folder>/merged.json. Then data/local is committed and pushed. Run by sync_cameras.py (the
weekly keepalive) and by hand at any time.
"""
import csv, gzip, io, json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
LOCAL = os.path.join(ROOT, "data", "local"); SITE = os.path.join(LOCAL, "raceday", "site"); BRANCH = "madis-data"
DEST = {"region": os.path.join(LOCAL, "camnet", "madis"), "lake": os.path.join(LOCAL, "madis", "sammamish")}


def git(cwd, *args, binary=False):
    r = subprocess.run(["git", "-C", cwd] + list(args), capture_output=True, timeout=900)
    if r.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(args), r.stderr.decode(errors="replace")[:300]))
    return r.stdout if binary else r.stdout.decode()


def show(name, binary=True):
    return git(SITE, "show", "origin/%s:%s" % (BRANCH, name), binary=binary)


def sync():
    try:
        git(SITE, "fetch", "--quiet", "origin", BRANCH)
    except RuntimeError:
        return "no %s branch yet" % BRANCH
    names = git(SITE, "ls-tree", "-r", "--name-only", "origin/" + BRANCH).split(); out = []
    for which, dest in DEST.items():
        os.makedirs(dest, exist_ok=True); mp = os.path.join(dest, "merged.json"); merged = set(json.load(open(mp))) if os.path.exists(mp) else set(); rows = 0; n = 0
        for name in sorted(x for x in names if x.startswith(which + "/chunks/") and x.endswith(".csv.gz")):
            base = os.path.basename(name)
            if base in merged:
                continue
            r = list(csv.reader(io.StringIO(gzip.decompress(show(name)).decode("utf-8"))))
            p = os.path.join(dest, base.split(".")[0] + ".csv"); new = not os.path.exists(p)
            with open(p, "a", newline="") as fh:
                csv.writer(fh).writerows(r if new else r[1:])
            merged.add(base); rows += len(r) - 1; n += 1
            json.dump(sorted(merged), open(mp, "w"))                # after every chunk: a stop here never appends a chunk twice
        for f in ("progress.json", "filled.json"):
            if which + "/" + f in names:
                p = os.path.join(dest, f); have = set(json.load(open(p))) if os.path.exists(p) else set()
                json.dump(sorted(have | set(json.loads(show(which + "/" + f)))), open(p, "w"))
        if which + "/stations_meta.json" in names:
            p = os.path.join(dest, "stations_meta.json"); old = json.load(open(p)) if os.path.exists(p) else {}
            for s, m in json.loads(show(which + "/stations_meta.json")).items():
                o = old.get(s, {}); m["first"] = min(m.get("first", "9"), o.get("first", "9")); m["last"] = max(m.get("last", "0"), o.get("last", "0")); old[s] = m
            json.dump(old, open(p, "w"), indent=0, sort_keys=True)
        done = len(json.load(open(os.path.join(dest, "progress.json")))) if os.path.exists(os.path.join(dest, "progress.json")) else 0
        out.append("%s: %d new chunks, %d rows, %d windows done" % (which, n, rows, done))
    return "; ".join(out)


def commit():
    git(LOCAL, "add", "-A", "--", "camnet/madis", "madis")
    if subprocess.run(["git", "-C", LOCAL, "diff", "--cached", "--quiet"]).returncode == 0:
        return "nothing new"
    git(LOCAL, "commit", "--quiet", "-m", "Station history synced from the cloud pull", "--", "camnet/madis", "madis"); git(LOCAL, "push", "--quiet")
    return "committed and pushed"


if __name__ == "__main__":
    print(sync())
    if "--no-commit" not in sys.argv:
        print(commit())
