"""Re-run the fog analyses when enough new data has arrived; write a dated report; back the results up.

    .venv/Scripts/python.exe research/lakes/camnet/auto_analyse.py [--dry-run] [--only STAGE] [--force] [--mark STAGE,..] [--no-sync] [--no-commit]

Why (user, 2026-12-09): the camera network, the stations and the lake cameras only started recording in December 2026;
the analyses must run by themselves as the record grows, not when somebody remembers.
Started once a week by the laptop's keepalive task (data/local/raceday/keepalive_relay.py, Windows Task Scheduler
"Whatcom relay keepalive", Sundays 10:00 or the next time the laptop is on), as a separate low-priority process.
STOP IT: create the empty file data/local/camnet/AUTO_OFF (the driver then exits at once, and between stages);
delete the file to resume. A run in progress also stops between stages when the file appears.

Each stage has a measure of how much data it has and a step; it runs when the measure has grown by the step since its
last successful run (auto_state.json), or the first time its minimum is met:
  lake_cameras   days of lake-camera record (+3)       camera_label, camera_vs_sensors, fog_spatial (sammamish/), lake_apply
  lake_field     MB of Sammamish station archive (+10%) field_interp --set lake (physical interpolation, stations left out)
  homes_field    MB of regional station record (+10%, from 1 MB)   field_interp --set homes
  camera_nodes   days of camera-network record (+7, from 2)        camera_nodes (readings; forecasts once READY)
  airports       days since the airports were last fetched (30)    fetch_airports, fetch_water, fetch_column (archived
                                                                   model column incl. the lake point, paced; first, as the
                                                                   sky is a net-gbt input, inputs.py), fog_network_ml
                                                                   (+ verify), field_interp --set region, fog_hopfield
                                                                   --regimes B (the Hopfield memory model), fog_soft (column test and
                                                                   the rowing impairment target), fetch_asos1min + fog_soft
                                                                   --truth sensor (one-minute visibility as dense-fog truth), fog_persist
                                                                                                    (about 6 h in all)
Before each program the run waits for free memory and hands it only the cores idle at that moment (resources.py); the
heavy programs save each finished piece, so a run that is stopped or killed resumes when it is next started.
A stage that fails keeps its old mark, so it is tried again next week; its output is in reports/logs/<stage>.log.
The report (data/local/camnet/reports/<date>.md) says what ran, what did not and how far each is from its step, and
quotes the headline scores. Then data/local's own paths (camnet, sammamish/fog, madis) are committed and pushed to the
private backup.
"""
import argparse, glob, json, os, subprocess, sys, time
from datetime import datetime

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import resources as R  # noqa: E402
ROOT = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
LOCAL = os.path.join(ROOT, "data", "local")
OUT = os.path.join(LOCAL, "camnet")
OFF = os.path.join(OUT, "AUTO_OFF"); STATE = os.path.join(OUT, "auto_state.json"); LOCK = os.path.join(OUT, "auto_running.lock")
REPORTS = os.path.join(OUT, "reports")
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
SAM = os.path.join(CODE, "..", "sammamish")


def mb(*patterns):
    return round(sum(os.path.getsize(p) for pat in patterns for p in glob.glob(os.path.join(LOCAL, pat))) / 1e6, 3)


def days(*patterns):
    return len({os.path.basename(p)[:10] for pat in patterns for p in glob.glob(os.path.join(LOCAL, pat))})


# name: (measure(), unit, first run needs, step (absolute, or a fraction with 'x'), commands, timeout h)
STAGES = {
    "lake_cameras": (lambda: days("sammamish/wsdot_cam/*/????-??-??.csv*", "sammamish/plateau_cam/*/????-??-??.csv*"), "days of lake-camera record", 2, 3,
                     [[os.path.join(SAM, "camera_label.py")], [os.path.join(SAM, "camera_vs_sensors.py")], [os.path.join(SAM, "fog_spatial.py")], [os.path.join(CODE, "lake_apply.py")]], 1.0),
    "lake_field": (lambda: mb("madis/sammamish/*.csv"), "MB of Sammamish station archive", 1.0, "x0.10", [[os.path.join(CODE, "field_interp.py"), "--set", "lake"]], 2.0),
    "homes_field": (lambda: mb("camnet/madis/????-??.csv", "camnet/stations/*.csv*"), "MB of regional station record", 1.0, "x0.10", [[os.path.join(CODE, "field_interp.py"), "--set", "homes"]], 4.0),
    "camera_nodes": (lambda: days("camnet/net/????-??-??.csv*"), "days of camera-network record", 2, 7, [[os.path.join(CODE, "camera_nodes.py")]], 4.0),
    "airports": (lambda: int(time.time() // 86400), "day number (airports refetched every 30 days)", 0, 30,
                 [[os.path.join(CODE, "fetch_airports.py")], [os.path.join(CODE, "fetch_water.py")],
                  [os.path.join(CODE, "fetch_column.py"), "--point", "LAKE:47.6607:-122.1057"],          # the sky is one of net-gbt's inputs (inputs.py): fetched first
                  [os.path.join(CODE, "fog_network_ml.py"), "--epochs", "6"],
                  [os.path.join(CODE, "field_interp.py"), "--set", "region"], [os.path.join(CODE, "fog_hopfield.py"), "--regimes", "B"],
                  [os.path.join(CODE, "fog_soft.py")],
                  [os.path.join(CODE, "fetch_asos1min.py")], [os.path.join(CODE, "fog_soft.py"), "--truth", "sensor"],
                  [os.path.join(CODE, "fog_persist.py")]], 10.0),
}


def due(name, state, force):
    measure, unit, first, step, _, _ = STAGES[name]; now = measure(); last = state.get(name, {}).get("measure")
    if last is None:
        need = first
    else:
        need = last * (1 + float(step[1:])) if isinstance(step, str) else last + step
    return (force or now >= need), now, need, unit


def run_stage(name, log):
    _, _, _, _, cmds, hours = STAGES[name]; t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        for cmd in cmds:
            if os.path.exists(OFF):
                fh.write("AUTO_OFF present: stopped\n"); return False, "stopped by AUTO_OFF"
            R._state["log"] = lambda m: (fh.write(m + "\n"), fh.flush())
            free = R.guard(pause_max_min=30); n = R.threads()             # wait for memory before each program; give it only the idle cores
            env = dict(os.environ, OMP_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n))
            fh.write("\n=== %s (%.1f GB free, %d threads)\n" % (" ".join(os.path.basename(c) for c in cmd), free, n)); fh.flush()
            try:
                r = subprocess.run([PY, "-W", "ignore", "-u"] + cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=env, timeout=hours * 3600 - (time.time() - t0),
                                   creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired:
                return False, "%s ran past %g h" % (os.path.basename(cmd[0]), hours)
            if r.returncode:
                return False, "%s exited %d" % (os.path.basename(cmd[0]), r.returncode)
    return True, "%.0f min" % ((time.time() - t0) / 60)


def load(name):
    p = os.path.join(OUT, name)
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def headlines():
    """A few lines of scores from the result files, for the report."""
    L = []
    F = load("field_interp.json") or {}
    for net, title in (("lake", "Lake Sammamish home stations"), ("homes", "all stations in the region"), ("region", "airports")):
        r = F.get(net) or {}
        if "T" not in r:
            L.append("- Physical field, %s: %s" % (title, r.get("status", "not run yet"))); continue
        h = r["hours"]; row = lambda v: ", ".join("%s %.2f" % (k, r[v][k]["mae"]) for k in ("nearest", "idw", "hourly-lapse", "physical+hourly", "learned") if k in r[v])   # noqa: E731
        L.append("- Physical field, %s (%d stations, %d test hours, station left out): mean absolute error, deg C. Temperature: %s. Dew point: %s." % (title, h["stations"], h["test"], row("T"), row("Td")))
        sat = r.get("T-Td", {})
        if "saturation_roc_auc" in sat.get("idw", {}):
            L.append("  Near-saturation (T - Td within 1 C; base rate %.0f%%): ROC area %s." % (100 * sat["idw"]["saturation_base_rate"],
                     ", ".join("%s %.3f" % (k, sat[k]["saturation_roc_auc"]) for k in ("idw", "hourly-lapse", "physical+hourly", "learned") if k in sat)))
    C = load("camera_nodes.json")
    if C:
        R = C["readiness"]; L.append("- Camera network: %d days, %d cameras with a reading, %d fog onsets on %d fog nights; forecasts %s (need %d days, %d fog nights, %d onsets)."
                                     % (R["days_recorded"], R["cameras_with_a_reading"], R["onsets"], R["fog_nights"], "fitted" if "forecast" in C else "not fitted yet",
                                        R["needs"]["days"], R["needs"]["fog_nights"], R["needs"]["onsets"]))
        for ld, r in (C.get("forecast") or {}).items():
            if "models" in r:
                L.append("  Fog at a camera within %s (base rate %.1f%%): " % (ld, 100 * r["models"]["clim"]["base_rate"]) + "; ".join(
                    "%s ROC %.3f, precision-recall area %.3f, ETS %s" % (m, o["roc_auc"], o["avg_precision"], o.get("alert", {}).get("ets")) for m, o in r["models"].items()))
    Vf = load("fog_network_verify.json")
    if Vf:
        try:
            for key, r in Vf.items():
                if "fog within 2 h" not in key or key.startswith("regime A"):
                    continue
                L.append("- Airports, %s (base rate %.1f%%): " % (key, 100 * r["clim"]["base_rate"]) + "; ".join(
                    "%s ROC %.3f, precision-recall area %.3f (%sx the base rate), ETS %s" % (m, o["roc_auc"], o["avg_precision"], o.get("avg_precision_lift", "?"), o.get("alert", {}).get("ets"))
                    for m, o in r.items() if m in ("near-lr", "own-gbt", "net-gbt", "phys-gbt")))
        except (KeyError, TypeError):
            L.append("- Airports: see fog_network_verify.json")
    H = load("fog_hopfield.json")
    try:
        r = H["results"]["regime B"]["fog within 2 h"]
        L.append("- Airports, Hopfield memory models, regime B, fog within 2 h: " + "; ".join(
            "%s ROC %.3f, precision-recall area %.3f, ETS %s" % (m, o["roc_auc"], o["avg_precision"], o.get("alert", {}).get("ets")) for m, o in r.items() if m not in ("clim", "own-gbt")))
    except (KeyError, TypeError):
        pass
    A = load("lake_apply.json")
    if A:
        for k, r in (A.get("camera_check") or {}).items():
            L.append("- Lake, airport-trained models at the river station, %s: %d camera-clear hours on %d days, fog followed %d times; Brier %s"
                     % (k, r["hours"], r["days"], r["fog_followed"], ", ".join("%s %.4f" % kv for kv in r["brier"].items())))
    return L


def git(*args):
    return subprocess.run(["git", "-C", LOCAL] + list(args), capture_output=True, text=True, timeout=900)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--only", default=""); ap.add_argument("--force", action="store_true")
    ap.add_argument("--mark", default="", help="record a stage as run by hand at today's data (comma-separated)")
    ap.add_argument("--no-sync", action="store_true"); ap.add_argument("--no-commit", action="store_true"); a = ap.parse_args()
    if os.path.exists(OFF):
        print("AUTO_OFF present: not running"); return 0
    if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 12 * 3600 and not a.dry_run:
        print("another run is in progress (%s)" % LOCK); return 0
    state = load("auto_state.json") or {}
    names = [a.only] if a.only else list(STAGES)
    if a.mark:
        for n in a.mark.split(","):
            state[n] = dict(measure=STAGES[n][0](), last_run=datetime.now().isoformat(timespec="minutes"), by_hand=True)
        json.dump(state, open(STATE, "w"), indent=1); print("marked:", a.mark); return 0
    if a.dry_run:
        for n in names:
            d, now, need, unit = due(n, state, a.force); print("%-13s %s: now %s, runs at %s -> %s" % (n, unit, now, round(need, 3), "RUN" if d else "wait"))
        return 0
    os.makedirs(os.path.join(REPORTS, "logs"), exist_ok=True); open(LOCK, "w").write(datetime.now().isoformat())
    try:
        lines = ["# Fog analyses, automatic run %s" % datetime.now().strftime("%Y-%m-%d %H:%M"), ""]
        if not a.no_sync:
            r = subprocess.run([PY, os.path.join(SAM, "sync_cameras.py")], capture_output=True, text=True, timeout=1800, cwd=ROOT)
            lines.append("Camera records synced: %s" % ((r.stdout.strip().replace("\n", "; ") or r.stderr.strip()[-200:]) or "nothing")); lines.append("")
        ran = 0
        for n in names:
            d, now, need, unit = due(n, state, a.force)
            if not d:
                lines.append("- **%s**: waiting (%s: %s now, runs at %s)" % (n, unit, now, round(need, 3))); continue
            if os.path.exists(OFF):
                lines.append("- **%s**: not run, AUTO_OFF appeared" % n); continue
            ok, msg = run_stage(n, os.path.join(REPORTS, "logs", n + ".log")); ran += 1
            if ok:
                state[n] = dict(measure=now, last_run=datetime.now().isoformat(timespec="minutes")); json.dump(state, open(STATE, "w"), indent=1)
            lines.append("- **%s**: %s (%s; %s: %s)" % (n, "ran" if ok else "FAILED", msg, unit, now) + ("" if ok else " - see reports/logs/%s.log; will be tried again" % n))
        lines += ["", "## Where the scores stand", ""] + headlines() + ["", "Stop these runs: create the empty file data/local/camnet/AUTO_OFF."]
        if ran or not os.path.exists(os.path.join(REPORTS, "latest.md")):
            txt = "\n".join(lines) + "\n"
            open(os.path.join(REPORTS, datetime.now().strftime("%Y-%m-%d") + ".md"), "w", encoding="utf-8").write(txt); open(os.path.join(REPORTS, "latest.md"), "w", encoding="utf-8").write(txt)
        print("\n".join(lines))
        if not a.no_commit:
            paths = [p for p in ("camnet", "sammamish/fog", "madis") if os.path.exists(os.path.join(LOCAL, p))]
            git("add", "-A", "--", *paths)
            if subprocess.run(["git", "-C", LOCAL, "diff", "--cached", "--quiet"]).returncode:
                c = git("commit", "--quiet", "-m", "Fog analyses: automatic run"); p = git("push", "--quiet")
                print("backup:", "committed and pushed" if not (c.returncode or p.returncode) else "commit/push failed: %s" % (c.stderr + p.stderr)[-200:])
    finally:
        if os.path.exists(LOCK):
            os.remove(LOCK)
    return 0


if __name__ == "__main__":
    sys.exit(main())
