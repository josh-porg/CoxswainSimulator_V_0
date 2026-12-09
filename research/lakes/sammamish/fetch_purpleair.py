"""PurpleAir sensors on the slopes around Lake Sammamish: hourly temperature and humidity, for the overnight cold pool.

    .venv/Scripts/python.exe research/lakes/sammamish/fetch_purpleair.py [START_DATE] [END_DATE]

Why: the north-end fog line's evening-before chance cannot see the cold pool forming in the valley (the forecast runs
too warm there). PurpleAir's outdoor sensors sit from lake level to about 550 ft on both sides of the lake, so the
difference between low and high sensors overnight measures the cold pool directly.

Needs the user's own read key in data/local/keys.env as PURPLEAIR_API_KEY (never committed). One list request, then
hourly-average history in 14-day pieces per sensor, a second apart. Points are spent per row and field; the script
prints the balance before and after. Saves data/local/sammamish/purpleair/sensors.json (index, position, altitude;
no names, which owners choose and may be personal) and history/<index>.csv. Existing files are extended, not refetched.
"""
import csv, json, os, sys, time, urllib.request
from datetime import datetime, timedelta, timezone

CODE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.abspath(os.path.join(CODE, "..", "..", "..", "data", "local", "sammamish"))
OUT = os.path.join(HERE, "purpleair")
KEYS = os.path.abspath(os.path.join(HERE, "..", "keys.env"))
API = "https://api.purpleair.com/v1/"
BOX = dict(nwlat=47.70, nwlng=-122.17, selat=47.53, selng=-122.01)
CHUNK_DAYS = 14


def key():
    return dict(l.strip().split("=", 1) for l in open(KEYS) if "=" in l)["PURPLEAIR_API_KEY"]


def get(path, k):
    req = urllib.request.Request(API + path, headers={"X-API-Key": k, "User-Agent": "CoxswainSimulator lake study (research)"})
    return json.loads(urllib.request.urlopen(req, timeout=90).read())


def points(k):
    try:
        return get("organization", k).get("remaining_points")
    except Exception:
        return None


def main(start, end):
    k = key(); os.makedirs(os.path.join(OUT, "history"), exist_ok=True)
    print("points before:", points(k))
    q = "sensors?fields=latitude,longitude,altitude,date_created,last_seen&location_type=0&max_age=86400&" + "&".join("%s=%s" % kv for kv in BOX.items())
    d = get(q, k); F = d["fields"]
    S = [dict(zip(F, r)) for r in d["data"]]
    S = [s for s in S if s.get("altitude") is not None]
    json.dump(dict(fetched=datetime.now(timezone.utc).isoformat(timespec="seconds"), box=BOX, sensors=S), open(os.path.join(OUT, "sensors.json"), "w"), indent=1)
    print(len(S), "outdoor sensors with an altitude")
    t0 = int(start.replace(tzinfo=timezone.utc).timestamp()); t_end = int(end.replace(tzinfo=timezone.utc).timestamp())
    for s in S:
        idx = s["sensor_index"]; p = os.path.join(OUT, "history", "%d.csv" % idx)
        have = {}
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                have[int(r["time_stamp"])] = r
        first = max(t0, int(s.get("date_created") or t0))
        a = max([first] + [max(have) + 1] if have else [first])
        rows = 0
        while a < t_end:
            b = min(a + CHUNK_DAYS * 86400, t_end)
            try:
                h = get("sensors/%d/history?start_timestamp=%d&end_timestamp=%d&average=60&fields=temperature,humidity" % (idx, a, b), k)
                for r in h.get("data", []):
                    row = dict(zip(h["fields"], r)); have[int(row["time_stamp"])] = row; rows += 1
            except Exception as e:
                print("  sensor %d %s: %s" % (idx, datetime.fromtimestamp(a, timezone.utc).date(), str(e)[:120]))
            a = b; time.sleep(1.1)
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["time_stamp", "temperature", "humidity"])
            for t in sorted(have):
                w.writerow([t, have[t].get("temperature"), have[t].get("humidity")])
        print("  sensor %d alt %4s ft: +%d rows (%d total)" % (idx, s["altitude"], rows, len(have)))
    print("points after:", points(k))


if __name__ == "__main__":
    a = datetime.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime(2026, 10, 1)
    b = datetime.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else datetime.now(timezone.utc).replace(tzinfo=None)
    main(a, b)
