"""Find lakeshore fog sites: an airport with an hourly visibility record within a few km of a lake whose water
temperature is measured continuously. Candidate sites for a pooled ("foundation") lake fog model.

    .venv/Scripts/python.exe research/lakes/lakeshore/find_sites.py

Sources (free, no key):
  * USGS water services: every lake/reservoir site (site type LK) with instantaneous water temperature (00010),
    state by state (the service takes one state per request).
  * NOAA CO-OPS: Great Lakes water-level stations that also report water temperature (a fixed list, checked).
  * NCEI's ISD station history (isd-history.csv): airports with hourly reports through 2023-2026 and their positions.
Matches each water site to airports within MAX_KM and keeps those whose ISD record covers 2023-01 to 2025-06 (NCEI's hourly
archive stops in August 2025 for many airports, Renton included: two full fog seasons, 2023-24 and 2024-25).
Writes data/local/lakeshore/candidates.json. Lake Washington (King County's buoy, Renton) is added by hand.
"""
import csv, io, json, math, os, time, urllib.request

CODE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(CODE, "..", "..", "..", "data", "local", "lakeshore"))
UA = {"User-Agent": "CoxswainSimulator lake study (research)"}
MAX_KM = 12.0
STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA "
          "RI SC SD TN TX UT VT VA WA WV WI WY").split()
COOPS = ["9063063", "9099064", "9075080", "9087031", "9063053", "9063079", "9063085", "9087044", "9087088", "9087096", "9099018",
         "9099090", "9014070", "9034052", "9044020", "9052000", "9052058", "9063028", "9087068", "9087072", "9075014", "9075065",
         "9076024", "9076070", "9087079", "9087023", "9087057", "9063038", "9063020", "9052030", "9014098"]


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read().decode("utf-8", "replace")


def km(a, b, c, d):
    p = math.pi / 180
    x = (d - b) * p * math.cos((a + c) / 2 * p); y = (c - a) * p
    return 6371 * math.hypot(x, y)


def usgs_sites():
    out = []
    for st in STATES:
        try:
            txt = get("https://waterservices.usgs.gov/nwis/site/?format=rdb&stateCd=%s&siteType=LK&parameterCd=00010&hasDataTypeCd=iv&siteStatus=all" % st)
        except Exception as e:
            print("  USGS %s: %s" % (st, str(e)[:80])); continue
        lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
        if len(lines) < 3:
            continue
        hd = lines[0].split("\t")
        for l in lines[2:]:
            r = dict(zip(hd, l.split("\t")))
            try:
                out.append(dict(source="usgs", id=r["site_no"], name=r["station_nm"], lat=float(r["dec_lat_va"]), lon=float(r["dec_long_va"]), state=st))
            except (KeyError, ValueError):
                pass
        time.sleep(0.3)
    return out


def coops_sites():
    out = []
    for s in COOPS:
        try:
            j = json.loads(get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=water_temperature&station=%s&begin_date=20251101"
                               "&end_date=20251102&time_zone=gmt&units=metric&format=json&interval=h&application=lake_fog_research" % s))
            if "metadata" in j:
                m = j["metadata"]; out.append(dict(source="coops", id=s, name=m["name"], lat=float(m["lat"]), lon=float(m["lon"]), state="GL"))
        except Exception as e:
            print("  CO-OPS %s: %s" % (s, str(e)[:80]))
        time.sleep(0.3)
    return out


def isd():
    p = os.path.join(OUT, "isd-history.csv")
    if not os.path.exists(p):
        open(p, "w", encoding="utf-8").write(get("https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv", timeout=300))
    out = []
    for r in csv.DictReader(open(p, encoding="utf-8")):
        try:
            if r["CTRY"] != "US" or not r["ICAO"].startswith("K") or r["BEGIN"] > "20230101" or r["END"] < "20250601":
                continue
            out.append(dict(icao=r["ICAO"], usaf=r["USAF"], wban=r["WBAN"], name=r["STATION NAME"], lat=float(r["LAT"]), lon=float(r["LON"]),
                            elev_m=float(r["ELEV(M)"]) if r["ELEV(M)"] else None))
        except ValueError:
            pass
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "water_sites.json")
    if os.path.exists(cache):
        W, G = json.load(open(cache))
    else:
        W, G = usgs_sites(), coops_sites(); json.dump([W, G], open(cache, "w"))
    print(len(W), "USGS lake sites with water temperature;", len(G), "Great Lakes CO-OPS stations with water temperature")
    A = isd(); print(len(A), "US airports with hourly records 2023-2026")
    cands = []
    for w in W + G:
        near = sorted(((km(w["lat"], w["lon"], a["lat"], a["lon"]), a) for a in A), key=lambda x: x[0])
        for d, a in near:
            if d > MAX_KM:
                break
            cands.append(dict(water=w, airport=a, km=round(d, 2)))
    cands.append(dict(water=dict(source="kingcounty", id="Washington", name="Lake Washington buoy (King County)", lat=47.61, lon=-122.25, state="WA"),
                      airport=next(a for a in A if a["icao"] == "KRNT"), km=None))
    json.dump(cands, open(os.path.join(OUT, "candidates.json"), "w"), indent=1)
    for c in cands:
        print("%-6s %-5s %-40s %-28s %s km" % (c["water"]["source"], c["airport"]["icao"], c["water"]["name"][:40], c["airport"]["name"][:28], c["km"]))


if __name__ == "__main__":
    main()
