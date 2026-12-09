"""A catalogue of public traffic cameras across greater Seattle, east to SR 203, for the fog camera network.

    .venv/Scripts/python.exe research/lakes/camnet/build_catalogue.py

Why (user, 2026-12-08): use the network of traffic cameras to forecast fog at one point from visibility drops at others.
No agency keeps an archive, so the network has to be recorded (site relay/cam_network.py); this builds its camera list.
Box: 47.25-47.90 N, 122.45-121.85 W (Tacoma's north edge to Everett's south edge, Puget Sound to Duvall-Carnation-Fall City).
Sources (all public, no key):
  wsdot      WSDOT ArcGIS TravelInfoCamerasWeather/FeatureServer/0 (title, image URL, position)
  seattle    Seattle DOT travelers map (web.seattle.gov/Travelers/api/Map/Data, type 2), its own cameras only
  redmond    City of Redmond gis.redmond.gov Traffic/Cameras/MapServer/0 (published, enabled)
  issaquah   City of Issaquah apps.issaquahwa.gov traffic_cameras MapServer (its own cameras; WSDOT's left to wsdot)
  sammamish  City of Sammamish traffic cameras page (no positions published: placed by street grid, +-150 m)
  kingco     King County Roads (gismaps.kingcounty.gov RoadAlerts/KingCo_Traffic_Cameras): rural roads, the east plateau
             and the Snoqualmie valley side, where the others are thin
Bellevue serves video only (trafficmap.bellevuewa.gov) and is left out.
Thinning, to stay light on every server: one camera per CELL (about 1.3 km) per source, the first by title; every camera
within LAKE_KM of Lake Sammamish is kept. The ten cameras the lake recorder already reads (relay/wsdot_cam.py) are left
out (they are recorded there, with the same measurements). Elevation from Open-Meteo's elevation API (90 m DEM).
Writes data/local/camnet/cameras_all.json (everything found) and the site's relay/cameras.json (the thinned list).
"""
import json, math, os, re, time, urllib.parse, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "data", "local", "camnet")
SITE = os.path.join(ROOT, "data", "local", "raceday", "site", "relay", "cameras.json")
BOX = (47.25, 47.90, -122.45, -121.85)
CELL = (0.012, 0.018)
LAKE = (47.60, -122.09); LAKE_KM = 9.0
UA = {"User-Agent": "Mozilla/5.0 (lake fog research; camera catalogue, a few requests)"}
LAKE_RECORDER = {"520vc01225", "520vc01169", "520vc01183", "520vc01184"}
SAMM = {  # 228th Ave at lon -122.0345; numbered streets ~0.000905 deg of latitude apart from Main (47.6097)
    "01_228th_and_IPLR": (47.5826, -122.0345, "228th Ave SE at Issaquah-Pine Lake Rd"), "02_228th_and_SE_24th": (47.5880, -122.0345, "228th Ave SE at SE 24th"),
    "03_228th_and_SE_20th": (47.5916, -122.0345, "228th Ave SE at SE 20th"), "03_Sahalee_and_NE_37th": (47.6432, -122.0470, "Sahalee Way NE at NE 37th"),
    "04_228th_and_SE_16th": (47.5952, -122.0345, "228th Ave SE at SE 16th"), "05_228th_and_SE_10th": (47.6007, -122.0345, "228th Ave SE at SE 10th"),
    "06_228th_and_SE_8th": (47.6025, -122.0345, "228th Ave SE at SE 8th"), "07_228th_and_SE_4th": (47.6061, -122.0345, "228th Ave SE at SE 4th"),
    "08_228th_and_E_Main": (47.6097, -122.0345, "228th Ave at E Main"), "09_228th_and_NE_4th": (47.6133, -122.0345, "228th Ave NE at NE 4th"),
    "10_228th_and_NE_8th": (47.6170, -122.0345, "228th Ave NE at NE 8th"), "11_228th_and_NE_12th": (47.6206, -122.0345, "228th Ave NE at NE 12th"),
    "12_228th_and_NE_25th": (47.6323, -122.0345, "228th Ave NE at NE 25th Way"), "14_NE_8th_and_242nd": (47.6170, -122.0160, "NE 8th St at 242nd Ave NE")}
SAMM_RECORDED = {"03_Sahalee_and_NE_37th", "12_228th_and_NE_25th", "11_228th_and_NE_12th", "09_228th_and_NE_4th", "04_228th_and_SE_16th", "01_228th_and_IPLR"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.loads(r.read())


def inbox(lat, lon):
    return BOX[0] <= lat <= BOX[1] and BOX[2] <= lon <= BOX[3]


def km(a, b):
    return 111.2 * math.hypot(a[0] - b[0], (a[1] - b[1]) * math.cos(math.radians(a[0])))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


def wsdot():
    q = ("https://data.wsdot.wa.gov/arcgis/rest/services/TravelInformation/TravelInfoCamerasWeather/FeatureServer/0/query?where=1%3D1"
         "&geometry={2},{0},{3},{1}&geometryType=esriGeometryEnvelope&inSR=4326&outSR=4326&outFields=CameraTitle,ImageURL&f=json").format(*BOX)
    out = []
    for f in get(q)["features"]:
        a, g = f["attributes"], f["geometry"]; u = a.get("ImageURL") or ""
        cid = os.path.basename(u).replace(".jpg", "")
        if u.startswith("https://images.wsdot.wa.gov/") and cid not in LAKE_RECORDER:
            out.append(dict(id="w_" + cid, src="wsdot", url=u, lat=round(g["y"], 5), lon=round(g["x"], 5), title=a.get("CameraTitle") or cid))
    return out


def seattle():
    out = []
    for f in get("https://web.seattle.gov/Travelers/api/Map/Data?zoomId=13&type=2")["Features"]:
        lat, lon = f["PointCoordinate"]
        for c in f["Cameras"][:1]:
            if c.get("Type") == "sdot" and c.get("ImageUrl"):
                out.append(dict(id="s_" + slug(c["Id"]), src="seattle", url="https://www.seattle.gov/trafficcams/images/" + urllib.parse.quote(c["ImageUrl"]),
                                lat=round(lat, 5), lon=round(lon, 5), title=c.get("Description") or c["Id"]))
    return out


def redmond():
    q = ("https://gis.redmond.gov/arcgis/rest/services/Traffic/Cameras/MapServer/0/query?where=d_Published%3D%27Yes%27+and+d_CameraStatus%3D%27Enabled%27"
         "&outFields=ImagePath,Description,TCID&outSR=4326&f=json")
    return [dict(id="r_%s" % f["attributes"]["TCID"], src="redmond", url=f["attributes"]["ImagePath"], lat=round(f["geometry"]["y"], 5),
                 lon=round(f["geometry"]["x"], 5), title=f["attributes"].get("Description") or "") for f in get(q)["features"] if f["attributes"].get("ImagePath")]


def issaquah():
    q = "https://apps.issaquahwa.gov/server/rest/services/General_Mapservices/traffic_cameras/MapServer/0/query?where=1%3D1&outFields=Description,CamURL&outSR=4326&f=json"
    out = []
    for f in get(q)["features"]:
        u = f["attributes"].get("CamURL") or ""
        if "products.issaquahwa.gov/cams/" in u:
            out.append(dict(id="i_" + slug(os.path.basename(u).replace(".jpg", "")), src="issaquah", url=u, lat=round(f["geometry"]["y"], 5),
                            lon=round(f["geometry"]["x"], 5), title=f["attributes"].get("Description") or ""))
    return out


def kingco():
    q = ("https://gismaps.kingcounty.gov/ArcGIS/rest/services/RoadAlerts/KingCo_Traffic_Cameras/MapServer/0/query?where=CurrentStatus%3D%27Active%27"
         "&outFields=Location,ImageURL,TrafficCameraID&outSR=4326&f=json")
    return [dict(id="k_%s" % f["attributes"]["TrafficCameraID"], src="kingco", url=f["attributes"]["ImageURL"], lat=round(f["geometry"]["y"], 5),
                 lon=round(f["geometry"]["x"], 5), title=f["attributes"].get("Location") or "") for f in get(q)["features"]
            if f.get("geometry") and (f["attributes"].get("ImageURL") or "").startswith("https://info.kingcounty.gov/")]


def sammamish():
    return [dict(id="m_" + slug(k), src="sammamish", url="https://sammamish.azurewebsites.net/Static/TrafficCameras/%s.jpg" % k, lat=v[0], lon=v[1], title=v[2])
            for k, v in SAMM.items() if k not in SAMM_RECORDED]


def elevations(C):
    for i in range(0, len(C), 100):
        part = C[i:i + 100]
        d = get("https://api.open-meteo.com/v1/elevation?latitude=%s&longitude=%s" % (",".join(str(c["lat"]) for c in part), ",".join(str(c["lon"]) for c in part)))
        for c, e in zip(part, d["elevation"]):
            c["elev_m"] = round(e)
        time.sleep(1)


def main():
    allc = []
    for fn in (wsdot, seattle, redmond, issaquah, sammamish, kingco):
        try:
            got = [c for c in fn() if inbox(c["lat"], c["lon"])]
        except Exception as e:
            print(fn.__name__, "failed:", str(e)[:100]); got = []
        print("%-10s %4d cameras in the box" % (fn.__name__, len(got))); allc += got; time.sleep(1)
    seen, keep = set(), []
    for c in sorted(allc, key=lambda c: (c["src"], c["title"])):
        cell = (c["src"], int(c["lat"] / CELL[0]), int(c["lon"] / CELL[1]))
        near = km((c["lat"], c["lon"]), LAKE) <= LAKE_KM
        if near or cell not in seen:
            keep.append(c)
        seen.add(cell)
    ids = [c["id"] for c in keep]; assert len(ids) == len(set(ids)), "duplicate ids"
    elevations(keep)
    os.makedirs(OUT, exist_ok=True)
    json.dump(allc, open(os.path.join(OUT, "cameras_all.json"), "w"), indent=0)
    json.dump(dict(box=BOX, cell_deg=CELL, cameras=keep), open(SITE, "w"), indent=0)
    by = {}
    for c in keep:
        by[c["src"]] = by.get(c["src"], 0) + 1
    print("kept", len(keep), by, "| elevation %d to %d m" % (min(c["elev_m"] for c in keep), max(c["elev_m"] for c in keep)))


if __name__ == "__main__":
    main()
