"""More wind stations for a lake model: every weather station WSDOT's public map layer lists around the lake, with the
history findu keeps (about two months for CWOP) and the forecast as issued at each.

    .venv/Scripts/python.exe research/lakes/wind_stations.py data/local/<lake>/lake.json

* WSDOT's ArcGIS layer TravelInfoCamerasWeather/FeatureServer/1 (public, no key): CWOP home stations and WSDOT road
  weather stations with position and current values. One request. Saved as history/layer_stations.json.
* CWOP stations not already in history/: findu's table (fetch_history.findu), 2 s apart, and the Open-Meteo
  forecast archive at each (gfs_seamless, as the page uses). Saved as history/<call>.csv, forecast_<call>.csv, the same
  files fetch_history.py writes (so calibrate.py can take them if lake.json lists them; it does not by default).
* WSDOT road stations (the Traveler API, key in data/local/keys.env): WSDOT keeps only about a week of history
  (2026-12-07: 1 Nov, 10/20/30 Nov all empty; 6-7 Dec present), so their history cannot be tested yet; noted here only.
Public data of other people's stations: kept in data/local; names by place only.
"""
import json, os, sys, time, urllib.parse, urllib.request

import fetch_history as FH                                 # reads sys.argv[1] (the lake.json) on import

LAYER = "https://data.wsdot.wa.gov/arcgis/rest/services/TravelInformation/TravelInfoCamerasWeather/FeatureServer/1/query"
PAD = (0.06, 0.08)                                         # degrees beyond the lake's DEM box


def layer():
    la0, lo0, la1, lo1 = FH.CFG["dem_bounds"]
    q = dict(where="1=1", geometry="%s,%s,%s,%s" % (lo0 - PAD[1], la0 - PAD[0], lo1 + PAD[1], la1 + PAD[0]), geometryType="esriGeometryEnvelope",
             inSR=4326, outSR=4326, outFields="WeatherStationDescription,WeatherReportDateTime,WindSpeed", f="json")
    j = json.loads(FH.get(LAYER + "?" + urllib.parse.urlencode(q)))
    out = []
    for f in j.get("features", []):
        d = f["attributes"]["WeatherStationDescription"]; call = d.split()[0]
        # CWOP ids (CW1234...) and amateur-radio APRS calls (KE7JL, KE7PGE-13) both have a digit; WSDOT's own stations are named
        cwop = any(ch.isdigit() for ch in call) and call.replace("-", "").isalnum() and call.upper() == call
        out.append(dict(call=call if cwop else None, desc=d if not cwop else " ".join(d.split()[1:]).title(), lat=f["geometry"]["y"], lon=f["geometry"]["x"], cwop=cwop))
    return out


def main():
    os.makedirs(FH.OUT, exist_ok=True)
    S = layer()
    json.dump(S, open(os.path.join(FH.OUT, "layer_stations.json"), "w"), indent=1)
    print("%d stations in WSDOT's layer around the lake (%d CWOP)" % (len(S), sum(s["cwop"] for s in S)))
    for s in S:
        if not s["cwop"]:
            print("  WSDOT road station, history ~1 week only: %s (%.4f, %.4f)" % (s["desc"], s["lat"], s["lon"])); continue
        if os.path.exists(os.path.join(FH.OUT, "%s.csv" % s["call"])):
            print("  %s: already in history/" % s["call"]); continue
        FH.STATIONS.clear(); FH.STATIONS[s["call"]] = (s["lat"], s["lon"])
        try:
            FH.main()
        except Exception as e:                                  # noqa: BLE001
            print("  %s failed: %s" % (s["call"], str(e)[:100]))
        time.sleep(2)


if __name__ == "__main__":
    main()
