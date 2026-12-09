"""Puget Sound water temperature, hourly, 2018 on: NOAA CO-OPS station 9446484 (Tacoma, Commencement Bay).

    .venv/Scripts/python.exe research/lakes/camnet/fetch_water.py

For the fog field's water term (field_interp.py): air next to the Sound is held toward the water's temperature. Seattle's
own tide station (9447130) serves no water temperature; Tacoma's does. One request per year (the API's limit for
hourly data), 2 s apart. Times UTC. Writes data/local/camnet/sound_water_9446484.csv (time_utc, water_c).
The lake's water is King County's buoy (data/local/sammamish/buoy, lake_fog_data.water).
"""
import os, time, urllib.request
from datetime import date

OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "local", "camnet", "sound_water_9446484.csv"))
URL = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=water_temperature&station=9446484&begin_date=%d0101&end_date=%d1231"
       "&interval=h&units=metric&time_zone=gmt&format=csv&application=lake_fog_research")

if __name__ == "__main__":
    rows = []
    for y in range(2018, date.today().year + 1):
        txt = urllib.request.urlopen(urllib.request.Request(URL % (y, y), headers={"User-Agent": "lake fog research"}), timeout=120).read().decode()
        n = 0
        for line in txt.splitlines()[1:]:
            f = line.split(",")
            try:
                rows.append((f[0].replace(" ", "T"), float(f[1]))); n += 1
            except (ValueError, IndexError):
                pass
        print(y, n, "hours", flush=True); time.sleep(2)
    with open(OUT, "w") as fh:
        fh.write("time_utc,water_c\n"); fh.writelines("%s,%.1f\n" % r for r in rows)
    print("wrote", len(rows), "hours")
