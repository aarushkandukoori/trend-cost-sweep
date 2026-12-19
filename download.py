"""Download the raw series into data/raw. Run once: python download.py

The FRED series come from ALFRED, the St. Louis Fed archive site, which
serves the same series and the latest vintage."""
import io
import time
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
FRED = ["DEXJPUS", "DEXUSEU", "DEXUSUK", "DEXCAUS", "DEXSZUS", "DEXUSAL",
        "DCOILWTICO", "DCOILBRENTEU", "DHHNGSP"]
FRENCH = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_Factors_daily_CSV.zip")


def get(url):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3"})
            with urllib.request.urlopen(req, timeout=90) as f:
                return f.read()
        except Exception as e:
            print("retry", url, e)
            time.sleep(20)
    raise SystemExit("could not download " + url)


RAW.mkdir(parents=True, exist_ok=True)
for sid in FRED:
    time.sleep(3)
    data = get("https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=" + sid)
    (RAW / (sid + ".csv")).write_bytes(data)
    print(sid, len(data), "bytes")

zf = zipfile.ZipFile(io.BytesIO(get(FRENCH)))
name = zf.namelist()[0]
(RAW / "french_daily.csv").write_bytes(zf.read(name))
(RAW / "downloaded_on.txt").write_text(str(date.today()) + "\n")
print("french", name)
