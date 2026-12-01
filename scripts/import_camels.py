"""Extract the Chacabuquito daily series from the cited CAMELS-CL release."""
import argparse
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://store.pangaea.de/Publications/Alvarez-Garreton-etal_2018/"
    "2_CAMELScl_streamflow_m3s.zip"
)
GAUGE = "5410002"
START = "1990-01-01"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()

    archive = args.archive
    if archive is None:
        archive = ROOT / ".cache" / "camels-cl-streamflow.zip"
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            temporary = archive.with_suffix(".part")
            urlretrieve(URL, temporary)
            temporary.replace(archive)

    with ZipFile(archive) as source:
        with source.open("2_CAMELScl_streamflow_m3s.txt") as table:
            data = pd.read_csv(table, sep="\t", usecols=["gauge_id", GAUGE], dtype="string")
    dates = pd.DatetimeIndex(pd.to_datetime(data["gauge_id"]), name="fecha")
    discharge = pd.to_numeric(data[GAUGE], errors="coerce").to_numpy()
    series = pd.Series(discharge, index=dates, name="caudal_m3s").sort_index()
    series = series.where(series.ge(0)).loc[START:].asfreq("D")
    series.loc[:series.last_valid_index()].to_csv(ROOT / "data/caudal.csv")


if __name__ == "__main__":
    main()
