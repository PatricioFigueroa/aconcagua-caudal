"""Regenerate the dashboard's predictions with the TimesFM 2.5 checkpoint."""
import argparse
from pathlib import Path

import pandas as pd

from forecasting import MODEL_ID, coverage, prediction_table, score

DATA = Path(__file__).resolve().parent / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=MODEL_ID)
    args = parser.parse_args()

    series = pd.read_csv(DATA / "caudal.csv", parse_dates=["fecha"], index_col="fecha")
    predictions = prediction_table(series["caudal_m3s"], args.checkpoint)
    temporary = DATA / "pronosticos.tmp"
    predictions.to_csv(temporary, index=False, float_format="%.6f")
    temporary.replace(DATA / "pronosticos.csv")
    print(f"{predictions['corte'].nunique()} fechas de corte")
    for horizon in (7, 14):
        print(f"\nDía {horizon} · cobertura P10–P90: {coverage(predictions, horizon):.1%}")
        print(score(predictions, horizon).to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
