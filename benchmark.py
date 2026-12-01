"""Regenerate the dashboard's predictions with the TimesFM 2.5 checkpoint."""
import argparse
from pathlib import Path

import pandas as pd

from forecasting import HORIZONS, MODEL_ID, add_local_predictions, coverage, prediction_table, score

DATA = Path(__file__).resolve().parent / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=MODEL_ID)
    parser.add_argument(
        "--solo-local", action="store_true",
        help="Reentrena el modelo local y reutiliza los pronósticos de TimesFM del CSV.",
    )
    args = parser.parse_args()

    series = pd.read_csv(DATA / "caudal.csv", parse_dates=["fecha"], index_col="fecha")["caudal_m3s"]
    if args.solo_local:
        existing = pd.read_csv(DATA / "pronosticos.csv", parse_dates=["corte", "fecha"])
        predictions = add_local_predictions(series, existing)
    else:
        predictions = prediction_table(series, args.checkpoint)
    temporary = DATA / "pronosticos.tmp"
    predictions.to_csv(temporary, index=False, float_format="%.6f")
    temporary.replace(DATA / "pronosticos.csv")
    print(f"{predictions['corte'].nunique()} fechas de corte")
    print("\nTrayectoria de 1 a 14 días")
    print(score(predictions, 14, trajectory=True).to_string(index=False, float_format="%.3f"))
    for horizon in HORIZONS:
        cuts = int(predictions["horizonte"].eq(horizon).sum())
        if not cuts:
            continue
        print(f"\nDía {horizon} · {cuts} cortes · cobertura P10–P90: {coverage(predictions, horizon):.1%}")
        print(score(predictions, horizon).to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
