import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting import HORIZONS, FIRST_ORIGIN, bootstrap_improvement, coverage, eligible_origins, local_features, score, select_horizon

DATA = Path(__file__).resolve().parents[1] / "data"


class ForecastingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_csv(
            DATA / "caudal.csv", parse_dates=["fecha"], index_col="fecha"
        )["caudal_m3s"]
        cls.predictions = pd.read_csv(
            DATA / "pronosticos.csv", parse_dates=["corte", "fecha"]
        )

    def test_features_are_unchanged_by_future_observations(self):
        full = local_features(self.history)
        past = local_features(self.history.loc[:FIRST_ORIGIN])
        pd.testing.assert_series_equal(full.loc[FIRST_ORIGIN], past.loc[FIRST_ORIGIN])

    def test_predictions_align_with_observations_and_origin(self):
        predictions = self.predictions
        days = (predictions["fecha"] - predictions["corte"]).dt.days
        self.assertTrue(days.eq(predictions["horizonte"]).all())
        self.assertTrue(predictions.groupby("corte").size().isin(HORIZONS).all())
        self.assertFalse(predictions.duplicated(["corte", "horizonte"]).any())
        self.assertTrue(predictions["observado"].eq(self.history.loc[predictions["fecha"]].to_numpy()).all())
        self.assertTrue(predictions["persistencia"].eq(self.history.loc[predictions["corte"]].to_numpy()).all())
        self.assertTrue(predictions["modelo_local"].notna().all())
        self.assertTrue(predictions["modelo_local"].ge(0).all())

    def test_quantiles_and_metrics(self):
        predictions = self.predictions
        self.assertTrue(predictions["timesfm_p10"].le(predictions["timesfm_p50"]).all())
        self.assertTrue(predictions["timesfm_p50"].le(predictions["timesfm_p90"]).all())
        self.assertTrue(predictions["timesfm_p10"].ge(0).all())
        for horizon in HORIZONS:
            self.assertTrue(0 <= coverage(predictions, horizon) <= 1)
            self.assertEqual(len(score(predictions, horizon)), 5 if horizon <= 14 else 4)
            expected = select_horizon(predictions, horizon)
            self.assertEqual(sorted(expected["corte"].unique()), eligible_origins(self.history, horizon))
            self.assertTrue(expected.groupby("corte").size().eq(horizon).all())
            expected_mae = expected["modelo_local"].sub(expected["observado"]).abs().mean()
            actual = score(predictions, horizon, trajectory=True).set_index("Modelo")
            self.assertAlmostEqual(actual.loc["Modelo entrenado", "MAE (m³/s)"], expected_mae)

    def test_features_ignore_data_after_a_mid_series_origin(self):
        origin = self.history.index[1000]
        altered = self.history.copy()
        altered.loc[altered.index > origin] = 1e6
        pd.testing.assert_series_equal(
            local_features(self.history).loc[origin], local_features(altered).loc[origin]
        )

    def test_score_known_values(self):
        table = pd.DataFrame({
            "corte": pd.to_datetime(["2020-01-01"] * 2), "horizonte": [1, 2],
            "observado": [10.0, 20.0], "modelo_local": [12.0, 17.0],
            "persistencia": [10.0, 10.0], "estacional": [10.0, 20.0],
        })
        row = score(table, 2, trajectory=True).set_index("Modelo").loc["Modelo entrenado"]
        self.assertAlmostEqual(row["MAE (m³/s)"], 2.5)
        self.assertAlmostEqual(row["RMSE (m³/s)"], np.sqrt(6.5))
        self.assertAlmostEqual(row["Sesgo (m³/s)"], -0.5)
        self.assertAlmostEqual(coverage(table.assign(timesfm_p10=[9.0, 15.0], timesfm_p90=[11.0, 19.0]), 2), 0.0)

    def test_bootstrap_is_deterministic_and_ci_contains_estimate(self):
        first = bootstrap_improvement(self.predictions)
        self.assertEqual(first, bootstrap_improvement(self.predictions))
        estimate, low, high = first
        self.assertLessEqual(low, estimate)
        self.assertLessEqual(estimate, high)
        expected = self.predictions.loc[self.predictions["horizonte"].le(14) & self.predictions["corte"].isin(
            self.predictions.loc[self.predictions["horizonte"].eq(14), "corte"])]
        mae = lambda c: expected[c].sub(expected["observado"]).abs().mean()
        self.assertAlmostEqual(estimate, 1 - mae("modelo_local") / mae("timesfm_p50"))

    def test_bootstrap_known_value(self):
        table = pd.DataFrame({
            "corte": pd.to_datetime(["2020-01-01", "2020-01-15"]), "horizonte": [14, 14],
            "observado": [10.0, 10.0], "modelo_local": [11.0, 11.0], "timesfm_p50": [12.0, 12.0],
        })
        self.assertEqual(bootstrap_improvement(table, resamples=50), (0.5, 0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
