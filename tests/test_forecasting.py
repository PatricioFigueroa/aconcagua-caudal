import unittest
from pathlib import Path

import pandas as pd

from forecasting import FIRST_ORIGIN, HORIZON, coverage, features, score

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
        full = features(self.history)
        past = features(self.history.loc[:FIRST_ORIGIN])
        pd.testing.assert_series_equal(full.loc[FIRST_ORIGIN], past.loc[FIRST_ORIGIN])

    def test_predictions_align_with_observations_and_origin(self):
        predictions = self.predictions
        days = (predictions["fecha"] - predictions["corte"]).dt.days
        self.assertTrue(days.eq(predictions["horizonte"]).all())
        self.assertTrue(predictions.groupby("corte").size().eq(HORIZON).all())
        self.assertTrue(predictions["observado"].eq(self.history.loc[predictions["fecha"]].to_numpy()).all())
        self.assertTrue(predictions["persistencia"].eq(self.history.loc[predictions["corte"]].to_numpy()).all())

    def test_quantiles_and_metrics(self):
        predictions = self.predictions
        self.assertTrue(predictions["timesfm_p10"].le(predictions["timesfm_p50"]).all())
        self.assertTrue(predictions["timesfm_p50"].le(predictions["timesfm_p90"]).all())
        self.assertTrue(predictions["timesfm_p10"].ge(0).all())
        for horizon in (7, 14):
            self.assertTrue(0 <= coverage(predictions, horizon) <= 1)
            self.assertEqual(len(score(predictions, horizon)), 3)


if __name__ == "__main__":
    unittest.main()
