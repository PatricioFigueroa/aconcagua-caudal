"""Forecasting and date-aligned historical evaluation for one daily gauge."""
import numpy as np
import pandas as pd

HORIZON = 14
CONTEXT = 736
FIRST_ORIGIN = pd.Timestamp("2015-01-01")
MODEL_ID = "google/timesfm-2.5-200m-pytorch"
MODEL_REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
LAGS = (0, 1, 2, 3, 7, 14, 30)


def features(series: pd.Series) -> pd.DataFrame:
    data = pd.DataFrame({f"rezago_{lag}": series.shift(lag) for lag in LAGS})
    seasonal_phase = 2 * np.pi * (series.index.day_of_year - 1) / 365.25
    data["dia_seno"] = np.sin(seasonal_phase)
    data["dia_coseno"] = np.cos(seasonal_phase)
    return data


def eligible_origins(series: pd.Series) -> list[pd.Timestamp]:
    origins = pd.date_range(FIRST_ORIGIN, series.index[-1], freq="14D")
    eligible = []
    for origin in origins:
        history = series.loc[:origin].tail(CONTEXT)
        future = series.loc[origin + pd.Timedelta(days=1):].head(HORIZON)
        if len(history) != CONTEXT or len(future) != HORIZON:
            continue
        if pd.isna(history.iloc[-1]) or not future.notna().all():
            continue
        if history.notna().mean() >= 0.95:
            eligible.append(origin)
    return eligible


def boosted_forecast(series: pd.Series, origins: list[pd.Timestamp]) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor

    predictors = features(series)
    last_training_date = FIRST_ORIGIN - pd.Timedelta(days=1)
    forecasts = []
    for day in range(1, HORIZON + 1):
        target = series.shift(-day)
        # Both the input window and its label must end before the test period.
        train_end = last_training_date - pd.Timedelta(days=day)
        train = target.notna() & series.notna() & (target.index <= train_end)
        model = HistGradientBoostingRegressor(max_iter=160, random_state=42)
        model.fit(predictors.loc[train], target.loc[train])
        forecasts.append(model.predict(predictors.loc[origins]))
    return np.maximum(np.stack(forecasts, axis=1), 0)


def timesfm_forecast(contexts: list[np.ndarray], checkpoint: str = MODEL_ID):
    import timesfm
    import torch

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        checkpoint,
        revision=MODEL_REVISION if checkpoint == MODEL_ID else None,
        torch_compile=False,
    )
    model.compile(timesfm.ForecastConfig(
        max_context=CONTEXT,
        max_horizon=HORIZON,
        per_core_batch_size=4,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        fix_quantile_crossing=True,
    ))
    with torch.inference_mode():
        _, quantiles = model.forecast(horizon=HORIZON, inputs=contexts.copy())

    # Index 0 is the point forecast. Indices 1–9 are the deciles.
    if quantiles.shape != (len(contexts), HORIZON, 10):
        raise ValueError(f"Forma inesperada del pronóstico: {quantiles.shape}")
    return np.maximum(quantiles[:, :, [1, 5, 9]], 0)


def prediction_table(series: pd.Series, checkpoint: str = MODEL_ID) -> pd.DataFrame:
    origins = eligible_origins(series)
    if not origins:
        raise ValueError("La serie no contiene fechas evaluables en el período de prueba.")
    contexts = [series.loc[:origin].tail(CONTEXT).to_numpy() for origin in origins]
    boosted = boosted_forecast(series, origins)
    quantiles = timesfm_forecast(contexts, checkpoint)
    dates = pd.DatetimeIndex(origins).repeat(HORIZON)
    horizons = np.tile(np.arange(1, HORIZON + 1), len(origins))
    targets = dates + pd.to_timedelta(horizons, unit="D")
    return pd.DataFrame({
        "corte": dates,
        "fecha": targets,
        "horizonte": horizons,
        "observado": series.loc[targets].to_numpy(),
        "persistencia": np.repeat(series.loc[origins].to_numpy(), HORIZON),
        "boosting": boosted.ravel(),
        "timesfm_p10": quantiles[:, :, 0].ravel(),
        "timesfm_p50": quantiles[:, :, 1].ravel(),
        "timesfm_p90": quantiles[:, :, 2].ravel(),
    })


def score(predictions: pd.DataFrame, horizon: int) -> pd.DataFrame:
    sample = predictions.loc[predictions["horizonte"].eq(horizon)]
    rows = []
    for name, column in (
        ("Persistencia", "persistencia"),
        ("Gradient boosting", "boosting"),
        ("TimesFM 2.5", "timesfm_p50"),
    ):
        errors = sample[column] - sample["observado"]
        rows.append({
            "Modelo": name,
            "MAE (m³/s)": errors.abs().mean(),
            "RMSE (m³/s)": np.sqrt(errors.pow(2).mean()),
            "Sesgo (m³/s)": errors.mean(),
        })
    return pd.DataFrame(rows)


def coverage(predictions: pd.DataFrame, horizon: int) -> float:
    sample = predictions.loc[predictions["horizonte"].eq(horizon)]
    return float(sample["observado"].between(
        sample["timesfm_p10"], sample["timesfm_p90"]
    ).mean())
