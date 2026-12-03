"""Forecasting and date-aligned historical evaluation for one daily gauge."""
import numpy as np
import pandas as pd

HORIZONS = (7, 14, 30, 60, 90, 360)
BASELINE_HORIZON = 14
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


def eligible_origins(series: pd.Series, horizon: int = BASELINE_HORIZON) -> list[pd.Timestamp]:
    origins = pd.date_range(FIRST_ORIGIN, series.index[-1], freq="14D")
    eligible = []
    for origin in origins:
        history = series.loc[:origin].tail(CONTEXT)
        future = series.loc[origin + pd.Timedelta(days=1):].head(horizon)
        if len(history) != CONTEXT or len(future) != horizon:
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
    for day in range(1, BASELINE_HORIZON + 1):
        target = series.shift(-day)
        # Both the input window and its label must end before the test period.
        train_end = last_training_date - pd.Timedelta(days=day)
        train = target.notna() & series.notna() & (target.index <= train_end)
        model = HistGradientBoostingRegressor(max_iter=160, random_state=42)
        model.fit(predictors.loc[train], target.loc[train])
        forecasts.append(model.predict(predictors.loc[origins]))
    return np.maximum(np.stack(forecasts, axis=1), 0)


def local_features(series: pd.Series) -> pd.DataFrame:
    data = features(series)
    for lag in (1, 2, 3, 5, 7, 14, 21, 30):
        data[f"cambio_{lag}"] = series - series.shift(lag)
    for days in (3, 5, 7, 14, 30, 90):
        window = series.rolling(days, min_periods=days // 2 + 1)
        data[f"nivel_{days}"] = window.mean()
        data[f"desvio_{days}"] = window.std()
    data["harmonic_sin"] = 2 * data["dia_seno"] * data["dia_coseno"]
    data["harmonic_cos"] = data["dia_coseno"].pow(2) - data["dia_seno"].pow(2)
    return data


def add_local_predictions(
    series: pd.Series, predictions: pd.DataFrame, training_cutoff=FIRST_ORIGIN,
) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits

    predictors = local_features(series)
    result = predictions.copy()
    if (result["corte"] < training_cutoff).any():
        raise ValueError("Las fechas evaluadas deben comenzar después del entrenamiento.")

    def predict_day(day, rows):
        targets = series.shift(-int(day)) - series
        last_origin = training_cutoff - pd.Timedelta(days=int(day))
        train = targets.notna() & (targets.index < last_origin)
        origins = pd.DatetimeIndex(rows["corte"])
        inputs = predictors
        if day > BASELINE_HORIZON:
            inputs = predictors.assign(anio_anterior=series.shift(365 - int(day)))
        model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=120, max_leaf_nodes=15,
            min_samples_leaf=35, learning_rate=0.07,
            random_state=42, early_stopping=False,
        )
        model.fit(inputs.loc[train], targets.loc[train])
        changes = model.predict(inputs.loc[origins])
        return pd.Series(np.maximum(series.loc[origins].to_numpy() + changes, 0), index=rows.index)

    with threadpool_limits(limits=1):
        by_horizon = Parallel(n_jobs=4, prefer="threads")(
            delayed(predict_day)(day, rows) for day, rows in result.groupby("horizonte")
        )
    result["modelo_local"] = pd.concat(by_horizon)
    return result


def timesfm_forecast(contexts: list[np.ndarray], checkpoint: str = MODEL_ID, *, horizon: int):
    import timesfm
    import torch

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        checkpoint,
        revision=MODEL_REVISION if checkpoint == MODEL_ID else None,
        torch_compile=False,
    )
    model.compile(timesfm.ForecastConfig(
        max_context=CONTEXT,
        max_horizon=horizon,
        per_core_batch_size=4,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        fix_quantile_crossing=True,
    ))
    with torch.inference_mode():
        _, quantiles = model.forecast(horizon=horizon, inputs=contexts.copy())

    # Index 0 is the point forecast. Indices 1–9 are the deciles.
    if quantiles.shape != (len(contexts), horizon, 10):
        raise ValueError(f"Forma inesperada del pronóstico: {quantiles.shape}")
    return np.maximum(quantiles[:, :, [1, 5, 9]], 0)


def observations_by_cut(series: pd.Series) -> pd.DataFrame:
    counts = {origin: days for days in HORIZONS for origin in eligible_origins(series, days)}
    if not counts:
        raise ValueError("La serie no contiene fechas evaluables en el período de prueba.")
    origins = sorted(counts)
    dates = pd.DatetimeIndex(origins).repeat([counts[date] for date in origins])
    horizons = np.concatenate([np.arange(1, counts[date] + 1) for date in origins])
    targets = dates + pd.to_timedelta(horizons, unit="D")
    # The calendar-day median uses only observations before the evaluation period.
    train = series.loc[series.index < FIRST_ORIGIN].dropna()
    calendar = train.groupby(train.index.strftime("%m-%d")).median()
    return pd.DataFrame({
        "corte": dates,
        "fecha": targets,
        "horizonte": horizons,
        "observado": series.loc[targets].to_numpy(),
        "persistencia": series.loc[dates].to_numpy(),
        "estacional": calendar.reindex(targets.strftime("%m-%d")).to_numpy(),
    })


def add_reference_predictions(series: pd.Series, predictions: pd.DataFrame, checkpoint: str) -> pd.DataFrame:
    predictions = predictions.copy()
    origins = pd.DatetimeIndex(predictions["corte"].unique()).sort_values()
    contexts = [series.loc[:origin].tail(CONTEXT).to_numpy() for origin in origins]
    horizon = int(predictions["horizonte"].max())
    days = predictions["horizonte"].to_numpy() - 1
    origin_indices = origins.get_indexer(predictions["corte"])
    quantiles = timesfm_forecast(contexts, checkpoint, horizon=horizon)
    predictions[["timesfm_p10", "timesfm_p50", "timesfm_p90"]] = quantiles[origin_indices, days]
    short = days < BASELINE_HORIZON
    predictions["boosting"] = np.nan
    predictions.loc[short, "boosting"] = boosted_forecast(series, list(origins))[origin_indices[short], days[short]]
    return predictions


def prediction_table(series: pd.Series, checkpoint: str = MODEL_ID) -> pd.DataFrame:
    predictions = add_reference_predictions(series, observations_by_cut(series), checkpoint)
    return add_local_predictions(series, predictions)


def select_horizon(predictions: pd.DataFrame, horizon: int) -> pd.DataFrame:
    dates = predictions.loc[predictions["horizonte"].eq(horizon), "corte"]
    return predictions.loc[predictions["horizonte"].le(horizon) & predictions["corte"].isin(dates)]


def score(predictions: pd.DataFrame, horizon: int, *, trajectory: bool = False) -> pd.DataFrame:
    sample = select_horizon(predictions, horizon) if trajectory else predictions.loc[predictions["horizonte"].eq(horizon)]
    rows = []
    for name, column in (
        ("Modelo entrenado", "modelo_local"),
        ("Persistencia", "persistencia"),
        ("Mediana estacional", "estacional"),
        ("Gradient boosting original", "boosting"),
        ("TimesFM 2.5", "timesfm_p50"),
    ):
        if column not in sample or sample[column].isna().any():
            continue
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


def bootstrap_improvement(
    predictions: pd.DataFrame, horizon: int = BASELINE_HORIZON, *,
    model: str = "modelo_local", reference: str = "timesfm_p50",
    resamples: int = 5000, level: float = 0.95, seed: int = 0,
) -> tuple[float, float, float]:
    """Relative trajectory-MAE improvement of model over reference, with a paired percentile CI by cut."""
    sample = select_horizon(predictions, horizon)
    # Every cut has the same number of rows, so the mean of per-cut MAEs is the pooled MAE.
    errors = sample.assign(
        model=(sample[model] - sample["observado"]).abs(),
        reference=(sample[reference] - sample["observado"]).abs(),
    ).groupby("corte")[["model", "reference"]].mean().to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(errors), (resamples, len(errors)))
    means = errors[picks].mean(axis=1)
    gains = 1 - means[:, 0] / means[:, 1]
    low, high = np.quantile(gains, [(1 - level) / 2, (1 + level) / 2])
    return float(1 - errors[:, 0].mean() / errors[:, 1].mean()), float(low), float(high)
