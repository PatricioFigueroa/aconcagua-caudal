"""Interactive historical replay of Aconcagua streamflow forecasts."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecasting import HORIZONS, coverage, score, select_horizon

DATA = Path(__file__).resolve().parent / "data"
OBSERVED = "#213740"
LOCAL = "#305fa6"
TIMESFM = "#00796b"
BAND = "rgba(0, 121, 107, 0.20)"
BASELINES = (
    ("persistencia", "Último caudal observado", "#8c5a2d", "dot"),
    ("boosting", "Gradient boosting", "#86528c", "dash"),
    ("estacional", "Mediana estacional", "#6d5a2a", "longdash"),
)


@st.cache_data
def load_data():
    history = pd.read_csv(DATA / "caudal.csv", parse_dates=["fecha"])
    predictions = pd.read_csv(
        DATA / "pronosticos.csv", parse_dates=["corte", "fecha"]
    )
    return history, predictions


def chart(history, forecast, origin, compare=False):
    horizon = int(forecast["horizonte"].iloc[-1])
    observed = pd.concat([
        history.rename(columns={"caudal_m3s": "observado"}),
        forecast[["fecha", "observado"]],
    ])
    relative_days = (observed["fecha"] - origin).dt.days
    formatted_forecast_dates = forecast["fecha"].dt.strftime("%d/%m/%Y")
    observed_dates = observed["fecha"].dt.strftime("%d/%m/%Y")
    last_observed = forecast["persistencia"].iloc[0]
    forecast_days = [0, *forecast["horizonte"]]
    forecast_dates = [origin.strftime("%d/%m/%Y"), *formatted_forecast_dates]
    anchor_hover = "%{customdata}<br>Caudal al corte: %{y:.1f} m³/s<extra></extra>"
    fig = go.Figure()
    if compare:
        fig.add_trace(go.Scatter(
            x=forecast["horizonte"], y=forecast["timesfm_p10"],
            mode="lines", line={"width": 0}, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=forecast["horizonte"], y=forecast["timesfm_p90"],
            mode="lines", line={"width": 0}, fill="tonexty",
            fillcolor=BAND, hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter(
        x=relative_days, y=observed["observado"], mode="lines+markers" if horizon <= 30 else "lines",
        line={"color": OBSERVED, "width": 2.5}, marker={"size": 4},
        customdata=observed_dates,
        hovertemplate="%{customdata}<br>Observado: %{y:.1f} m³/s<extra></extra>",
    ))
    if compare:
        comparison = (*BASELINES, ("timesfm_p50", "TimesFM 2.5", TIMESFM, "dashdot"))
        for key, label, color, dash in comparison:
            if key not in forecast or forecast[key].isna().any():
                continue
            day_hover = f"%{{customdata}}<br>{label}: %{{y:.1f}} m³/s<extra></extra>"
            fig.add_trace(go.Scatter(
                x=forecast_days, y=[last_observed, *forecast[key]], mode="lines",
                line={"color": color, "width": 2, "dash": dash},
                customdata=forecast_dates,
                hovertemplate=[anchor_hover, *([day_hover] * horizon)],
            ))
    local_hover = "%{customdata}<br>Modelo entrenado: %{y:.1f} m³/s<extra></extra>"
    fig.add_trace(go.Scatter(
        x=forecast_days, y=[last_observed, *forecast["modelo_local"]],
        mode="lines+markers" if horizon <= 30 else "lines",
        line={"color": LOCAL, "width": 2.5, "dash": "dash"},
        marker={"size": [0, *([6] * horizon)]}, customdata=forecast_dates,
        hovertemplate=[anchor_hover, *([local_hover] * horizon)],
    ))
    fig.add_vline(x=0, line_dash="dot", line_color="#657985", line_width=1.5)
    history_days = int(-relative_days.min())
    ticks = (-history_days, 0, horizon // 2, horizon)
    tick_text = ["Corte" if day == 0 else f"{day:+d}".replace("-", "−") for day in ticks]
    fig.update_layout(
        height=275, margin={"l": 43, "r": 15, "b": 43, "t": 9},
        paper_bgcolor="#fff", plot_bgcolor="#fff", showlegend=False,
        hovermode="closest", dragmode=False, separators=",.",
        font={"color": OBSERVED, "size": 12},
        xaxis={
            "title": {"text": "Días respecto al corte", "standoff": 8},
            "range": [-history_days - max(0.55, horizon * 0.02), horizon + max(0.75, horizon * 0.025)],
            "tickvals": ticks, "ticktext": tick_text, "showgrid": False,
            "showspikes": False, "zeroline": False, "fixedrange": True,
        },
        yaxis={
            "showspikes": False, "gridcolor": "#e4eced", "nticks": 5,
            "zeroline": False, "fixedrange": True, "automargin": True,
        },
    )
    return fig


def chart_legend(compare, forecast):
    markers = [
        (OBSERVED, "solid", "Caudal observado"),
        (LOCAL, "dashed", "Modelo entrenado"),
    ]
    if compare:
        markers.extend([
            (TIMESFM, "dashed", "TimesFM 2.5"),
            (BAND, "solid", "Rango de TimesFM"),
        ])
        markers.extend((color, "dotted" if dash == "dot" else "dashed", label)
                       for key, label, color, dash in BASELINES
                       if key in forecast and forecast[key].notna().all())
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:0.4rem">'
        f'<span aria-hidden="true" style="width:1.35rem;border-top:'
        f'{6 if color == BAND else 3}px {style} {color}"></span>{label}</span>'
        for color, style, label in markers
    )
    st.html(
        '<div aria-label="Leyenda del gráfico" style="display:flex;flex-wrap:wrap;'
        f'gap:0.4rem 1.1rem;font-size:0.875rem;margin-bottom:0.2rem">{items}</div>'
    )


def main():
    st.set_page_config(page_title="Caudal del Aconcagua", page_icon="🌊", layout="centered")
    st.html("""
        <style>
          [data-testid="stMainBlockContainer"] {padding-block: 3rem 2.75rem}
          [data-testid="stMainBlockContainer"] h1 {
            font-size: clamp(1.6rem, 5.7vw, 2.55rem);
            padding-block: .2rem .35rem;
          }
          @media (max-width: 576px) {
            [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap: .55rem}
            [data-testid="stMainBlockContainer"] h3 {
              font-size: 1.3rem;
              padding-block: .3rem .4rem;
            }
            .st-key-forecast-controls [data-testid="stHorizontalBlock"] {gap: .7rem}
            .st-key-forecast-controls [data-testid="stColumn"] {
              flex: 1 1 calc(50% - .7rem);
              min-width: 8.75rem;
            }
          }
        </style>
    """)
    st.title("Caudal del Aconcagua")
    st.caption("Chacabuquito · Pronósticos históricos")

    try:
        history, predictions = load_data()
    except FileNotFoundError:
        st.error("Faltan los datos del tablero. El README indica cómo regenerarlos.")
        st.stop()

    with st.container(key="forecast-controls"):
        left, right = st.columns([1.3, 1], gap="medium")
        offered = [h for h in HORIZONS if predictions["horizonte"].eq(h).any()]
        horizon = right.selectbox(
            "Horizonte", offered, format_func=lambda day: f"{day} días", filter_mode=None,
        )
        evaluated = select_horizon(predictions, horizon)
        origins = sorted(evaluated["corte"].unique(), reverse=True)
        if st.session_state.get("origin") not in origins:
            st.session_state["origin"] = origins[0]
        origin = left.selectbox(
            "Fecha de corte", origins, format_func=lambda date: date.strftime("%d/%m/%Y"),
            filter_mode=None, key="origin",
        )
    plot_area = st.container()
    compare = st.checkbox("Comparar con TimesFM y los modelos de referencia")
    forecast = evaluated.loc[evaluated["corte"].eq(origin)]
    historical_window = history.loc[
        history["fecha"].between(origin - pd.Timedelta(days=min(horizon, 90)), origin)
    ]
    last_day = forecast.iloc[-1]
    last_observed = forecast["persistencia"].iloc[0]

    with plot_area:
        st.caption(
            f"Caudal al corte: {last_observed:.1f} m³/s. "
            "Las curvas parten de esa medición. El pronóstico empieza al día siguiente."
        )
        chart_legend(compare, forecast)
        st.plotly_chart(
            chart(historical_window, forecast, origin, compare),
            width="stretch", theme=None, config={"displayModeBar": False},
        )
        st.caption(
            f"Día {horizon} · Modelo entrenado: {last_day['modelo_local']:.1f} m³/s · "
            f"Medición: {last_day['observado']:.1f} m³/s."
        )
        if compare:
            within_range = forecast["observado"].between(
                forecast["timesfm_p10"], forecast["timesfm_p90"]
            ).sum()
            st.caption(
                f"La zona verde muestra el rango P10–P90 de TimesFM. En este corte "
                f"incluyó la medición en {within_range} de {horizon} días."
            )

    st.subheader("Error en todos los cortes")
    st.caption(f"MAE en m³/s sobre {len(origins)} fechas. Menor es mejor.")
    if horizon > 14:
        st.caption("Los cortes están separados por 14 días. Las ventanas de evaluación de este horizonte se solapan.")
    endpoint = score(predictions, horizon).set_index("Modelo")["MAE (m³/s)"]
    trajectory = score(predictions, horizon, trajectory=True).set_index("Modelo")["MAE (m³/s)"]
    comparison = pd.DataFrame({f"Días 1–{horizon}": trajectory, f"Día {horizon}": endpoint})
    st.dataframe(
        comparison.sort_values(f"Días 1–{horizon}").round(2).reset_index(),
        hide_index=True, width="stretch",
    )

    with st.expander("Datos y método"):
        st.markdown(
            "El modelo entrenado predice cuánto cambia el caudal desde el corte. Usa caudales "
            "previos, tendencias recientes y calendario. A más de 14 días incorpora el caudal "
            "de 365 días antes de la fecha pronosticada. El entrenamiento termina en 2014. "
            "La mediana estacional usa los caudales de esa fecha del calendario antes de 2015. "
            "TimesFM 2.5 se usa sin ajuste local. La zona verde muestra sus percentiles 10 a 90, "
            "un intervalo nominal del 80 %.\n\n"
            "Fuentes: [CAMELS-CL (PANGAEA)](https://doi.org/10.1594/PANGAEA.894885) · "
            "[TimesFM (Google Research)](https://github.com/google-research/timesfm)."
        )
        st.caption(f"Cobertura de la banda de TimesFM al día {horizon}: {coverage(predictions, horizon):.1%}.")
        st.dataframe(score(predictions, horizon).round(2), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
