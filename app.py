"""Interactive historical replay of Aconcagua streamflow forecasts."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecasting import coverage, score

DATA = Path(__file__).resolve().parent / "data"
COLORS = {
    "observado": "#1c3438",
    "persistencia": "#806348",
    "boosting": "#854c86",
    "timesfm_p50": "#007f73",
}
LABELS = {
    "observado": "Caudal observado",
    "persistencia": "Persistencia",
    "boosting": "Gradient boosting",
    "timesfm_p50": "TimesFM 2.5 · P50",
}


@st.cache_data
def load_data():
    history = pd.read_csv(DATA / "caudal.csv", parse_dates=["fecha"])
    predictions = pd.read_csv(
        DATA / "pronosticos.csv", parse_dates=["corte", "fecha"]
    )
    return history, predictions


def chart(history, forecast, origin):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=forecast["fecha"], y=forecast["timesfm_p10"], mode="lines",
        line={"width": 0}, showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=forecast["fecha"], y=forecast["timesfm_p90"], mode="lines",
        line={"width": 0}, fill="tonexty", fillcolor="rgba(0,127,115,0.18)",
        name="TimesFM · P10–P90", hoverinfo="skip",
    ))
    observed = pd.concat([
        history.rename(columns={"caudal_m3s": "observado"}),
        forecast[["fecha", "observado"]],
    ])
    fig.add_trace(go.Scatter(
        x=observed["fecha"], y=observed["observado"], mode="lines",
        line={"color": COLORS["observado"], "width": 2.5},
        name=LABELS["observado"],
    ))
    for key in ("persistencia", "boosting", "timesfm_p50"):
        fig.add_trace(go.Scatter(
            x=forecast["fecha"], y=forecast[key], mode="lines",
            line={"color": COLORS[key], "width": 2, "dash": "dash"},
            name=LABELS[key],
        ))
    fig.add_vline(x=origin.to_pydatetime(), line_dash="dot", line_color="#687a7a")
    fig.update_layout(
        height=455, margin={"l": 0, "r": 18, "b": 0, "t": 16},
        yaxis_title="Caudal (m³/s)", hovermode="x unified",
        hoverlabel={"namelength": -1},
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def main():
    st.set_page_config(page_title="Caudal del Aconcagua", page_icon="🌊", layout="wide")
    st.title("Caudal del Aconcagua")
    st.caption("Río Aconcagua en Chacabuquito · Estación DGA 05410002-7 · Evaluación histórica")
    st.write("Elige una fecha y compara qué habrían pronosticado tres modelos frente al caudal observado.")

    try:
        history, predictions = load_data()
    except FileNotFoundError:
        st.error("Faltan los datos del tablero. El README indica cómo regenerarlos.")
        st.stop()

    origins = sorted(predictions["corte"].unique(), reverse=True)
    left, right = st.columns([2, 1])
    origin = left.selectbox("Fecha de corte", origins, format_func=lambda date: date.strftime("%d/%m/%Y"))
    horizon = right.radio("Horizonte", (7, 14), index=1, horizontal=True, format_func=lambda day: f"{day} días")

    forecast = predictions.loc[
        predictions["corte"].eq(origin) & predictions["horizonte"].le(horizon)
    ]
    historical_window = history.loc[
        history["fecha"].between(origin - pd.Timedelta(days=44), origin)
    ]
    st.plotly_chart(chart(historical_window, forecast, origin), width="stretch")
    st.caption("La línea vertical marca el último día conocido por los modelos.")

    st.subheader(f"Resultados al día {horizon}")
    st.caption(
        f"{len(origins)} fechas de corte · "
        f"{origins[-1]:%d/%m/%Y} a {origins[0]:%d/%m/%Y}"
    )
    metrics, band = st.columns([3, 1.3])
    metrics.dataframe(score(predictions, horizon).round(2), hide_index=True, width="stretch")
    band.metric("Cobertura P10–P90", f"{coverage(predictions, horizon):.1%}")
    band.caption("Proporción de observaciones dentro de la banda. Referencia nominal del 80%.")

    with st.expander("Datos y método"):
        st.markdown(
            "La persistencia mantiene el último caudal. Gradient boosting usa rezagos y calendario. "
            "TimesFM 2.5 usa hasta 736 días de caudal histórico. Los tres modelos se comparan en "
            "las mismas fechas. El tablero reproduce pronósticos históricos.\n\n"
            "Fuentes: [CAMELS-CL (PANGAEA)](https://doi.org/10.1594/PANGAEA.894885) · "
            "[TimesFM (Google Research)](https://github.com/google-research/timesfm)."
        )


if __name__ == "__main__":
    main()
