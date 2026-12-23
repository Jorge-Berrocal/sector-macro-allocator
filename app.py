from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Macro Sector Allocator",
    page_icon="📊",
    layout="wide",
)

DATA_DIR = Path("data")

SIGNAL_LABELS = {
    "vix_level": "Nivel VIX (Volatilidad Implícita)",
    "vix_term_structure": "Estructura VIX / VIX3M",
    "market_breadth_4w": "Amplitud de Mercado (RSP / SPY 4S)",
    "infl_breakeven_4w": "Inflación Implícita (TIP / IEF 4S)",
    "copper_gold_4w": "Ratio Cobre / Oro (4S)",
    "dgs2_change_4w": "Cambio Bono Tesoro 2Y (4S)",
    "curve_10y3m": "Pendiente Curva (10Y - 3M)",
    "hy_spread_chg_4w": "Cambio Spread High Yield (4S)",
    "nfci_conditions": "Condiciones Financieras (Chicago Fed NFCI)",
    "jobless_claims_rel": "Solicitudes Desempleo Relativas (ICSA)",
}


@st.cache_data
def load_data():
    alloc = pd.read_csv(DATA_DIR / "current_allocation.csv", index_col=0)
    weights = pd.read_csv(DATA_DIR / "weekly_weights.csv", index_col=0, parse_dates=True)
    bt = pd.read_csv(DATA_DIR / "backtest_results.csv", index_col=0, parse_dates=True)
    signals = pd.read_csv(DATA_DIR / "leading_signals.csv", index_col=0, parse_dates=True)
    betas = pd.read_csv(DATA_DIR / "latest_betas.csv", index_col=0)
    return alloc, weights, bt, signals, betas


alloc_df, weights_df, bt_df, signals_df, betas_df = load_data()
last_date = weights_df.index[-1].strftime("%Y-%m-%d")

# Encabezado y estado actual del régimen
st.title("📊 Asignación Táctica Multi-Activo por Señales Adelantadas")
st.caption(f"Última actualización semanal (cierre viernes): **{last_date}** | Universo: 17 ETFs (Sectores, Commodities y Renta Fija)")

curr_stress = float(bt_df["stress_z"].iloc[-1])
regime_label = "Estrés / Defensivo" if curr_stress > 0.75 else ("Cautela Moderada" if curr_stress > 0 else "Expansión / Apetito por Riesgo")

ann_ret = (1.0 + bt_df["strategy_ret"].mean()) ** 52 - 1.0
ann_vol = bt_df["strategy_ret"].std() * np.sqrt(52)
sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
max_dd = bt_df["strategy_dd"].min()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Régimen Actual Detectado", regime_label, f"Stress Z-Score: {curr_stress:+.2f}")
c2.metric("Retorno Anualizado (OOS)", f"{ann_ret:.2%}", f"vs Benchmark: {((1 + bt_df['benchmark_ret'].mean())**52 - 1):.2%}")
c3.metric("Ratio de Sharpe", f"{sharpe:.2f}", f"Volatilidad: {ann_vol:.2%}")
c4.metric("Caída Máxima (Max DD)", f"{max_dd:.2%}", f"vs Benchmark: {bt_df['benchmark_dd'].min():.2%}")

tab1, tab2, tab3 = st.tabs([
    "1. Asignación Actual y Rebalanceo",
    "2. Señales Adelantadas y Sensibilidades",
    "3. Backtest Fuera de Muestra",
])

# --- PESTAÑA 1: PESOS ACTUALES ---
with tab1:
    col_left, col_right = st.columns([1.1, 1.4])

    with col_left:
        st.subheader("Distribución por Clase de Activo")
        class_summary = alloc_df.groupby("clase_activo")["peso_actual"].sum().reset_index()
        fig_pie = px.pie(
            class_summary,
            values="peso_actual",
            names="clase_activo",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Pesos Objetivo por Instrumento vs. Semana Anterior")
        active_alloc = alloc_df[alloc_df["peso_actual"] > 0.001].sort_values("peso_actual", ascending=True)
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            y=active_alloc.index,
            x=active_alloc["peso_anterior"] * 100,
            name="Semana Anterior (%)",
            orientation="h",
            marker_color="lightgray",
        ))
        fig_bar.add_trace(go.Bar(
            y=active_alloc.index,
            x=active_alloc["peso_actual"] * 100,
            name="Peso Actual (%)",
            orientation="h",
            marker_color="#1f77b4",
        ))
        fig_bar.update_layout(
            barmode="group",
            xaxis_title="Ponderación (%)",
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Tabla Detallada de Órdenes y Parámetros Estimados")
    display_df = alloc_df.copy()
    display_df.index.name = "Ticker"
    display_df = display_df.sort_values("peso_actual", ascending=False)
    st.dataframe(
        display_df.style.format({
            "peso_actual": "{:.2%}",
            "peso_anterior": "{:.2%}",
            "cambio_semanal": "{:+.2%}",
            "ret_esperado_anual": "{:+.2%}",
            "volatilidad_anual": "{:.2%}",
        }),
        use_container_width=True,
    )

# --- PESTAÑA 2: SEÑALES Y BETAS ---
with tab2:
    st.subheader("Evolución de Indicadores Adelantados (Tesis de Inversión)")
    selected_sig = st.selectbox(
        "Selecciona una señal macro-financiera para inspeccionar:",
        options=list(SIGNAL_LABELS.keys()),
        format_func=lambda k: SIGNAL_LABELS[k],
    )

    roll_mean = signals_df[selected_sig].rolling(156, min_periods=52).mean()
    roll_std = signals_df[selected_sig].rolling(156, min_periods=52).std()
    z_series = ((signals_df[selected_sig] - roll_mean) / roll_std).clip(-3, 3)

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        fig_raw = px.line(
            signals_df.tail(260),
            y=selected_sig,
            title=f"{SIGNAL_LABELS[selected_sig]} (Últimos 5 años - Valor Nativo)",
        )
        fig_raw.update_layout(xaxis_title="", yaxis_title="Valor", margin=dict(t=40, b=20))
        st.plotly_chart(fig_raw, use_container_width=True)

    with s_col2:
        fig_z = go.Figure()
        fig_z.add_trace(go.Scatter(
            x=z_series.tail(260).index,
            y=z_series.tail(260).values,
            mode="lines",
            name="Z-Score Móvil (3A)",
            line=dict(color="#ff7f0e"),
        ))
        fig_z.add_hline(y=1.5, line_dash="dash", line_color="red", annotation_text="+1.5 SD")
        fig_z.add_hline(y=-1.5, line_dash="dash", line_color="green", annotation_text="-1.5 SD")
        fig_z.add_hline(y=0, line_color="gray", line_width=1)
        fig_z.update_layout(
            title="Señal Estandarizada (Z-Score usado por el modelo)",
            yaxis_title="Desviaciones Estándar",
            margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig_z, use_container_width=True)

    st.subheader("Matriz Actual de Sensibilidades (Betas Ridge EWMA)")
    st.caption("Muestra cómo responde cada ETF ante un aumento de +1 desviación estándar en cada señal adelantada.")
    betas_renamed = betas_df.rename(index=SIGNAL_LABELS)
    fig_heat = px.imshow(
        betas_renamed * 100,
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        aspect="auto",
        labels=dict(x="ETF", y="Señal Adelantada", color="Impacto 4S (%)"),
    )
    fig_heat.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig_heat, use_container_width=True)

# --- PESTAÑA 3: BACKTEST ---
with tab3:
    st.subheader("Crecimiento Acumulado Fuera de Muestra (Base = 1.0)")
    fig_cum = go.Figure()
    fig_cum.add_trace(go.Scatter(
        x=bt_df.index, y=bt_df["strategy_cum"],
        name="Estrategia Dinámica (Neta de costos)", line=dict(color="#1f77b4", width=2.5),
    ))
    fig_cum.add_trace(go.Scatter(
        x=bt_df.index, y=bt_df["benchmark_cum"],
        name="Benchmark Equiponderado (1/N)", line=dict(color="gray", width=1.8, dash="dot"),
    ))
    fig_cum.update_layout(yaxis_title="Valor del Portafolio", margin=dict(t=20, b=20))
    st.plotly_chart(fig_cum, use_container_width=True)

    st.subheader("Perfil de Caídas (Drawdown Histórico)")
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=bt_df.index, y=bt_df["strategy_dd"] * 100,
        name="Drawdown Estrategia (%)", fill="tozeroy", line=dict(color="#d62728"),
    ))
    fig_dd.add_trace(go.Scatter(
        x=bt_df.index, y=bt_df["benchmark_dd"] * 100,
        name="Drawdown Benchmark (%)", line=dict(color="gray", dash="dash"),
    ))
    fig_dd.update_layout(yaxis_title="Caída desde Máximo (%)", margin=dict(t=20, b=20))
    st.plotly_chart(fig_dd, use_container_width=True)