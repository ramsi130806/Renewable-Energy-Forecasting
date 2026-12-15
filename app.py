"""
Universal Multi-Region Hybrid Solar & Wind Forecasting Dashboard (Streamlit)
Course: Neural Networks — Azerbaijan State Oil and Industry University (ASOIU)
Topic 08: Renewable Energy Generation Forecasting
Design Standard: High-Fidelity UI with Iconify Vectors and Unsplash Editorial Photography
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

from src.data_loader import (
    PRESET_REGIONS,
    FEATURE_COLS,
    fetch_live_forecast_open_meteo,
    compute_physical_capacity_factors,
    add_cyclical_and_lag_features,
)
from src.models import MLPForecaster, LSTMForecaster, GRUForecaster


def _st_ver():
    try:
        parts = [int(p) for p in st.__version__.split(".")[:2]]
        return (parts[0], parts[1])
    except Exception:
        return (1, 50)


_ST_VER = _st_ver()
_STRETCH_KW = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}
_IMG_STRETCH_KW = (
    {"width": "stretch"}
    if _ST_VER >= (1, 50)
    else ({"use_container_width": True} if _ST_VER >= (1, 40) else {"use_column_width": True})
)


# ---------------------------------------------------------------------------
# ICONIFY SVG HELPER (Figma-Compatible Clean Vector Icons)
# ---------------------------------------------------------------------------
def iconify(name: str, color: str = "currentColor", size: int = 18) -> str:
    """Returns clean inline SVG vector matching Iconify / Figma design specs."""
    icons = {
        "zap": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>'
        ),
        "sun": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/>'
            f'<line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/>'
            f'<line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>'
        ),
        "wind": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><path d="M9.59 4.59A2 2 0 1 1 11 8H2m10.59 11.41A2 2 0 1 0 14 16H2m15.73-8.27A2.5 2.5 0 1 1 19.5 12H2"/></svg>'
        ),
        "globe": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/>'
            f'<path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>'
        ),
        "users": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
            f'<path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
        ),
        "activity": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
        ),
        "sliders": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
            f'<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
            f'<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>'
        ),
        "alert-triangle": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
            f'<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
        ),
        "cpu": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/>'
            f'<line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/>'
            f'<line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>'
        ),
        "award": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/></svg>'
        ),
        "map-pin": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>'
        ),
        "cloud": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align: middle; display: inline-block;"><path d="M18 10h-1.26A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z"/></svg>'
        ),
    }
    return icons.get(name, "")


favicon_path = "outputs/favicon.png" if os.path.exists("outputs/favicon.png") else None

st.set_page_config(
    page_title="Universal Hybrid Renewable Energy Forecaster | ASOIU Topic 08",
    page_icon=favicon_path or "https://images.unsplash.com/photo-1466611653911-95081537e5b7?auto=format&fit=crop&w=64&q=80",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_trained_artifacts():
    """Loads scaler, trained PyTorch models (MLP, LSTM, GRU), and evaluation summary."""
    if not os.path.exists("models/scaler.pkl") or not os.path.exists("outputs/evaluation_summary.json"):
        return None

    scaler = joblib.load("models/scaler.pkl")
    input_dim = len(FEATURE_COLS)

    mlp = MLPForecaster(input_dim=input_dim, hidden_dims=(128, 64, 32), output_dim=2, dropout=0.15)
    mlp.load_state_dict(torch.load("models/mlp_forecaster.pt", map_location="cpu", weights_only=True))
    mlp.eval()

    lstm = LSTMForecaster(input_dim=input_dim, hidden_dim=64, num_layers=2, output_dim=2, dropout=0.15)
    lstm.load_state_dict(torch.load("models/lstm_forecaster.pt", map_location="cpu", weights_only=True))
    lstm.eval()

    gru = GRUForecaster(input_dim=input_dim, hidden_dim=64, num_layers=2, output_dim=2, dropout=0.15)
    gru.load_state_dict(torch.load("models/gru_forecaster.pt", map_location="cpu", weights_only=True))
    gru.eval()

    with open("outputs/evaluation_summary.json", "r", encoding="utf-8") as f:
        eval_summary = json.load(f)

    test_df = pd.read_csv("outputs/test_predictions.csv", parse_dates=["timestamp"])
    return {
        "scaler": scaler,
        "MLP": mlp,
        "LSTM": lstm,
        "GRU": gru,
        "eval_summary": eval_summary,
        "test_df": test_df,
    }


def run_sequence_inference(df: pd.DataFrame, artifacts: dict, seq_len: int = 24):
    """Runs MLP, GRU, and LSTM inference over a prepared DataFrame."""
    if len(df) == 0:
        return df.copy()

    scaler = artifacts["scaler"]
    feat_df = df[FEATURE_COLS].ffill().bfill().fillna(0.0)
    X_scaled = scaler.transform(feat_df.values)

    X_seq, X_flat, valid_indices = [], [], []
    if len(X_scaled) <= seq_len:
        # Pad short uploaded CSVs by repeating the first row up to seq_len + len(X_scaled)
        pad_rows = np.repeat(X_scaled[:1], seq_len, axis=0)
        X_padded = np.vstack([pad_rows, X_scaled])
        for i in range(seq_len, len(X_padded)):
            X_seq.append(X_padded[i - seq_len + 1 : i + 1])
            X_flat.append(X_padded[i])
            valid_indices.append(i - seq_len)
    else:
        for i in range(seq_len, len(X_scaled)):
            X_seq.append(X_scaled[i - seq_len + 1 : i + 1])
            X_flat.append(X_scaled[i])
            valid_indices.append(i)

    X_seq_t = torch.tensor(np.array(X_seq, dtype=np.float32))
    X_flat_t = torch.tensor(np.array(X_flat, dtype=np.float32))

    with torch.no_grad():
        mlp_preds = artifacts["MLP"](X_flat_t).numpy()
        lstm_preds = artifacts["LSTM"](X_seq_t).numpy()
        gru_preds = artifacts["GRU"](X_seq_t).numpy()

    out_df = df.iloc[valid_indices].copy().reset_index(drop=True)
    out_df["mlp_solar_cf"] = np.clip(mlp_preds[:, 0], 0, 1)
    out_df["mlp_wind_cf"] = np.clip(mlp_preds[:, 1], 0, 1)
    out_df["lstm_solar_cf"] = np.clip(lstm_preds[:, 0], 0, 1)
    out_df["lstm_wind_cf"] = np.clip(lstm_preds[:, 1], 0, 1)
    out_df["gru_solar_cf"] = np.clip(gru_preds[:, 0], 0, 1)
    out_df["gru_wind_cf"] = np.clip(gru_preds[:, 1], 0, 1)
    return out_df


def main():
    # Figma-grade Hero Header with Unsplash Renewable Energy Photography and Dark Glassmorphism Overlay
    hero_html = f"""
    <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.94) 0%, rgba(30, 58, 138, 0.88) 55%, rgba(6, 78, 59, 0.85) 100%),
                url('https://images.unsplash.com/photo-1466611653911-95081537e5b7?auto=format&fit=crop&w=1600&q=80') center/cover no-repeat;
                padding: 2.2rem 2.4rem; border-radius: 16px; color: white; margin-bottom: 1.5rem;
                box-shadow: 0 12px 30px -5px rgba(0, 0, 0, 0.35); border: 1px solid rgba(255, 255, 255, 0.12);">
        <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-bottom: 0.6rem;">
            <span style="background: rgba(56, 189, 248, 0.18); border: 1px solid rgba(56, 189, 248, 0.4); border-radius: 8px; padding: 6px 12px; display: inline-flex; align-items: center; gap: 8px; font-size: 0.82rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #38bdf8;">
                {iconify('zap', color='#38bdf8', size=16)} GridPulse AI Engine
            </span>
            <span style="background: rgba(16, 185, 129, 0.18); border: 1px solid rgba(16, 185, 129, 0.4); border-radius: 8px; padding: 6px 12px; font-size: 0.82rem; font-weight: 600; color: #34d399;">
                ASOIU · Topic 08 · Production Prototype
            </span>
        </div>
        <h1 style="margin: 0; font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; color: #ffffff;">
            Universal Multi-Region Hybrid Solar & Wind Forecasting System
        </h1>
        <p style="margin: 0.5rem 0 1.1rem 0; font-size: 1.02rem; opacity: 0.92; line-height: 1.5; max-width: 950px; color: #e2e8f0;">
            Next-hour capacity factor prediction using PyTorch sequence architectures (MLP, LSTM, and Champion GRU). Evaluated against chronological naive persistence baselines with physical plant capacity scaling across global regions.
        </p>
        <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 18px; padding-top: 0.9rem; border-top: 1px solid rgba(255, 255, 255, 0.15); font-size: 0.88rem; color: #cbd5e1;">
            <span style="display: inline-flex; align-items: center; gap: 6px; font-weight: 600; color: #ffffff;">
                {iconify('users', color='#38bdf8', size=16)} Project Team:
            </span>
            <span><b>Nuran Yusifov</b> · Deep Learning Lead (LSTM &amp; GRU Architecture)</span>
            <span><b>Ayshe Kerimova</b> · Data &amp; Baseline Engineer</span>
            <span><b>Zehra Alizade</b> · Evaluation, Failure Cases &amp; Prototype Lead</span>
        </div>
    </div>
    """
    st.markdown(hero_html, unsafe_allow_html=True)

    artifacts = load_trained_artifacts()
    if artifacts is None:
        st.warning("Trained models not found yet! Please run python -m src.train_evaluate first.")
        if st.button("Train All Neural Network Models Now", type="primary"):
            with st.spinner("Training PyTorch MLP, LSTM, and GRU models (~1 minute)..."):
                from src.train_evaluate import run_full_pipeline
                run_full_pipeline()
            st.rerun()
        return

    eval_summary = artifacts["eval_summary"]
    test_df = artifacts["test_df"]

    # Sidebar: Universal Region & Capacity Settings
    st.sidebar.markdown(f"### {iconify('sliders', '#38bdf8', 20)} Region & Plant Configuration", unsafe_allow_html=True)
    region_choice = st.sidebar.selectbox(
        "Select Preset Region or Custom Coordinates:",
        list(PRESET_REGIONS.keys()) + ["Custom Global Coordinates (Lat/Lon)"],
        index=0,
    )

    if region_choice == "Custom Global Coordinates (Lat/Lon)":
        lat = st.sidebar.number_input("Latitude (°N)", value=38.7223, min_value=-65.0, max_value=70.0, step=0.1)
        lon = st.sidebar.number_input("Longitude (°E)", value=-9.1393, min_value=-180.0, max_value=180.0, step=0.1)
        default_solar_mw, default_wind_mw = 150.0, 150.0
    else:
        preset = PRESET_REGIONS[region_choice]
        lat, lon = preset["lat"], preset["lon"]
        default_solar_mw, default_wind_mw = preset["solar_mw"], preset["wind_mw"]
        st.sidebar.caption(f"Coordinates: {lat:.4f}°N, {lon:.4f}°E")

    solar_mw = st.sidebar.slider("Installed Solar PV Capacity (MW)", 10.0, 1000.0, float(default_solar_mw), 10.0)
    wind_mw = st.sidebar.slider("Installed Wind Farm Capacity (MW)", 10.0, 1000.0, float(default_wind_mw), 10.0)
    energy_mode = st.sidebar.radio("Active Power View:", ["Hybrid (Solar + Wind)", "Solar Farm Only", "Wind Farm Only"])

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Why Universal Normalization?**\n\n"
        "Models predict normalized **Capacity Factor (0–100%)** from universal meteorological variables "
        "and scale dynamically to any region's installed MW capacity."
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Project Team (ASOIU)**\n\n"
        "- **Nuran Yusifov:** Deep Learning Lead (LSTM & GRU)\n"
        "- **Ayshe Kerimova:** Data & Baseline Engineer (Split & MLP)\n"
        "- **Zehra Alizade:** Evaluation, Failure Cases & Dashboard"
    )

    # Top KPI Summary Row
    m_gru = eval_summary["metrics"].get("GRU", eval_summary["metrics"].get("LSTM"))
    m_naive = eval_summary["metrics"]["Naive (t-24)"]
    improvement_pct = (1.0 - m_gru["hybrid_mae_mw"] / m_naive["hybrid_mae_mw"]) * 100.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Champion Architecture", "PyTorch 2-Layer GRU", f"{improvement_pct:.1f}% lower MAE vs Naive")
    col2.metric("Solar Test MAE / RMSE", f"{m_gru['solar_mae_cf']:.2f}% CF", f"R² = {m_gru['solar_r2']:.4f}")
    col3.metric("Wind Test MAE / RMSE", f"{m_gru['wind_mae_cf']:.2f}% CF", f"R² = {m_gru['wind_r2']:.4f}")
    col4.metric("Total Plant Capacity", f"{solar_mw + wind_mw:.0f} MW", f"{solar_mw:.0f} MW Solar + {wind_mw:.0f} MW Wind")

    # Main Navigation Tabs (Clean Professional Titles)
    tab1, tab2, tab3, tab4 = st.tabs([
        "Test Set Forecast Explorer",
        "What-If Weather Simulator",
        "Live Regional Forecaster",
        "Benchmark Evaluation & Failure Cases",
    ])

    # ==========================================
    # TAB 1: TEST SET FORECAST EXPLORER
    # ==========================================
    with tab1:
        st.subheader(f"Historical Test Set Forecast Comparison ({energy_mode})")
        max_idx = len(test_df) - 168
        start_hour = st.slider(
            "Select Test Set Window Start Hour (Chronological 15% Test Split):",
            min_value=0,
            max_value=max(1, max_idx),
            value=100,
            step=12,
        )
        window_hours = st.select_slider("Forecast Horizon Window Length:", options=[48, 72, 120, 168, 240], value=120)
        sub_df = test_df.iloc[start_hour : start_hour + window_hours].copy()

        if energy_mode == "Solar Farm Only":
            actual_series = sub_df["solar_cf"] * solar_mw
            naive_series = sub_df["naive_t24_solar_cf"] * solar_mw
            mlp_series = sub_df["mlp_solar_cf"] * solar_mw
            gru_series = sub_df["gru_solar_cf"] * solar_mw
            lstm_series = sub_df["lstm_solar_cf"] * solar_mw
            y_title = f"Solar Generation (MW, Cap={solar_mw:.0f} MW)"
        elif energy_mode == "Wind Farm Only":
            actual_series = sub_df["wind_cf"] * wind_mw
            naive_series = sub_df["naive_t24_wind_cf"] * wind_mw
            mlp_series = sub_df["mlp_wind_cf"] * wind_mw
            gru_series = sub_df["gru_wind_cf"] * wind_mw
            lstm_series = sub_df["lstm_wind_cf"] * wind_mw
            y_title = f"Wind Generation (MW, Cap={wind_mw:.0f} MW)"
        else:
            actual_series = sub_df["solar_cf"] * solar_mw + sub_df["wind_cf"] * wind_mw
            naive_series = sub_df["naive_t24_solar_cf"] * solar_mw + sub_df["naive_t24_wind_cf"] * wind_mw
            mlp_series = sub_df["mlp_solar_cf"] * solar_mw + sub_df["mlp_wind_cf"] * wind_mw
            gru_series = sub_df["gru_solar_cf"] * solar_mw + sub_df["gru_wind_cf"] * wind_mw
            lstm_series = sub_df["lstm_solar_cf"] * solar_mw + sub_df["lstm_wind_cf"] * wind_mw
            y_title = f"Total Hybrid Generation (MW, Cap={solar_mw + wind_mw:.0f} MW)"

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sub_df["timestamp"], y=actual_series, name="Actual Generation",
                                 line=dict(color="#f59e0b", width=3.2)))
        fig.add_trace(go.Scatter(x=sub_df["timestamp"], y=naive_series, name="Naive Baseline (t-24)",
                                 line=dict(color="#9ca3af", width=1.6, dash="dot")))
        fig.add_trace(go.Scatter(x=sub_df["timestamp"], y=mlp_series, name="PyTorch MLP",
                                 line=dict(color="#3b82f6", width=2, dash="dash")))
        fig.add_trace(go.Scatter(x=sub_df["timestamp"], y=lstm_series, name="PyTorch LSTM",
                                 line=dict(color="#06b6d4", width=2, dash="dashdot")))
        fig.add_trace(go.Scatter(x=sub_df["timestamp"], y=gru_series, name="PyTorch GRU (Champion)",
                                 line=dict(color="#10b981", width=2.6)))
        fig.update_layout(
            height=450,
            xaxis_title="Timestamp (UTC)",
            yaxis_title=y_title,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
            hovermode="x unified",
        )
        st.plotly_chart(fig, **_STRETCH_KW)

        # Weather telemetry context chart
        with st.expander("View Synchronized Weather Telemetry (Irradiance, Wind Speed & Temperature)"):
            wfig = make_subplots(specs=[[{"secondary_y": True}]])
            wfig.add_trace(go.Scatter(x=sub_df["timestamp"], y=sub_df["shortwave_radiation"],
                                      name="Solar Irradiance (W/m²)", line=dict(color="#eab308", width=2)), secondary_y=False)
            wfig.add_trace(go.Scatter(x=sub_df["timestamp"], y=sub_df["wind_speed_100m"],
                                      name="Hub Wind Speed 100m (m/s)", line=dict(color="#06b6d4", width=2)), secondary_y=True)
            wfig.update_yaxes(title_text="Solar Irradiance (W/m²)", secondary_y=False)
            wfig.update_yaxes(title_text="Wind Speed (m/s)", secondary_y=True)
            wfig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20), hovermode="x unified")
            st.plotly_chart(wfig, **_STRETCH_KW)

    # ==========================================
    # TAB 2: INTERACTIVE WHAT-IF WEATHER SIMULATOR
    # ==========================================
    with tab2:
        st.subheader("Neural Network What-If Weather Simulator")
        st.write(
            "Adjust the meteorological sliders below to test how the **PyTorch MLP, GRU, and LSTM** models respond "
            "to changing sunlight, wind speeds, clouds, and time of day in real-time."
        )

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            sim_ghi = st.slider("Solar Irradiance (W/m²)", 0, 1100, 750, 25)
            sim_cloud = st.slider("Cloud Cover (%)", 0, 100, 15, 5)
            sim_temp = st.slider("Ambient Temperature (°C)", -10.0, 45.0, 24.0, 1.0)
        with sc2:
            sim_wind100 = st.slider("Hub Wind Speed at 100m (m/s)", 0.0, 30.0, 9.5, 0.5)
            sim_wdir = st.slider("Wind Direction (°)", 0, 360, 180, 15)
            sim_pressure = st.slider("Surface Pressure (hPa)", 980.0, 1040.0, 1013.0, 1.0)
        with sc3:
            sim_hour = st.slider("Hour of Day (UTC)", 0, 23, 13, 1)
            sim_month = st.slider("Month of Year", 1, 12, 6, 1)
            sim_humidity = st.slider("Relative Humidity (%)", 10, 100, 50, 5)

        # Build a 24-hour context window ending with user custom parameters
        base_window = test_df.iloc[120:144].copy().reset_index(drop=True)
        last_idx = len(base_window) - 1
        base_window.loc[last_idx, "shortwave_radiation"] = sim_ghi
        base_window.loc[last_idx, "direct_radiation"] = sim_ghi * (1.0 - 0.5 * (sim_cloud / 100.0))
        base_window.loc[last_idx, "diffuse_radiation"] = sim_ghi - base_window.loc[last_idx, "direct_radiation"]
        base_window.loc[last_idx, "wind_speed_100m"] = sim_wind100
        base_window.loc[last_idx, "wind_speed_10m"] = sim_wind100 / 1.38
        base_window.loc[last_idx, "wind_dir_sin"] = np.sin(np.deg2rad(sim_wdir))
        base_window.loc[last_idx, "wind_dir_cos"] = np.cos(np.deg2rad(sim_wdir))
        base_window.loc[last_idx, "temperature_2m"] = sim_temp
        base_window.loc[last_idx, "relative_humidity_2m"] = sim_humidity
        base_window.loc[last_idx, "cloud_cover"] = sim_cloud
        base_window.loc[last_idx, "surface_pressure"] = sim_pressure
        base_window.loc[last_idx, "hour_sin"] = np.sin(2 * np.pi * sim_hour / 24.0)
        base_window.loc[last_idx, "hour_cos"] = np.cos(2 * np.pi * sim_hour / 24.0)
        base_window.loc[last_idx, "month_sin"] = np.sin(2 * np.pi * (sim_month - 1) / 12.0)
        base_window.loc[last_idx, "month_cos"] = np.cos(2 * np.pi * (sim_month - 1) / 12.0)

        X_sim_scaled = artifacts["scaler"].transform(base_window[FEATURE_COLS].values)
        X_sim_seq = torch.tensor(X_sim_scaled[np.newaxis, :, :], dtype=torch.float32)
        X_sim_flat = torch.tensor(X_sim_scaled[-1:, :], dtype=torch.float32)

        with torch.no_grad():
            pred_mlp = artifacts["MLP"](X_sim_flat).numpy()[0]
            pred_lstm = artifacts["LSTM"](X_sim_seq).numpy()[0]
            pred_gru = artifacts["GRU"](X_sim_seq).numpy()[0]

        gru_solar_mw = float(np.clip(pred_gru[0], 0, 1) * solar_mw)
        gru_wind_mw = float(np.clip(pred_gru[1], 0, 1) * wind_mw)
        gru_total_mw = gru_solar_mw + gru_wind_mw

        st.markdown("#### Instant Neural Network Inference (PyTorch GRU Champion)")
        k1, k2, k3 = st.columns(3)
        k1.metric("Predicted Solar Output", f"{gru_solar_mw:.1f} MW", f"{pred_gru[0]*100:.1f}% Capacity Factor")
        k2.metric("Predicted Wind Output", f"{gru_wind_mw:.1f} MW", f"{pred_gru[1]*100:.1f}% Capacity Factor")
        k3.metric("Combined Grid Supply", f"{gru_total_mw:.1f} MW", f"{(gru_total_mw/(solar_mw+wind_mw))*100:.1f}% Utilization")

        comp_df = pd.DataFrame({
            "Architecture": ["PyTorch MLP", "PyTorch LSTM", "PyTorch GRU (Champion)"],
            "Solar Forecast (MW)": [pred_mlp[0] * solar_mw, pred_lstm[0] * solar_mw, gru_solar_mw],
            "Wind Forecast (MW)": [pred_mlp[1] * wind_mw, pred_lstm[1] * wind_mw, gru_wind_mw],
            "Total Hybrid (MW)": [
                pred_mlp[0] * solar_mw + pred_mlp[1] * wind_mw,
                pred_lstm[0] * solar_mw + pred_lstm[1] * wind_mw,
                gru_total_mw,
            ],
        })
        st.dataframe(comp_df.style.format({
            "Solar Forecast (MW)": "{:.2f}",
            "Wind Forecast (MW)": "{:.2f}",
            "Total Hybrid (MW)": "{:.2f}",
        }), **_STRETCH_KW)

    # ==========================================
    # TAB 3: LIVE GLOBAL REGION FORECASTER
    # ==========================================
    with tab3:
        st.subheader(f"Live 72-Hour Forecast for {region_choice}")
        st.write(
            f"Fetches real meteorological forecasts for **`({lat:.4f}°N, {lon:.4f}°E)`** from the **Open-Meteo API** "
            "or lets you upload your own regional CSV file, running live inference with our trained neural networks."
        )

        col_btn, col_up = st.columns([1, 2])
        with col_btn:
            fetch_clicked = st.button("Fetch Live 72-Hour Weather & Predict Now", type="primary")
        with col_up:
            uploaded_csv = st.file_uploader("Or Upload Custom Regional Weather CSV:", type=["csv"])

        region_key = (region_choice, round(lat, 4), round(lon, 4))
        has_matching_live = (
            "live_forecast_df" in st.session_state
            and st.session_state.get("live_forecast_region") == region_key
        )

        if uploaded_csv is not None:
            try:
                custom_df = pd.read_csv(uploaded_csv)
                if "timestamp" not in custom_df.columns:
                    raise ValueError("CSV must contain a 'timestamp' column.")
                custom_df["timestamp"] = pd.to_datetime(custom_df["timestamp"])
                if "solar_cf" not in custom_df.columns:
                    custom_df = compute_physical_capacity_factors(custom_df, add_realistic_anomalies=False)
                if "hour_sin" not in custom_df.columns:
                    custom_df = add_cyclical_and_lag_features(custom_df)
                live_out = run_sequence_inference(custom_df, artifacts)
                st.success(f"Ran neural network inference on {len(live_out)} uploaded hourly rows.")
            except Exception as e:
                st.error(f"Could not process uploaded CSV ({e}). Showing default 72-hour test forecast.")
                live_out = test_df.iloc[-72:].copy()
        elif fetch_clicked or has_matching_live:
            if fetch_clicked:
                with st.spinner(f"Fetching live weather telemetry for {region_choice} ({lat:.2f}, {lon:.2f})..."):
                    try:
                        raw_live = fetch_live_forecast_open_meteo(lat=lat, lon=lon, forecast_days=3)
                        st.session_state["live_forecast_df"] = run_sequence_inference(raw_live, artifacts)
                        st.session_state["live_forecast_region"] = region_key
                    except Exception as e:
                        st.warning(f"Live API unreachable ({e}). Showing cached test region forecast.")
                        st.session_state["live_forecast_df"] = test_df.iloc[-72:].copy()
                        st.session_state["live_forecast_region"] = region_key
            live_out = st.session_state["live_forecast_df"]
        else:
            live_out = test_df.iloc[-72:].copy()
            st.info("Click 'Fetch Live 72-Hour Weather & Predict Now' above to query real-time global weather, or inspect default 72-hour forecast below.")

        lfig = go.Figure()
        lfig.add_trace(go.Scatter(
            x=live_out["timestamp"], y=live_out["gru_solar_cf"] * solar_mw,
            name="GRU Solar Forecast (MW)", fill="tozeroy", line=dict(color="#f59e0b", width=2.5)
        ))
        lfig.add_trace(go.Scatter(
            x=live_out["timestamp"], y=live_out["gru_wind_cf"] * wind_mw,
            name="GRU Wind Forecast (MW)", fill="tozeroy", line=dict(color="#06b6d4", width=2.5)
        ))
        lfig.add_trace(go.Scatter(
            x=live_out["timestamp"],
            y=live_out["gru_solar_cf"] * solar_mw + live_out["gru_wind_cf"] * wind_mw,
            name="Combined Hybrid Power (MW)", line=dict(color="#10b981", width=3, dash="dot")
        ))
        lfig.update_layout(
            height=420,
            title=f"72-Hour Renewable Power Forecast — {region_choice} ({solar_mw:.0f} MW Solar + {wind_mw:.0f} MW Wind)",
            xaxis_title="Timestamp (UTC)",
            yaxis_title="Predicted Generation (MW)",
            hovermode="x unified",
        )
        st.plotly_chart(lfig, **_STRETCH_KW)

    # ==========================================
    # TAB 4: EVALUATION, BASELINES & 3 FAILURE CASES
    # ==========================================
    with tab4:
        st.subheader("Quantitative Benchmark: Baselines vs. Neural Networks")
        rows = []
        for model_name, m in eval_summary["metrics"].items():
            rows.append({
                "Model Architecture": model_name,
                "Solar MAE (MW)": m["solar_mae_mw"],
                "Solar RMSE (MW)": m["solar_rmse_mw"],
                "Solar R²": m["solar_r2"],
                "Wind MAE (MW)": m["wind_mae_mw"],
                "Wind RMSE (MW)": m["wind_rmse_mw"],
                "Wind R²": m["wind_r2"],
                "Hybrid MAE (MW)": m["hybrid_mae_mw"],
                "Hybrid RMSE (MW)": m["hybrid_rmse_mw"],
                "Hybrid R²": m["hybrid_r2"],
            })
        metrics_table = pd.DataFrame(rows)
        st.dataframe(
            metrics_table.style.format({
                "Solar MAE (MW)": "{:.2f}", "Solar RMSE (MW)": "{:.2f}", "Solar R²": "{:.4f}",
                "Wind MAE (MW)": "{:.2f}", "Wind RMSE (MW)": "{:.2f}", "Wind R²": "{:.4f}",
                "Hybrid MAE (MW)": "{:.2f}", "Hybrid RMSE (MW)": "{:.2f}", "Hybrid R²": "{:.4f}",
            }).highlight_min(subset=["Solar MAE (MW)", "Wind MAE (MW)", "Hybrid MAE (MW)", "Hybrid RMSE (MW)"], color="#d1fae5"),
            **_STRETCH_KW,
        )

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Training vs. Validation Loss Curves")
            if os.path.exists("outputs/learning_curves.png"):
                st.image("outputs/learning_curves.png", **_IMG_STRETCH_KW)
        with c_right:
            st.markdown("##### Model Error Comparison (MAE & RMSE)")
            if os.path.exists("outputs/metrics_comparison.png"):
                st.image("outputs/metrics_comparison.png", **_IMG_STRETCH_KW)

        st.markdown("---")
        st.subheader("Documented Meteorological Failure Cases (3 Required Cases)")

        # Unsplash photo mapping for the three failure case physical phenomena
        unsplash_cases = {
            1: {
                "img": "https://images.unsplash.com/photo-1534088568595-a066f410bcda?auto=format&fit=crop&w=800&q=80",
                "label": "Case 1: Sudden Atmospheric Cloud Plume Over Solar PV Array",
            },
            2: {
                "img": "https://images.unsplash.com/photo-1527482797697-8795b05a13fe?auto=format&fit=crop&w=800&q=80",
                "label": "Case 2: Severe Gale Storm Triggering Turbine Cut-Out Protection",
            },
            3: {
                "img": "https://images.unsplash.com/photo-1497440001374-f26997328c1b?auto=format&fit=crop&w=800&q=80",
                "label": "Case 3: Unforecast Wind Ramp Surge Front",
            },
        }

        for idx_fc, fc in enumerate(eval_summary.get("failure_cases", []), start=1):
            with st.expander(f"Case {idx_fc}: {fc['title']} [Peak Error: {fc['peak_error_mw']:.1f} MW at {fc['timestamp']}]", expanded=(idx_fc == 1)):
                col_img, col_txt = st.columns([1, 2])
                with col_img:
                    meta = unsplash_cases.get(idx_fc, unsplash_cases[1])
                    st.image(meta["img"], caption=meta["label"], **_IMG_STRETCH_KW)
                with col_txt:
                    st.markdown(f"- **Timestamp:** `{fc['timestamp']}`")
                    st.markdown(f"- **Actual Output vs. Prediction:** `{fc['actual_mw']:.1f} MW` actual vs. `{fc['lstm_pred_mw']:.1f} MW` predicted (Peak Error: `{fc['peak_error_mw']:.1f} MW`)")
                    st.markdown(f"- **Root Cause Analysis:** {fc['cause']}")
                    st.markdown(f"- **Engineering Mitigation:** {fc['mitigation']}")

        if os.path.exists("outputs/failure_cases.png"):
            st.image("outputs/failure_cases.png", caption="Three Specific Failure Cases Analyzed on the Chronological Test Split", **_IMG_STRETCH_KW)


if __name__ == "__main__":
    main()
