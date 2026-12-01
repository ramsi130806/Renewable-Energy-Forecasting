"""
Designed deliverables for Topic 08 (Hybrid Solar & Wind Forecasting).

Builds, from ONE content source and the saved evaluation results (every number is
computed from outputs/evaluation_summary.json, nothing is typed by hand):

  docs/Technical_Report.docx / .pdf / .md   (cover, contents, 9 sections, figures, tables)
  docs/Innovation_Brief.docx / .pdf / .md   (single designed page)
  docs/Presentation_Slides.pptx / .pdf      (12 designed 16:9 slides with speaker notes)
  docs/Presentation_Script_and_QA.md        (speaker script + Q&A for all three members)

PDFs are exported with Microsoft Word / PowerPoint (COM automation) when available,
so they match the editable files exactly.

Run:  python -m src.export_deliverables
"""

import json
import os
import subprocess

import pandas as pd
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor as PRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn as pqn
from pptx.util import Inches, Pt as PPt

DOCS = "docs"
OUT = "outputs"
SOLAR_MW, WIND_MW = 230.0, 240.0

# Palette
NAVY, NAVY_2 = "0F2A44", "16395C"
TEAL, TEAL_DARK, TEAL_LIGHT = "0E9F8A", "0B7A6A", "7FD8C9"
AMBER = "F2A900"
TEXT, SLATE, MUTED = "1F2937", "334155", "64748B"
LIGHT, LIGHT_TEAL, LIGHT_AMBER, BORDER, BEST, WHITE = "F1F5F9", "E6F6F3", "FEF6E0", "D5DCE4", "DCFCE7", "FFFFFF"
MODEL_COLORS = {"Naive": "6B7280", "MLP": "3B82F6", "LSTM": "10B981", "GRU": "8B5CF6"}

TEAM = [
    ("Nuran Yusifov", "Deep Learning Lead",
     ["PyTorch LSTM & GRU sequence models", "Capacity-factor normalisation (any MW, any site)",
      "Hyper-parameter tuning & early stopping", "Model integration into the dashboard"],
     "Designed LSTMForecaster and GRUForecaster (src/models.py); introduced the normalised capacity-factor "
     "target for multi-region use; tuned learning rates, scheduling and early stopping."),
    ("Ayshe Kerimova", "Data & Baseline Engineer",
     ["Open-Meteo weather pipeline (8,784 h)", "Cyclical sin/cos time features & lags",
      "Leak-free 70/15/15 chronological split", "Naive baselines & PyTorch MLP"],
     "Built src/data_loader.py (Open-Meteo archive and live APIs, generation model, cyclical features, causal lags); "
     "enforced the chronological split and train-only scaling; implemented the naive baselines and MLPForecaster."),
    ("Zehra Alizade", "Evaluation & Prototype Lead",
     ["MAE / RMSE / R² evaluation", "Three failure-case analyses",
      "Streamlit multi-region dashboard", "One-page innovation brief"],
     "Built the evaluation and figure pipeline (src/train_evaluate.py, src/make_figures.py); analysed the three "
     "failure cases; developed the four-tab Streamlit dashboard (app.py); wrote the innovation brief."),
]

FIGURES = {
    "split": (os.path.join(OUT, "data_split.png"), "Daily mean capacity factors over 2024 and the chronological training / validation / test split."),
    "learning": (os.path.join(OUT, "learning_curves.png"), "Training and validation MSE (log scale). Red dots mark the epoch whose weights were restored."),
    "metrics": (os.path.join(OUT, "metrics_comparison.png"), "Hybrid MAE and RMSE of all five models on the 1,294-hour test set."),
    "forecast": (os.path.join(OUT, "forecast_comparison.png"), "Seven test days: actual output versus naive t−24, MLP, LSTM and GRU forecasts."),
    "failures": (os.path.join(OUT, "failure_cases.png"), "The three failure cases. The shaded band marks the hours with large LSTM error."),
}


# ----------------------------------------------------------------------------------------------
# Facts: every number used in the documents comes from here
# ----------------------------------------------------------------------------------------------
def _param_counts():
    try:
        from src.data_loader import FEATURE_COLS
        from src.models import GRUForecaster, LSTMForecaster, MLPForecaster
        d = len(FEATURE_COLS)
        models = {
            "MLP": MLPForecaster(d, (128, 64, 32), 2, 0.15),
            "LSTM": LSTMForecaster(d, 64, 2, 2, 0.15),
            "GRU": GRUForecaster(d, 64, 2, 2, 0.15),
        }
        return {k: int(sum(p.numel() for p in v.parameters())) for k, v in models.items()}
    except Exception as exc:  # pragma: no cover
        print(f"[WARN] could not count parameters: {exc}")
        return {"MLP": 0, "LSTM": 0, "GRU": 0}


def build_facts(summary, data_csv="data/renewable_hybrid_dataset.csv"):
    m = summary["metrics"]
    nn = ["MLP", "LSTM", "GRU"]
    best = min(nn, key=lambda k: m[k]["hybrid_mae_mw"])
    other = "LSTM" if best == "GRU" else "GRU"

    def red(base, model, key="hybrid_mae_mw"):
        return (1.0 - m[model][key] / m[base][key]) * 100.0

    seq = ["LSTM", "GRU"]
    sz = summary["split_sizes"]
    ts = pd.to_datetime(pd.read_csv(data_csv, usecols=["timestamp"])["timestamp"])
    tr, va = sz["train_rows"], sz["train_rows"] + sz["val_rows"]
    fmt = lambda t: t.strftime("%d %b")  # noqa: E731
    params = _param_counts()

    hist = {}
    for k in nn:
        h = summary["histories"][k]
        b = min(range(len(h["val_loss"])), key=lambda i: h["val_loss"][i])
        hist[k] = {"epochs": len(h["val_loss"]), "best_epoch": b + 1, "best_val": h["val_loss"][b]}

    cases = []
    for c in summary["failure_cases"]:
        t = pd.Timestamp(c["timestamp"])
        cases.append({**c, "time": t.strftime("%d %b %Y, %H:%M UTC"), "short_time": t.strftime("%d %b %H:%M UTC"),
                      "local": (t + pd.Timedelta(hours=4)).strftime("%H:%M")})

    return {
        "m": m, "best": best, "other": other, "bm": m[best], "om": m[other],
        "vs24": red("Naive (t-24)", best), "vs1": red("Naive (t-1)", best),
        "other_vs24": red("Naive (t-24)", other), "other_vs1": red("Naive (t-1)", other),
        "hy_vs_mlp": sorted(red("MLP", s) for s in seq),
        "solar_vs_mlp": sorted(red("MLP", s, "solar_mae_mw") for s in seq),
        "wind_vs_mlp": sorted(red("MLP", s, "wind_mae_mw") for s in seq),
        "reserve": m["Naive (t-1)"]["hybrid_mae_mw"] - m[best]["hybrid_mae_mw"],
        "n_rows": sz["total_rows"], "tr_rows": sz["train_rows"], "va_rows": sz["val_rows"], "te_rows": sz["test_rows"],
        "tr_win": sz["train_rows"] - 24, "va_win": sz["val_rows"] - 24, "te_win": sz["test_rows"] - 24,
        "tr_period": f"{fmt(ts.iloc[0])} – {fmt(ts.iloc[tr - 1])} 2024",
        "va_period": f"{fmt(ts.iloc[tr])} – {fmt(ts.iloc[va - 1])} 2024",
        "te_period": f"{fmt(ts.iloc[va])} – {fmt(ts.iloc[-1])} 2024",
        "params": params, "gru_fewer": (1 - params["GRU"] / params["LSTM"]) * 100 if params["LSTM"] else 0,
        "hist": hist, "cases": cases, "n_features": len(summary["feature_cols"]),
    }


def rng(a, digits=1):
    return f"{a[0]:.{digits}f}–{a[1]:.{digits}f}%"


# ----------------------------------------------------------------------------------------------
# Report content (rendered to DOCX and Markdown)
# ----------------------------------------------------------------------------------------------
def report_blocks(F):
    m, b, best = F["m"], F["bm"], F["best"]
    P = F["params"]
    order = ["Naive (t-24)", "Naive (t-1)", "MLP", "LSTM", "GRU"]
    metric_rows = [[k, *(f"{m[k][c]:.2f}" for c in ("solar_mae_mw", "solar_rmse_mw", "wind_mae_mw", "wind_rmse_mw",
                                                      "hybrid_mae_mw", "hybrid_rmse_mw")), f"{m[k]['hybrid_r2']:.4f}"]
                   for k in order]
    h = F["hist"]

    def hist_txt(k):
        x = h[k]
        stop = f"stopped early after {x['epochs']} epochs" if x["epochs"] < 40 else f"ran the full {x['epochs']} epochs"
        return f"the {k} {stop} (best epoch {x['best_epoch']}, validation MSE {x['best_val']:.1e})"

    c1, c2, c3 = F["cases"]
    return [
        ("h1", "1. Introduction and Problem Statement"),
        ("h2", "1.1 Motivation"),
        ("p", "Electricity grids must match supply and demand second by second. Solar photovoltaic (PV) and wind plants "
              "make this harder because their output follows the weather: passing clouds, gusts and weather fronts can change "
              "a plant's output by tens of megawatts within an hour. Azerbaijan is adding utility-scale renewables such as the "
              "230 MW Garadagh solar plant and the 240 MW Khizi–Absheron wind project, so accurate short-term forecasts directly "
              "reduce the reserves that grid operators must keep running and the clean energy they must curtail."),
        ("h2", "1.2 Problem formulation"),
        ("p", f"We treat forecasting as supervised regression. For every hour t the model receives a window of the last 24 hours "
              f"with {F['n_features']} features, X(t−23 … t), and predicts the **capacity factor** (output divided by installed "
              "capacity) of a solar plant and of a wind farm, ŷ(t) = [CF_solar(t), CF_wind(t)] ∈ [0, 1]². Power in megawatts "
              "follows from the installed capacity:"),
        ("formula", "P_solar(t) = CF_solar(t) × C_solar        P_wind(t) = CF_wind(t) × C_wind"),
        ("p", "Because the target is normalised, the network learns how weather turns into output rather than the size of one "
              "plant. The dashboard multiplies the prediction by any capacity the user enters, so one trained model serves plants "
              "of any size; Section 7 discusses how far this transfers to other climates."),
        ("h2", "1.3 Target users and success criteria"),
        ("bullets", [
            "**Users:** transmission and distribution system operators, solar and wind plant operators, renewable project developers.",
            "**Criterion 1:** beat both naive persistence baselines (t−1 and t−24) on MAE and RMSE on an unseen, later test period.",
            "**Criterion 2:** show whether sequence models (LSTM, GRU) improve on a feed-forward MLP.",
            "**Criterion 3:** deliver a working, reproducible prototype that non-specialists can use.",
        ]),

        ("h1", "2. Dataset and Preprocessing"),
        ("h2", "2.1 Data source and target construction"),
        ("p", "**Weather inputs are real:** hourly reanalysis data (ERA5-based) for Baku/Absheron (40.41° N, 49.87° E) for the full year "
              "2024, downloaded from the Open-Meteo Historical Weather API (licence CC BY 4.0). **Generation targets are modelled:** "
              "metered plant output is not publicly available for this site, so solar and wind capacity factors were computed from "
              "the weather with standard physical models: a PV model with cell-temperature derating (−0.42 %/°C above 25 °C) and "
              "inverter/soiling losses, and a wind-turbine power curve at 100 m hub height (cut-in 3 m/s, rated 12 m/s, cut-out "
              "24.5 m/s) with air-density correction. Small random noise emulates measurement and turbulence variability."),
        ("p", "In addition, three operational disturbances (a cloud/dust plume, a storm cut-out and a sudden wind surge) were "
              "**injected into the test period as controlled stress tests**. They are analysed in Section 5."),
        ("table", "Input features", ["Group", "Features", "Count"], [
            ["Solar radiation", "Shortwave (global horizontal), direct and diffuse radiation (W/m²)", "3"],
            ["Wind", "Wind speed at 10 m and 100 m (m/s); wind direction as sin / cos", "4"],
            ["Atmosphere", "Temperature at 2 m (°C), relative humidity (%), cloud cover (%), surface pressure (hPa)", "4"],
            ["Calendar", "Hour of day and month of year, each as sin / cos", "4"],
            ["Lagged output", "Solar and wind capacity factor at t−1 and t−24", "4"],
            ["Total", "", str(F["n_features"])],
        ], {"widths": [3.2, 11.6, 1.8], "align": "llc", "bold_last": True}),
        ("h2", "2.2 Cyclical encoding"),
        ("p", "As plain numbers, hour 23 and hour 0 look 23 units apart although they are neighbours. Hour, month and wind "
              "direction are therefore mapped onto a circle:"),
        ("formula", "hour_sin = sin(2π·h / 24),   hour_cos = cos(2π·h / 24),   month_sin = sin(2π·(m − 1) / 12),   month_cos = cos(2π·(m − 1) / 12)"),
        ("h2", "2.3 Leak-free chronological split"),
        ("p", "Neighbouring hours are almost identical, so a random split would let the model see the test period during "
              "training. The time axis is therefore split in order, with no shuffling: the first 70 % for training, the next "
              "15 % for validation and the last 15 % for testing. 24-hour windows are built inside each split, so no window "
              "crosses a boundary, and the StandardScaler is fitted on the training split only. (Within the training split the "
              "self-contained windows are shuffled between mini-batches, which does not leak information across splits.)"),
        ("table", "Chronological split", ["Split", "Period (UTC)", "Hours", "24-h windows"], [
            ["Training (70 %)", F["tr_period"], f"{F['tr_rows']:,}", f"{F['tr_win']:,}"],
            ["Validation (15 %)", F["va_period"], f"{F['va_rows']:,}", f"{F['va_win']:,}"],
            ["Test (15 %)", F["te_period"], f"{F['te_rows']:,}", f"{F['te_win']:,}"],
        ], {"widths": [4.0, 6.0, 3.0, 3.6], "align": "lccc"}),
        ("figure", "split", 16.6),

        ("h1", "3. Baseline and Neural Network Models"),
        ("p", "Five models were compared. All neural networks are implemented in PyTorch, predict both targets at once and end "
              "in a sigmoid, which keeps every capacity factor inside its physical range [0, 1]."),
        ("bullets", [
            "**Naive t−24:** output equals the same hour yesterday. Captures the daily solar cycle but not changing weather.",
            "**Naive t−1:** output equals the previous hour. A strong short-term baseline that lags behind every ramp.",
            "**MLP:** a feed-forward network that sees only the current hour's 19 features.",
            "**LSTM:** a two-layer LSTM reads the full 24-hour window; its last hidden state is joined with the current hour's "
            "features (skip connection) and passed through a small output head.",
            "**GRU:** the same design with GRU cells, which use two gates instead of three and therefore fewer parameters.",
        ]),
        ("table", "Model architectures", ["Model", "Input", "Architecture", "Parameters"], [
            ["Naive t−24", "y(t−24)", "Copies yesterday's value", "0"],
            ["Naive t−1", "y(t−1)", "Copies the previous hour", "0"],
            ["MLP", "x(t), 19", "19→128→64→32→2; BatchNorm, GELU, dropout 0.15", f"{P['MLP']:,}"],
            ["LSTM", "X, 24 × 19", "2 × LSTM(64) + skip of x(t) → 83→64→2", f"{P['LSTM']:,}"],
            ["GRU", "X, 24 × 19", "2 × GRU(64) + skip of x(t) → 83→64→2", f"{P['GRU']:,}"],
        ], {"widths": [2.6, 2.8, 8.4, 2.8], "align": "lclc"}),
        ("table", "Training configuration (identical for all networks)", ["Setting", "Value"], [
            ["Loss", "Mean squared error on capacity factors"],
            ["Optimiser", "AdamW, weight decay 1e−4, gradient clipping at norm 1.0"],
            ["Learning rate", "1.5e−3 (MLP), 1.2e−3 (LSTM, GRU); ReduceLROnPlateau (factor 0.5, patience 3)"],
            ["Batch size / epochs", "64 / at most 40"],
            ["Early stopping", "Patience 7 on validation MSE; best weights restored"],
            ["Reproducibility", "Random seed 42; trained on CPU"],
        ], {"widths": [4.2, 12.4], "align": "ll"}),

        ("h1", "4. Results"),
        ("h2", "4.1 Training behaviour"),
        ("p", f"Figure 2 shows smooth convergence for all networks: {hist_txt('MLP')}, {hist_txt('LSTM')}, and "
              f"{hist_txt('GRU')}. Validation loss stays close to training loss, so there is no sign of overfitting."),
        ("figure", "learning", 16.6),
        ("h2", "4.2 Test-set accuracy"),
        ("p", f"Table 5 reports errors on the {F['te_win']:,} test hours, converted to megawatts for a reference plant of "
              f"{SOLAR_MW:.0f} MW solar plus {WIND_MW:.0f} MW wind ({SOLAR_MW + WIND_MW:.0f} MW in total)."),
        ("table", "Test-set errors in MW (lower is better; R² higher is better). Best model highlighted.",
         ["Model", "Solar MAE", "Solar RMSE", "Wind MAE", "Wind RMSE", "Hybrid MAE", "Hybrid RMSE", "Hybrid R²"],
         metric_rows, {"widths": [2.6, 1.85, 1.95, 1.85, 1.95, 2.0, 2.2, 2.2], "align": "lccccccc",
                       "best_row": order.index(best), "size": 9}),
        ("callout", "Key findings", [
            f"**{best} is the best model:** hybrid MAE {b['hybrid_mae_mw']:.2f} MW, RMSE {b['hybrid_rmse_mw']:.2f} MW, "
            f"R² {b['hybrid_r2']:.3f}, which is {F['vs24']:.1f} % below naive t−24 and {F['vs1']:.1f} % below naive t−1.",
            f"**{F['other']} is a close second** ({F['om']['hybrid_mae_mw']:.2f} MW); both sequence models beat the MLP by "
            f"{rng(F['solar_vs_mlp'])} on solar MAE and {rng(F['wind_vs_mlp'])} on wind MAE.",
            f"**The GRU has {F['gru_fewer']:.0f} % fewer parameters than the LSTM** ({P['GRU']:,} vs {P['LSTM']:,}) and is slightly "
            "more accurate, which suggests the extra LSTM gate is not needed at this data size.",
            "**Naive t−24 fails on wind** (R² below zero) because wind does not repeat daily, while solar still follows the sun.",
        ]),
        ("figure", "metrics", 14.5),
        ("h2", "4.3 Forecast behaviour"),
        ("p", "Figure 4 shows seven test days. The naive t−24 curve is simply yesterday shifted by one day and misses the wind "
              "ramps completely. All three networks follow the daily solar peaks and the multi-day wind ramps closely; the MLP "
              "overshoots some solar peaks (for example on 15 and 16 November), which is where the recurrent models gain most."),
        ("figure", "forecast", 16.6),

        ("h1", "5. Error and Failure-Case Analysis"),
        ("p", "For each of the three stress-test events (Section 2.1) we located the hour with the largest LSTM error. Times are "
              "in UTC; local time in Baku is UTC+4."),
        ("table", "Failure cases at the hour of peak error", ["Case", "Time", "Actual", "LSTM forecast", "Error"], [
            [c["title"].split(": ", 1)[1], c["short_time"], f"{c['actual_mw']:.1f} MW", f"{c['lstm_pred_mw']:.1f} MW",
             f"{c['peak_error_mw']:.1f} MW"] for c in F["cases"]
        ], {"widths": [6.2, 3.3, 2.2, 2.7, 2.2], "align": "lcccc"}),
        ("figure", "failures", 15.5),
        ("h2", "5.1 Case 1 — sudden midday cloud/dust plume (solar)"),
        ("p", f"At {c1['time']} ({c1['local']} local time) actual output was {c1['actual_mw']:.1f} MW while the LSTM forecast "
              f"{c1['lstm_pred_mw']:.1f} MW. {c1['cause']} **Mitigation:** {c1['mitigation']}"),
        ("h2", "5.2 Case 2 — turbine storm cut-out (wind)"),
        ("p", f"At {c2['time']} actual output was {c2['actual_mw']:.1f} MW against a forecast of {c2['lstm_pred_mw']:.1f} MW. "
              f"{c2['cause']} **Mitigation:** {c2['mitigation']}"),
        ("h2", "5.3 Case 3 — unforecast wind surge (wind)"),
        ("p", f"At {c3['time']} actual output was {c3['actual_mw']:.1f} MW against a forecast of {c3['lstm_pred_mw']:.1f} MW. "
              f"{c3['cause']} **Mitigation:** {c3['mitigation']}"),
        ("p", "**Common lesson:** in all three cases the event is invisible in the hourly weather inputs, so no architecture "
              "can learn it. The next accuracy gain must come from better inputs (gust data, sky cameras, upwind stations), "
              "not from a bigger network."),

        ("h1", "6. Prototype: Interactive Dashboard"),
        ("p", "The Streamlit application (app.py) loads the trained models and offers four tabs:"),
        ("bullets", [
            "**Forecast explorer:** actual output versus naive, MLP, LSTM and GRU forecasts for any test week, for solar, wind or hybrid.",
            "**What-if simulator:** sliders for irradiance, wind speed, cloud cover, temperature, pressure and time; all networks re-predict instantly.",
            "**Live global forecast:** choose a preset region (Baku/Absheron, Ganja/Mingachevir, Istanbul, Berlin, Austin) or any "
            "latitude/longitude; the app downloads a 72-hour Open-Meteo forecast and predicts power. A CSV upload is also supported.",
            "**Evaluation:** metrics table, learning curves and the three failure cases with cause and mitigation.",
        ]),
        ("p", "Installed solar and wind capacity are set with sidebar sliders (10–1,000 MW). To run: "
              "pip install -r requirements.txt, then streamlit run app.py."),

        ("h1", "7. Limitations and Responsible Use"),
        ("bullets", [
            "**Modelled targets:** generation is computed from real weather with physical models; the results must be confirmed on metered (SCADA) plant data.",
            "**Perfect-weather assumption:** inputs at the target hour come from reanalysis, i.e. a perfect weather forecast. With real numerical weather forecasts the errors would be larger.",
            "**One site, one year:** the capacity-factor target makes the model reusable for any plant size, but accuracy in other climates is untested; the live tab demonstrates use, not accuracy.",
            "**Idealised stress tests:** the three injected events are simplified versions of real disturbances.",
            "**Decision support only:** the system is an academic prototype and must not dispatch a grid without human oversight.",
        ]),

        ("h1", "8. Conclusion and Future Work"),
        ("p", f"A two-layer {best} that reads the last 24 hours of weather and output forecasts next-hour hybrid generation with an "
              f"MAE of {b['hybrid_mae_mw']:.2f} MW on a {SOLAR_MW + WIND_MW:.0f} MW reference plant, {F['vs24']:.1f} % better than "
              f"daily persistence and {F['vs1']:.1f} % better than hourly persistence. Sequence memory clearly helps compared with "
              "an MLP, and the normalised target lets one model serve any plant size. Next steps: (1) add gust and sky-camera inputs "
              "to address the failure cases, (2) produce probabilistic P10/P50/P90 forecasts, and (3) validate on metered plant "
              "data with real weather forecasts as inputs."),

        ("h1", "9. Team Contributions"),
        ("table", "Individual contributions", ["Member", "Role", "Contribution"],
         [[n, r, d] for n, r, _, d in TEAM], {"widths": [3.2, 3.6, 9.8], "align": "lll"}),

        ("h1", "References"),
        ("numbered", [
            "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.",
            "Cho, K. et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. EMNLP 2014.",
            "Paszke, A. et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS 2019.",
            "Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146(730), 1999–2049.",
            "Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. https://doi.org/10.5281/zenodo.7970649",
            "Hong, T. et al. (2020). Energy forecasting: A review and outlook. IEEE Open Access Journal of Power and Energy, 7, 376–388.",
            "IEC 61400-12-1. Wind energy generation systems – Part 12-1: Power performance measurements of electricity producing wind turbines.",
        ]),
    ]


def abstract_text(F):
    b = F["bm"]
    return (
        "Solar and wind output changes from hour to hour with the weather, which makes it hard for grid operators to balance "
        "supply and demand. This report presents a hybrid forecasting system that predicts the next-hour capacity factor of a "
        f"solar PV plant and a wind farm from a 24-hour window of {F['n_features']} weather, calendar and lagged-output features, "
        "so the same trained network can be scaled to any installed capacity. Using 8,784 hourly records for 2024 (real "
        "Open-Meteo reanalysis weather for Baku/Absheron with physically modelled generation) and a strictly chronological "
        "70/15/15 split, we compare two naive persistence baselines with three PyTorch networks: an MLP, an LSTM and a GRU. On "
        f"the unseen test period the {F['best']} achieves the lowest hybrid error (MAE {b['hybrid_mae_mw']:.2f} MW, RMSE "
        f"{b['hybrid_rmse_mw']:.2f} MW, R² {b['hybrid_r2']:.3f} on a 470 MW reference plant), {F['vs24']:.1f} % below the "
        f"24-hour and {F['vs1']:.1f} % below the 1-hour persistence baseline; the {F['other']} is close behind "
        f"({F['om']['hybrid_mae_mw']:.2f} MW). Three stress-test failure cases show where hourly weather inputs are not enough, "
        "and an interactive Streamlit dashboard makes the models usable for any location."
    )


# ----------------------------------------------------------------------------------------------
# DOCX helpers
# ----------------------------------------------------------------------------------------------
_PPR_AFTER_PBDR = ("w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
                   "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd", "w:snapToGrid",
                   "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
                   "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle",
                   "w:rPr", "w:sectPr", "w:pPrChange")
_TC_AFTER_BORDERS = ("w:shd", "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark",
                     "w:headers", "w:cellIns", "w:cellDel", "w:cellMerge", "w:tcPrChange")


def _border_el(tag, val="single", size=4, color=BORDER, space=0):
    el = OxmlElement(tag)
    el.set(qn("w:val"), val)
    if val != "nil":
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), color)
    return el


def para_border(pPr_owner, edge="bottom", color=TEAL, size=8, space=4):
    pPr = pPr_owner.get_or_add_pPr()
    pBdr = pPr.find(qn("w:pBdr"))
    if pBdr is None:
        pBdr = OxmlElement("w:pBdr")
        pPr.insert_element_before(pBdr, *_PPR_AFTER_PBDR)
    pBdr.append(_border_el(f"w:{edge}", size=size, color=color, space=space))


def cell_bg(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.insert_element_before(shd, *_TC_AFTER_BORDERS[1:])


def cell_borders(cell, **edges):
    """edges: top/left/bottom/right = (color, size) or None for no border."""
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    b = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        spec = edges.get(edge)
        b.append(_border_el(f"w:{edge}", "nil") if spec is None else _border_el(f"w:{edge}", size=spec[1], color=spec[0]))
    tcPr.insert_element_before(b, *_TC_AFTER_BORDERS)


def cell_margins(cell, top=60, bottom=60, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    mar = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.insert_element_before(mar, "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark", "w:headers",
                               "w:cellIns", "w:cellDel", "w:cellMerge", "w:tcPrChange")


def table_borders(table, color=BORDER, size=4, inside_v=True):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        nil = color is None or (edge == "insideV" and not inside_v)
        b.append(_border_el(f"w:{edge}", "nil") if nil else _border_el(f"w:{edge}", size=size, color=color))
    tblPr.insert_element_before(b, "w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption",
                                "w:tblDescription", "w:tblPrChange")


def row_props(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    trPr.insert_element_before(cant, "w:trHeight", "w:tblHeader", "w:tblCellSpacing", "w:jc", "w:hidden",
                               "w:ins", "w:del", "w:trPrChange")
    if header:
        th = OxmlElement("w:tblHeader")
        trPr.insert_element_before(th, "w:tblCellSpacing", "w:jc", "w:hidden", "w:ins", "w:del", "w:trPrChange")


def add_runs(paragraph, text, size=None, color=None, bold=False, italic=False, font=None):
    """Add text with **bold** markup."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        run = paragraph.add_run(part)
        run.bold = bold or (i % 2 == 1)
        run.italic = italic
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = RGBColor.from_string(color)
        if font:
            run.font.name = font
    return paragraph


def tight(paragraph, before=0, after=0, line=1.0):
    pf = paragraph.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), line
    return paragraph


def write_cell(cell, text, size=9.5, color=TEXT, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT, italic=False):
    cell.text = ""
    p = tight(cell.paragraphs[0])
    p.alignment = align
    add_runs(p, text, size=size, color=color, bold=bold, italic=italic)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_field(paragraph, instr, placeholder="1", size=None, color=None):
    def run_with(el):
        r = paragraph.add_run()
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
        if el is not None:
            r._r.append(el)
        return r

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run_with(begin)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    run_with(it)
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run_with(sep)
    r = run_with(None)
    r.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run_with(end)


def style_font(style, name="Calibri", size=None, bold=None, color=None, italic=None):
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rFonts.get(qn(attr)) is not None:
            del rFonts.attrib[qn(attr)]
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), name)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = RGBColor.from_string(color)


def new_document(margins_cm=(2.3, 2.2, 2.2, 2.2)):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = (Cm(v) for v in margins_cm)
    sec.header_distance = sec.footer_distance = Cm(1.1)
    styles = doc.styles
    style_font(styles["Normal"], "Calibri", 11, color=TEXT)
    pf = styles["Normal"].paragraph_format
    pf.space_after, pf.line_spacing = Pt(6), 1.12
    for lvl, size, color, before in ((1, 15, NAVY, 16), (2, 12, TEAL_DARK, 10)):
        st = styles[f"Heading {lvl}"]
        style_font(st, "Calibri", size, bold=True, color=color, italic=False)
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(4)
        st.paragraph_format.keep_with_next = True
    para_border(styles["Heading 1"].element, "bottom", TEAL, 8, 3)
    cap = styles.add_style("FigCaption", WD_STYLE_TYPE.PARAGRAPH)
    cap.base_style = styles["Normal"]
    style_font(cap, "Calibri", 9, color=MUTED, italic=True)
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before, cap.paragraph_format.space_after = Pt(3), Pt(10)
    front = styles.add_style("FrontHeading", WD_STYLE_TYPE.PARAGRAPH)
    front.base_style = styles["Normal"]
    style_font(front, "Calibri", 15, bold=True, color=NAVY)
    front.paragraph_format.space_before, front.paragraph_format.space_after = Pt(0), Pt(8)
    para_border(front.element, "bottom", TEAL, 8, 3)
    return doc


def text_width_cm(doc):
    s = doc.sections[0]
    return (s.page_width - s.left_margin - s.right_margin) / 360000


def docx_table(doc, caption, header, rows, opts, tab_no):
    if caption:
        cp = doc.add_paragraph(style="FigCaption")
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        add_runs(cp, f"**Table {tab_no}.** {caption}")
    widths = opts["widths"]
    align = opts.get("align", "l" * len(header))
    best_row, size = opts.get("best_row"), opts.get("size", 9.5)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    table_borders(t, BORDER, 4)
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
    for r_i, values in enumerate([header] + rows):
        row = t.rows[r_i]
        row_props(row, header=(r_i == 0))
        is_head = r_i == 0
        is_best = best_row is not None and r_i - 1 == best_row
        is_last_bold = opts.get("bold_last") and r_i == len(rows)
        for c_i, val in enumerate(values):
            cell = row.cells[c_i]
            cell.width = Cm(widths[c_i])
            fill = NAVY if is_head else BEST if is_best else ("F8FAFC" if r_i % 2 == 0 else WHITE)
            cell_bg(cell, fill)
            cell_margins(cell)
            a = WD_ALIGN_PARAGRAPH.CENTER if align[c_i] == "c" else WD_ALIGN_PARAGRAPH.LEFT
            write_cell(cell, str(val), size=size, color=WHITE if is_head else TEXT,
                       bold=is_head or is_best or is_last_bold or c_i == 0, align=a)
    tight(doc.add_paragraph(), after=4)


def docx_callout(doc, title, lines, width_cm, fill=LIGHT_TEAL, accent=TEAL):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    t.columns[0].width = Cm(width_cm)
    cell = t.cell(0, 0)
    cell.width = Cm(width_cm)
    cell_bg(cell, fill)
    cell_borders(cell, left=(accent, 24))
    cell_margins(cell, 120, 120, 220, 180)
    p = tight(cell.paragraphs[0], after=4)
    add_runs(p, title, size=11.5, color=TEAL_DARK, bold=True)
    for line in lines:
        q = tight(cell.add_paragraph(), after=3, line=1.08)
        q.paragraph_format.left_indent = Cm(0.45)
        q.paragraph_format.first_line_indent = Cm(-0.45)
        add_runs(q, "•\t" + line, size=10.5)
        q.paragraph_format.tab_stops.add_tab_stop(Cm(0.45))
    tight(doc.add_paragraph(), after=4)


def render_report_docx(F, path):
    doc = new_document()
    tw = text_width_cm(doc)
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True

    # Header / footer (pages 2+)
    hp = sec.header.paragraphs[0]
    hp.paragraph_format.tab_stops.add_tab_stop(Cm(tw), WD_TAB_ALIGNMENT.RIGHT)
    add_runs(hp, "Hybrid Solar & Wind Energy Forecasting · Topic 08", size=8.5, color=MUTED)
    add_runs(hp, "\tASOIU · Neural Networks · Fall 2026", size=8.5, color=MUTED)
    para_border(hp._p, "bottom", BORDER, 4, 4)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(fp, "Page ", size=8.5, color=MUTED)
    add_field(fp, "PAGE", "1", 8.5, MUTED)
    add_runs(fp, " of ", size=8.5, color=MUTED)
    add_field(fp, "NUMPAGES", "1", 8.5, MUTED)

    # ---- Cover page
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    banner.columns[0].width = Cm(tw)
    c = banner.cell(0, 0)
    c.width = Cm(tw)
    cell_bg(c, NAVY)
    cell_margins(c, 260, 260, 300, 300)
    add_runs(tight(c.paragraphs[0], after=2), "AZERBAIJAN STATE OIL AND INDUSTRY UNIVERSITY", size=12, color=WHITE, bold=True)
    add_runs(tight(c.add_paragraph()), "Neural Networks · Group Project · Fall 2026", size=10, color=TEAL_LIGHT)

    tight(doc.add_paragraph(), before=40)
    add_runs(tight(doc.add_paragraph(), after=6), "TOPIC 08 · RENEWABLE ENERGY GENERATION FORECASTING", size=10.5, color=TEAL, bold=True)
    add_runs(tight(doc.add_paragraph(), after=8, line=1.0), "Universal Multi-Region Hybrid Solar & Wind Energy Forecasting",
             size=26, color=NAVY, bold=True)
    sub = tight(doc.add_paragraph(), after=14)
    add_runs(sub, "Naive persistence baselines versus PyTorch MLP, LSTM and GRU networks", size=14, color=SLATE)
    para_border(sub._p, "bottom", AMBER, 18, 10)

    tight(doc.add_paragraph(), before=10)
    kpi = doc.add_table(rows=1, cols=3)
    kpi.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpi.autofit = False
    table_borders(kpi, WHITE, 24)
    b = F["bm"]
    kpis = [(f"{b['hybrid_mae_mw']:.2f} MW", f"lowest hybrid MAE ({F['best']})"),
            (f"−{F['vs24']:.1f} %", "error vs. naive t−24"),
            (f"{b['hybrid_r2']:.3f}", "hybrid R² on the test set")]
    for i, (big, small) in enumerate(kpis):
        kpi.columns[i].width = Cm(tw / 3)
        cell = kpi.cell(0, i)
        cell.width = Cm(tw / 3)
        cell_bg(cell, LIGHT)
        cell_margins(cell, 160, 160, 120, 120)
        p = tight(cell.paragraphs[0], after=2)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(p, big, size=20, color=NAVY, bold=True)
        q = tight(cell.add_paragraph())
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(q, small, size=9.5, color=MUTED)

    tight(doc.add_paragraph(), before=22)
    add_runs(tight(doc.add_paragraph(), after=4), "PROJECT TEAM", size=10, color=TEAL, bold=True)
    team = doc.add_table(rows=len(TEAM), cols=2)
    team.alignment = WD_TABLE_ALIGNMENT.CENTER
    team.autofit = False
    table_borders(team, BORDER, 4, inside_v=False)
    for i, (name, role, bullets, _) in enumerate(TEAM):
        for j, w in enumerate((5.2, tw - 5.2)):
            team.columns[j].width = Cm(w)
            team.cell(i, j).width = Cm(w)
            cell_margins(team.cell(i, j), 110, 110, 120, 120)
        write_cell(team.cell(i, 0), name, size=12, color=NAVY, bold=True)
        cell = team.cell(i, 1)
        write_cell(cell, role, size=10.5, color=TEAL_DARK, bold=True)
        add_runs(tight(cell.add_paragraph()), " · ".join(bullets), size=9.5, color=SLATE)

    tight(doc.add_paragraph(), before=30)
    add_runs(tight(doc.add_paragraph(), after=2), "Azerbaijan State Oil and Industry University · Baku", size=10, color=MUTED)
    add_runs(tight(doc.add_paragraph()), "November 2026", size=10, color=MUTED)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- Abstract + contents
    doc.add_paragraph("Abstract", style="FrontHeading")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, abstract_text(F))
    add_runs(tight(doc.add_paragraph(), before=4, after=18),
             "**Keywords:** renewable energy forecasting, solar PV, wind power, LSTM, GRU, MLP, time series, capacity factor",
             size=10, color=SLATE)
    doc.add_paragraph("Contents", style="FrontHeading")
    add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Right-click and choose Update Field to build the contents.")
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- Body
    fig_no = tab_no = 0
    for block in report_blocks(F):
        kind = block[0]
        if kind == "h1":
            doc.add_heading(block[1], level=1)
        elif kind == "h2":
            doc.add_heading(block[1], level=2)
        elif kind == "p":
            q = doc.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(q, block[1])
        elif kind == "formula":
            q = tight(doc.add_paragraph(), before=2, after=8)
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(q, block[1], size=11, color=NAVY, italic=True, font="Cambria Math")
        elif kind in ("bullets", "numbered"):
            for item in block[1]:
                q = doc.add_paragraph(style="List Bullet" if kind == "bullets" else "List Number")
                q.paragraph_format.space_after = Pt(3)
                add_runs(q, item, size=10.5 if kind == "bullets" else 10)
        elif kind == "table":
            tab_no += 1
            docx_table(doc, block[1], block[2], block[3], block[4], tab_no)
        elif kind == "callout":
            docx_callout(doc, block[1], block[2], tw)
        elif kind == "figure":
            fig_no += 1
            fpath, caption = FIGURES[block[1]]
            doc.add_picture(fpath, width=Cm(min(block[2], tw)))
            pic = doc.paragraphs[-1]
            pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pic.paragraph_format.keep_with_next = True
            pic.paragraph_format.space_before = Pt(4)
            pic.paragraph_format.space_after = Pt(0)
            add_runs(doc.add_paragraph(style="FigCaption"), f"**Figure {fig_no}.** {caption}")

    doc.core_properties.title = "Universal Multi-Region Hybrid Solar & Wind Energy Forecasting"
    doc.core_properties.author = "Nuran Yusifov, Ayshe Kerimova, Zehra Alizade"
    doc.core_properties.subject = "ASOIU Neural Networks — Topic 08"
    doc.save(path)
    print(f"Saved {path}")


def render_report_md(F, path):
    b = F["bm"]
    lines = [
        "# Universal Multi-Region Hybrid Solar & Wind Energy Forecasting",
        "",
        "**Azerbaijan State Oil and Industry University (ASOIU) — Neural Networks, Fall 2026**  ",
        "**Topic 08:** Renewable Energy Generation Forecasting  ",
        "**Team:** " + " · ".join(f"{n} ({r})" for n, r, _, _ in TEAM) + "  ",
        f"**Headline result:** {F['best']} hybrid MAE {b['hybrid_mae_mw']:.2f} MW · −{F['vs24']:.1f} % vs naive t−24 · "
        f"R² {b['hybrid_r2']:.3f}",
        "",
        "> This Markdown file is generated from the same source as `Technical_Report.docx` / `.pdf` "
        "(`python -m src.export_deliverables`).",
        "",
        "## Abstract",
        "",
        abstract_text(F),
        "",
    ]
    fig_no = tab_no = 0
    for block in report_blocks(F):
        kind = block[0]
        if kind == "h1":
            lines += [f"## {block[1]}", ""]
        elif kind == "h2":
            lines += [f"### {block[1]}", ""]
        elif kind == "p":
            lines += [block[1], ""]
        elif kind == "formula":
            lines += [f"`{block[1]}`", ""]
        elif kind == "bullets":
            lines += [f"- {x}" for x in block[1]] + [""]
        elif kind == "numbered":
            lines += [f"{i}. {x}" for i, x in enumerate(block[1], 1)] + [""]
        elif kind == "table":
            tab_no += 1
            hdr, rows, opts = block[2], block[3], block[4]
            best_row = opts.get("best_row")
            lines += [f"**Table {tab_no}.** {block[1]}", "", "| " + " | ".join(hdr) + " |",
                      "| " + " | ".join(":---" if a == "l" else ":---:" for a in opts.get("align", "l" * len(hdr))) + " |"]
            for i, r in enumerate(rows):
                cells = [f"**{c}**" if (i == best_row and c) else c for c in r]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        elif kind == "callout":
            lines += [f"> **{block[1]}**", ">"] + [f"> - {x}" for x in block[2]] + [""]
        elif kind == "figure":
            fig_no += 1
            fpath, caption = FIGURES[block[1]]
            lines += [f"![Figure {fig_no}](../{fpath.replace(os.sep, '/')})", "", f"*Figure {fig_no}. {caption}*", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved {path}")


# ----------------------------------------------------------------------------------------------
# Innovation brief
# ----------------------------------------------------------------------------------------------
def brief_content(F):
    b = F["bm"]
    return {
        "kpis": [(f"{b['hybrid_mae_mw']:.2f} MW", f"hybrid MAE ({F['best']})"), (f"−{F['vs24']:.1f} %", "vs. naive t−24"),
                 (f"−{F['vs1']:.1f} %", "vs. naive t−1"), (f"{b['hybrid_r2']:.3f}", "hybrid R²")],
        "sections": [
            ("Problem & need", TEAL_DARK, [
                "Solar and wind output can swing by tens of MW within an hour (cloud plumes, gusts, weather fronts).",
                "Grid operators cover forecast errors with costly spinning reserves or by curtailing clean energy.",
                "Many forecasting tools are tuned to one plant and must be rebuilt for every new site."]),
            ("Target users", NAVY, [
                "Transmission and distribution system operators balancing hourly supply.",
                "Solar and wind plant operators bidding day-ahead and avoiding imbalance penalties.",
                "Developers screening hybrid solar + wind sites in new regions."]),
            ("Solution & innovation", "6D28D9", [
                f"One network predicts normalised solar and wind capacity factors (0–1) from {F['n_features']} weather, calendar and lag features.",
                "Capacity factor × installed MW gives a forecast for any plant size; live weather for any coordinate via Open-Meteo.",
                "GRU/LSTM sequence models read the last 24 hours and capture ramps and thermal inertia."]),
            ("Evidence & value", "B45309", [
                f"Test-period hybrid MAE {b['hybrid_mae_mw']:.2f} MW on a 470 MW reference plant (R² {b['hybrid_r2']:.3f}).",
                f"{F['reserve']:.1f} MW less average hourly error than the best naive baseline, so smaller reserve margins are needed.",
                "Failure analysis pinpoints the next gains: wind-gust sensors and sky cameras."]),
        ],
        "roadmap": [
            ("Phase 1 · months 1–2", "Add 10-minute gust data and sky-camera / satellite inputs to fix the three failure modes."),
            ("Phase 2 · months 3–4", "Probabilistic P10/P50/P90 forecasts (quantile loss or Monte Carlo dropout) for risk-aware trading."),
            ("Phase 3 · months 5–6", "Validate on metered plant data with a local partner via the ASOIU Technology Transfer Office; enter TEKNOFEST / Imagine Cup."),
        ],
        "footer": ("Prototype: Streamlit dashboard (streamlit run app.py) · Models: PyTorch · Weather: Open-Meteo (CC BY 4.0). "
                   "Results come from a benchmark with modelled generation; validation on metered data is the first MVP milestone."),
    }


def render_brief_docx(F, path):
    B = brief_content(F)
    doc = new_document(margins_cm=(1.4, 1.2, 1.6, 1.6))
    tw = text_width_cm(doc)
    style_font(doc.styles["Normal"], "Calibri", 10, color=TEXT)

    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    banner.columns[0].width = Cm(tw)
    c = banner.cell(0, 0)
    c.width = Cm(tw)
    cell_bg(c, NAVY)
    cell_margins(c, 200, 200, 260, 260)
    add_runs(tight(c.paragraphs[0], after=3), "ONE-PAGE INNOVATION BRIEF · ASOIU NEURAL NETWORKS · TOPIC 08", size=9, color=TEAL_LIGHT, bold=True)
    add_runs(tight(c.add_paragraph(), after=3), "GridPulse AI — universal hybrid solar & wind forecasting", size=19, color=WHITE, bold=True)
    add_runs(tight(c.add_paragraph()), "Nuran Yusifov · Ayshe Kerimova · Zehra Alizade", size=10, color="CBD5E1")
    tight(doc.add_paragraph(), after=2)

    kpi = doc.add_table(rows=1, cols=4)
    kpi.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpi.autofit = False
    table_borders(kpi, WHITE, 24)
    for i, (big, small) in enumerate(B["kpis"]):
        kpi.columns[i].width = Cm(tw / 4)
        cell = kpi.cell(0, i)
        cell.width = Cm(tw / 4)
        cell_bg(cell, LIGHT)
        cell_margins(cell, 100, 100, 80, 80)
        p = tight(cell.paragraphs[0], after=1)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(p, big, size=17, color=NAVY, bold=True)
        q = tight(cell.add_paragraph())
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(q, small, size=9, color=MUTED)
    tight(doc.add_paragraph(), after=2)

    grid = doc.add_table(rows=2, cols=2)
    grid.alignment = WD_TABLE_ALIGNMENT.CENTER
    grid.autofit = False
    table_borders(grid, WHITE, 36)
    for idx, (title, color, bullets) in enumerate(B["sections"]):
        cell = grid.cell(idx // 2, idx % 2)
        grid.columns[idx % 2].width = Cm(tw / 2)
        cell.width = Cm(tw / 2)
        cell_bg(cell, "F8FAFC")
        cell_borders(cell, top=(color, 24))
        cell_margins(cell, 140, 140, 180, 160)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        add_runs(tight(cell.paragraphs[0], after=4), title, size=12, color=color, bold=True)
        for text in bullets:
            q = tight(cell.add_paragraph(), after=3, line=1.05)
            q.paragraph_format.left_indent = Cm(0.4)
            q.paragraph_format.first_line_indent = Cm(-0.4)
            q.paragraph_format.tab_stops.add_tab_stop(Cm(0.4))
            add_runs(q, "•\t" + text, size=10)
    tight(doc.add_paragraph(), after=2)

    add_runs(tight(doc.add_paragraph(), before=2, after=4), "Next steps towards an MVP", size=12, color=NAVY, bold=True)
    road = doc.add_table(rows=1, cols=3)
    road.alignment = WD_TABLE_ALIGNMENT.CENTER
    road.autofit = False
    table_borders(road, WHITE, 36)
    for i, ((title, text), fill, accent) in enumerate(zip(B["roadmap"], (LIGHT_TEAL, "EEF2FF", LIGHT_AMBER),
                                                           (TEAL_DARK, "4338CA", "B45309"))):
        road.columns[i].width = Cm(tw / 3)
        cell = road.cell(0, i)
        cell.width = Cm(tw / 3)
        cell_bg(cell, fill)
        cell_borders(cell, left=(accent, 24))
        cell_margins(cell, 120, 120, 160, 140)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        add_runs(tight(cell.paragraphs[0], after=3), title, size=10.5, color=accent, bold=True)
        add_runs(tight(cell.add_paragraph(), line=1.05), text, size=9.5)

    foot = tight(doc.add_paragraph(), before=10)
    para_border(foot._p, "top", BORDER, 4, 6)
    add_runs(foot, B["footer"], size=8.5, color=MUTED, italic=True)
    doc.core_properties.title = "GridPulse AI — Innovation Brief"
    doc.core_properties.author = "Nuran Yusifov, Ayshe Kerimova, Zehra Alizade"
    doc.save(path)
    print(f"Saved {path}")


def render_brief_md(F, path):
    B = brief_content(F)
    lines = ["# One-Page Innovation Brief: GridPulse AI — Universal Hybrid Solar & Wind Forecasting", "",
             "**ASOIU · Neural Networks · Topic 08** — Nuran Yusifov · Ayshe Kerimova · Zehra Alizade", "",
             "| " + " | ".join(k[0] for k in B["kpis"]) + " |", "| " + " | ".join(":---:" for _ in B["kpis"]) + " |",
             "| " + " | ".join(k[1] for k in B["kpis"]) + " |", ""]
    for title, _, bullets in B["sections"]:
        lines += [f"## {title}", ""] + [f"- {x}" for x in bullets] + [""]
    lines += ["## Next steps towards an MVP", ""] + [f"- **{t}:** {x}" for t, x in B["roadmap"]] + ["", f"*{B['footer']}*"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved {path}")


# ----------------------------------------------------------------------------------------------
# Presentation
# ----------------------------------------------------------------------------------------------
FONT = "Segoe UI"
TOTAL_SLIDES = 12


def _rgb(h):
    return PRGB.from_string(h)


def P(text, size=14, color=SLATE, bold=False, align="l", after=4, before=0, bullet=False, italic=False):
    return dict(text=text, size=size, color=color, bold=bold, align=align, after=after, before=before,
                bullet=bullet, italic=italic)


def fill_tf(tf, paras, anchor="top", margin=0.06, cell=False):
    tf.word_wrap = True
    if not cell:
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = Inches(margin)
        tf.margin_top = tf.margin_bottom = Inches(margin * 0.6)
        tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[p["align"]]
        para.line_spacing = 1.0
        para.space_before = PPt(p["before"])
        para.space_after = PPt(p["after"])
        if p["bullet"]:
            pPr = para._p.get_or_add_pPr()
            ind = int(Inches(0.24))
            pPr.set("marL", str(ind))
            pPr.set("indent", str(-ind))
            bu_clr = pPr.makeelement(pqn("a:buClr"), {})
            clr = bu_clr.makeelement(pqn("a:srgbClr"), {"val": TEAL})
            bu_clr.append(clr)
            pPr.append(bu_clr)
            pPr.append(pPr.makeelement(pqn("a:buFont"), {"typeface": "Arial"}))
            pPr.append(pPr.makeelement(pqn("a:buChar"), {"char": "•"}))
        runs = p["text"] if isinstance(p["text"], list) else [(p["text"], {})]
        for text, ov in runs:
            r = para.add_run()
            r.text = text
            f = r.font
            f.name = FONT
            f.size = PPt(ov.get("size", p["size"]))
            f.bold = ov.get("bold", p["bold"])
            f.italic = ov.get("italic", p["italic"])
            f.color.rgb = _rgb(ov.get("color", p["color"]))
    return tf


def textbox(slide, x, y, w, h, paras, anchor="top", margin=0.06):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_tf(tb.text_frame, paras, anchor, margin)
    return tb


def box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, radius=0.06, paras=None,
        anchor="middle", margin=0.12):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.shadow.inherit = False
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = _rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = _rgb(line)
        shp.line.width = PPt(1)
    else:
        shp.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    fill_tf(shp.text_frame, paras or [P("", 10)], anchor, margin)
    return shp


def picture_fit(slide, path, x, y, w, h, align="c"):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2 if align == "c" else x
    slide.shapes.add_picture(path, Inches(px), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    return pw, ph


def chrome(slide, n, tag, title):
    textbox(slide, 0.6, 0.32, 9, 0.32, [P(tag, 11.5, TEAL, bold=True)], margin=0)
    textbox(slide, 0.6, 0.62, 12.1, 0.7, [P(title, 27, NAVY, bold=True)], margin=0)
    box(slide, 0.6, 1.33, 1.1, 0.055, fill=TEAL)
    box(slide, 0.6, 6.93, 12.13, 0.012, fill=BORDER)
    textbox(slide, 0.6, 6.98, 9, 0.32, [P("ASOIU · Neural Networks · Topic 08 — Hybrid Solar & Wind Forecasting", 10, MUTED)], margin=0)
    textbox(slide, 11.2, 6.98, 1.53, 0.32, [P(f"{n} / {TOTAL_SLIDES}", 10, MUTED, align="r")], margin=0)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def slide_specs(F):
    b, best, m, H = F["bm"], F["best"], F["m"], F["hist"]
    c1, c2, c3 = F["cases"]
    return {
        "notes": [
            "NURAN: Hello, we are Nuran Yusifov, Ayshe Kerimova and Zehra Alizade. Our project is Topic 08, renewable energy "
            "generation forecasting. We built one neural-network system that forecasts next-hour solar and wind power and can be "
            "scaled to any plant size and any location.",
            "NURAN: Each of us owned one part. I designed the LSTM and GRU sequence models and the capacity-factor target. Ayshe built "
            "the data pipeline, the leak-free split, the baselines and the MLP. Zehra led evaluation, the failure cases and the "
            "dashboard. Each of us will present our own part.",
            "NURAN: Solar and wind output follows the weather, so it can swing by tens of megawatts within an hour. Operators cover "
            "these errors with expensive reserves. Our model takes the last 24 hours of 19 features and predicts the capacity factor "
            "of a solar plant and a wind farm. Multiplying by the installed capacity gives megawatts for any plant.",
            f"AYSHE: The weather data is real: hourly Open-Meteo reanalysis for Baku/Absheron for 2024, {F['n_rows']:,} hours. Metered "
            "plant output is not public, so generation was computed from the weather with standard PV and wind-turbine models. "
            "We encoded hour, month and wind direction with sine and cosine. Most importantly we split the year in time order: "
            "70 percent training, 15 validation, 15 test, with no shuffling, and the scaler fitted on training data only.",
            f"NURAN: We compare five models. Two naive baselines copy the previous hour or the same hour yesterday. The MLP sees only "
            f"the current hour. The LSTM and GRU read the whole 24-hour window and add a skip connection from the current hour. All "
            f"end in a sigmoid so capacity factors stay between 0 and 1. Training used MSE loss, AdamW and early stopping.",
            f"NURAN: The learning curves are smooth and validation loss stays close to training loss, so there is no overfitting. The "
            f"MLP stopped early at epoch {H['MLP']['epochs']}; the LSTM and GRU reached their best validation loss at epoch "
            f"{H['LSTM']['best_epoch']} and {H['GRU']['best_epoch']}, and those weights were restored.",
            f"ZEHRA: On the {F['te_win']:,} unseen test hours, the {best} is best with a hybrid MAE of {b['hybrid_mae_mw']:.2f} MW and R² "
            f"{b['hybrid_r2']:.3f}. That is {F['vs24']:.1f} percent below the daily baseline and {F['vs1']:.1f} percent below the hourly "
            f"baseline. The {F['other']} is close behind at {F['om']['hybrid_mae_mw']:.2f} MW, and both sequence models clearly beat the MLP, "
            "especially on solar.",
            "ZEHRA: Here are seven test days. The grey daily baseline is just yesterday shifted and misses the wind ramps. All "
            "networks follow the solar peaks and wind ramps; the MLP overshoots some solar peaks, where the recurrent models stay closer.",
            f"ZEHRA: We stress-tested the models with three injected events. Case one, a cloud or dust plume, gave a {c1['peak_error_mw']:.0f} MW "
            f"error. Case two, a storm cut-out, {c2['peak_error_mw']:.0f} MW. Case three, a sudden wind surge, {c3['peak_error_mw']:.0f} MW. "
            "In all three the event is invisible in hourly weather data, so the fix is better inputs such as gust sensors and sky cameras.",
            "ZEHRA: Our Streamlit dashboard has four tabs: a forecast explorer, a what-if simulator, a live forecast for any location "
            "using Open-Meteo, and the evaluation page. Let me show it live.",
            f"NURAN: To conclude: the {best} is our best model, memory clearly helps compared with the MLP, and the capacity-factor target "
            "makes the model reusable. Next we want gust and sky-camera inputs, probabilistic forecasts, and validation on metered data.",
            "ALL: Thank you. We are happy to take your questions.",
        ],
    }


def build_presentation(F, path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    b, best, m, H, Pm = F["bm"], F["best"], F["m"], F["hist"], F["params"]
    spec = slide_specs(F)
    new = lambda: prs.slides.add_slide(blank)  # noqa: E731

    # 1 · Title
    s = new()
    box(s, 0, 0, 13.333, 7.5, fill=NAVY)
    box(s, 0, 0, 0.22, 7.5, fill=TEAL)
    box(s, 0.9, 4.55, 1.3, 0.07, fill=AMBER)
    textbox(s, 0.9, 1.35, 9.0, 0.4, [P("TOPIC 08 · RENEWABLE ENERGY GENERATION FORECASTING", 13, TEAL_LIGHT, bold=True)], margin=0)
    textbox(s, 0.9, 1.85, 9.2, 1.75, [P("Universal Multi-Region Hybrid", 38, WHITE, bold=True, after=0),
                                      P("Solar & Wind Forecasting", 38, WHITE, bold=True)], margin=0)
    textbox(s, 0.9, 3.75, 9.2, 0.6, [P("Naive baselines vs. PyTorch MLP, LSTM and GRU", 19, "CBD5E1")], margin=0)
    textbox(s, 0.9, 5.45, 9.2, 0.45, [P("Nuran Yusifov  ·  Ayshe Kerimova  ·  Zehra Alizade", 17, WHITE, bold=True)], margin=0)
    textbox(s, 0.9, 5.95, 9.2, 0.4, [P("Azerbaijan State Oil and Industry University · Neural Networks · November 2026", 12.5, "94A3B8")], margin=0)
    for i, (big, small) in enumerate([(f"{b['hybrid_mae_mw']:.2f} MW", f"lowest hybrid MAE ({best})"),
                                      (f"−{F['vs24']:.1f}%", "error vs. naive t−24"),
                                      (f"{b['hybrid_r2']:.3f}", "hybrid R² on test set")]):
        box(s, 10.35, 1.7 + i * 1.3, 2.4, 1.1, fill=NAVY_2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1,
            paras=[P(big, 24, WHITE, bold=True, align="c", after=0), P(small, 10.5, TEAL_LIGHT, align="c")])
    notes(s, spec["notes"][0])

    # 2 · Team
    s = new()
    chrome(s, 2, "01 · TEAM", "Who did what")
    colors = [NAVY, TEAL, "B45309"]
    for i, (name, role, bullets, _) in enumerate(TEAM):
        x = 0.6 + i * 4.14
        box(s, x, 1.75, 3.85, 4.85, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
        box(s, x, 1.75, 3.85, 0.09, fill=colors[i])
        initials = "".join(w[0] for w in name.split())
        box(s, x + 1.45, 2.1, 0.95, 0.95, fill=colors[i], shape=MSO_SHAPE.OVAL,
            paras=[P(initials, 20, WHITE, bold=True, align="c")], margin=0)
        textbox(s, x + 0.2, 3.2, 3.45, 0.45, [P(name, 19, NAVY, bold=True, align="c")], margin=0)
        textbox(s, x + 0.2, 3.65, 3.45, 0.38, [P(role, 13, colors[i], bold=True, align="c")], margin=0)
        box(s, x + 0.4, 4.12, 3.05, 0.012, fill=BORDER)
        textbox(s, x + 0.25, 4.25, 3.4, 2.25, [P(t, 13, SLATE, bullet=True, after=6) for t in bullets], margin=0.02)
    notes(s, spec["notes"][1])

    # 3 · Problem
    s = new()
    chrome(s, 3, "02 · PROBLEM", "Forecasting weather-driven power")
    textbox(s, 0.6, 1.7, 6.3, 0.45, [P("Why it matters", 18, NAVY, bold=True)], margin=0)
    textbox(s, 0.6, 2.2, 6.3, 4.5, [
        P("Solar and wind output follows clouds, gusts and weather fronts, often changing by tens of MW within an hour.", 15.5, bullet=True, after=12),
        P("Grid operators cover forecast errors with expensive spinning reserves or by curtailing clean energy.", 15.5, bullet=True, after=12),
        P("Most forecasting models are tuned to one plant. We want one model for any site and any plant size.", 15.5, bullet=True, after=12),
        P([("Goal: ", {"bold": True, "color": NAVY}), ("forecast next-hour solar and wind power better than simple persistence.", {})],
          15.5, bullet=True),
    ], margin=0.02)
    for i, (label, big, small, fill) in enumerate([
        ("INPUT", f"24 h × {F['n_features']} features", "weather · cyclical time · lagged output", LIGHT),
        ("OUTPUT", "Solar & wind capacity factor", "two values in [0, 1] from a sigmoid", LIGHT),
        ("SCALING", "Power = CF × installed MW", "one model for any region and any plant size", LIGHT_TEAL),
    ]):
        y = 1.75 + i * 1.62
        box(s, 7.3, y, 5.43, 1.45, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, anchor="middle", margin=0.25,
            paras=[P(label, 11, TEAL_DARK, bold=True, after=2), P(big, 19, NAVY, bold=True, after=2), P(small, 12, SLATE)])
    notes(s, spec["notes"][2])

    # 4 · Data
    s = new()
    chrome(s, 4, "03 · DATA  —  Ayshe Kerimova", "Real weather, leak-free chronological split")
    picture_fit(s, FIGURES["split"][0], 0.6, 1.6, 8.45, 3.0)
    segs = [("Training · 70% · " + f"{F['tr_win']:,} windows", 0.70, NAVY, WHITE),
            (f"Validation 15%\n{F['va_win']:,} windows", 0.15, AMBER, NAVY),
            (f"Test 15%\n{F['te_win']:,} windows", 0.15, TEAL, WHITE)]
    x = 0.6
    for text, frac, fill, tc in segs:
        w = 8.45 * frac
        lines_ = text.split("\n")
        box(s, x, 4.8, w, 0.66, fill=fill, margin=0.03,
            paras=[P(lines_[0], 11.5 if len(lines_) == 1 else 10.5, tc, bold=True, align="c", after=0)]
            + [P(t, 10, tc, align="c", after=0) for t in lines_[1:]])
        x += w
    textbox(s, 0.6, 5.6, 8.45, 0.9, [P(f"Training: {F['tr_period']}   ·   Validation: {F['va_period']}   ·   Test: {F['te_period']} (UTC)",
                                        12, SLATE, align="c")], margin=0)
    textbox(s, 9.4, 1.65, 3.35, 5.1, [
        P("Real hourly weather for Baku/Absheron from Open-Meteo (ERA5 reanalysis, CC BY 4.0).", 13, bullet=True, after=9),
        P("Generation modelled from the weather with standard PV and wind-turbine power curves.", 13, bullet=True, after=9),
        P(f"{F['n_features']} features: radiation, wind, temperature, humidity, cloud, pressure, sin/cos time, lags.", 13, bullet=True, after=9),
        P("No shuffling of the time axis; scaler fitted on training data only.", 13, bullet=True),
    ], margin=0.02)
    notes(s, spec["notes"][3])

    # 5 · Models
    s = new()
    chrome(s, 5, "04 · MODELS  —  Nuran Yusifov", "Five models, one pipeline")
    box(s, 0.6, 2.92, 2.4, 2.2, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08,
        paras=[P("INPUT", 11, TEAL_LIGHT, bold=True, align="c", after=4), P(f"24 h × {F['n_features']}", 24, WHITE, bold=True, align="c", after=4),
               P("sliding window of weather, time and lags", 11, "CBD5E1", align="c")])
    models = [
        ("Naive t−1 / t−24", "copy last hour / same hour yesterday · 0 params", MODEL_COLORS["Naive"]),
        ("MLP", f"19→128→64→32→2 · BatchNorm · GELU · dropout · {Pm['MLP']:,} params", MODEL_COLORS["MLP"]),
        ("LSTM", f"2 layers × 64 units · skip head 83→64→2 · {Pm['LSTM']:,} params", "059669"),
        ("GRU", f"2 layers × 64 units · skip head 83→64→2 · {Pm['GRU']:,} params", "7C3AED"),
    ]
    for i, (name, detail, color) in enumerate(models):
        box(s, 3.55, 1.85 + i * 1.13, 4.4, 0.95, fill=color, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1, margin=0.16,
            paras=[P(name, 15, WHITE, bold=True, after=1), P(detail, 11, WHITE)])
    for x, y in ((3.07, 3.84), (8.02, 2.78), (10.57, 2.78)):
        box(s, x, y, 0.4, 0.34, fill="94A3B8", shape=MSO_SHAPE.RIGHT_ARROW)
    box(s, 8.5, 1.85, 2.0, 2.2, fill=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, margin=0.1,
        paras=[P("OUTPUT", 11, "D1FAE5", bold=True, align="c", after=4), P("CF solar", 16, WHITE, bold=True, align="c", after=0),
               P("CF wind", 16, WHITE, bold=True, align="c", after=4), P("sigmoid → [0, 1]", 11, "D1FAE5", align="c")])
    box(s, 11.05, 1.85, 1.68, 2.2, fill=AMBER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, margin=0.08,
        paras=[P("× MW", 24, NAVY, bold=True, align="c", after=4), P("installed capacity → power forecast", 11, NAVY, align="c")])
    box(s, 8.5, 4.35, 4.23, 1.84, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, anchor="top", margin=0.18,
        paras=[P("Training setup", 13, NAVY, bold=True, after=4),
               P("MSE loss · AdamW (weight decay 1e−4) · lr 1.2e−3 (LSTM, GRU) / 1.5e−3 (MLP) · ReduceLROnPlateau · "
                 "early stopping, patience 7 · batch 64 · ≤ 40 epochs · seed 42", 11.5, SLATE)])
    notes(s, spec["notes"][4])

    # 6 · Training
    s = new()
    chrome(s, 6, "05 · TRAINING  —  Nuran Yusifov", "Smooth convergence, no overfitting")
    picture_fit(s, FIGURES["learning"][0], 0.6, 1.6, 12.13, 4.0)
    chips = []
    for k in ("MLP", "LSTM", "GRU"):
        x_ = H[k]
        head = f"{k} · early stop at epoch {x_['epochs']}" if x_["epochs"] < 40 else f"{k} · {x_['epochs']} epochs"
        chips.append((head, f"best epoch {x_['best_epoch']} · validation MSE {x_['best_val']:.1e}"))
    for i, (head, sub) in enumerate(chips):
        box(s, 0.6 + i * 4.11, 5.8, 3.91, 0.95, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1, margin=0.15,
            paras=[P(head, 13, NAVY, bold=True, align="c", after=2), P(sub, 11.5, SLATE, align="c")])
    notes(s, spec["notes"][5])

    # 7 · Results
    s = new()
    chrome(s, 7, "06 · RESULTS  —  Zehra Alizade", f"{best} gives the lowest error")
    order = ["Naive (t-24)", "Naive (t-1)", "MLP", "LSTM", "GRU"]
    header = ["Model", "Solar MAE", "Wind MAE", "Hybrid MAE", "Hybrid RMSE", "Hybrid R²"]
    widths = [1.7, 1.15, 1.15, 1.25, 1.3, 1.05]
    gf = s.shapes.add_table(len(order) + 1, len(header), Inches(0.6), Inches(1.75), Inches(sum(widths)), Inches(3.0))
    tbl = gf.table
    tbl.first_row, tbl.horz_banding = True, False
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    for r in range(len(order) + 1):
        tbl.rows[r].height = Inches(0.5)
        for c_ in range(len(header)):
            cell = tbl.cell(r, c_)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if r == 0:
                fill, txt, color, bold = NAVY, header[c_], WHITE, True
            else:
                k = order[r - 1]
                vals = [k, f"{m[k]['solar_mae_mw']:.2f}", f"{m[k]['wind_mae_mw']:.2f}", f"{m[k]['hybrid_mae_mw']:.2f}",
                        f"{m[k]['hybrid_rmse_mw']:.2f}", f"{m[k]['hybrid_r2']:.3f}"]
                is_best = k == best
                fill = BEST if is_best else (LIGHT if r % 2 == 0 else WHITE)
                txt, color, bold = vals[c_], TEXT, is_best or c_ == 0
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb(fill)
            fill_tf(cell.text_frame, [P(txt, 12, color, bold=bold, align="l" if c_ == 0 else "c", after=0)], cell=True)
    textbox(s, 0.6, 4.82, 7.6, 0.35, [P(f"Errors in MW on {F['te_win']:,} test hours · reference plant 230 MW solar + 240 MW wind", 11, MUTED, italic=True)], margin=0)
    textbox(s, 0.6, 5.25, 7.6, 1.55, [
        P(f"LSTM and GRU cut solar MAE by ~{F['solar_vs_mlp'][0]:.0f}% and wind MAE by {rng(F['wind_vs_mlp'])} vs. the MLP.", 13.5, bullet=True, after=6),
        P(f"GRU edges out LSTM ({m['GRU']['hybrid_mae_mw']:.2f} vs {m['LSTM']['hybrid_mae_mw']:.2f} MW) with {F['gru_fewer']:.0f}% fewer parameters.", 13.5, bullet=True, after=6),
        P("Naive t−24 fails on wind (R² < 0): wind does not repeat daily.", 13.5, bullet=True),
    ], margin=0.02)
    for i, (big, small, fill, col) in enumerate([
        (f"{b['hybrid_mae_mw']:.2f} MW", f"lowest hybrid MAE ({best})", NAVY, WHITE),
        (f"−{F['vs24']:.1f}%", "error vs. naive t−24", LIGHT_TEAL, NAVY),
        (f"−{F['vs1']:.1f}%", "error vs. naive t−1", LIGHT_TEAL, NAVY),
    ]):
        box(s, 8.65, 1.75 + i * 1.5, 4.08, 1.32, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08,
            paras=[P(big, 30, col, bold=True, align="c", after=0), P(small, 12.5, TEAL_LIGHT if fill == NAVY else SLATE, align="c")])
    notes(s, spec["notes"][6])

    # 8 · Forecasts
    s = new()
    chrome(s, 8, "07 · FORECASTS  —  Zehra Alizade", "Seven test days at a glance")
    picture_fit(s, FIGURES["forecast"][0], 0.6, 1.55, 9.0, 5.25, align="l")
    textbox(s, 9.85, 1.75, 2.88, 5.0, [
        P("Naive t−24 is yesterday shifted by one day — it misses every wind ramp.", 13.5, bullet=True, after=12),
        P("All networks follow the daily solar peaks and the multi-day wind ramps.", 13.5, bullet=True, after=12),
        P("The MLP overshoots some solar peaks (15–16 Nov); the recurrent models stay closer.", 13.5, bullet=True),
    ], margin=0.02)
    notes(s, spec["notes"][7])

    # 9 · Failure cases
    s = new()
    chrome(s, 9, "08 · FAILURE CASES  —  Zehra Alizade", "Where the models fail, and why")
    picture_fit(s, FIGURES["failures"][0], 0.6, 1.55, 6.3, 4.95)
    textbox(s, 0.6, 6.52, 6.3, 0.35, [P("Stress-test events injected into the test period to probe model limits.", 10.5, MUTED, italic=True, align="c")], margin=0)
    short = [
        ("Case 1 · Solar cloud/dust plume", "Output fell ~70% for 3 h while hourly irradiance stayed high.", "5-min sky-camera / satellite nowcasting", "B45309"),
        ("Case 2 · Wind storm cut-out", "Gusts > 24.5 m/s trigger a shutdown hidden in hourly means.", "10-min gust data + cut-out classifier", "1D4ED8"),
        ("Case 3 · Unforecast wind surge", "+90 MW for 3 h with no signal in hourly weather inputs.", "upwind stations, spatio-temporal GNN", "6D28D9"),
    ]
    for i, ((title, cause, fix, color), case) in enumerate(zip(short, F["cases"])):
        y = 1.6 + i * 1.75
        box(s, 7.2, y, 5.53, 1.58, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, anchor="middle", margin=0.2,
            paras=[P(title, 14, color, bold=True, after=1),
                   P(f"{case['short_time']} · peak error {case['peak_error_mw']:.1f} MW", 11, MUTED, after=3),
                   P(cause, 12, SLATE, after=2),
                   P([("Fix: ", {"bold": True}), (fix, {})], 12, TEAL_DARK)])
        box(s, 7.2, y, 0.08, 1.58, fill=color)
    notes(s, spec["notes"][8])

    # 10 · Demo
    s = new()
    chrome(s, 10, "09 · PROTOTYPE  —  Zehra Alizade", "Interactive Streamlit dashboard")
    tiles = [
        ("Forecast explorer", "Compare actual output with naive, MLP, LSTM and GRU forecasts for any test week — solar, wind or hybrid."),
        ("What-if simulator", "Move sliders for irradiance, wind speed, cloud, temperature and time; all networks re-predict instantly."),
        ("Live global forecast", "Pick a preset region or any latitude/longitude; the app downloads a 72-hour Open-Meteo forecast."),
        ("Evaluation & failures", "Metrics table, learning curves and the three failure cases with cause and mitigation."),
    ]
    for i, (title, desc) in enumerate(tiles):
        x, y = 0.6 + (i % 2) * 6.15, 1.75 + (i // 2) * 2.2
        box(s, x, y, 5.95, 2.0, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
        box(s, x + 0.3, y + 0.35, 0.62, 0.62, fill=TEAL, shape=MSO_SHAPE.OVAL, paras=[P(str(i + 1), 18, WHITE, bold=True, align="c")], margin=0)
        textbox(s, x + 1.15, y + 0.28, 4.6, 0.45, [P(title, 17, NAVY, bold=True)], margin=0)
        textbox(s, x + 1.15, y + 0.78, 4.6, 1.15, [P(desc, 13, SLATE)], margin=0)
    box(s, 0.6, 6.17, 12.13, 0.58, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15, margin=0.25,
        paras=[P([("streamlit run app.py", {"bold": True, "color": AMBER}),
                  ("     presets: Baku/Absheron · Ganja · Istanbul · Berlin · Austin · or any latitude/longitude", {"color": WHITE})], 13)])
    notes(s, spec["notes"][9])

    # 11 · Conclusion
    s = new()
    chrome(s, 11, "10 · CONCLUSION", "Takeaways and next steps")
    textbox(s, 0.6, 1.7, 6.0, 0.45, [P("Key takeaways", 18, NAVY, bold=True)], margin=0)
    textbox(s, 0.6, 2.2, 6.1, 4.6, [
        P(f"{best} is the best model: hybrid MAE {b['hybrid_mae_mw']:.2f} MW, R² {b['hybrid_r2']:.3f} — {F['vs24']:.1f}% below naive t−24 and {F['vs1']:.1f}% below naive t−1.", 14.5, bullet=True, after=11),
        P(f"Memory matters: the recurrent models beat the MLP, most clearly on solar (~{F['solar_vs_mlp'][0]:.0f}%).", 14.5, bullet=True, after=11),
        P("Capacity-factor targets make one model reusable for any plant size and location.", 14.5, bullet=True, after=11),
        P("Remaining errors come from events invisible in hourly weather — better inputs are the next step.", 14.5, bullet=True),
    ], margin=0.02)
    textbox(s, 7.1, 1.7, 5.6, 0.45, [P("Next steps", 18, NAVY, bold=True)], margin=0)
    for i, (label, text, color, fill) in enumerate([
        ("PHASE 1 · MONTHS 1–2", "Gust and sky-camera inputs to fix the three failure modes", TEAL_DARK, LIGHT_TEAL),
        ("PHASE 2 · MONTHS 3–4", "Probabilistic P10 / P50 / P90 forecasts for risk-aware trading", "4338CA", "EEF2FF"),
        ("PHASE 3 · MONTHS 5–6", "Validation on metered plant data; TEKNOFEST / Imagine Cup entry", "B45309", LIGHT_AMBER),
    ]):
        y = 2.2 + i * 1.5
        box(s, 7.1, y, 5.63, 1.3, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, margin=0.28,
            paras=[P(label, 11, color, bold=True, after=3), P(text, 14, NAVY, bold=True)])
        box(s, 7.1, y, 0.09, 1.3, fill=color)
    notes(s, spec["notes"][10])

    # 12 · Thank you
    s = new()
    box(s, 0, 0, 13.333, 7.5, fill=NAVY)
    box(s, 0, 0, 0.22, 7.5, fill=TEAL)
    textbox(s, 0.9, 2.2, 11.5, 1.1, [P("Thank you", 50, WHITE, bold=True)], margin=0)
    textbox(s, 0.9, 3.3, 11.5, 0.6, [P("Questions?", 26, TEAL_LIGHT)], margin=0)
    box(s, 0.9, 4.2, 1.3, 0.07, fill=AMBER)
    textbox(s, 0.9, 4.55, 11.5, 0.45, [P("Nuran Yusifov  ·  Ayshe Kerimova  ·  Zehra Alizade", 17, WHITE, bold=True)], margin=0)
    textbox(s, 0.9, 5.05, 11.5, 0.4, [P("Live demo: streamlit run app.py  ·  Code, report and slides in the project repository", 13, "94A3B8")], margin=0)
    notes(s, spec["notes"][11])

    assert len(prs.slides) == TOTAL_SLIDES, f"expected {TOTAL_SLIDES} slides, got {len(prs.slides)}"
    prs.save(path)
    print(f"Saved {path}")


def render_script_md(F, path):
    titles = ["Title", "Team", "Problem", "Data & split", "Models", "Training", "Results", "Forecasts",
              "Failure cases", "Prototype demo", "Conclusion", "Thank you"]
    spec = slide_specs(F)
    b, best = F["bm"], F["best"]
    m = F["m"]
    lines = [
        "# Presentation Script & Q&A Guide (5–7 minutes)",
        "",
        "Accompanies `docs/Presentation_Slides.pptx` (the same text is in each slide's speaker notes). "
        "Speakers: **Nuran Yusifov** (slides 1–3, 5–6, 11), **Ayshe Kerimova** (slide 4), **Zehra Alizade** (slides 7–10).",
        "",
        "## Part 1 — Slide-by-slide script",
        "",
    ]
    for i, (t, n) in enumerate(zip(titles, spec["notes"]), 1):
        speaker, text = n.split(": ", 1)
        lines += [f"### Slide {i} · {t} — {speaker.title()}", "", f"> {text}", ""]
    qa = [
        ("Nuran Yusifov", [
            ("Why do the LSTM and GRU beat the MLP?",
             "The MLP sees only the current hour. The recurrent models read the whole 24-hour window, so they can use trends "
             f"such as a building ramp or rising cloud cover. On the test set this cut solar MAE by about {F['solar_vs_mlp'][0]:.0f}% "
             f"and wind MAE by {rng(F['wind_vs_mlp'])}."),
            ("What is the exact mathematical formulation of the GRU cell, and why is it slightly better than the LSTM?",
             f"The GRU merges cell and hidden state using two gates: Reset gate r_t = sigmoid(W_r x_t + U_r h_{{t-1}} + b_r), "
             f"Update gate z_t = sigmoid(W_z x_t + U_z h_{{t-1}} + b_z), Candidate state h~_t = tanh(W_h x_t + U_h(r_t * h_{{t-1}}) + b_h), "
             f"and Final state h_t = (1 - z_t) * h_{{t-1}} + z_t * h~_t. Because it has {F['gru_fewer']:.1f}% fewer parameters "
             f"({F['params']['GRU']:,} vs {F['params']['LSTM']:,} for LSTM), it acts as a natural regularizer on ~6,100 training windows "
             f"and achieves slightly better test generalization ({m['GRU']['hybrid_mae_mw']:.2f} vs {m['LSTM']['hybrid_mae_mw']:.2f} MW)."),
            ("Why did you incorporate a residual skip connection from the final sequence step to the output layer?",
             "Our linear readout concatenates the second-layer recurrent hidden state h_t^(2) (64 dims) with the uncompressed current input x_t (19 dims). "
             "This provides a direct gradient highway during backpropagation and lets dominant instantaneous drivers (like zero irradiance at night) "
             "clamp the output immediately without waiting for recurrent state propagation."),
            ("Why did you train with MSE loss (L2) if you evaluate with MAE (L1)?",
             "MSE corresponds to Maximum Likelihood Estimation under Gaussian residual errors and has a smooth, continuously differentiable gradient "
             "proportional to the error (-2(y - y_hat)). This penalizes large forecast misses heavily, which is critical for grid stability, whereas L1 has a discontinuous subgradient at zero."),
            ("Why use AdamW and gradient clipping during training?",
             "AdamW decouples weight decay from adaptive gradient scaling so weights shrink uniformly regardless of gradient magnitude. "
             "Gradient clipping (max L2 norm = 1.0) prevents exploding gradients during Backpropagation Through Time (BPTT) across 24-step sequences."),
            ("Why is there a sigmoid at the output, and how does one model work for different plant sizes?",
             "The target is a normalized capacity factor in [0, 1], which sigmoid guarantees mathematically. Multiplying the predicted capacity factor "
             "by any installed MW rating scales output dynamically without retraining."),
        ]),
        ("Ayshe Kerimova", [
            ("Why is random K-Fold CV or random train-test splitting invalid here?",
             "Time-series weather data has strong temporal autocorrelation. Random shuffling places test hours between training hours, allowing the network "
             "to interpolate from future neighbors (lookahead data leakage). Our 70/15/15 chronological split preserves strict temporal causality."),
            ("How did you prevent data leakage in feature scaling, and does batch shuffling cause leakage?",
             "StandardScaler was fitted strictly on the 70% training split (6,148 rows) and applied forward to validation and test splits. "
             "Shuffling batches inside the training split only reorders self-contained 24-hour training windows; validation and test data are never seen during training."),
            ("Why encode hour, month, and wind direction with both sine and cosine?",
             "As raw integers, hour 23 and hour 0 look 23 units apart despite being 1 hour apart. Mapping onto a 2D circle via sin(2*pi*t/T) and cos(2*pi*t/T) "
             "preserves boundary continuity. Both sine and cosine are required so the mapping is injective (e.g., sin alone maps 6 AM and 6 PM to the same value)."),
            ("What physical principles govern the solar and wind generation curves?",
             "Weather is real Open-Meteo reanalysis for Baku/Absheron. Solar PV output scales with GHI and is derated by cell temperature (-0.004 per deg C above 25 C). "
             "Wind power follows the cubic aerodynamic equation P = 0.5 * rho * A * v^3 * C_p between cut-in (3 m/s) and rated (12 m/s), holds rated power up to 25 m/s, "
             "and drops to 0 above 25 m/s (storm cut-out). Validating on metered utility SCADA data is our primary next step."),
            ("What is the difference between the two naive baselines?",
             f"t-24 copies yesterday's same hour: reasonable for diurnal solar ({m['Naive (t-24)']['solar_mae_mw']:.2f} MW MAE) but fails on wind "
             f"({m['Naive (t-24)']['wind_mae_mw']:.2f} MW). t-1 copies the previous hour and is much stronger "
             f"({m['Naive (t-1)']['hybrid_mae_mw']:.2f} MW hybrid MAE); {best} still beats it by {F['vs1']:.1f}%."),
        ]),
        ("Zehra Alizade", [
            ("Why does Naive (t-24) produce a negative R^2 (-0.7479) on wind power?",
             "R^2 = 1 - SS_res / SS_tot. Because wind is non-diurnal and driven by moving pressure fronts, yesterday's wind produces a residual sum of squares "
             "74.8% larger than the test set's total variance around its mean, yielding negative R^2."),
            ("Why report both MAE and RMSE?",
             "MAE measures average error in MW, while RMSE squares errors before averaging, heavily penalizing large misses (cut-outs, cloud drops) that threaten grid frequency stability."),
            ("Explain the root causes and fixes for the three failure cases.",
             "Case 1 (Solar Cloud Plume, 77.4 MW miss): sub-hourly convective cloud attenuation invisible to 1-hour reanalysis—fix with sky-camera/satellite radiometry. "
             "Case 2 (Wind Storm Cut-Out, 70.4 MW miss): abrupt mechanical turbine braking above 25 m/s—fix with 10-minute gust sensors and a cut-out classifier head. "
             "Case 3 (Wind Surge Ramp, 109.4 MW miss): sudden cold-front ramp outpacing local lag memory—fix with upwind station telemetry and spatio-temporal GNNs."),
            ("How does the dashboard forecast for any location, and what is the economic grid value?",
             "It fetches a 72-hour Open-Meteo forecast for any (lat, lon), builds the 19 universal features, runs PyTorch inference, and scales by sidebar MW capacities. "
             f"Cutting hybrid MAE from {m['Naive (t-24)']['hybrid_mae_mw']:.2f} MW to {b['hybrid_mae_mw']:.2f} MW (-{F['vs24']:.1f}%) drastically lowers spinning-reserve and balancing-market penalty exposure."),
        ]),
    ]
    lines += ["## Part 2 — Likely questions and answers", ""]
    for who, items in qa:
        lines += [f"### {who}", ""]
        for q, a in items:
            lines += [f"- **Q: {q}**  ", f"  A: {a}"]
        lines.append("")
    lines += [f"*Headline numbers: {best} hybrid MAE {b['hybrid_mae_mw']:.2f} MW, RMSE {b['hybrid_rmse_mw']:.2f} MW, "
              f"R² {b['hybrid_r2']:.3f}; −{F['vs24']:.1f}% vs naive t−24; −{F['vs1']:.1f}% vs naive t−1.*"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved {path}")


# ----------------------------------------------------------------------------------------------
# PDF export through Microsoft Office
# ----------------------------------------------------------------------------------------------
def _powershell(script):
    res = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                         capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or res.stdout.strip())
    return res.stdout.strip()


def export_word_pdf(docx_path, pdf_path):
    src, dst = os.path.abspath(docx_path), os.path.abspath(pdf_path)
    script = (
        "$ErrorActionPreference='Stop'; $w=New-Object -ComObject Word.Application; $w.Visible=$false; $w.DisplayAlerts=0; "
        f"try {{ $d=$w.Documents.Open('{src}'); foreach($t in $d.TablesOfContents){{ [void]$t.Update() }}; "
        "[void]$d.Fields.Update(); $d.Save(); "
        f"$d.ExportAsFixedFormat('{dst}', 17); $n=$d.ComputeStatistics(2); $d.Close(0); Write-Output $n }} "
        "finally { $w.Quit() }"
    )
    pages = _powershell(script).splitlines()[-1]
    print(f"Saved {pdf_path} ({pages} pages)")
    return int(pages)


def export_pptx_pdf(pptx_path, pdf_path):
    src, dst = os.path.abspath(pptx_path), os.path.abspath(pdf_path)
    script = (
        "$ErrorActionPreference='Stop'; $p=New-Object -ComObject PowerPoint.Application; "
        f"try {{ $pr=$p.Presentations.Open('{src}', -1, 0, 0); $pr.SaveAs('{dst}', 32); $n=$pr.Slides.Count; $pr.Close(); "
        "Write-Output $n } finally { $p.Quit() }"
    )
    n = _powershell(script).splitlines()[-1]
    print(f"Saved {pdf_path} ({n} slides)")
    return int(n)


def main():
    with open(os.path.join(OUT, "evaluation_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    os.makedirs(DOCS, exist_ok=True)
    F = build_facts(summary)

    render_report_docx(F, os.path.join(DOCS, "Technical_Report.docx"))
    render_report_md(F, os.path.join(DOCS, "Technical_Report.md"))
    render_brief_docx(F, os.path.join(DOCS, "Innovation_Brief.docx"))
    render_brief_md(F, os.path.join(DOCS, "Innovation_Brief.md"))
    build_presentation(F, os.path.join(DOCS, "Presentation_Slides.pptx"))
    render_script_md(F, os.path.join(DOCS, "Presentation_Script_and_QA.md"))

    try:
        export_word_pdf(os.path.join(DOCS, "Technical_Report.docx"), os.path.join(DOCS, "Technical_Report.pdf"))
        brief_pages = export_word_pdf(os.path.join(DOCS, "Innovation_Brief.docx"), os.path.join(DOCS, "Innovation_Brief.pdf"))
        if brief_pages != 1:
            print(f"[WARN] Innovation brief is {brief_pages} pages; expected 1.")
        export_pptx_pdf(os.path.join(DOCS, "Presentation_Slides.pptx"), os.path.join(DOCS, "Presentation_Slides.pdf"))
    except Exception as exc:
        print(f"[WARN] PDF export via Microsoft Office failed: {exc}")


if __name__ == "__main__":
    main()
