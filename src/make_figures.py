"""
Report- and presentation-quality figures for Topic 08 (Hybrid Solar & Wind Forecasting).

Reads the saved artefacts (no retraining needed):
  - outputs/evaluation_summary.json   (metrics, loss histories, failure cases)
  - outputs/test_predictions.csv      (test-set predictions of every model)
  - data/renewable_hybrid_dataset.csv (full hourly dataset, for the split figure)

Writes to outputs/:
  learning_curves.png, forecast_comparison.png, metrics_comparison.png,
  failure_cases.png, data_split.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT_DIR = "outputs"
SOLAR_MW = 230.0
WIND_MW = 240.0

NAVY = "#0F2A44"
TEAL = "#0E9F8A"
SOLAR_C = "#F2A900"
WIND_C = "#2B8FD6"
RED = "#DC2626"

MODEL_STYLE = {
    "Actual": dict(color="#111827", lw=2.4, ls="-"),
    "Naive (t-24)": dict(color="#9CA3AF", lw=1.4, ls=":"),
    "MLP": dict(color="#3B82F6", lw=1.6, ls="--"),
    "LSTM": dict(color="#10B981", lw=1.9, ls="-"),
    "GRU": dict(color="#8B5CF6", lw=1.7, ls="-."),
}
PRED_PREFIX = {"Naive (t-24)": "naive_t24", "Naive (t-1)": "naive_t1", "MLP": "mlp", "LSTM": "lstm", "GRU": "gru"}

SHORT_TITLES = {
    "failure_case_1": "Case 1 · Solar — sudden midday cloud/dust plume",
    "failure_case_2": "Case 2 · Wind — turbine storm cut-out shutdown",
    "failure_case_3": "Case 3 · Wind — unforecast 3-hour wind surge",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#334155",
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titlecolor": NAVY,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.8,
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def _save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path}")


def fig_learning_curves(summary):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, name in zip(axes, ["MLP", "LSTM", "GRU"]):
        hist = summary["histories"][name]
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        color = MODEL_STYLE[name]["color"]
        ax.plot(epochs, hist["train_loss"], color=color, lw=2.0)
        ax.plot(epochs, hist["val_loss"], color=color, lw=2.0, ls="--", alpha=0.75)
        best = int(np.argmin(hist["val_loss"]))
        ax.scatter(epochs[best], hist["val_loss"][best], color=RED, zorder=5, s=38)
        ax.annotate(
            f"best epoch {epochs[best]}\nval MSE {hist['val_loss'][best]:.1e}",
            (epochs[best], hist["val_loss"][best]),
            xytext=(-8, 34), textcoords="offset points", ha="right", fontsize=8.5, color="#991B1B",
            arrowprops=dict(arrowstyle="-", color="#991B1B", lw=0.8),
        )
        ax.set_yscale("log")
        ax.set_title(f"{name}  ·  {len(epochs)} epochs", loc="left")
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("MSE loss (log scale)")
    handles = [
        Line2D([], [], color="#475569", lw=2, label="Training loss"),
        Line2D([], [], color="#475569", lw=2, ls="--", label="Validation loss"),
        Line2D([], [], color=RED, marker="o", lw=0, label="Best validation epoch (weights restored)"),
    ]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    _save(fig, "learning_curves.png")


def fig_forecast(preds):
    window = preds.iloc[100:268]
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.8), sharex=True)
    for ax, (key, cap, label) in zip(axes, [("solar", SOLAR_MW, "Solar PV"), ("wind", WIND_MW, "Wind")]):
        ax.plot(window["timestamp"], window[f"{key}_cf"] * cap, label="Actual", **MODEL_STYLE["Actual"])
        for model in ["Naive (t-24)", "MLP", "LSTM", "GRU"]:
            ax.plot(window["timestamp"], window[f"{PRED_PREFIX[model]}_{key}_cf"] * cap, label=model, **MODEL_STYLE[model])
        ax.set_ylabel(f"{label} power (MW)")
        ax.set_title(f"{label} — 7-day test window ({cap:.0f} MW reference plant)", loc="left")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[1].set_xlabel("Date (UTC, 2024)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05))
    _save(fig, "forecast_comparison.png")


def fig_metrics(summary):
    metrics = summary["metrics"]
    order = ["Naive (t-24)", "Naive (t-1)", "MLP", "LSTM", "GRU"]
    mae = [metrics[m]["hybrid_mae_mw"] for m in order]
    rmse = [metrics[m]["hybrid_rmse_mw"] for m in order]
    best = min(["MLP", "LSTM", "GRU"], key=lambda m: metrics[m]["hybrid_mae_mw"])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(order))
    width = 0.38
    bars_mae = ax.bar(x - width / 2, mae, width, color=NAVY, label="Hybrid MAE (MW)")
    bars_rmse = ax.bar(x + width / 2, rmse, width, color=TEAL, label="Hybrid RMSE (MW)")
    ax.bar_label(bars_mae, fmt="%.2f", padding=3, fontsize=9, fontweight="bold", color=NAVY)
    ax.bar_label(bars_rmse, fmt="%.2f", padding=3, fontsize=9, fontweight="bold", color="#0B7A6A")
    ax.set_xticks(x, order)
    for tick, model in zip(ax.get_xticklabels(), order):
        if model == best:
            tick.set_fontweight("bold")
            tick.set_color("#047857")
    ax.set_ylim(0, max(rmse) * 1.15)
    ax.set_ylabel("Error on test split (MW)")
    ax.set_title(f"Hybrid forecast error by model (lower is better) — best: {best}", loc="left")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, "metrics_comparison.png")


def fig_failures(preds, summary):
    cases = summary["failure_cases"]
    fig, axes = plt.subplots(len(cases), 1, figsize=(12, 10))
    for ax, case in zip(axes, cases):
        idx = case["center_idx"]
        key = "solar" if case["target_idx"] == 0 else "wind"
        cap = case["capacity_mw"]
        lo, hi = max(0, idx - 18), min(len(preds), idx + 19)
        win = preds.iloc[lo:hi]
        ts = win["timestamp"].values
        actual = win[f"{key}_cf"].values * cap
        err = np.abs(actual - win[f"lstm_{key}_cf"].values * cap)
        local = idx - lo
        thr = 0.35 * err[local]
        start, end = local, local
        while start > 0 and err[start - 1] >= thr:
            start -= 1
        while end < len(err) - 1 and err[end + 1] >= thr:
            end += 1
        half_hour = np.timedelta64(30, "m")
        ax.axvspan(ts[start] - half_hour, ts[end] + half_hour, color="#FEE2E2", lw=0, label="Failure window")

        ax.plot(ts, actual, label="Actual", **MODEL_STYLE["Actual"])
        for model in ["MLP", "LSTM", "GRU"]:
            ax.plot(ts, win[f"{PRED_PREFIX[model]}_{key}_cf"].values * cap, label=model, **MODEL_STYLE[model])
        ax.scatter([ts[local]], [actual[local]], color=RED, zorder=6, s=42)
        under_forecast = actual[local] > win[f"lstm_{key}_cf"].values[local] * cap
        ax.annotate(
            f"peak error {case['peak_error_mw']:.1f} MW",
            (ts[local], actual[local]), xytext=(12, 8 if under_forecast else -20), textcoords="offset points",
            fontsize=9, fontweight="bold", color="#991B1B", zorder=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
        )
        ax.set_title(SHORT_TITLES.get(case["id"], case["title"]), loc="left")
        ax.set_ylabel(f"{'Solar' if key == 'solar' else 'Wind'} power (MW)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.8)
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.035))
    _save(fig, "failure_cases.png")


def fig_data_split(data_csv):
    data = pd.read_csv(data_csv, parse_dates=["timestamp"])
    n = len(data)
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    daily = data.set_index("timestamp")[["solar_cf", "wind_cf"]].resample("D").mean()

    fig, ax = plt.subplots(figsize=(13, 3.8))
    spans = [
        (data["timestamp"].iloc[0], data["timestamp"].iloc[train_end], "#E0F2FE", f"Training\n70% · {train_end:,} h"),
        (data["timestamp"].iloc[train_end], data["timestamp"].iloc[val_end], "#FEF3C7", f"Validation\n15% · {val_end - train_end:,} h"),
        (data["timestamp"].iloc[val_end], data["timestamp"].iloc[-1], "#DCFCE7", f"Test\n15% · {n - val_end:,} h"),
    ]
    for start, end, color, label in spans:
        ax.axvspan(start, end, color=color, lw=0, zorder=0)
        ax.text(start + (end - start) / 2, 0.96, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.plot(daily.index, daily["solar_cf"] * 100, color=SOLAR_C, lw=1.6, label="Solar capacity factor (daily mean)")
    ax.plot(daily.index, daily["wind_cf"] * 100, color=WIND_C, lw=1.6, label="Wind capacity factor (daily mean)")
    ax.set_ylim(0, float(np.nanmax(daily.values)) * 100 * 1.45)
    ax.set_xlim(data["timestamp"].iloc[0], data["timestamp"].iloc[-1])
    ax.set_ylabel("Capacity factor (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_title(f"Chronological split of {n:,} hourly records (2024) — no shuffling", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    _save(fig, "data_split.png")


def main():
    apply_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "evaluation_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    preds = pd.read_csv(os.path.join(OUT_DIR, "test_predictions.csv"), parse_dates=["timestamp"])
    print("Generating report figures...")
    fig_learning_curves(summary)
    fig_forecast(preds)
    fig_metrics(summary)
    fig_failures(preds, summary)
    fig_data_split("data/renewable_hybrid_dataset.csv")


if __name__ == "__main__":
    main()
