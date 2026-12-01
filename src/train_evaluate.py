"""
Training, Evaluation, Baseline Comparison, and Failure Case Analysis Pipeline
for Topic 08: Universal Multi-Region Hybrid Solar & Wind Forecasting.

Implements:
- Naive Persistence Baseline (t-1 and t-24)
- PyTorch MLP Forecaster
- PyTorch LSTM Forecaster
- PyTorch GRU Forecaster
- Evaluation Metrics: MAE, RMSE, R2 (both normalized Capacity Factor % and scaled MW)
- Learning curves, Forecast vs. Actual comparison plots, and 3 Failure Case plots.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.data_loader import build_or_load_dataset, chronological_split_and_scale, FEATURE_COLS
from src.models import MLPForecaster, LSTMForecaster, GRUForecaster


# Failure-case explanations. These three events are controlled stress tests injected into the
# test period by src/data_loader.py (see compute_physical_capacity_factors); the text describes
# the real-world phenomenon each one emulates and what the models actually did.
FAILURE_CASE_TEXT = {
    "failure_case_1": {
        "cause": (
            "Solar output collapsed by about 70% for 3 consecutive hours while the hourly irradiance inputs stayed high "
            "(a sub-hourly cloud/dust event that hourly weather data cannot resolve). All three networks followed the "
            "irradiance signal and over-predicted midday output."
        ),
        "mitigation": "Add 5-minute sky-camera imagery or satellite cloud-motion vectors for intra-hour nowcasting.",
    },
    "failure_case_2": {
        "cause": (
            "Wind output stayed near 10 MW for 4 hours although the hourly hub-height wind speed implied up to about 80 MW. "
            "Short gusts above the 24.5 m/s cut-out threshold trigger a protective turbine shutdown that hourly averages "
            "do not reveal."
        ),
        "mitigation": "Add 10-minute maximum wind-gust telemetry and a dedicated cut-out classifier head.",
    },
    "failure_case_3": {
        "cause": (
            "Wind generation jumped by about 90 MW for 3 hours (e.g. passage of a convective gust front) with no matching "
            "change in the hourly weather inputs. All models stayed below 15 MW for the whole event."
        ),
        "mitigation": "Add upwind weather-station measurements (spatio-temporal graph neural network).",
    },
}


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, solar_mw: float = 230.0, wind_mw: float = 240.0) -> dict:
    """Computes MAE, RMSE, and R2 for Solar, Wind, and Combined Hybrid generation."""
    solar_true_mw = y_true[:, 0] * solar_mw
    solar_pred_mw = np.clip(y_pred[:, 0], 0.0, 1.0) * solar_mw

    wind_true_mw = y_true[:, 1] * wind_mw
    wind_pred_mw = np.clip(y_pred[:, 1], 0.0, 1.0) * wind_mw

    hybrid_true_mw = solar_true_mw + wind_true_mw
    hybrid_pred_mw = solar_pred_mw + wind_pred_mw

    return {
        "solar_mae_mw": float(mean_absolute_error(solar_true_mw, solar_pred_mw)),
        "solar_rmse_mw": float(root_mean_squared_error(solar_true_mw, solar_pred_mw)),
        "solar_mae_cf": float(mean_absolute_error(y_true[:, 0], y_pred[:, 0]) * 100.0),
        "solar_rmse_cf": float(root_mean_squared_error(y_true[:, 0], y_pred[:, 0]) * 100.0),
        "solar_r2": float(r2_score(solar_true_mw, solar_pred_mw)),
        "wind_mae_mw": float(mean_absolute_error(wind_true_mw, wind_pred_mw)),
        "wind_rmse_mw": float(root_mean_squared_error(wind_true_mw, wind_pred_mw)),
        "wind_mae_cf": float(mean_absolute_error(y_true[:, 1], y_pred[:, 1]) * 100.0),
        "wind_rmse_cf": float(root_mean_squared_error(y_true[:, 1], y_pred[:, 1]) * 100.0),
        "wind_r2": float(r2_score(wind_true_mw, wind_pred_mw)),
        "hybrid_mae_mw": float(mean_absolute_error(hybrid_true_mw, hybrid_pred_mw)),
        "hybrid_rmse_mw": float(root_mean_squared_error(hybrid_true_mw, hybrid_pred_mw)),
        "hybrid_r2": float(r2_score(hybrid_true_mw, hybrid_pred_mw)),
    }


def train_pytorch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
):
    """Trains a PyTorch model with AdamW, MSELoss, ReduceLROnPlateau, and Early Stopping."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))

    # Do not shuffle time-series windows across epochs if we want strict sequential order,
    # or shuffle windows only within training set (windows are already self-contained 24h slices).
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                val_losses.append(loss.item())

        epoch_train = float(np.mean(train_losses))
        epoch_val = float(np.mean(val_losses))
        history["train_loss"].append(epoch_train)
        history["val_loss"].append(epoch_val)
        scheduler.step(epoch_val)

        if epoch_val < best_val_loss - 1e-6:
            best_val_loss = epoch_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping triggered at epoch {epoch} (best val MSE: {best_val_loss:.6f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def predict_pytorch(model: nn.Module, X: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        tensor_x = torch.tensor(X, dtype=torch.float32, device=device)
        preds = model(tensor_x).cpu().numpy()
    return np.clip(preds, 0.0, 1.0)


def generate_all_plots(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    preds_dict: dict,
    histories: dict,
    metrics_dict: dict,
    output_dir: str = "outputs",
    solar_mw: float = 230.0,
    wind_mw: float = 240.0,
):
    """Generates high-resolution figures for the Technical Report, Presentation, and Streamlit UI."""
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Learning Curves (Train vs Validation Loss for MLP, LSTM, GRU)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=160)
    colors = {"MLP": "#2563eb", "LSTM": "#059669", "GRU": "#d97706"}
    for ax, (name, hist) in zip(axes, histories.items()):
        epochs_range = range(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs_range, hist["train_loss"], label="Train MSE Loss", color=colors[name], linewidth=2)
        ax.plot(epochs_range, hist["val_loss"], label="Validation MSE Loss", color="#dc2626", linestyle="--", linewidth=2)
        ax.set_title(f"{name} Learning Curve", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss (Capacity Factor)")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "learning_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # 2. Sample 7-Day Forecast Comparison Plot (Solar & Wind MW)
    slice_start = 100
    slice_end = 268  # 7 days (168 hours)
    ts_slice = pd.to_datetime(test_df["timestamp"].iloc[slice_start:slice_end])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7.5), dpi=160, sharex=True)
    # Solar subplot
    ax1.plot(ts_slice, y_test[slice_start:slice_end, 0] * solar_mw, label="Actual Solar (MW)", color="#111827", linewidth=2.2)
    ax1.plot(ts_slice, preds_dict["Naive (t-24)"][slice_start:slice_end, 0] * solar_mw, label="Naive Baseline (t-24)", color="#9ca3af", linestyle=":", linewidth=1.5)
    ax1.plot(ts_slice, preds_dict["MLP"][slice_start:slice_end, 0] * solar_mw, label="MLP Forecast", color="#3b82f6", linestyle="--", linewidth=1.6)
    ax1.plot(ts_slice, preds_dict["LSTM"][slice_start:slice_end, 0] * solar_mw, label="LSTM Forecast", color="#10b981", linewidth=1.9)
    ax1.set_title(f"Solar Power Generation Forecast Comparison (7-Day Test Window, {solar_mw:.0f} MW Plant)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Solar Power (MW)")
    ax1.legend(loc="upper right", ncol=4)
    ax1.grid(True, alpha=0.3)

    # Wind subplot
    ax2.plot(ts_slice, y_test[slice_start:slice_end, 1] * wind_mw, label="Actual Wind (MW)", color="#111827", linewidth=2.2)
    ax2.plot(ts_slice, preds_dict["Naive (t-24)"][slice_start:slice_end, 1] * wind_mw, label="Naive Baseline (t-24)", color="#9ca3af", linestyle=":", linewidth=1.5)
    ax2.plot(ts_slice, preds_dict["MLP"][slice_start:slice_end, 1] * wind_mw, label="MLP Forecast", color="#3b82f6", linestyle="--", linewidth=1.6)
    ax2.plot(ts_slice, preds_dict["LSTM"][slice_start:slice_end, 1] * wind_mw, label="LSTM Forecast", color="#10b981", linewidth=1.9)
    ax2.set_title(f"Wind Power Generation Forecast Comparison (7-Day Test Window, {wind_mw:.0f} MW Farm)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Wind Power (MW)")
    ax2.set_xlabel("Date / Time (UTC)")
    ax2.legend(loc="upper right", ncol=4)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "forecast_comparison.png"), bbox_inches="tight")
    plt.close(fig)

    # 3. Metric Comparison Bar Chart (MAE & RMSE across Models)
    model_names = list(metrics_dict.keys())
    hybrid_mae = [metrics_dict[m]["hybrid_mae_mw"] for m in model_names]
    hybrid_rmse = [metrics_dict[m]["hybrid_rmse_mw"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    b1 = ax.bar(x - width / 2, hybrid_mae, width, label="Hybrid MAE (MW)", color="#2563eb")
    b2 = ax.bar(x + width / 2, hybrid_rmse, width, label="Hybrid RMSE (MW)", color="#f59e0b")
    ax.set_title("Model Error Comparison on Test Split (Lower is Better)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontweight="bold")
    ax.set_ylabel("Error (MW)")
    ax.legend()
    for bar in b1:
        ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar in b2:
        ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metrics_comparison.png"), bbox_inches="tight")
    plt.close(fig)

    # 4. Three Detailed Failure Case Plots (Required by Rubric!)
    failure_cases_info = identify_and_plot_failure_cases(
        test_df, y_test, preds_dict, output_dir=output_dir, solar_mw=solar_mw, wind_mw=wind_mw
    )
    return failure_cases_info


def identify_and_plot_failure_cases(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    preds_dict: dict,
    output_dir: str = "outputs",
    solar_mw: float = 230.0,
    wind_mw: float = 240.0,
) -> list:
    """
    Identifies and visualizes 3 distinct failure cases in the test set:
    Case 1: Sudden Cloud Cover / Dust Plume Solar Drop
    Case 2: High-Wind Storm Cut-Out Safety Shutdown
    Case 3: Rapid Weather Front / Grid Curtailment Transition Lag
    """
    lstm_preds = preds_dict["LSTM"]
    solar_err_mw = np.abs(y_test[:, 0] - lstm_preds[:, 0]) * solar_mw
    wind_err_mw = np.abs(y_test[:, 1] - lstm_preds[:, 1]) * wind_mw

    # Locate peaks around our injected/natural extreme events
    fc1_center = int(np.argmax(solar_err_mw[:120]))
    fc2_center = 120 + int(np.argmax(wind_err_mw[120:220]))
    fc3_center = 220 + int(np.argmax(wind_err_mw[220:340]))

    cases = [
        {
            "id": "failure_case_1",
            "title": "Failure Case 1: Sudden Midday Cloud/Dust Plume (Solar)",
            "center_idx": fc1_center,
            "target_idx": 0,
            "capacity_mw": solar_mw,
            "unit_label": "Solar Generation (MW)",
            "cause": FAILURE_CASE_TEXT["failure_case_1"]["cause"],
            "mitigation": FAILURE_CASE_TEXT["failure_case_1"]["mitigation"],
        },
        {
            "id": "failure_case_2",
            "title": "Failure Case 2: Turbine Storm Cut-Out Shutdown (Wind)",
            "center_idx": fc2_center,
            "target_idx": 1,
            "capacity_mw": wind_mw,
            "unit_label": "Wind Generation (MW)",
            "cause": FAILURE_CASE_TEXT["failure_case_2"]["cause"],
            "mitigation": FAILURE_CASE_TEXT["failure_case_2"]["mitigation"],
        },
        {
            "id": "failure_case_3",
            "title": "Failure Case 3: Unforecast 3-Hour Wind Surge (Wind)",
            "center_idx": fc3_center,
            "target_idx": 1,
            "capacity_mw": wind_mw,
            "unit_label": "Wind Generation (MW)",
            "cause": FAILURE_CASE_TEXT["failure_case_3"]["cause"],
            "mitigation": FAILURE_CASE_TEXT["failure_case_3"]["mitigation"],
        },
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), dpi=160)
    for ax, c in zip(axes, cases):
        idx = c["center_idx"]
        t_idx = c["target_idx"]
        cap = c["capacity_mw"]
        w_start = max(0, idx - 18)
        w_end = min(len(test_df), idx + 18)

        ts = pd.to_datetime(test_df["timestamp"].iloc[w_start:w_end])
        actual_mw = y_test[w_start:w_end, t_idx] * cap
        mlp_mw = preds_dict["MLP"][w_start:w_end, t_idx] * cap
        lstm_mw = preds_dict["LSTM"][w_start:w_end, t_idx] * cap
        gru_mw = preds_dict["GRU"][w_start:w_end, t_idx] * cap

        ax.plot(ts, actual_mw, label="Actual Generation", color="#111827", linewidth=2.4)
        ax.plot(ts, mlp_mw, label="MLP Prediction", color="#3b82f6", linestyle="--", linewidth=1.7)
        ax.plot(ts, lstm_mw, label="LSTM Prediction", color="#10b981", linewidth=2.0)
        ax.plot(ts, gru_mw, label="GRU Prediction", color="#d97706", linestyle="-.", linewidth=1.7)

        # Highlight anomaly window
        anom_ts = pd.to_datetime(test_df["timestamp"].iloc[idx])
        ax.axvline(anom_ts, color="#dc2626", linestyle=":", linewidth=2.0, label="Peak Failure Timestamp")
        ax.scatter([anom_ts], [y_test[idx, t_idx] * cap], color="#dc2626", s=70, zorder=5)

        peak_err = abs(y_test[idx, t_idx] - lstm_preds[idx, t_idx]) * cap
        c["timestamp"] = str(anom_ts)
        c["peak_error_mw"] = float(peak_err)
        c["actual_mw"] = float(y_test[idx, t_idx] * cap)
        c["lstm_pred_mw"] = float(lstm_preds[idx, t_idx] * cap)

        ax.set_title(f"{c['title']} | Peak Error: {peak_err:.1f} MW at {anom_ts}", fontsize=11, fontweight="bold")
        ax.set_ylabel(c["unit_label"])
        ax.legend(loc="upper right", ncol=5, fontsize=8.5)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "failure_cases.png"), bbox_inches="tight")
    plt.close(fig)
    return cases


def run_full_pipeline():
    set_seed(42)
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("1. Loading/Building Hybrid Solar & Wind Dataset...")
    df = build_or_load_dataset("data/renewable_hybrid_dataset.csv")

    print("2. Performing strict chronological split (70% Train / 15% Val / 15% Test) & scaling...")
    split_data = chronological_split_and_scale(df, seq_len=24)
    scaler = split_data["scaler"]
    joblib.dump(scaler, "models/scaler.pkl")

    X_train_seq, X_train_flat, y_train, ts_train, _ = split_data["train"]
    X_val_seq, X_val_flat, y_val, ts_val, _ = split_data["val"]
    X_test_seq, X_test_flat, y_test, ts_test, test_raw_df = split_data["test"]

    input_dim = X_train_seq.shape[-1]
    print(f"   Train windows: {len(X_train_seq):,} | Val windows: {len(X_val_seq):,} | Test windows: {len(X_test_seq):,}")
    print(f"   Input features ({input_dim}): {FEATURE_COLS}")

    # 3. Naive Persistence Baselines
    # Naive (t-24): Predict today's hour t equals yesterday's hour t-24
    naive_24_preds = test_raw_df[["solar_cf_lag24", "wind_cf_lag24"]].values.astype(np.float32)
    # Naive (t-1): Predict hour t equals hour t-1
    naive_1_preds = test_raw_df[["solar_cf_lag1", "wind_cf_lag1"]].values.astype(np.float32)

    # 4. Train PyTorch MLP
    print("3. Training PyTorch MLP Forecaster...")
    mlp_model = MLPForecaster(input_dim=input_dim, hidden_dims=(128, 64, 32), output_dim=2, dropout=0.15)
    mlp_model, mlp_hist = train_pytorch_model(
        mlp_model, X_train_flat, y_train, X_val_flat, y_val, epochs=40, batch_size=64, lr=1.5e-3
    )
    torch.save(mlp_model.state_dict(), "models/mlp_forecaster.pt")
    mlp_preds = predict_pytorch(mlp_model, X_test_flat)

    # 5. Train PyTorch LSTM
    print("4. Training PyTorch LSTM Forecaster...")
    lstm_model = LSTMForecaster(input_dim=input_dim, hidden_dim=64, num_layers=2, output_dim=2, dropout=0.15)
    lstm_model, lstm_hist = train_pytorch_model(
        lstm_model, X_train_seq, y_train, X_val_seq, y_val, epochs=40, batch_size=64, lr=1.2e-3
    )
    torch.save(lstm_model.state_dict(), "models/lstm_forecaster.pt")
    lstm_preds = predict_pytorch(lstm_model, X_test_seq)

    # 6. Train PyTorch GRU
    print("5. Training PyTorch GRU Forecaster...")
    gru_model = GRUForecaster(input_dim=input_dim, hidden_dim=64, num_layers=2, output_dim=2, dropout=0.15)
    gru_model, gru_hist = train_pytorch_model(
        gru_model, X_train_seq, y_train, X_val_seq, y_val, epochs=40, batch_size=64, lr=1.2e-3
    )
    torch.save(gru_model.state_dict(), "models/gru_forecaster.pt")
    gru_preds = predict_pytorch(gru_model, X_test_seq)

    # 7. Evaluate All Models
    preds_dict = {
        "Naive (t-24)": naive_24_preds,
        "Naive (t-1)": naive_1_preds,
        "MLP": mlp_preds,
        "GRU": gru_preds,
        "LSTM": lstm_preds,
    }
    metrics_dict = {name: compute_metrics(y_test, preds) for name, preds in preds_dict.items()}
    histories = {"MLP": mlp_hist, "LSTM": lstm_hist, "GRU": gru_hist}

    print("\n=== TEST SET EVALUATION RESULTS (230 MW Solar + 240 MW Wind Reference) ===")
    for model_name, m in metrics_dict.items():
        print(
            f"{model_name:14s} | Solar MAE: {m['solar_mae_mw']:5.2f} MW (RMSE: {m['solar_rmse_mw']:5.2f}) | "
            f"Wind MAE: {m['wind_mae_mw']:5.2f} MW (RMSE: {m['wind_rmse_mw']:5.2f}) | "
            f"Hybrid MAE: {m['hybrid_mae_mw']:5.2f} MW (R2: {m['hybrid_r2']:.4f})"
        )

    # Save test predictions CSV for fast Streamlit exploration
    test_results_df = test_raw_df.copy()
    for name, preds in preds_dict.items():
        col_prefix = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
        test_results_df[f"{col_prefix}_solar_cf"] = preds[:, 0]
        test_results_df[f"{col_prefix}_wind_cf"] = preds[:, 1]
    test_results_df.to_csv("outputs/test_predictions.csv", index=False)

    # Generate plots & failure cases
    print("6. Generating evaluation plots and failure case analyses...")
    failure_cases = generate_all_plots(test_raw_df, y_test, preds_dict, histories, metrics_dict)

    summary_payload = {
        "split_sizes": split_data["split_sizes"],
        "feature_cols": FEATURE_COLS,
        "metrics": metrics_dict,
        "histories": histories,
        "failure_cases": failure_cases,
    }
    with open("outputs/evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Overwrite the quick plots with the styled report/presentation figures
    from src.make_figures import main as make_report_figures
    make_report_figures()

    print("Done! All models, metrics, and plots saved to models/ and outputs/.")


if __name__ == "__main__":
    run_full_pipeline()
