# GridPulse AI — Universal Multi-Region Hybrid Solar & Wind Forecasting System

![GridPulse AI - Hybrid Renewable Energy Forecasting](https://images.unsplash.com/photo-1466611653911-95081537e5b7?auto=format&fit=crop&w=1200&q=80)

**Azerbaijan State Oil and Industry University (ASOIU) — Neural Networks Group Project (Topic 08)**  
**Instructor:** Ahmad Ahmadzada  
**Team:** Nuran Yusifov · Ayshe Kerimova · Zehra Alizade  

---

## Project Overview

Renewable energy generation fluctuates rapidly with changing weather, creating costly balancing challenges for grid operators. Traditional forecasting models are locked to a single power plant's megawatt (MW) capacity and must be retrained for every new site.

**GridPulse AI** solves this by training PyTorch deep sequence models (`MLP`, `LSTM`, and `GRU`) to predict normalized **Solar Capacity Factor (`[0, 1]`)** and **Wind Capacity Factor (`[0, 1]`)** from a **24-hour sliding window of 19 universal meteorological, cyclical, and lag features**. Multiplying the predicted capacity factor by any plant's installed MW rating allows a single trained model to scale dynamically to **any geographic region and any farm size worldwide**.

---

## Key Benchmark Results (470 MW Reference Grid: 230 MW Solar + 240 MW Wind)

Evaluated across **1,294 unseen chronological test-set sequence windows** (final 15% of 2024):

| Model Architecture | Parameters | Solar MAE (MW) | Wind MAE (MW) | Hybrid MAE (MW) | Hybrid RMSE (MW) | Hybrid $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Baseline ($t-24$)** | 0 | 7.00 | 85.28 | 86.62 | 110.15 | -0.7479 |
| **Naive Baseline ($t-1$)** | 0 | 5.72 | 16.34 | 18.48 | 28.44 | 0.8835 |
| **PyTorch MLP** | 13,410 | 2.88 | 6.86 | 7.80 | 11.66 | 0.9804 |
| **PyTorch LSTM (2-Layer)** | 60,546 | 1.98 | 5.93 | 6.74 | 10.58 | 0.9839 |
| **PyTorch GRU (2-Layer, Champion)** | **46,786** | **1.97** | **5.86** | **6.62** | **10.45** | **0.9843** |

* **92.4% lower Hybrid MAE** than the 24-hour persistence baseline (`6.62 MW` vs. `86.62 MW`).
* **64.2% lower Hybrid MAE** than the 1-hour persistence baseline (`6.62 MW` vs. `18.48 MW`).
* **22.7% fewer parameters** than the 2-layer LSTM (`46,786` vs. `60,546`), delivering better generalization and faster inference.

---

## Dataset, Physics & Leak-Free Pipeline

* **Historical Weather Source:** **8,784 consecutive hourly records** for the full year **2024** (`2024-01-01` to `2024-12-31`, UTC) fetched from the **Open-Meteo Historical Weather & Solar Radiation Archive API** (`archive-api.open-meteo.com`, CC-BY 4.0, ERA5 reanalysis) for Baku/Absheron (`40.4093°N, 49.8671°E`).
* **Live Forecast Source (Dashboard Tab 3):** Queries the **Open-Meteo Live Forecast API** (`api.open-meteo.com/v1/forecast`) in real time for any selected global coordinates (`past_days=2`, `forecast_days=3`).
* **Physics-Based Targets (`src/data_loader.py`):**
  * **Solar PV (`solar_cf`):** Driven by Global Horizontal Irradiance (`shortwave_radiation`), Ross cell-temperature model with wind cooling, `-0.0042/°C` thermal derating above `25°C`, and cloud/soiling losses.
  * **Wind Turbine (`wind_cf`):** IEC Class II `100m` hub-height curve with `3.0 m/s` cut-in, smooth cubic ramp to `12.0 m/s` rated speed, rated plateau up to `24.5 m/s`, and aerodynamic storm cut-out above `24.5 m/s`.
* **19 Engineered Features:**
  * *Meteorological (9):* `shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `wind_speed_10m`, `wind_speed_100m`, `temperature_2m`, `relative_humidity_2m`, `cloud_cover`, `surface_pressure`.
  * *Cyclical Trigonometric (6):* `sin`/`cos` encodings for `hour`, `month`, and `wind_direction_10m` to preserve midnight and directional continuity.
  * *Causal Autoregressive Lags (4):* `solar_cf_lag1`, `solar_cf_lag24`, `wind_cf_lag1`, `wind_cf_lag24`.
* **Strict Chronological Split (Zero Data Leakage):**
  * **70% Train** (`6,148` hours / `6,124` windows) · **15% Validation** (`1,318` hours / `1,294` windows) · **15% Test** (`1,318` hours / `1,294` windows).
  * `StandardScaler` (`models/scaler.pkl`) is fitted **strictly on the 70% training split** and applied forward.

---

## Model Architectures & Training Configuration

All PyTorch architectures (`src/models.py`) terminate in a **Sigmoid** output layer to bound capacity factors strictly within `[0, 1]`:

* **`MLPForecaster` (`13,410` params):** 3-layer feed-forward network (`128 -> 64 -> 32 -> 2`, ReLU, dropout `0.15`) observing only the current hour (`t`).
* **`LSTMForecaster` (`60,546` params):** 2-layer stacked LSTM (`hidden_dim=64`, dropout `0.15`) reading 24-hour sequences `(batch, 24, 19)` with a residual skip connection concatenating `h_t^(2)` and uncompressed current features `x_t`.
* **`GRUForecaster` (`46,786` params — Champion):** 2-layer stacked GRU (`hidden_dim=64`, dropout `0.15`) reading 24-hour sequences `(batch, 24, 19)` with the same residual skip connection.
* **Optimization (`src/train_evaluate.py`):** `MSELoss`, `AdamW` (`weight_decay=1e-4`), gradient clipping (`max_norm=1.0`), `ReduceLROnPlateau`, and Early Stopping (best validation weights restored: epoch `26` for MLP, epoch `38` for LSTM and GRU).

---

## Documented Failure Cases (3 Stress-Tested Events)

1. **Sudden Midday Cloud / Dust Plume (`2024-11-10 08:00 UTC` — Peak Error: `77.4 MW`):** Actual `23.7 MW` vs. predicted `101.2 MW`. Sub-hourly convective cloud attenuation is invisible to 1-hour reanalysis grids. *Mitigation:* 5-minute all-sky cameras or geostationary satellite radiometry.
2. **Turbine Storm Cut-Out Shutdown (`2024-11-14 00:00 UTC` — Peak Error: `70.4 MW`):** Actual `9.6 MW` vs. predicted `80.0 MW`. Severe gale winds triggered mechanical rotor braking above safety thresholds, creating a sharp discontinuity. *Mitigation:* 10-minute gust sensors + binary cut-out classifier head.
3. **Unforecast 3-Hour Wind Surge (`2024-11-18 15:00 UTC` — Peak Error: `109.4 MW`):** Actual `111.6 MW` vs. predicted `2.2 MW`. A rapid cold front accelerated winds after hours of calm air, outpacing local lag memory. *Mitigation:* Upwind meteorological station telemetry + spatio-temporal GNNs.

---

## Visual Results

![Model Error Comparison](outputs/metrics_comparison.png)
![7-Day Forecast Comparison](outputs/forecast_comparison.png)
![Training vs Validation Curves](outputs/learning_curves.png)
![Three Failure Cases](outputs/failure_cases.png)

---

## Interactive Streamlit Dashboard (`app.py`)

The web application includes a global sidebar (5 preset regions + custom `lat/lon`, Solar/Wind MW capacity sliders, Hybrid/Solar/Wind view toggle) and **4 interactive tabs**:

1. **Test Set Forecast Explorer:** Scrub through the 1,318 unseen test hours (`48h`–`240h` windows) comparing Actual output against Naive (`t-24`), MLP, LSTM, and GRU, plus expandable synchronized weather telemetry.
2. **What-If Weather Simulator:** 9 real-time meteorological sliders running instant PyTorch inference across MLP, LSTM, and GRU side-by-side.
3. **Live Regional Forecaster:** Fetches live 72-hour weather forecasts via Open-Meteo for any global coordinates, or accepts custom regional CSV uploads.
4. **Benchmark Evaluation & Failure Cases:** Full quantitative comparison table, training/error plots, and root-cause autopsies for all 3 failure cases.

---

## Repository Structure

```text
Renewable-Energy-Forecasting/
├── app.py                              # 4-tab Streamlit interactive dashboard (compatible with Streamlit >=1.38)
├── requirements.txt                    # Python dependencies
├── run_dashboard.bat                   # One-click Windows launcher
├── streamlit.bat                       # Windows CLI wrapper
├── README.md                           # Project documentation
├── data/
│   └── renewable_hybrid_dataset.csv    # 8,784 hourly weather & capacity-factor records (2024)
├── models/
│   ├── scaler.pkl                      # StandardScaler fitted strictly on 70% training split
│   ├── mlp_forecaster.pt               # Trained PyTorch MLP weights (13,410 params)
│   ├── lstm_forecaster.pt              # Trained PyTorch LSTM weights (60,546 params)
│   └── gru_forecaster.pt               # Trained PyTorch GRU weights (46,786 params)
├── outputs/
│   ├── evaluation_summary.json         # Ground-truth metrics, training histories & failure case metadata
│   ├── test_predictions.csv            # Hourly test-set predictions across all 5 models
│   ├── learning_curves.png             # Train vs. Validation MSE curves
│   ├── forecast_comparison.png         # 7-day Solar & Wind forecast comparison
│   ├── metrics_comparison.png          # MAE & RMSE bar chart
│   ├── failure_cases.png               # 3 documented failure cases with root-cause annotations
│   ├── data_split.png                  # Chronological 70/15/15 split visualization
│   └── favicon.png                     # Custom dashboard favicon
├── docs/
│   ├── Technical_Report.pdf/.docx/.md  # 11-page Technical Report
│   ├── Innovation_Brief.pdf/.docx/.md  # 1-page Executive Innovation Brief
│   ├── Presentation_Slides.pdf/.pptx   # 12-slide 16:9 Presentation Deck with speaker notes
│   ├── Presentation_Script_and_QA.md   # Slide-by-slide script + 15 technical defense Q&As
│   ├── Presentation_Speech_10min.pdf   # Full 10–12 minute 3-part spoken presentation script
│   ├── Presentation_Speech_Short.pdf   # Concise 5–6 minute 3-part spoken presentation script
│   └── Idkidk.pdf                      # Beginner-friendly project guidebook
└── src/
    ├── data_loader.py                  # Open-Meteo archive/live APIs, physics curves & 70/15/15 split
    ├── models.py                       # PyTorch MLPForecaster, LSTMForecaster & GRUForecaster
    ├── train_evaluate.py               # Training loop, baseline evaluation & JSON export
    ├── make_figures.py                 # 300-DPI Matplotlib/Seaborn figure generator
    └── export_deliverables.py          # Automated DOCX, PPTX, MD & PDF report builder
```

---

## How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/ramsi130806/Renewable-Energy-Forecasting.git
cd Renewable-Energy-Forecasting
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Interactive Dashboard
All trained weights are already saved in `models/`, so you can launch immediately:
```bash
python -m streamlit run app.py
```
*(Or double-click `run_dashboard.bat` on Windows.)*

### 4. Re-Train Models & Regenerate Outputs (Optional)
```bash
python -m src.train_evaluate
python -m src.make_figures
python -m src.export_deliverables
```

---

## Team Contributions

| Team Member | Role | Contributions |
| :--- | :--- | :--- |
| **Nuran Yusifov** | Deep Learning Lead | Designed `LSTMForecaster` and `GRUForecaster` in `src/models.py`; implemented universal Capacity Factor formulation, residual skip connections, Sigmoid bounding, and `AdamW` / Early Stopping tuning. |
| **Ayshe Kerimova** | Data & Baseline Engineer | Built `src/data_loader.py`; integrated Open-Meteo historical/live APIs; engineered $\sin/\cos$ cyclical encodings and causal lags; enforced leak-free 70/15/15 chronological split; built Naive baselines and `MLPForecaster`. |
| **Zehra Alizade** | Evaluation, Failure Cases & Prototype Lead | Built evaluation and figure pipelines (`src/train_evaluate.py`, `src/make_figures.py`); analyzed the 3 meteorological failure cases; developed the 4-tab Streamlit dashboard (`app.py`); authored the Innovation Brief. |
