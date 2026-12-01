# Universal Multi-Region Hybrid Solar & Wind Energy Forecasting

**Azerbaijan State Oil and Industry University (ASOIU) — Neural Networks, Fall 2026**  
**Topic 08:** Renewable Energy Generation Forecasting  
**Team:** Nuran Yusifov (Deep Learning Lead) · Ayshe Kerimova (Data & Baseline Engineer) · Zehra Alizade (Evaluation & Prototype Lead)  
**Headline result:** GRU hybrid MAE 6.62 MW · −92.4 % vs naive t−24 · R² 0.984

> This Markdown file is generated from the same source as `Technical_Report.docx` / `.pdf` (`python -m src.export_deliverables`).

## Abstract

Solar and wind output changes from hour to hour with the weather, which makes it hard for grid operators to balance supply and demand. This report presents a hybrid forecasting system that predicts the next-hour capacity factor of a solar PV plant and a wind farm from a 24-hour window of 19 weather, calendar and lagged-output features, so the same trained network can be scaled to any installed capacity. Using 8,784 hourly records for 2024 (real Open-Meteo reanalysis weather for Baku/Absheron with physically modelled generation) and a strictly chronological 70/15/15 split, we compare two naive persistence baselines with three PyTorch networks: an MLP, an LSTM and a GRU. On the unseen test period the GRU achieves the lowest hybrid error (MAE 6.62 MW, RMSE 10.45 MW, R² 0.984 on a 470 MW reference plant), 92.4 % below the 24-hour and 64.2 % below the 1-hour persistence baseline; the LSTM is close behind (6.74 MW). Three stress-test failure cases show where hourly weather inputs are not enough, and an interactive Streamlit dashboard makes the models usable for any location.

## 1. Introduction and Problem Statement

### 1.1 Motivation

Electricity grids must match supply and demand second by second. Solar photovoltaic (PV) and wind plants make this harder because their output follows the weather: passing clouds, gusts and weather fronts can change a plant's output by tens of megawatts within an hour. Azerbaijan is adding utility-scale renewables such as the 230 MW Garadagh solar plant and the 240 MW Khizi–Absheron wind project, so accurate short-term forecasts directly reduce the reserves that grid operators must keep running and the clean energy they must curtail.

### 1.2 Problem formulation

We treat forecasting as supervised regression. For every hour t the model receives a window of the last 24 hours with 19 features, X(t−23 … t), and predicts the **capacity factor** (output divided by installed capacity) of a solar plant and of a wind farm, ŷ(t) = [CF_solar(t), CF_wind(t)] ∈ [0, 1]². Power in megawatts follows from the installed capacity:

`P_solar(t) = CF_solar(t) × C_solar        P_wind(t) = CF_wind(t) × C_wind`

Because the target is normalised, the network learns how weather turns into output rather than the size of one plant. The dashboard multiplies the prediction by any capacity the user enters, so one trained model serves plants of any size; Section 7 discusses how far this transfers to other climates.

### 1.3 Target users and success criteria

- **Users:** transmission and distribution system operators, solar and wind plant operators, renewable project developers.
- **Criterion 1:** beat both naive persistence baselines (t−1 and t−24) on MAE and RMSE on an unseen, later test period.
- **Criterion 2:** show whether sequence models (LSTM, GRU) improve on a feed-forward MLP.
- **Criterion 3:** deliver a working, reproducible prototype that non-specialists can use.

## 2. Dataset and Preprocessing

### 2.1 Data source and target construction

**Weather inputs are real:** hourly reanalysis data (ERA5-based) for Baku/Absheron (40.41° N, 49.87° E) for the full year 2024, downloaded from the Open-Meteo Historical Weather API (licence CC BY 4.0). **Generation targets are modelled:** metered plant output is not publicly available for this site, so solar and wind capacity factors were computed from the weather with standard physical models: a PV model with cell-temperature derating (−0.42 %/°C above 25 °C) and inverter/soiling losses, and a wind-turbine power curve at 100 m hub height (cut-in 3 m/s, rated 12 m/s, cut-out 24.5 m/s) with air-density correction. Small random noise emulates measurement and turbulence variability.

In addition, three operational disturbances (a cloud/dust plume, a storm cut-out and a sudden wind surge) were **injected into the test period as controlled stress tests**. They are analysed in Section 5.

**Table 1.** Input features

| Group | Features | Count |
| :--- | :--- | :---: |
| Solar radiation | Shortwave (global horizontal), direct and diffuse radiation (W/m²) | 3 |
| Wind | Wind speed at 10 m and 100 m (m/s); wind direction as sin / cos | 4 |
| Atmosphere | Temperature at 2 m (°C), relative humidity (%), cloud cover (%), surface pressure (hPa) | 4 |
| Calendar | Hour of day and month of year, each as sin / cos | 4 |
| Lagged output | Solar and wind capacity factor at t−1 and t−24 | 4 |
| Total |  | 19 |

### 2.2 Cyclical encoding

As plain numbers, hour 23 and hour 0 look 23 units apart although they are neighbours. Hour, month and wind direction are therefore mapped onto a circle:

`hour_sin = sin(2π·h / 24),   hour_cos = cos(2π·h / 24),   month_sin = sin(2π·(m − 1) / 12),   month_cos = cos(2π·(m − 1) / 12)`

### 2.3 Leak-free chronological split

Neighbouring hours are almost identical, so a random split would let the model see the test period during training. The time axis is therefore split in order, with no shuffling: the first 70 % for training, the next 15 % for validation and the last 15 % for testing. 24-hour windows are built inside each split, so no window crosses a boundary, and the StandardScaler is fitted on the training split only. (Within the training split the self-contained windows are shuffled between mini-batches, which does not leak information across splits.)

**Table 2.** Chronological split

| Split | Period (UTC) | Hours | 24-h windows |
| :--- | :---: | :---: | :---: |
| Training (70 %) | 01 Jan – 13 Sep 2024 | 6,148 | 6,124 |
| Validation (15 %) | 13 Sep – 07 Nov 2024 | 1,318 | 1,294 |
| Test (15 %) | 07 Nov – 31 Dec 2024 | 1,318 | 1,294 |

![Figure 1](../outputs/data_split.png)

*Figure 1. Daily mean capacity factors over 2024 and the chronological training / validation / test split.*

## 3. Baseline and Neural Network Models

Five models were compared. All neural networks are implemented in PyTorch, predict both targets at once and end in a sigmoid, which keeps every capacity factor inside its physical range [0, 1].

- **Naive t−24:** output equals the same hour yesterday. Captures the daily solar cycle but not changing weather.
- **Naive t−1:** output equals the previous hour. A strong short-term baseline that lags behind every ramp.
- **MLP:** a feed-forward network that sees only the current hour's 19 features.
- **LSTM:** a two-layer LSTM reads the full 24-hour window; its last hidden state is joined with the current hour's features (skip connection) and passed through a small output head.
- **GRU:** the same design with GRU cells, which use two gates instead of three and therefore fewer parameters.

**Table 3.** Model architectures

| Model | Input | Architecture | Parameters |
| :--- | :---: | :--- | :---: |
| Naive t−24 | y(t−24) | Copies yesterday's value | 0 |
| Naive t−1 | y(t−1) | Copies the previous hour | 0 |
| MLP | x(t), 19 | 19→128→64→32→2; BatchNorm, GELU, dropout 0.15 | 13,410 |
| LSTM | X, 24 × 19 | 2 × LSTM(64) + skip of x(t) → 83→64→2 | 60,546 |
| GRU | X, 24 × 19 | 2 × GRU(64) + skip of x(t) → 83→64→2 | 46,786 |

**Table 4.** Training configuration (identical for all networks)

| Setting | Value |
| :--- | :--- |
| Loss | Mean squared error on capacity factors |
| Optimiser | AdamW, weight decay 1e−4, gradient clipping at norm 1.0 |
| Learning rate | 1.5e−3 (MLP), 1.2e−3 (LSTM, GRU); ReduceLROnPlateau (factor 0.5, patience 3) |
| Batch size / epochs | 64 / at most 40 |
| Early stopping | Patience 7 on validation MSE; best weights restored |
| Reproducibility | Random seed 42; trained on CPU |

## 4. Results

### 4.1 Training behaviour

Figure 2 shows smooth convergence for all networks: the MLP stopped early after 33 epochs (best epoch 26, validation MSE 7.4e-04), the LSTM ran the full 40 epochs (best epoch 38, validation MSE 5.6e-04), and the GRU ran the full 40 epochs (best epoch 38, validation MSE 5.4e-04). Validation loss stays close to training loss, so there is no sign of overfitting.

![Figure 2](../outputs/learning_curves.png)

*Figure 2. Training and validation MSE (log scale). Red dots mark the epoch whose weights were restored.*

### 4.2 Test-set accuracy

Table 5 reports errors on the 1,294 test hours, converted to megawatts for a reference plant of 230 MW solar plus 240 MW wind (470 MW in total).

**Table 5.** Test-set errors in MW (lower is better; R² higher is better). Best model highlighted.

| Model | Solar MAE | Solar RMSE | Wind MAE | Wind RMSE | Hybrid MAE | Hybrid RMSE | Hybrid R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive (t-24) | 7.00 | 15.45 | 85.28 | 109.35 | 86.62 | 110.15 | -0.7479 |
| Naive (t-1) | 5.72 | 10.97 | 16.34 | 26.96 | 18.48 | 28.44 | 0.8835 |
| MLP | 2.88 | 5.62 | 6.86 | 10.36 | 7.80 | 11.66 | 0.9804 |
| LSTM | 1.98 | 4.91 | 5.93 | 9.47 | 6.74 | 10.58 | 0.9839 |
| **GRU** | **1.97** | **4.80** | **5.86** | **9.37** | **6.62** | **10.45** | **0.9843** |

> **Key findings**
>
> - **GRU is the best model:** hybrid MAE 6.62 MW, RMSE 10.45 MW, R² 0.984, which is 92.4 % below naive t−24 and 64.2 % below naive t−1.
> - **LSTM is a close second** (6.74 MW); both sequence models beat the MLP by 31.4–31.6% on solar MAE and 13.5–14.6% on wind MAE.
> - **The GRU has 23 % fewer parameters than the LSTM** (46,786 vs 60,546) and is slightly more accurate, which suggests the extra LSTM gate is not needed at this data size.
> - **Naive t−24 fails on wind** (R² below zero) because wind does not repeat daily, while solar still follows the sun.

![Figure 3](../outputs/metrics_comparison.png)

*Figure 3. Hybrid MAE and RMSE of all five models on the 1,294-hour test set.*

### 4.3 Forecast behaviour

Figure 4 shows seven test days. The naive t−24 curve is simply yesterday shifted by one day and misses the wind ramps completely. All three networks follow the daily solar peaks and the multi-day wind ramps closely; the MLP overshoots some solar peaks (for example on 15 and 16 November), which is where the recurrent models gain most.

![Figure 4](../outputs/forecast_comparison.png)

*Figure 4. Seven test days: actual output versus naive t−24, MLP, LSTM and GRU forecasts.*

## 5. Error and Failure-Case Analysis

For each of the three stress-test events (Section 2.1) we located the hour with the largest LSTM error. Times are in UTC; local time in Baku is UTC+4.

**Table 6.** Failure cases at the hour of peak error

| Case | Time | Actual | LSTM forecast | Error |
| :--- | :---: | :---: | :---: | :---: |
| Sudden Midday Cloud/Dust Plume (Solar) | 10 Nov 08:00 UTC | 23.7 MW | 101.2 MW | 77.4 MW |
| Turbine Storm Cut-Out Shutdown (Wind) | 14 Nov 00:00 UTC | 9.6 MW | 80.0 MW | 70.4 MW |
| Unforecast 3-Hour Wind Surge (Wind) | 18 Nov 15:00 UTC | 111.6 MW | 2.2 MW | 109.4 MW |

![Figure 5](../outputs/failure_cases.png)

*Figure 5. The three failure cases. The shaded band marks the hours with large LSTM error.*

### 5.1 Case 1 — sudden midday cloud/dust plume (solar)

At 10 Nov 2024, 08:00 UTC (12:00 local time) actual output was 23.7 MW while the LSTM forecast 101.2 MW. Solar output collapsed by about 70% for 3 consecutive hours while the hourly irradiance inputs stayed high (a sub-hourly cloud/dust event that hourly weather data cannot resolve). All three networks followed the irradiance signal and over-predicted midday output. **Mitigation:** Add 5-minute sky-camera imagery or satellite cloud-motion vectors for intra-hour nowcasting.

### 5.2 Case 2 — turbine storm cut-out (wind)

At 14 Nov 2024, 00:00 UTC actual output was 9.6 MW against a forecast of 80.0 MW. Wind output stayed near 10 MW for 4 hours although the hourly hub-height wind speed implied up to about 80 MW. Short gusts above the 24.5 m/s cut-out threshold trigger a protective turbine shutdown that hourly averages do not reveal. **Mitigation:** Add 10-minute maximum wind-gust telemetry and a dedicated cut-out classifier head.

### 5.3 Case 3 — unforecast wind surge (wind)

At 18 Nov 2024, 15:00 UTC actual output was 111.6 MW against a forecast of 2.2 MW. Wind generation jumped by about 90 MW for 3 hours (e.g. passage of a convective gust front) with no matching change in the hourly weather inputs. All models stayed below 15 MW for the whole event. **Mitigation:** Add upwind weather-station measurements (spatio-temporal graph neural network).

**Common lesson:** in all three cases the event is invisible in the hourly weather inputs, so no architecture can learn it. The next accuracy gain must come from better inputs (gust data, sky cameras, upwind stations), not from a bigger network.

## 6. Prototype: Interactive Dashboard

The Streamlit application (app.py) loads the trained models and offers four tabs:

- **Forecast explorer:** actual output versus naive, MLP, LSTM and GRU forecasts for any test week, for solar, wind or hybrid.
- **What-if simulator:** sliders for irradiance, wind speed, cloud cover, temperature, pressure and time; all networks re-predict instantly.
- **Live global forecast:** choose a preset region (Baku/Absheron, Ganja/Mingachevir, Istanbul, Berlin, Austin) or any latitude/longitude; the app downloads a 72-hour Open-Meteo forecast and predicts power. A CSV upload is also supported.
- **Evaluation:** metrics table, learning curves and the three failure cases with cause and mitigation.

Installed solar and wind capacity are set with sidebar sliders (10–1,000 MW). To run: pip install -r requirements.txt, then streamlit run app.py.

## 7. Limitations and Responsible Use

- **Modelled targets:** generation is computed from real weather with physical models; the results must be confirmed on metered (SCADA) plant data.
- **Perfect-weather assumption:** inputs at the target hour come from reanalysis, i.e. a perfect weather forecast. With real numerical weather forecasts the errors would be larger.
- **One site, one year:** the capacity-factor target makes the model reusable for any plant size, but accuracy in other climates is untested; the live tab demonstrates use, not accuracy.
- **Idealised stress tests:** the three injected events are simplified versions of real disturbances.
- **Decision support only:** the system is an academic prototype and must not dispatch a grid without human oversight.

## 8. Conclusion and Future Work

A two-layer GRU that reads the last 24 hours of weather and output forecasts next-hour hybrid generation with an MAE of 6.62 MW on a 470 MW reference plant, 92.4 % better than daily persistence and 64.2 % better than hourly persistence. Sequence memory clearly helps compared with an MLP, and the normalised target lets one model serve any plant size. Next steps: (1) add gust and sky-camera inputs to address the failure cases, (2) produce probabilistic P10/P50/P90 forecasts, and (3) validate on metered plant data with real weather forecasts as inputs.

## 9. Team Contributions

**Table 7.** Individual contributions

| Member | Role | Contribution |
| :--- | :--- | :--- |
| Nuran Yusifov | Deep Learning Lead | Designed LSTMForecaster and GRUForecaster (src/models.py); introduced the normalised capacity-factor target for multi-region use; tuned learning rates, scheduling and early stopping. |
| Ayshe Kerimova | Data & Baseline Engineer | Built src/data_loader.py (Open-Meteo archive and live APIs, generation model, cyclical features, causal lags); enforced the chronological split and train-only scaling; implemented the naive baselines and MLPForecaster. |
| Zehra Alizade | Evaluation & Prototype Lead | Built the evaluation and figure pipeline (src/train_evaluate.py, src/make_figures.py); analysed the three failure cases; developed the four-tab Streamlit dashboard (app.py); wrote the innovation brief. |

## References

1. Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.
2. Cho, K. et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. EMNLP 2014.
3. Paszke, A. et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS 2019.
4. Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146(730), 1999–2049.
5. Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. https://doi.org/10.5281/zenodo.7970649
6. Hong, T. et al. (2020). Energy forecasting: A review and outlook. IEEE Open Access Journal of Power and Energy, 7, 376–388.
7. IEC 61400-12-1. Wind energy generation systems – Part 12-1: Power performance measurements of electricity producing wind turbines.
