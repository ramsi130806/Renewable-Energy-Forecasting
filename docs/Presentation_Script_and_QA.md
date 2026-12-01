# Presentation Script & Q&A Guide (5–7 minutes)

Accompanies `docs/Presentation_Slides.pptx` (the same text is in each slide's speaker notes). Speakers: **Nuran Yusifov** (slides 1–3, 5–6, 11), **Ayshe Kerimova** (slide 4), **Zehra Alizade** (slides 7–10).

## Part 1 — Slide-by-slide script

### Slide 1 · Title — Nuran

> Hello, we are Nuran Yusifov, Ayshe Kerimova and Zehra Alizade. Our project is Topic 08, renewable energy generation forecasting. We built one neural-network system that forecasts next-hour solar and wind power and can be scaled to any plant size and any location.

### Slide 2 · Team — Nuran

> Each of us owned one part. I designed the LSTM and GRU sequence models and the capacity-factor target. Ayshe built the data pipeline, the leak-free split, the baselines and the MLP. Zehra led evaluation, the failure cases and the dashboard. Each of us will present our own part.

### Slide 3 · Problem — Nuran

> Solar and wind output follows the weather, so it can swing by tens of megawatts within an hour. Operators cover these errors with expensive reserves. Our model takes the last 24 hours of 19 features and predicts the capacity factor of a solar plant and a wind farm. Multiplying by the installed capacity gives megawatts for any plant.

### Slide 4 · Data & split — Ayshe

> The weather data is real: hourly Open-Meteo reanalysis for Baku/Absheron for 2024, 8,784 hours. Metered plant output is not public, so generation was computed from the weather with standard PV and wind-turbine models. We encoded hour, month and wind direction with sine and cosine. Most importantly we split the year in time order: 70 percent training, 15 validation, 15 test, with no shuffling, and the scaler fitted on training data only.

### Slide 5 · Models — Nuran

> We compare five models. Two naive baselines copy the previous hour or the same hour yesterday. The MLP sees only the current hour. The LSTM and GRU read the whole 24-hour window and add a skip connection from the current hour. All end in a sigmoid so capacity factors stay between 0 and 1. Training used MSE loss, AdamW and early stopping.

### Slide 6 · Training — Nuran

> The learning curves are smooth and validation loss stays close to training loss, so there is no overfitting. The MLP stopped early at epoch 33; the LSTM and GRU reached their best validation loss at epoch 38 and 38, and those weights were restored.

### Slide 7 · Results — Zehra

> On the 1,294 unseen test hours, the GRU is best with a hybrid MAE of 6.62 MW and R² 0.984. That is 92.4 percent below the daily baseline and 64.2 percent below the hourly baseline. The LSTM is close behind at 6.74 MW, and both sequence models clearly beat the MLP, especially on solar.

### Slide 8 · Forecasts — Zehra

> Here are seven test days. The grey daily baseline is just yesterday shifted and misses the wind ramps. All networks follow the solar peaks and wind ramps; the MLP overshoots some solar peaks, where the recurrent models stay closer.

### Slide 9 · Failure cases — Zehra

> We stress-tested the models with three injected events. Case one, a cloud or dust plume, gave a 77 MW error. Case two, a storm cut-out, 70 MW. Case three, a sudden wind surge, 109 MW. In all three the event is invisible in hourly weather data, so the fix is better inputs such as gust sensors and sky cameras.

### Slide 10 · Prototype demo — Zehra

> Our Streamlit dashboard has four tabs: a forecast explorer, a what-if simulator, a live forecast for any location using Open-Meteo, and the evaluation page. Let me show it live.

### Slide 11 · Conclusion — Nuran

> To conclude: the GRU is our best model, memory clearly helps compared with the MLP, and the capacity-factor target makes the model reusable. Next we want gust and sky-camera inputs, probabilistic forecasts, and validation on metered data.

### Slide 12 · Thank you — All

> Thank you. We are happy to take your questions.

## Part 2 — Likely questions and answers

### Nuran Yusifov

- **Q: Why do the LSTM and GRU beat the MLP?**  
  A: The MLP sees only the current hour. The recurrent models read the whole 24-hour window, so they can use trends such as a building ramp or rising cloud cover. On the test set this cut solar MAE by about 31% and wind MAE by 13.5–14.6%.
- **Q: What is the exact mathematical formulation of the GRU cell, and why is it slightly better than the LSTM?**  
  A: The GRU merges cell and hidden state using two gates: Reset gate r_t = sigmoid(W_r x_t + U_r h_{t-1} + b_r), Update gate z_t = sigmoid(W_z x_t + U_z h_{t-1} + b_z), Candidate state h~_t = tanh(W_h x_t + U_h(r_t * h_{t-1}) + b_h), and Final state h_t = (1 - z_t) * h_{t-1} + z_t * h~_t. Because it has 22.7% fewer parameters (46,786 vs 60,546 for LSTM), it acts as a natural regularizer on ~6,100 training windows and achieves slightly better test generalization (6.62 vs 6.74 MW).
- **Q: Why did you incorporate a residual skip connection from the final sequence step to the output layer?**  
  A: Our linear readout concatenates the second-layer recurrent hidden state h_t^(2) (64 dims) with the uncompressed current input x_t (19 dims). This provides a direct gradient highway during backpropagation and lets dominant instantaneous drivers (like zero irradiance at night) clamp the output immediately without waiting for recurrent state propagation.
- **Q: Why did you train with MSE loss (L2) if you evaluate with MAE (L1)?**  
  A: MSE corresponds to Maximum Likelihood Estimation under Gaussian residual errors and has a smooth, continuously differentiable gradient proportional to the error (-2(y - y_hat)). This penalizes large forecast misses heavily, which is critical for grid stability, whereas L1 has a discontinuous subgradient at zero.
- **Q: Why use AdamW and gradient clipping during training?**  
  A: AdamW decouples weight decay from adaptive gradient scaling so weights shrink uniformly regardless of gradient magnitude. Gradient clipping (max L2 norm = 1.0) prevents exploding gradients during Backpropagation Through Time (BPTT) across 24-step sequences.
- **Q: Why is there a sigmoid at the output, and how does one model work for different plant sizes?**  
  A: The target is a normalized capacity factor in [0, 1], which sigmoid guarantees mathematically. Multiplying the predicted capacity factor by any installed MW rating scales output dynamically without retraining.

### Ayshe Kerimova

- **Q: Why is random K-Fold CV or random train-test splitting invalid here?**  
  A: Time-series weather data has strong temporal autocorrelation. Random shuffling places test hours between training hours, allowing the network to interpolate from future neighbors (lookahead data leakage). Our 70/15/15 chronological split preserves strict temporal causality.
- **Q: How did you prevent data leakage in feature scaling, and does batch shuffling cause leakage?**  
  A: StandardScaler was fitted strictly on the 70% training split (6,148 rows) and applied forward to validation and test splits. Shuffling batches inside the training split only reorders self-contained 24-hour training windows; validation and test data are never seen during training.
- **Q: Why encode hour, month, and wind direction with both sine and cosine?**  
  A: As raw integers, hour 23 and hour 0 look 23 units apart despite being 1 hour apart. Mapping onto a 2D circle via sin(2*pi*t/T) and cos(2*pi*t/T) preserves boundary continuity. Both sine and cosine are required so the mapping is injective (e.g., sin alone maps 6 AM and 6 PM to the same value).
- **Q: What physical principles govern the solar and wind generation curves?**  
  A: Weather is real Open-Meteo reanalysis for Baku/Absheron. Solar PV output scales with GHI and is derated by cell temperature (-0.004 per deg C above 25 C). Wind power follows the cubic aerodynamic equation P = 0.5 * rho * A * v^3 * C_p between cut-in (3 m/s) and rated (12 m/s), holds rated power up to 25 m/s, and drops to 0 above 25 m/s (storm cut-out). Validating on metered utility SCADA data is our primary next step.
- **Q: What is the difference between the two naive baselines?**  
  A: t-24 copies yesterday's same hour: reasonable for diurnal solar (7.00 MW MAE) but fails on wind (85.28 MW). t-1 copies the previous hour and is much stronger (18.48 MW hybrid MAE); GRU still beats it by 64.2%.

### Zehra Alizade

- **Q: Why does Naive (t-24) produce a negative R^2 (-0.7479) on wind power?**  
  A: R^2 = 1 - SS_res / SS_tot. Because wind is non-diurnal and driven by moving pressure fronts, yesterday's wind produces a residual sum of squares 74.8% larger than the test set's total variance around its mean, yielding negative R^2.
- **Q: Why report both MAE and RMSE?**  
  A: MAE measures average error in MW, while RMSE squares errors before averaging, heavily penalizing large misses (cut-outs, cloud drops) that threaten grid frequency stability.
- **Q: Explain the root causes and fixes for the three failure cases.**  
  A: Case 1 (Solar Cloud Plume, 77.4 MW miss): sub-hourly convective cloud attenuation invisible to 1-hour reanalysis—fix with sky-camera/satellite radiometry. Case 2 (Wind Storm Cut-Out, 70.4 MW miss): abrupt mechanical turbine braking above 25 m/s—fix with 10-minute gust sensors and a cut-out classifier head. Case 3 (Wind Surge Ramp, 109.4 MW miss): sudden cold-front ramp outpacing local lag memory—fix with upwind station telemetry and spatio-temporal GNNs.
- **Q: How does the dashboard forecast for any location, and what is the economic grid value?**  
  A: It fetches a 72-hour Open-Meteo forecast for any (lat, lon), builds the 19 universal features, runs PyTorch inference, and scales by sidebar MW capacities. Cutting hybrid MAE from 86.62 MW to 6.62 MW (-92.4%) drastically lowers spinning-reserve and balancing-market penalty exposure.

*Headline numbers: GRU hybrid MAE 6.62 MW, RMSE 10.45 MW, R² 0.984; −92.4% vs naive t−24; −64.2% vs naive t−1.*