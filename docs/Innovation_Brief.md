# One-Page Innovation Brief: GridPulse AI — Universal Hybrid Solar & Wind Forecasting

**ASOIU · Neural Networks · Topic 08** — Nuran Yusifov · Ayshe Kerimova · Zehra Alizade

| 6.62 MW | −92.4 % | −64.2 % | 0.984 |
| :---: | :---: | :---: | :---: |
| hybrid MAE (GRU) | vs. naive t−24 | vs. naive t−1 | hybrid R² |

## Problem & need

- Solar and wind output can swing by tens of MW within an hour (cloud plumes, gusts, weather fronts).
- Grid operators cover forecast errors with costly spinning reserves or by curtailing clean energy.
- Many forecasting tools are tuned to one plant and must be rebuilt for every new site.

## Target users

- Transmission and distribution system operators balancing hourly supply.
- Solar and wind plant operators bidding day-ahead and avoiding imbalance penalties.
- Developers screening hybrid solar + wind sites in new regions.

## Solution & innovation

- One network predicts normalised solar and wind capacity factors (0–1) from 19 weather, calendar and lag features.
- Capacity factor × installed MW gives a forecast for any plant size; live weather for any coordinate via Open-Meteo.
- GRU/LSTM sequence models read the last 24 hours and capture ramps and thermal inertia.

## Evidence & value

- Test-period hybrid MAE 6.62 MW on a 470 MW reference plant (R² 0.984).
- 11.9 MW less average hourly error than the best naive baseline, so smaller reserve margins are needed.
- Failure analysis pinpoints the next gains: wind-gust sensors and sky cameras.

## Next steps towards an MVP

- **Phase 1 · months 1–2:** Add 10-minute gust data and sky-camera / satellite inputs to fix the three failure modes.
- **Phase 2 · months 3–4:** Probabilistic P10/P50/P90 forecasts (quantile loss or Monte Carlo dropout) for risk-aware trading.
- **Phase 3 · months 5–6:** Validate on metered plant data with a local partner via the ASOIU Technology Transfer Office; enter TEKNOFEST / Imagine Cup.

*Prototype: Streamlit dashboard (streamlit run app.py) · Models: PyTorch · Weather: Open-Meteo (CC BY 4.0). Results come from a benchmark with modelled generation; validation on metered data is the first MVP milestone.*