# Universal Multi-Region Hybrid Solar & Wind Energy Forecasting System

![GridPulse AI - Hybrid Renewable Energy Forecasting](https://images.unsplash.com/photo-1466611653911-95081537e5b7?auto=format&fit=crop&w=1200&q=80)

**Azerbaijan State Oil and Industry University (ASOIU) — Neural Networks Group Project (Fall 2026)**  
**Topic 08:** Renewable Energy Generation Forecasting  

---

## Project Overview
This project develops a **Universal Multi-Region Hybrid Solar & Wind Power Forecasting System** using deep sequence neural networks in **PyTorch** (`MLP`, `LSTM`, and `GRU`) and an interactive **Streamlit** dashboard.

Unlike traditional models locked to a single power plant's megawatt (MW) scale, our models predict normalized **Solar Capacity Factor (0–100%)** and **Wind Capacity Factor (0–100%)** from a 24-hour sliding window of 19 universal meteorological, thermodynamic, cyclical temporal ($\sin/\cos$), and causal autoregressive lag features—dynamically scaling to **any geographic region and any installed MW capacity**.

---

## Summary of Test Set Results (230 MW Solar + 240 MW Wind Reference Grid)

| Model Architecture | Solar MAE (MW) | Solar RMSE (MW) | Wind MAE (MW) | Wind RMSE (MW) | Hybrid MAE (MW) | Hybrid RMSE (MW) | Hybrid $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Baseline ($t-24$)** | 7.00 | 15.45 | 85.28 | 109.35 | 86.62 | 110.15 | -0.7479 |
| **Naive Baseline ($t-1$)** | 5.72 | 10.97 | 16.34 | 26.96 | 18.48 | 28.44 | 0.8835 |
| **PyTorch MLP** | 2.88 | 5.62 | 6.86 | 10.36 | 7.80 | 11.66 | 0.9804 |
| **PyTorch LSTM (2-Layer)** | 1.98 | 4.91 | 5.93 | 9.47 | 6.74 | 10.58 | 0.9839 |
| **PyTorch GRU (Champion)** | **1.97** | **4.80** | **5.86** | **9.37** | **6.62** | **10.45** | **0.9843** |

---

## Repository Structure
```text
Neural Networks/
├── app.py                          # Interactive 4-tab Universal Streamlit Web Dashboard
├── requirements.txt                # Reproducible Python dependencies
├── README.md                       # Instructions, results & team contribution table
├── data/
│   └── renewable_hybrid_dataset.csv # 8,784 hourly weather & hybrid power records (Open-Meteo CC-BY 4.0)
├── models/
│   ├── scaler.pkl                  # StandardScaler fitted strictly on the 70% training split
│   ├── mlp_forecaster.pt           # Trained PyTorch MLP weights
│   ├── lstm_forecaster.pt          # Trained PyTorch 2-Layer LSTM weights
│   └── gru_forecaster.pt           # Trained PyTorch 2-Layer GRU weights
├── outputs/
│   ├── evaluation_summary.json     # Full metrics, loss histories & failure case metadata
│   ├── test_predictions.csv        # Test set predictions across all 5 models
│   ├── learning_curves.png         # Train vs. Validation MSE loss curves
│   ├── forecast_comparison.png     # 7-day Solar & Wind forecast comparison plot
│   ├── metrics_comparison.png      # Model MAE & RMSE bar chart
│   └── failure_cases.png           # 3 specific failure case plots with root-cause annotations
├── docs/
│   ├── Technical_Report.pdf        # Ready-to-submit PDF Technical Report
│   ├── Technical_Report.docx       # Editable Word Technical Report
│   ├── Technical_Report.md         # Markdown Technical Report
│   ├── Innovation_Brief.pdf        # Ready-to-submit 1-Page Innovation Brief (PDF)
│   ├── Innovation_Brief.docx       # Editable 1-Page Innovation Brief (Word)
│   ├── Innovation_Brief.md         # Markdown 1-Page Innovation Brief
│   ├── Presentation_Slides.pdf     # 12-Slide Presentation deck (PDF)
│   ├── Presentation_Slides.pptx    # 12-Slide PowerPoint Presentation with speaker notes
│   └── Presentation_Script_and_QA.md # Spoken presentation script & defense Q&A for all 3 members
└── src/
    ├── data_loader.py              # Open-Meteo archive/live APIs, cyclical features & 70/15/15 split
    ├── models.py                   # PyTorch MLPForecaster, LSTMForecaster, and GRUForecaster
    ├── train_evaluate.py           # Full training loop, evaluation metrics & plot generation
    └── export_deliverables.py      # Automated PDF, DOCX, and PPTX document builder
```

---

## How to Run (Reproducible Instructions)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Streamlit Dashboard
All models are already trained and saved in `models/`. To open the web dashboard:
```bash
python -m streamlit run app.py
```
Or on Windows:
```cmd
run_dashboard.bat
```

### 3. Re-Train Models & Regenerate Deliverables (Optional)
```bash
python -m src.train_evaluate
python -m src.export_deliverables
```

---

## Team Member Contributions

| Team Member | Role | Responsibilities & Modules |
| :--- | :--- | :--- |
| **Nuran Yusifov** | Deep Learning Lead (LSTM & GRU Architecture) | Designed `LSTMForecaster` and `GRUForecaster` in `src/models.py`; implemented universal Capacity Factor normalization; tuned hyperparameters (`AdamW`, `ReduceLROnPlateau`, early stopping). |
| **Ayshe Kerimova** | Data & Baseline Engineer | Built `src/data_loader.py`; integrated Open-Meteo historical/live APIs; created cyclical encodings ($\sin/\cos$) and causal lags; enforced leak-free 70/15/15 chronological split; built Naive baselines and `MLPForecaster`. |
| **Zehra Alizade** | Evaluation, Failure Cases & Dashboard Lead | Built `src/train_evaluate.py` evaluation & plotting pipeline; analyzed the 3 failure cases; developed the multi-region Streamlit dashboard (`app.py`); authored the Innovation Brief. |
