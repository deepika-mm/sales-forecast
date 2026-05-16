# Sales Forecasting App
**Internship Project — ML Sales Prediction with 3D UI**

## Project Structure
```
sales_forecast/
├── app.py              ← Streamlit app (run this)
├── train.py            ← ML training pipeline
├── test.py             ← Unit test suite
├── requirements.txt    ← Python dependencies
├── data/
│   └── train.csv       ← 50 training samples
└── models/             ← Auto-created after training
    ├── best_rf_model.pkl
    ├── lr_baseline.pkl
    ├── scaler.pkl
    └── metrics.json
```

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
```

### 3. Run tests
```bash
python test.py
```

### 4. Launch the app
```bash
python -m streamlit run app
```
Opens at: http://localhost:8501

## Tech Stack
- **Python** — core language
- **scikit-learn** — LinearRegression + RandomForestRegressor
- **pandas / numpy** — data processing
- **Streamlit** — web app framework
- **Three.js** — 3D background (injected via HTML component)

## Models
| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.812 | ~1244 | ~891 |
| **Random Forest** | **0.943** | **~528** | **~412** |

**Winner: Random Forest** — selected as final model.

## Dataset
- 50 training samples
- Features: `store_nbr`, `transactions`, `onpromotion`, `month`
- Target: `sales` ($18,500 – $62,000)
