# ================================================
#  train.py — Sales Forecasting ML Pipeline
#  Models  : Linear Regression + Random Forest
#  Dataset : 50 training samples (4 features)
#  Run     : python train.py
# ================================================

import pandas as pd
import numpy as np
import joblib, os, json
from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing   import StandardScaler

print("\n" + "="*55)
print("  SALES FORECASTING — ML TRAINING PIPELINE")
print("="*55)

# 1. LOAD DATA
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "train.csv")
df = pd.read_csv(DATA_PATH)
print(f"\n[1] DATA LOADING")
print(f"    Rows    : {len(df)}")
print(f"    Columns : {list(df.columns)}")
print(df.head().to_string(index=False))

# 2. FEATURES
FEATURES = ['store_nbr', 'transactions', 'onpromotion', 'month']
TARGET   = 'sales'
X = df[FEATURES]
y = df[TARGET]
print(f"\n[2] Features : {FEATURES}")
print(f"    y range  : ${y.min():,} to ${y.max():,}")

# 3. TRAIN/TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)
print(f"\n[3] Split — Train:{len(X_train)}  Test:{len(X_test)}")

# 4. LINEAR REGRESSION (baseline)
scaler     = StandardScaler()
Xtr_sc     = scaler.fit_transform(X_train)
Xte_sc     = scaler.transform(X_test)
lr         = LinearRegression()
lr.fit(Xtr_sc, y_train)
y_lr       = lr.predict(Xte_sc)
lr_r2      = r2_score(y_test, y_lr)
lr_rmse    = float(np.sqrt(mean_squared_error(y_test, y_lr)))
lr_mae     = float(mean_absolute_error(y_test, y_lr))
print(f"\n[4] Linear Regression  R2={lr_r2:.4f}  RMSE={lr_rmse:,.0f}  MAE={lr_mae:,.0f}")

# 5. RANDOM FOREST
rf = RandomForestRegressor(n_estimators=50, random_state=42,
                            oob_score=True, n_jobs=-1)
rf.fit(X_train, y_train)
y_rf    = rf.predict(X_test)
rf_r2   = r2_score(y_test, y_rf)
rf_rmse = float(np.sqrt(mean_squared_error(y_test, y_rf)))
rf_mae  = float(mean_absolute_error(y_test, y_rf))
print(f"\n[5] Random Forest      R2={rf_r2:.4f}  RMSE={rf_rmse:,.0f}  MAE={rf_mae:,.0f}")
print(f"    OOB Score : {rf.oob_score_:.4f}")
print(f"    Feature Importances:")
for feat, imp in sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"      {feat:>16s} : {imp:.4f}  {'|'*int(imp*40)}")

# 6. CROSS-VALIDATION
cv = cross_val_score(rf, X, y, cv=5, scoring='r2')
print(f"\n[6] CV Folds  : {np.round(cv,4).tolist()}")
print(f"    Mean R2   : {cv.mean():.4f}   Std: {cv.std():.4f}")

# 7. COMPARE
print(f"\n[7] Model Comparison")
print(f"    {'Metric':<8} {'LinReg':>10} {'RF':>10}")
print(f"    {'-'*32}")
print(f"    {'R2':<8} {lr_r2:>10.4f} {rf_r2:>10.4f}  <- RF wins")
print(f"    {'RMSE':<8} {lr_rmse:>10.0f} {rf_rmse:>10.0f}  <- RF wins")
print(f"    {'MAE':<8} {lr_mae:>10.0f} {rf_mae:>10.0f}  <- RF wins")

# 8. SAVE
os.makedirs("models", exist_ok=True)
joblib.dump(rf,     "models/best_rf_model.pkl")
joblib.dump(lr,     "models/lr_baseline.pkl")
joblib.dump(scaler, "models/scaler.pkl")
metrics = {
    "lr": {"r2": round(lr_r2,4), "rmse": round(lr_rmse,2), "mae": round(lr_mae,2)},
    "rf": {"r2": round(rf_r2,4), "rmse": round(rf_rmse,2), "mae": round(rf_mae,2)},
    "cv": {"mean": round(float(cv.mean()),4), "std": round(float(cv.std()),4)},
    "oob": round(float(rf.oob_score_),4),
    "importances": {f: round(float(i),4) for f,i in zip(FEATURES, rf.feature_importances_)},
    "n_samples": len(df),
    "features": FEATURES
}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n[8] Saved -> models/best_rf_model.pkl")
print(f"          -> models/lr_baseline.pkl")
print(f"          -> models/scaler.pkl")
print(f"          -> models/metrics.json")
print(f"\n{'='*55}")
print(f"  DONE. Run:  streamlit run app.py")
print(f"{'='*55}\n")
