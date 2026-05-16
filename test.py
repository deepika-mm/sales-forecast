# ================================================
#  test.py — Unit Test Suite
#  Sales Forecasting ML Project
#  Run: python test.py
# ================================================

import os, sys, json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

passed = 0
failed = 0
total  = 0
FEATURES = ['store_nbr','transactions','onpromotion','month']

def test(name, condition, detail=""):
    global passed, failed, total
    total += 1
    status = "PASS" if condition else "FAIL"
    icon   = "✔" if condition else "✘"
    if condition: passed += 1
    else:         failed += 1
    print(f"  {icon} {status}  [{total:02d}] {name}")
    if detail: print(f"          => {detail}")

print("\n" + "="*55)
print("  SALES FORECASTING — TEST SUITE")
print("="*55)

# GROUP 1: Files exist
print("\n-- Group 1: File Existence --")
test("data/train.csv exists",          os.path.exists("data/train.csv"))
test("models/best_rf_model.pkl",       os.path.exists("models/best_rf_model.pkl"))
test("models/lr_baseline.pkl",         os.path.exists("models/lr_baseline.pkl"))
test("models/scaler.pkl",              os.path.exists("models/scaler.pkl"))
test("models/metrics.json",            os.path.exists("models/metrics.json"))

# GROUP 2: Data checks
print("\n-- Group 2: Data Validation --")
df = pd.read_csv("data/train.csv")
test("Dataset = 50 rows",              len(df) == 50,            f"Found {len(df)}")
test("Has 5 columns",                  df.shape[1] == 5,         f"Found {df.shape[1]}")
test("No missing values",              df.isnull().sum().sum()==0)
test("store_nbr in 1-54",             df['store_nbr'].between(1,54).all())
test("transactions > 0",              (df['transactions']>0).all())
test("onpromotion >= 0",              (df['onpromotion']>=0).all())
test("month in 1-12",                  df['month'].between(1,12).all())
test("sales > 0",                      (df['sales']>0).all())
test("sales min >= $18,000",           df['sales'].min()>=18000,  f"min=${df['sales'].min():,}")
test("sales max <= $65,000",           df['sales'].max()<=65000,  f"max=${df['sales'].max():,}")

# GROUP 3: Model loading
print("\n-- Group 3: Model Loading --")
try:
    rf     = joblib.load("models/best_rf_model.pkl")
    lr     = joblib.load("models/lr_baseline.pkl")
    scaler = joblib.load("models/scaler.pkl")
    test("RF loads OK",                True)
    test("LR loads OK",                True)
    test("Scaler loads OK",            True)
    test("RF has 50 estimators",       rf.n_estimators==50,  f"n_estimators={rf.n_estimators}")
    test("RF is fitted",               hasattr(rf,'estimators_'))
    test("LR is fitted",               hasattr(lr,'coef_'))
except Exception as e:
    test("Models load", False, str(e))
    sys.exit(1)

# GROUP 4: Predictions
print("\n-- Group 4: Prediction Output --")
try:
    s1     = pd.DataFrame([[1,1200,5,1]], columns=FEATURES)
    pred1  = rf.predict(s1)[0]
    test("Prediction returns number",   isinstance(pred1,(float,int,np.floating)))
    test("Prediction > 0",              pred1 > 0,              f"${pred1:,.2f}")
    test("Prediction in $5K-$100K",     5000 < pred1 < 100000,  f"${pred1:,.2f}")

    high = rf.predict(pd.DataFrame([[54,4500,45,12]],columns=FEATURES))[0]
    low  = rf.predict(pd.DataFrame([[1, 1100, 3, 1]],columns=FEATURES))[0]
    test("High store > low store",      high > low,  f"${high:,.0f} > ${low:,.0f}")

    dec = rf.predict(pd.DataFrame([[25,2500,15,12]],columns=FEATURES))[0]
    jan = rf.predict(pd.DataFrame([[25,2500,15, 1]],columns=FEATURES))[0]
    test("December > January",          dec > jan,   f"Dec=${dec:,.0f}  Jan=${jan:,.0f}")

    ph  = rf.predict(pd.DataFrame([[20,2000,40,6]],columns=FEATURES))[0]
    pl  = rf.predict(pd.DataFrame([[20,2000, 5,6]],columns=FEATURES))[0]
    test("More promos => higher sales", ph > pl,     f"40p=${ph:,.0f}  5p=${pl:,.0f}")
except Exception as e:
    test("Prediction tests", False, str(e))

# GROUP 5: Accuracy
print("\n-- Group 5: Model Accuracy --")
try:
    X = df[FEATURES]; y = df['sales']
    preds = rf.predict(X)
    r2    = r2_score(y, preds)
    rmse  = float(np.sqrt(mean_squared_error(y, preds)))
    mae   = float(mean_absolute_error(y, preds))
    test("RF R2 > 0.90",               r2   > 0.90,   f"R2={r2:.4f}")
    test("RF RMSE < 5000",             rmse < 5000,   f"RMSE={rmse:,.0f}")
    test("RF MAE  < 4000",             mae  < 4000,   f"MAE={mae:,.0f}")

    with open("models/metrics.json") as f: m = json.load(f)
    test("metrics.json has rf key",    "rf" in m)
    test("metrics.json has lr key",    "lr" in m)
    test("Saved RF R2 > 0.90",         m['rf']['r2'] > 0.90, f"saved={m['rf']['r2']}")
except Exception as e:
    test("Accuracy tests", False, str(e))

# GROUP 6: Edge Cases
print("\n-- Group 6: Edge Cases --")
try:
    cases = [
        ("Store 1  Jan  promo=0",  [1,  1000,  0,  1]),
        ("Store 54 Dec  promo=50", [54, 4800, 50, 12]),
        ("Store 27 Jun  promo=25", [27, 2500, 25,  6]),
        ("Very low trans=100",     [5,   100,  2,  3]),
        ("Max promo store mid",    [30, 3000, 50,  8]),
    ]
    for label, vals in cases:
        p = rf.predict(pd.DataFrame([vals],columns=FEATURES))[0]
        test(f"Edge: {label}", p > 0, f"${p:,.2f}")
except Exception as e:
    test("Edge cases", False, str(e))

# SUMMARY
print(f"\n{'='*55}")
print(f"  RESULTS : {passed} passed  /  {failed} failed  /  {total} total")
print(f"  STATUS  : {'ALL TESTS PASSED' if failed==0 else str(failed)+' FAILED'}")
print(f"{'='*55}\n")
sys.exit(0 if failed==0 else 1)
