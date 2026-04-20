"""
train.py — Standalone Model Trainer
Run: python train.py
Trains 4 ML models, saves them with joblib, and prints evaluation report.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import json
import os

np.random.seed(42)

# ── Generate Data ──────────────────────────────────────────────────────────────
def generate_data(n=600):
    data = {
        'study_hours':      np.random.uniform(1, 10, n),
        'attendance':       np.random.uniform(50, 100, n),
        'prev_gpa':         np.random.uniform(2.0, 4.0, n),
        'sleep_hours':      np.random.uniform(4, 9, n),
        'assignments_done': np.random.uniform(40, 100, n),
        'extracurricular':  np.random.randint(0, 2, n).astype(float),
        'internet_access':  np.random.randint(0, 2, n).astype(float),
        'family_support':   np.random.randint(1, 6, n).astype(float),
        'part_time_job':    np.random.randint(0, 2, n).astype(float),
        'stress_level':     np.random.randint(1, 6, n).astype(float),
    }
    df = pd.DataFrame(data)
    score = (
        df['study_hours'] * 4.5 + df['attendance'] * 0.35 +
        df['prev_gpa'] * 8.0 + df['sleep_hours'] * 1.2 +
        df['assignments_done'] * 0.20 + df['extracurricular'] * 2.0 +
        df['internet_access'] * 1.5 + df['family_support'] * 1.8 -
        df['part_time_job'] * 3.0 - df['stress_level'] * 1.5 +
        np.random.normal(0, 3, n)
    )
    score = (score - score.min()) / (score.max() - score.min()) * 100
    df['final_score'] = np.clip(score, 0, 100)
    return df

# ── Train & Evaluate ───────────────────────────────────────────────────────────
def train_and_evaluate():
    print("=" * 60)
    print("  EduPredict AI — Model Training Pipeline")
    print("=" * 60)

    df = generate_data(600)
    os.makedirs('../data', exist_ok=True)
    df.to_csv('../data/student_data.csv', index=False)
    print(f"\n✅ Generated {len(df)} training samples → saved to data/student_data.csv")

    features = [
        'study_hours', 'attendance', 'prev_gpa', 'sleep_hours',
        'assignments_done', 'extracurricular', 'internet_access',
        'family_support', 'part_time_job', 'stress_level'
    ]
    X, y = df[features], df['final_score']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        'Random Forest':         RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting':     GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Ridge Regression':      Ridge(alpha=1.0),
        'Support Vector Machine': SVR(kernel='rbf', C=100, gamma=0.1),
    }

    print("\n📊 Training Results:")
    print(f"{'Model':<28} {'R²':>8} {'MAE':>8} {'RMSE':>8} {'CV R²':>10}")
    print("-" * 66)

    all_metrics = {}
    for name, model in models.items():
        use_scaled = name in ('Ridge Regression', 'Support Vector Machine')
        X_tr = X_train_s if use_scaled else X_train
        X_te = X_test_s  if use_scaled else X_test

        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        cv_scores = cross_val_score(model, X_tr, y_train, cv=5, scoring='r2')

        r2   = r2_score(y_test, preds)
        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        all_metrics[name] = {'r2': round(r2,4), 'mae': round(mae,4), 'rmse': round(rmse,4), 'cv_mean': round(cv_scores.mean(),4)}
        print(f"{name:<28} {r2:>8.4f} {mae:>8.2f} {rmse:>8.2f} {cv_scores.mean():>10.4f}")

    # Save
    os.makedirs('saved_models', exist_ok=True)
    for name, model in models.items():
        fname = name.lower().replace(' ','_')
        joblib.dump(model, f'saved_models/{fname}.pkl')
    joblib.dump(scaler, 'saved_models/scaler.pkl')

    with open('saved_models/metrics.json','w') as f:
        json.dump(all_metrics, f, indent=2)

    best = max(all_metrics.items(), key=lambda x: x[1]['r2'])
    print(f"\n🏆 Best Model: {best[0]} (R² = {best[1]['r2']})")
    print(f"\n✅ Models saved to ml_model/saved_models/")

    # Feature importance
    rf = models['Random Forest']
    print("\n📈 Feature Importance (Random Forest):")
    for feat, imp in sorted(zip(features, rf.feature_importances_), key=lambda x: -x[1]):
        bar = '█' * int(imp * 100)
        print(f"  {feat:<22} {imp:.4f}  {bar}")

if __name__ == '__main__':
    train_and_evaluate()
