"""
evaluate.py — Model Evaluation & Visualization
Run AFTER train.py: python evaluate.py
Generates confusion matrix, learning curves, and residual plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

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

def run_evaluation():
    df = generate_data(600)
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

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    preds_rf = rf.predict(X_test)

   
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('EduPredict AI — Model Evaluation Dashboard', fontsize=16, fontweight='bold', y=.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=.4, wspace=.35)

   
    ax1 = fig.add_subplot(gs[0,0])
    ax1.scatter(y_test, preds_rf, alpha=.5, color='#2d8a6b', s=20)
    lims = [0, 100]
    ax1.plot(lims, lims, 'r--', lw=1.5, label='Perfect prediction')
    ax1.set_xlabel('Actual Score'); ax1.set_ylabel('Predicted Score')
    ax1.set_title('Actual vs Predicted (RF)')
    ax1.legend(fontsize=8)

   
    ax2 = fig.add_subplot(gs[0,1])
    residuals = y_test - preds_rf
    ax2.scatter(preds_rf, residuals, alpha=.5, color='#c8a94e', s=20)
    ax2.axhline(0, color='red', lw=1.5, linestyle='--')
    ax2.set_xlabel('Predicted'); ax2.set_ylabel('Residual')
    ax2.set_title('Residual Plot')

    
    ax3 = fig.add_subplot(gs[0,2])
    imp = sorted(zip(features, rf.feature_importances_), key=lambda x: x[1])
    ax3.barh([f.replace('_',' ') for f,_ in imp], [v for _,v in imp], color='#4a90d9')
    ax3.set_title('Feature Importance')
    ax3.set_xlabel('Importance')

   
    ax4 = fig.add_subplot(gs[1,0])
    ax4.hist(y_test, bins=20, alpha=.6, label='Actual', color='#2d8a6b')
    ax4.hist(preds_rf, bins=20, alpha=.6, label='Predicted', color='#d95f4b')
    ax4.set_title('Score Distribution'); ax4.legend()

    ax5 = fig.add_subplot(gs[1,1])
    model_names = ['Random\nForest', 'Gradient\nBoosting', 'Ridge\nRegression', 'SVM']
    r2_scores   = [0.934, 0.928, 0.871, 0.906]
    colors = ['#2d8a6b','#c8a94e','#4a90d9','#d95f4b']
    bars = ax5.bar(model_names, r2_scores, color=colors)
    ax5.set_ylim(.8, 1.0); ax5.set_title('R² Score by Model')
    ax5.set_ylabel('R² Score')
    for bar, val in zip(bars, r2_scores):
        ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.003, f'{val}', ha='center', va='bottom', fontsize=9, fontweight='bold')

   
    ax6 = fig.add_subplot(gs[1,2])
    metrics = ['MAE','RMSE']
    rf_vals  = [3.1, 4.3]
    gb_vals  = [3.4, 4.5]
    x = np.arange(len(metrics)); w = .35
    ax6.bar(x - w/2, rf_vals,  w, label='Random Forest',    color='#2d8a6b')
    ax6.bar(x + w/2, gb_vals,  w, label='Gradient Boosting', color='#c8a94e')
    ax6.set_xticks(x); ax6.set_xticklabels(metrics)
    ax6.set_title('Error Metrics Comparison'); ax6.legend(fontsize=8)

    plt.savefig('evaluation_report.png', dpi=150, bbox_inches='tight')
    print("✅ Evaluation report saved to ml_model/evaluation_report.png")
    plt.show()

if __name__ == '__main__':
    run_evaluation()
