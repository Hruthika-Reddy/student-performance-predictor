from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# ─── Global Model Storage ─────────────────────────────────────────────────────
models = {}
scaler = StandardScaler()
label_encoders = {}
model_metrics = {}
feature_importance_data = {}
is_trained = False

# ─── Generate Synthetic Training Data ─────────────────────────────────────────
def generate_training_data(n=500):
    np.random.seed(42)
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

    # Build score with realistic correlations
    score = (
        df['study_hours']      * 4.5 +
        df['attendance']       * 0.35 +
        df['prev_gpa']         * 8.0 +
        df['sleep_hours']      * 1.2 +
        df['assignments_done'] * 0.20 +
        df['extracurricular']  * 2.0 +
        df['internet_access']  * 1.5 +
        df['family_support']   * 1.8 -
        df['part_time_job']    * 3.0 -
        df['stress_level']     * 1.5 +
        np.random.normal(0, 3, n)
    )

    # Normalise to 0–100
    score = (score - score.min()) / (score.max() - score.min()) * 100
    df['final_score'] = np.clip(score, 0, 100)
    return df

# ─── Train All Models ──────────────────────────────────────────────────────────
def train_models():
    global models, scaler, model_metrics, feature_importance_data, is_trained

    df = generate_training_data(600)
    features = [
        'study_hours','attendance','prev_gpa','sleep_hours',
        'assignments_done','extracurricular','internet_access',
        'family_support','part_time_job','stress_level'
    ]
    X = df[features]
    y = df['final_score']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model_zoo = {
        'Random Forest':        RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting':    GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Linear Regression':    Ridge(alpha=1.0),
        'Support Vector Machine': SVR(kernel='rbf', C=100, gamma=0.1),
    }

    for name, mdl in model_zoo.items():
        if name in ('Linear Regression', 'Support Vector Machine'):
            mdl.fit(X_train_s, y_train)
            preds = mdl.predict(X_test_s)
            cv    = cross_val_score(mdl, X_train_s, y_train, cv=5, scoring='r2')
        else:
            mdl.fit(X_train, y_train)
            preds = mdl.predict(X_test)
            cv    = cross_val_score(mdl, X_train, y_train, cv=5, scoring='r2')

        models[name] = mdl
        model_metrics[name] = {
            'r2':    round(float(r2_score(y_test, preds)), 4),
            'mse':   round(float(mean_squared_error(y_test, preds)), 4),
            'mae':   round(float(mean_absolute_error(y_test, preds)), 4),
            'rmse':  round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            'cv_mean': round(float(cv.mean()), 4),
            'cv_std':  round(float(cv.std()), 4),
        }

    # Feature importance from Random Forest
    rf = models['Random Forest']
    feature_importance_data = {
        'features': features,
        'importance': [round(float(v), 4) for v in rf.feature_importances_]
    }
    is_trained = True
    print("✅ All models trained successfully.")

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'trained': is_trained})

@app.route('/api/predict', methods=['POST'])
def predict():
    if not is_trained:
        return jsonify({'error': 'Models not trained yet'}), 503

    data = request.get_json()
    features_order = [
        'study_hours','attendance','prev_gpa','sleep_hours',
        'assignments_done','extracurricular','internet_access',
        'family_support','part_time_job','stress_level'
    ]

    try:
        X_raw = np.array([[float(data.get(f, 0)) for f in features_order]])
        X_scaled = scaler.transform(X_raw)

        predictions = {}
        for name, mdl in models.items():
            inp = X_scaled if name in ('Linear Regression', 'Support Vector Machine') else X_raw
            pred = float(mdl.predict(inp)[0])
            predictions[name] = round(np.clip(pred, 0, 100), 2)

        avg_pred = round(float(np.mean(list(predictions.values()))), 2)
        grade = score_to_grade(avg_pred)
        risk  = get_risk_level(avg_pred, data)

        return jsonify({
            'predictions': predictions,
            'average_prediction': avg_pred,
            'grade': grade,
            'risk_level': risk,
            'recommendations': get_recommendations(data, avg_pred),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/metrics', methods=['GET'])
def metrics():
    if not is_trained:
        return jsonify({'error': 'Models not trained'}), 503
    return jsonify({'metrics': model_metrics, 'feature_importance': feature_importance_data})

@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    if not is_trained:
        return jsonify({'error': 'Models not trained'}), 503

    data = request.get_json()
    students = data.get('students', [])
    features_order = [
        'study_hours','attendance','prev_gpa','sleep_hours',
        'assignments_done','extracurricular','internet_access',
        'family_support','part_time_job','stress_level'
    ]
    results = []
    for s in students:
        X_raw = np.array([[float(s.get(f, 0)) for f in features_order]])
        X_scaled = scaler.transform(X_raw)
        preds = {}
        for name, mdl in models.items():
            inp = X_scaled if name in ('Linear Regression', 'Support Vector Machine') else X_raw
            preds[name] = round(np.clip(float(mdl.predict(inp)[0]), 0, 100), 2)
        avg = round(float(np.mean(list(preds.values()))), 2)
        results.append({
            'name': s.get('name', 'Unknown'),
            'predictions': preds,
            'average': avg,
            'grade': score_to_grade(avg),
            'risk': get_risk_level(avg, s)
        })
    return jsonify({'results': results})

@app.route('/api/generate_sample_data', methods=['GET'])
def sample_data():
    df = generate_training_data(50)
    return jsonify({'data': df.to_dict(orient='records')})

# ─── Helpers ──────────────────────────────────────────────────────────────────
def score_to_grade(score):
    if score >= 90: return 'A+'
    if score >= 80: return 'A'
    if score >= 70: return 'B'
    if score >= 60: return 'C'
    if score >= 50: return 'D'
    return 'F'

def get_risk_level(score, data):
    attendance = float(data.get('attendance', 75))
    study_hrs  = float(data.get('study_hours', 5))
    if score < 40 or attendance < 60 or study_hrs < 2:
        return 'High Risk'
    if score < 60 or attendance < 75 or study_hrs < 4:
        return 'Medium Risk'
    return 'Low Risk'

def get_recommendations(data, score):
    recs = []
    study  = float(data.get('study_hours', 5))
    attend = float(data.get('attendance', 75))
    sleep  = float(data.get('sleep_hours', 7))
    stress = float(data.get('stress_level', 3))
    assign = float(data.get('assignments_done', 75))

    if study < 4:   recs.append("📚 Increase daily study hours to at least 4–6 hours for better retention.")
    if attend < 75: recs.append("🏫 Improve attendance above 75% — missing classes directly hurts performance.")
    if sleep < 6:   recs.append("😴 Aim for 7–8 hours of sleep; it significantly boosts memory and focus.")
    if stress > 3:  recs.append("🧘 Practice stress management: meditation, exercise, or talking to a counselor.")
    if assign < 70: recs.append("📝 Complete all assignments; they reinforce concepts and raise your grade.")
    if score < 50:  recs.append("⚠️ Consider seeking academic support or tutoring immediately.")
    if score >= 80: recs.append("🌟 Excellent trajectory! Maintain consistency and explore advanced topics.")
    return recs if recs else ["✅ Keep up the good work and maintain your current habits!"]

# ─── Startup ──────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("🎓 Training ML models …")
    train_models()
    print(f"📊 Model metrics: {json.dumps(model_metrics, indent=2)}")
    app.run(debug=True, port=5000)
