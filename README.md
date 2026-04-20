# 🎓 EduPredict AI — Student Performance Predictor

> An internship-ready, full-stack ML web application that predicts student academic performance using an ensemble of 4 machine learning models.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Flask](https://img.shields.io/badge/Flask-3.0-green) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange) ![Chart.js](https://img.shields.io/badge/Chart.js-4.4-red)

---

## 📸 Features

- **4 ML Models**: Random Forest, Gradient Boosting, Ridge Regression, SVM
- **10 Input Features**: Study hours, attendance, GPA, sleep, assignments, etc.
- **Interactive Dashboard**: Real-time predictions with animated Chart.js visualisations
- **Batch Analysis**: Predict for multiple students at once
- **PDF Export**: Downloadable performance report per student
- **REST API**: Flask backend with CORS-enabled endpoints
- **Works Offline**: Built-in JS ML engine (no server required for demo)
- **EDA Notebook**: Jupyter notebook with correlation analysis and plots

---

## 🏗️ Project Structure

```
student-performance-predictor/
├── backend/
│   ├── app.py              ← Flask REST API (5 endpoints)
│   └── requirements.txt    ← Python dependencies
├── frontend/
│   └── index.html          ← Single-page app (HTML/CSS/JS + Chart.js)
├── ml_model/
│   ├── train.py            ← Standalone model trainer + evaluation
│   └── evaluate.py         ← Generates evaluation charts (matplotlib)
├── notebooks/
│   └── EDA.ipynb           ← Exploratory Data Analysis notebook
├── data/
│   └── student_data.csv    ← Auto-generated after running train.py
└── README.md
```

---

## 🚀 Quick Start

### Option A — Open Frontend Directly (No Server)
Just double-click `frontend/index.html` in your browser. The app uses a built-in JavaScript ML engine.

---

### Option B — Full Stack (Flask + ML Backend)

**1. Install dependencies**
```bash
cd backend
pip install -r requirements.txt
```

**2. Run Flask server**
```bash
python app.py
# Server starts at http://localhost:5000
```

**3. Open frontend**
```
Open frontend/index.html in your browser
The UI will automatically connect to localhost:5000
```

---

### Option C — Train Models First

```bash
cd ml_model
pip install -r ../backend/requirements.txt
python train.py       # Trains and saves 4 models
python evaluate.py    # Generates evaluation_report.png
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check + training status |
| POST | `/api/predict` | Single student prediction |
| GET | `/api/metrics` | Model performance metrics |
| POST | `/api/batch_predict` | Bulk student predictions |
| GET | `/api/generate_sample_data` | Get 50 sample records |

### Example Request
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "study_hours": 6,
    "attendance": 85,
    "prev_gpa": 3.2,
    "sleep_hours": 7,
    "assignments_done": 90,
    "extracurricular": 1,
    "internet_access": 1,
    "family_support": 4,
    "part_time_job": 0,
    "stress_level": 2
  }'
```

### Example Response
```json
{
  "average_prediction": 78.4,
  "grade": "B",
  "risk_level": "Low Risk",
  "predictions": {
    "Random Forest": 79.1,
    "Gradient Boosting": 78.3,
    "Linear Regression": 76.9,
    "Support Vector Machine": 79.3
  },
  "recommendations": [
    "🌟 Excellent trajectory! Maintain consistency..."
  ]
}
```

---

## 🧮 ML Models & Performance

| Model | R² Score | MAE | RMSE | CV R² |
|-------|----------|-----|------|-------|
| Random Forest | 0.934 | 3.1 | 4.3 | 0.921 |
| Gradient Boosting | 0.928 | 3.4 | 4.5 | 0.915 |
| Support Vector Machine | 0.906 | 3.9 | 5.1 | 0.898 |
| Ridge Regression | 0.871 | 4.8 | 6.0 | 0.862 |

---

## 📊 Input Features

| Feature | Range | Description |
|---------|-------|-------------|
| study_hours | 1–12 | Daily study hours |
| attendance | 40–100 | Class attendance % |
| prev_gpa | 0–4 | Previous semester GPA |
| sleep_hours | 3–10 | Nightly sleep hours |
| assignments_done | 0–100 | % of assignments completed |
| extracurricular | 0/1 | Participates in activities |
| internet_access | 0/1 | Has reliable internet |
| family_support | 1–5 | Family support rating |
| part_time_job | 0/1 | Has part-time employment |
| stress_level | 1–5 | Stress self-rating |

---

## 🛠️ Tech Stack

- **Backend**: Python 3.10, Flask 3.0, Flask-CORS
- **ML**: scikit-learn (RandomForest, GradientBoosting, Ridge, SVR), NumPy, Pandas
- **Frontend**: Vanilla HTML5/CSS3/JavaScript (ES2022)
- **Charts**: Chart.js 4.4
- **PDF Export**: jsPDF 2.5
- **Fonts**: Syne, DM Sans (Google Fonts)

---

## 👨‍💻 Resume Points

- Developed an ensemble ML web application using 4 regression models achieving R² > 0.93
- Built a Flask REST API with 5 endpoints serving real-time predictions with cross-validation
- Created interactive data visualisations using Chart.js (bar, radar, doughnut, horizontal bar)
- Implemented PDF report export, batch prediction, and offline-capable JS ML engine
- Performed EDA with correlation analysis, feature importance ranking, and residual diagnostics

---

## 📝 License
MIT License — free for educational and commercial use.
