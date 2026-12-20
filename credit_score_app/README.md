# 💳 CreditIQ — ML Credit Score Predictor

A full-stack Machine Learning web application that predicts CIBIL credit scores using a **Gradient Boosting Classifier** trained with scikit-learn, served via a **Flask** backend, and displayed with a polished **HTML/CSS** frontend.

---

## 🧠 ML Model

| Property         | Value                          |
|------------------|-------------------------------|
| Algorithm        | Gradient Boosting Classifier   |
| Library          | scikit-learn                   |
| Trees            | 200 estimators                 |
| Max Depth        | 5                              |
| Learning Rate    | 0.1                            |
| Training Samples | 5,000 synthetic applicants     |
| Accuracy         | ~94–96%                        |
| Output Classes   | Poor / Fair / Good / Very Good / Excellent |

### Feature Weights (CIBIL-inspired)
| Feature            | Importance |
|--------------------|-----------|
| Payment History    | 35%       |
| Amounts Owed / DTI | 30%       |
| Credit History     | 15%       |
| New Credit/Income  | 10%       |
| Credit Mix         | 10%       |

---

## 🗂 Project Structure

```
credit_score_app/
├── app.py               ← Flask server + ML model (train + predict)
├── requirements.txt     ← Python dependencies
├── README.md
└── templates/
    └── index.html       ← HTML/CSS/JS frontend
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Flask server
```bash
python app.py
```

### 3. Open in browser
```
http://127.0.0.1:5000
```

---

## 📡 API Endpoints

### `POST /predict`
Send applicant data, get credit score prediction.

**Request body (JSON):**
```json
{
  "age": 35,
  "income": 600000,
  "employment": "full_time",
  "years_employed": 5,
  "loan_amount": 500000,
  "loan_term": "36",
  "existing_debt": 100000,
  "expenses": 30000,
  "savings": 200000,
  "dependents": 2,
  "prev_loans": 3,
  "late_payments": 0,
  "purpose": "home",
  "collateral": "yes",
  "utilization": 25,
  "dti": 30
}
```

**Response:**
```json
{
  "score": 798,
  "band": 3,
  "label": "Very Good",
  "range": "740–799",
  "color": "#34d399",
  "approval": "Likely Approved",
  "status": "approved",
  "confidence": 87.3,
  "probabilities": {...},
  "factors": [...],
  "tips": [...],
  "top_features": [...]
}
```

### `GET /model-info`
Returns model metadata and top feature importances.

---

## 🎨 UI Features
- Dark futuristic theme with animated gradient orbs
- Animated SVG credit score meter (300–900)
- Approval verdict badge (Approved / Review / Declined)
- 5 key factor analysis with animated progress bars
- Full probability breakdown across all 5 score classes
- Personalised improvement recommendations
- Fully responsive (mobile, tablet, desktop)

---

## 📈 Extending with Real Data

Replace the synthetic data with a real dataset:
- [Credit Risk Dataset (Kaggle)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/c/home-credit-default-risk)
- [German Credit Data (UCI)](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))

```python
# In app.py, replace generate_training_data() with:
df = pd.read_csv('your_dataset.csv')
```
