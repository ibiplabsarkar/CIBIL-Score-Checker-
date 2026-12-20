"""
CreditIQ - Credit Score Predictor
ML Backend using scikit-learn + Flask 
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import json
import warnings
warnings.filterwarnings('ignore')
 
app = Flask(__name__)

# ─── Generate Synthetic Training Data ──────────────────────────────────────────
def generate_training_data(n=5000):
    np.random.seed(42)
    data = []

    for _ in range(n):
        age              = np.random.randint(21, 70)
        income           = np.random.choice([
                               np.random.randint(80000,  250000),
                               np.random.randint(250000, 700000),
                               np.random.randint(700000, 2500000)
                           ], p=[0.3, 0.5, 0.2])
        employment       = np.random.choice(['full_time','part_time','self_employed','unemployed','retired'],
                                            p=[0.55,0.10,0.20,0.08,0.07])
        years_employed   = max(0, np.random.randint(0, 25) if employment != 'unemployed' else 0)
        loan_amount      = np.random.randint(50000, 3000000)
        loan_term        = np.random.choice([12, 24, 36, 48, 60, 84])
        existing_debt    = np.random.randint(0, int(income * 1.5))
        expenses         = np.random.randint(int(income * 0.1), int(income * 0.6))
        savings          = np.random.randint(0, int(income * 3))
        dependents       = np.random.randint(0, 6)
        prev_loans       = np.random.randint(0, 10)
        late_payments    = np.random.choice([0,1,2,3,4,5], p=[0.55,0.20,0.12,0.07,0.04,0.02])
        utilization      = np.random.randint(0, 101)
        dti              = min(100, int((existing_debt / (income / 12 + 1)) * 100))
        collateral       = np.random.choice([1, 0], p=[0.45, 0.55])
        purpose_enc      = np.random.randint(0, 6)

        # Score calculation (ground truth)
        score = 300
        score += 210 * (1.0 if late_payments == 0 else 0.6 if late_payments == 1 else 0.3 if late_payments <= 3 else 0.1)
        score += 180 * max(0, 1 - dti / 100)
        score += 90  * min(prev_loans / 8, 1.0)
        inc_norm = min(income / 2000000, 1.0)
        emp_w    = {'full_time':1.0,'self_employed':0.8,'part_time':0.65,'retired':0.75,'unemployed':0.2}[employment]
        score += 60  * inc_norm * emp_w
        sav_ratio = min(savings / (income + 1), 3) / 3
        loan_ratio = min(loan_amount / (income + 1), 10) / 10
        score += 60  * (sav_ratio * 0.5 + (1 - loan_ratio) * 0.3 + collateral * 0.2)
        util_pen = 1.0 if utilization < 30 else 0.7 if utilization < 60 else 0.4
        score   *= util_pen
        score    = max(300, min(900, score + np.random.normal(0, 15)))

        # Label: 0=Poor(<580), 1=Fair(580-669), 2=Good(670-739), 3=VeryGood(740-799), 4=Excellent(800+)
        if   score >= 800: label = 4
        elif score >= 740: label = 3
        elif score >= 670: label = 2
        elif score >= 580: label = 1
        else:              label = 0

        data.append([age, income, employment, years_employed, loan_amount, loan_term,
                     existing_debt, expenses, savings, dependents, prev_loans,
                     late_payments, utilization, dti, collateral, purpose_enc,
                     round(score), label])

    cols = ['age','income','employment','years_employed','loan_amount','loan_term',
            'existing_debt','expenses','savings','dependents','prev_loans',
            'late_payments','utilization','dti','collateral','purpose_enc',
            'credit_score','label']
    return pd.DataFrame(data, columns=cols)


# ─── Feature Engineering ───────────────────────────────────────────────────────
def encode_employment(emp):
    mapping = {'full_time':4,'self_employed':3,'retired':2,'part_time':1,'unemployed':0,'':1}
    return mapping.get(emp, 1)

def encode_purpose(p):
    mapping = {'home':5,'education':4,'vehicle':3,'business':2,'medical':1,'personal':0,'':0}
    return mapping.get(p, 0)

def engineer_features(raw):
    """Convert raw form dict → numpy feature vector (16 features)."""
    income   = float(raw.get('income', 0)) or 1
    emp_enc  = encode_employment(raw.get('employment', ''))
    col_enc  = 1 if raw.get('collateral') == 'yes' else 0
    pur_enc  = encode_purpose(raw.get('purpose', ''))

    feats = [
        float(raw.get('age', 30)),
        income,
        emp_enc,
        float(raw.get('years_employed', 0)),
        float(raw.get('loan_amount', 0)),
        float(raw.get('loan_term', 36)),
        float(raw.get('existing_debt', 0)),
        float(raw.get('expenses', 0)),
        float(raw.get('savings', 0)),
        float(raw.get('dependents', 0)),
        float(raw.get('prev_loans', 0)),
        float(raw.get('late_payments', 0)),
        float(raw.get('utilization', 50)),
        float(raw.get('dti', 30)),
        col_enc,
        pur_enc,
    ]
    return np.array(feats).reshape(1, -1)


# ─── Train Model ───────────────────────────────────────────────────────────────
print("🔧  Generating training data …")
df = generate_training_data(5000)

FEATURE_COLS = ['age','income','employment','years_employed','loan_amount','loan_term',
                'existing_debt','expenses','savings','dependents','prev_loans',
                'late_payments','utilization','dti','collateral','purpose_enc']

# Encode employment for training
df['employment'] = df['employment'].map(encode_employment)

X = df[FEATURE_COLS].values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model',  GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, random_state=42
    ))
])

print("🚀  Training Gradient Boosting model …")
pipeline.fit(X_train, y_train)

y_pred  = pipeline.predict(X_test)
acc     = accuracy_score(y_test, y_pred)
print(f"✅  Model Accuracy: {acc*100:.1f}%")

# Feature importances (from GBM)
importances = pipeline.named_steps['model'].feature_importances_
feat_imp = dict(zip(FEATURE_COLS, importances.tolist()))


# ─── Score Ranges ──────────────────────────────────────────────────────────────
SCORE_BANDS = {
    4: {"label": "Excellent",  "range": "800–900", "color": "#10b981", "approval": "Highly Likely Approved",   "status": "approved"},
    3: {"label": "Very Good",  "range": "740–799", "color": "#34d399", "approval": "Likely Approved",          "status": "approved"},
    2: {"label": "Good",       "range": "670–739", "color": "#f59e0b", "approval": "Under Review",             "status": "review"},
    1: {"label": "Fair",       "range": "580–669", "color": "#f97316", "approval": "Conditional Approval",     "status": "review"},
    0: {"label": "Poor",       "range": "300–579", "color": "#ef4444", "approval": "High Risk – Likely Declined", "status": "declined"},
}

def band_to_score(band, proba):
    """Map predicted band + probability to a numeric score."""
    centres = {4: 850, 3: 770, 2: 705, 1: 625, 0: 450}
    base = centres[band]
    conf = max(proba) - 0.5          # confidence offset (-0.5 … +0.5)
    jitter = int(conf * 40)
    return max(300, min(900, base + jitter))

def get_factors(raw):
    dti   = float(raw.get('dti', 50))
    util  = float(raw.get('utilization', 50))
    late  = float(raw.get('late_payments', 0))
    emp   = raw.get('employment', '')
    sav   = float(raw.get('savings', 0))
    inc   = float(raw.get('income', 1)) or 1

    def pct_bar(val, low_good=True):
        return max(5, min(95, int(val)))

    return [
        {"name": "Payment History",
         "value": "Excellent" if late == 0 else "Fair" if late <= 2 else "Poor",
         "pct":   95 if late == 0 else 55 if late <= 2 else 20,
         "color": "#10b981" if late == 0 else "#f59e0b" if late <= 2 else "#ef4444"},
        {"name": "Debt-to-Income",
         "value": "Good" if dti < 30 else "Moderate" if dti < 50 else "High",
         "pct":   85 if dti < 30 else 55 if dti < 50 else 25,
         "color": "#10b981" if dti < 30 else "#f59e0b" if dti < 50 else "#ef4444"},
        {"name": "Credit Utilization",
         "value": "Optimal" if util < 30 else "Moderate" if util < 60 else "High",
         "pct":   90 if util < 30 else 60 if util < 60 else 30,
         "color": "#10b981" if util < 30 else "#f59e0b" if util < 60 else "#ef4444"},
        {"name": "Income Stability",
         "value": "Strong" if emp in ('full_time','self_employed') else "Weak" if emp == 'unemployed' else "Moderate",
         "pct":   88 if emp == 'full_time' else 15 if emp == 'unemployed' else 60,
         "color": "#10b981" if emp == 'full_time' else "#ef4444" if emp == 'unemployed' else "#f59e0b"},
        {"name": "Savings Buffer",
         "value": "Excellent" if sav > inc else "Adequate" if sav > inc * 0.3 else "Low",
         "pct":   92 if sav > inc else 65 if sav > inc * 0.3 else 28,
         "color": "#10b981" if sav > inc else "#f59e0b" if sav > inc * 0.3 else "#ef4444"},
    ]

def get_tips(raw, band):
    tips = []
    if float(raw.get('late_payments', 0)) > 0:
        tips.append({"icon": "💳", "text": "Pay all dues on time — even one missed payment significantly lowers your score."})
    if float(raw.get('dti', 0)) > 40:
        tips.append({"icon": "📉", "text": "Reduce your debt-to-income ratio by paying down existing loans before applying."})
    if float(raw.get('utilization', 0)) > 30:
        tips.append({"icon": "🔄", "text": "Keep credit card utilization below 30% for the best score impact."})
    if float(raw.get('savings', 0)) < float(raw.get('income', 1)) * 0.3:
        tips.append({"icon": "🏦", "text": "Build an emergency fund of at least 3–6 months of income."})
    if raw.get('employment') == 'unemployed':
        tips.append({"icon": "💼", "text": "Stable employment history is critical. Consider applying after securing a job."})
    if raw.get('collateral') == 'no' and band < 2:
        tips.append({"icon": "🏠", "text": "Offering collateral (property/vehicle) can strongly improve approval odds."})
    if not tips:
        tips.append({"icon": "🌟", "text": "Excellent financial profile! Keep up your great habits."})
    tips.append({"icon": "📊", "text": "Review your credit report regularly to spot and fix errors quickly."})
    return tips[:4]


# ─── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', accuracy=round(acc * 100, 1))


@app.route('/predict', methods=['POST'])
def predict():
    try:
        raw = request.get_json()
        X_input = engineer_features(raw)

        band  = int(pipeline.predict(X_input)[0])
        proba = pipeline.predict_proba(X_input)[0].tolist()
        score = band_to_score(band, proba)
        info  = SCORE_BANDS[band]

        top3_imp = sorted(feat_imp.items(), key=lambda x: -x[1])[:3]

        result = {
            "score":          score,
            "band":           band,
            "label":          info["label"],
            "range":          info["range"],
            "color":          info["color"],
            "approval":       info["approval"],
            "status":         info["status"],
            "confidence":     round(max(proba) * 100, 1),
            "probabilities":  {SCORE_BANDS[i]["label"]: round(p * 100, 1) for i, p in enumerate(proba)},
            "factors":        get_factors(raw),
            "tips":           get_tips(raw, band),
            "top_features":   [{"name": k.replace('_',' ').title(), "importance": round(v*100,1)} for k,v in top3_imp],
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/model-info')
def model_info():
    return jsonify({
        "algorithm":     "Gradient Boosting Classifier",
        "n_estimators":  200,
        "accuracy":      round(acc * 100, 1),
        "training_size": len(X_train),
        "features":      len(FEATURE_COLS),
        "classes":       ["Poor","Fair","Good","Very Good","Excellent"],
        "top_features":  sorted(feat_imp.items(), key=lambda x: -x[1])[:5],
    })


if __name__ == '__main__':
    print(f"\n🌐  Server running → http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
