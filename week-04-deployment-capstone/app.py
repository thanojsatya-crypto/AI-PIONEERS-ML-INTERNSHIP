"""Flask REST API & Simple Web Form for Loan Approval Prediction."""
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)
MODEL_PATH = Path(__file__).parent / "model.joblib"
FEATURES = ["annual_income", "credit_score", "loan_amount", "employment_years", "debt_to_income"]
model = joblib.load(MODEL_PATH)

HTML_PAGE = """
<!doctype html>
<html>
<head><title>Loan Approval Predictor</title>
<style>body{font-family:system-ui;max-width:480px;margin:40px auto;padding:20px;background:#f8fafc}
input,button{width:100%;padding:8px;margin:6px 0;box-sizing:border-box}
button{background:#0284c7;color:#fff;border:none;border-radius:6px;cursor:pointer;font-weight:600}
.card{background:#fff;padding:20px;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,.08)}</style>
</head>
<body><div class="card"><h2>Loan Approval Predictor API</h2>
<form id="f">
  <label>Annual Income (USD)</label><input name="annual_income" type="number" value="85000" required>
  <label>Credit Score (420–850)</label><input name="credit_score" type="number" value="740" required>
  <label>Loan Amount (USD)</label><input name="loan_amount" type="number" value="18000" required>
  <label>Employment Years</label><input name="employment_years" type="number" step="0.5" value="6" required>
  <label>Debt-to-Income Ratio (0–1)</label><input name="debt_to_income" type="number" step="0.01" value="0.22" required>
  <button type="submit">Predict</button>
</form>
<pre id="out"></pre>
<script>
document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const data = Object.fromEntries([...new FormData(e.target)].map(([k,v]) => [k, Number(v)]));
  const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
  document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
};
</script></div></body></html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_PATH.name})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True, silent=True)
    if not payload or any(k not in payload for k in FEATURES):
        return jsonify({"error": f"Missing required fields: {FEATURES}"}), 400
    row = pd.DataFrame([{k: float(payload[k]) for k in FEATURES}])
    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0][1])
    return jsonify({
        "decision": "Approved" if pred == 1 else "Rejected",
        "approval_probability": round(prob, 4),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
