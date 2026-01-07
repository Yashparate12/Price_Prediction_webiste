from flask import Flask, render_template, request, send_file, jsonify
import pandas as pd
import joblib
import json
from pathlib import Path
import io
import os
import threading
import time
import subprocess
import sys

app = Flask(__name__)

# =====================================================
# PATH CONFIG
# =====================================================
PROJECT_ROOT = Path(__file__).parent

MODEL_PATH = PROJECT_ROOT / "prediction" / "models" / "models" / "current_model.joblib"
PREPROCESSOR_PATH = PROJECT_ROOT / "artifacts" / "transformed" / "preprocessor.joblib"
FEATURE_LIST_PATH = PROJECT_ROOT / "artifacts" / "transformed" / "feature_list.json"
TRAIN_CSV_PATH = PROJECT_ROOT / "artifacts" / "transformed" / "train.csv"

# =====================================================
# LOAD ARTIFACTS
# =====================================================
preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

with open(FEATURE_LIST_PATH) as f:
    feature_data = json.load(f)

NUM_COLS = feature_data["num_cols"]
CAT_COLS = feature_data["cat_cols"]

train_df = pd.read_csv(TRAIN_CSV_PATH)
CAT_UNIQUES = {
    col: sorted(train_df[col].dropna().astype(str).unique().tolist())
    for col in CAT_COLS
}

# =====================================================
# GLOBAL STORE
# =====================================================
batch_result_df = None

# =====================================================
# ROUTES
# =====================================================
@app.route("/")
def home():
    return render_template(
        "index.html",
        num_cols=NUM_COLS,
        cat_cols=CAT_COLS,
        cat_uniques=CAT_UNIQUES
    )

@app.route("/predict", methods=["POST"])
def predict():
    data = {}

    for col in NUM_COLS:
        data[col] = float(request.form[col])

    for col in CAT_COLS:
        data[col] = request.form[col]

    df = pd.DataFrame([data])
    prediction = model.predict(preprocessor.transform(df))[0]

    return render_template(
        "index.html",
        prediction=round(prediction, 2),
        num_cols=NUM_COLS,
        cat_cols=CAT_COLS,
        cat_uniques=CAT_UNIQUES
    )

@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    global batch_result_df

    file = request.files["file"]
    df = pd.read_csv(file)

    preds = model.predict(preprocessor.transform(df))
    df["Predicted_Price_INR"] = preds.round(2)
    batch_result_df = df.copy()

    return render_template(
        "batch_preview.html",
        tables=[df.head(10).to_html(index=False, classes="table table-striped")]
    )

@app.route("/download_batch")
def download_batch():
    if batch_result_df is None:
        return "No data", 400

    buf = io.BytesIO()
    batch_result_df.to_csv(buf, index=False)
    buf.seek(0)

    return send_file(
        buf,
        as_attachment=True,
        download_name="batch_predictions.csv",
        mimetype="text/csv"
    )

@app.route("/health")
def health():
    return jsonify({"status": "UP"})

# =====================================================
# FORCE OPEN CHROME (NO webbrowser)
# =====================================================
def force_open_chrome(port):
    time.sleep(1)
    url = f"http://127.0.0.1:{port}/"

    if sys.platform.startswith("win"):
        chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        if not os.path.exists(chrome_exe):
            chrome_exe = r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"

        subprocess.Popen([chrome_exe, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    elif sys.platform.startswith("darwin"):
        subprocess.Popen(["open", "-a", "Google Chrome", url])

    else:
        subprocess.Popen(["google-chrome", url])

# =====================================================
# ENTRY POINT
# =====================================================
if __name__ == "__main__":
    PORT = 5000

    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        threading.Thread(target=force_open_chrome, args=(PORT,), daemon=True).start()

    app.run(host="127.0.0.1", port=PORT, debug=False)
