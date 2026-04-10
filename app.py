"""
app.py
======
Used Car Price Prediction — Flask Web Application
Run:  python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

# ─── Auto-train model if model.pkl is missing ─────────────────────────────────
if not os.path.exists("model.pkl"):
    print("model.pkl not found — running model.py to train …")
    from model import train_and_save
    train_and_save()

# ─── Load model + feature list ─────────────────────────────────────────────────
with open("model.pkl", "rb") as f:
    payload = pickle.load(f)

MODEL         = payload["model"]
FEATURE_COLS  = payload["features"]

# ─── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)


def build_input_vector(form):
    """
    Transforms raw HTML form data into a feature vector that matches
    exactly what the model was trained on (FEATURE_COLS order).
    """
    year           = int(form["year"])
    present_price  = float(form["present_price"])
    kms_driven     = int(form["kms_driven"])
    owner          = int(form["owner"])
    insurance      = int(form["insurance_valid"])
    service_hist   = int(form["service_history"])
    accident_type  = form["accident_type"]          # "None" / "Minor" / "Major"
    fuel_type      = form["fuel_type"]              # "Petrol" / "Diesel" / "CNG"
    seller_type    = form["seller_type"]            # "Dealer" / "Individual"
    transmission   = form["transmission"]           # "Manual" / "Automatic"

    # ── Derived features ──────────────────────────────────────────────────────
    car_age           = 2024 - year
    accident_severity = {"None": 0, "Minor": 1, "Major": 2}[accident_type]

    # ── One-hot dummies (must match get_dummies drop_first=True logic) ─────────
    # drop_first=True drops: Fuel_Type_CNG, Seller_Type_Dealer, Transmission_Automatic
    fuel_diesel    = 1 if fuel_type    == "Diesel"     else 0
    fuel_petrol    = 1 if fuel_type    == "Petrol"     else 0   # CNG → both 0
    seller_indiv   = 1 if seller_type  == "Individual" else 0   # Dealer → 0
    trans_manual   = 1 if transmission == "Manual"     else 0   # Automatic → 0

    # ── Assemble a dict in the SAME column order as FEATURE_COLS ─────────────
    row = {
        "Present_Price":          present_price,
        "Kms_Driven":             kms_driven,
        "Owner":                  owner,
        "Insurance_Valid":        insurance,
        "Service_History":        service_hist,
        "Accident_Severity":      accident_severity,
        "Car_Age":                car_age,
        "Fuel_Type_Diesel":       fuel_diesel,
        "Fuel_Type_Petrol":       fuel_petrol,
        "Seller_Type_Individual": seller_indiv,
        "Transmission_Manual":    trans_manual,
    }

    # Build DataFrame aligned to training feature order
    input_df = pd.DataFrame([row])
    input_df = input_df.reindex(columns=FEATURE_COLS, fill_value=0)
    return input_df, accident_type


def apply_accident_adjustment(price, accident_type):
    """
    Post-prediction business rule:
      • Minor accident → reduce price by 10 %
      • Major accident → reduce price by 30 %
    """
    if accident_type == "Minor":
        return round(price * 0.90, 2), "-10% (minor accident)"
    if accident_type == "Major":
        return round(price * 0.70, 2), "-30% (major accident)"
    return round(price, 2), "No adjustment"


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Render the input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle form submission, run prediction, return result."""
    try:
        input_df, accident_type = build_input_vector(request.form)

        raw_prediction          = MODEL.predict(input_df)[0]
        raw_prediction          = max(raw_prediction, 0.10)   # floor at ₹0.10 L

        final_price, note       = apply_accident_adjustment(raw_prediction, accident_type)

        result = {
            "raw_price":    round(raw_prediction, 2),
            "final_price":  final_price,
            "accident_note": note,
            "success": True,
        }
    except Exception as e:
        result = {"success": False, "error": str(e)}

    return render_template("index.html", result=result, form_data=request.form)


# ─── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True)
