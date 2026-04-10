"""
model.py
========
Used Car Price Prediction - Model Training Script
Generates synthetic CarDekho-like data, preprocesses it,
trains multiple models, evaluates them, and saves the best one.
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC DATASET (CarDekho-like)
# ─────────────────────────────────────────────

def generate_dataset(n=1500, seed=42):
    """
    Creates a realistic synthetic Indian used-car dataset.
    In a real project, replace this with pd.read_csv('car_data.csv').
    """
    np.random.seed(seed)

    fuel_types   = ["Petrol", "Diesel", "CNG"]
    seller_types = ["Dealer", "Individual"]
    transmissions = ["Manual", "Automatic"]
    owners        = [0, 1, 2, 3]          # 0 = first owner
    accident_types = ["None", "Minor", "Major"]

    year          = np.random.randint(2005, 2023, n)
    present_price = np.round(np.random.uniform(2.5, 25.0, n), 2)   # in Lakhs
    kms_driven    = np.random.randint(5000, 200000, n)
    fuel_type     = np.random.choice(fuel_types,    n, p=[0.50, 0.40, 0.10])
    seller_type   = np.random.choice(seller_types,  n, p=[0.55, 0.45])
    transmission  = np.random.choice(transmissions, n, p=[0.65, 0.35])
    owner         = np.random.choice(owners,         n, p=[0.55, 0.30, 0.10, 0.05])
    insurance     = np.random.randint(0, 2, n)     # 0 or 1
    service_hist  = np.random.randint(0, 2, n)     # 0 or 1
    accident_type = np.random.choice(accident_types, n, p=[0.70, 0.20, 0.10])

    # Derive a realistic selling price with some noise
    car_age = 2024 - year
    base_price = (
        present_price * 0.55
        - car_age * 0.25
        - kms_driven * 0.000015
        - owner * 0.4
        + (transmission == "Automatic") * 0.8
        + (fuel_type == "Diesel") * 0.5
        + insurance * 0.3
        + service_hist * 0.2
    )
    # Apply accident effect in the raw data too
    accident_factor = np.where(accident_type == "Major", 0.70,
                      np.where(accident_type == "Minor", 0.90, 1.0))
    selling_price = np.round(
        np.clip(base_price * accident_factor + np.random.normal(0, 0.3, n), 0.5, None), 2
    )

    df = pd.DataFrame({
        "Year":           year,
        "Present_Price":  present_price,
        "Kms_Driven":     kms_driven,
        "Fuel_Type":      fuel_type,
        "Seller_Type":    seller_type,
        "Transmission":   transmission,
        "Owner":          owner,
        "Insurance_Valid": insurance,
        "Service_History": service_hist,
        "Accident_Type":   accident_type,
        "Selling_Price":   selling_price,
    })
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df):
    """
    Cleans and engineers features from the raw dataframe.
    Returns: X (features), y (target), feature_columns list
    """
    df = df.copy()

    # 2a. Handle missing values (fill numeric with median, categorical with mode)
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["str", "category"]).columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    # catch any remaining object columns
    for col in df.columns[df.dtypes == object]:
        df[col] = df[col].fillna(df[col].mode()[0])

    # 2b. Feature Engineering — Car Age
    df["Car_Age"] = 2024 - df["Year"]
    df.drop("Year", axis=1, inplace=True)   # Year is now encoded in Car_Age

    # 2c. Encode Accident_Type with ordinal severity (None=0, Minor=1, Major=2)
    accident_map = {"None": 0, "Minor": 1, "Major": 2}
    df["Accident_Severity"] = df["Accident_Type"].map(accident_map)
    df.drop("Accident_Type", axis=1, inplace=True)

    # 2d. One-Hot Encoding for nominal categoricals
    df = pd.get_dummies(df, columns=["Fuel_Type", "Seller_Type", "Transmission"],
                        drop_first=True)

    # 2e. Separate features and target
    X = df.drop("Selling_Price", axis=1)
    y = df["Selling_Price"]

    return X, y, list(X.columns)


# ─────────────────────────────────────────────
# 3. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────

def evaluate(name, model, X_test, y_test):
    """Prints MAE, RMSE and R² for a fitted model."""
    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    r2    = r2_score(y_test, preds)
    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(f"  MAE  : ₹{mae:.4f} Lakhs")
    print(f"  RMSE : ₹{rmse:.4f} Lakhs")
    print(f"  R²   : {r2:.4f}")
    return {"model": model, "name": name, "MAE": mae, "RMSE": rmse, "R2": r2}


def train_and_save():
    """Main pipeline: generate → preprocess → train → evaluate → save."""

    print("=" * 50)
    print("  Used Car Price Prediction — Model Training")
    print("=" * 50)

    # Step 1: Data
    print("\n[1/5] Generating dataset …")
    df = generate_dataset()
    print(f"      Dataset shape: {df.shape}")
    df.to_csv("car_data.csv", index=False)   # save for reference
    print("      Saved to car_data.csv")

    # Step 2: Preprocess
    print("\n[2/5] Preprocessing …")
    X, y, feature_cols = preprocess(df)
    print(f"      Features: {feature_cols}")

    # Step 3: Train-test split
    print("\n[3/5] Splitting data (80/20) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Step 4: Train models
    print("\n[4/5] Training models …")
    models_cfg = {
        "Linear Regression":         LinearRegression(),
        "Random Forest Regressor":   RandomForestRegressor(
                                        n_estimators=150, random_state=42,
                                        max_depth=12, n_jobs=-1),
    }

    results = []
    for name, mdl in models_cfg.items():
        mdl.fit(X_train, y_train)
        results.append(evaluate(name, mdl, X_test, y_test))

    # Step 5: Pick best model (highest R²)
    best = max(results, key=lambda r: r["R2"])
    print(f"\n✅  Best model: {best['name']}  (R² = {best['R2']:.4f})")

    # Step 6: Save model + feature columns
    print("\n[5/5] Saving model …")
    payload = {"model": best["model"], "features": feature_cols}
    with open("model.pkl", "wb") as f:
        pickle.dump(payload, f)
    print("      Saved to model.pkl")
    print("\nDone! 🎉\n")

    return feature_cols


# ─────────────────────────────────────────────
# RUN WHEN CALLED DIRECTLY
# ─────────────────────────────────────────────

if __name__ == "__main__":
    train_and_save()
