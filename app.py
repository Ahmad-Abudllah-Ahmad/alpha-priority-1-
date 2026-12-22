#!/usr/bin/env python3
"""
===============================================================================
OIL & GAS PREDICTIVE MAINTENANCE — FLASK WEB APPLICATION
===============================================================================
Serves a stunning dashboard UI + REST API for:
  • Real-time failure prediction  (field sensor & IIoT machine)
  • Model performance metrics
  • Dataset analytics & feature importance
  • Live prediction with confidence scores
===============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

app = Flask(__name__, static_folder="static", template_folder="templates")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")

# ──────────────────────────────────────────────────────────────
# Load trained models + artifacts
# ──────────────────────────────────────────────────────────────
model_field = joblib.load(os.path.join(MODEL_DIR, "model_field_sensor.joblib"))
model_iiot = joblib.load(os.path.join(MODEL_DIR, "model_iiot_machine.joblib"))
scaler_field = joblib.load(os.path.join(MODEL_DIR, "scaler_field_sensor.joblib"))
scaler_iiot = joblib.load(os.path.join(MODEL_DIR, "scaler_iiot_machine.joblib"))
label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders_main.joblib"))

with open(os.path.join(MODEL_DIR, "config.json")) as f:
    config = json.load(f)
with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    metrics = json.load(f)
with open(os.path.join(MODEL_DIR, "feature_importance.json")) as f:
    feature_importance = json.load(f)
with open(os.path.join(MODEL_DIR, "dataset_stats.json")) as f:
    dataset_stats = json.load(f)


# ──────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metrics")
def get_metrics():
    return jsonify(metrics)


@app.route("/api/stats")
def get_stats():
    return jsonify(dataset_stats)


@app.route("/api/feature-importance")
def get_feature_importance():
    return jsonify(feature_importance)


@app.route("/api/config")
def get_config():
    return jsonify(config)


@app.route("/api/predict/field-sensor", methods=["POST"])
def predict_field_sensor():
    """Predict failure for field sensor data."""
    try:
        data = request.get_json()

        # Build feature vector in exact training order
        feature_cols = config["field_sensor_features"]
        features = {}

        # Encode categoricals
        cat_cols = config["cat_cols_main"]
        for col in feature_cols:
            val = data.get(col)
            if col in cat_cols:
                le = label_encoders[col]
                if val in le.classes_:
                    features[col] = le.transform([val])[0]
                else:
                    features[col] = 0  # unknown
            else:
                features[col] = float(val) if val is not None else 0.0

        X = np.array([[features[c] for c in feature_cols]])
        X_scaled = scaler_field.transform(X)

        proba = model_field.predict_proba(X_scaled)[0]
        pred = int(model_field.predict(X_scaled)[0])

        # Risk level
        fail_prob = float(proba[1])
        if fail_prob < 0.3:
            risk = "LOW"
        elif fail_prob < 0.6:
            risk = "MEDIUM"
        elif fail_prob < 0.85:
            risk = "HIGH"
        else:
            risk = "CRITICAL"

        return jsonify({
            "prediction": pred,
            "prediction_label": "FAILURE" if pred == 1 else "NORMAL",
            "confidence": round(float(max(proba)) * 100, 2),
            "failure_probability": round(fail_prob * 100, 2),
            "risk_level": risk,
            "probabilities": {
                "normal": round(float(proba[0]) * 100, 2),
                "failure": round(float(proba[1]) * 100, 2)
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/predict/iiot-machine", methods=["POST"])
def predict_iiot_machine():
    """Predict failure for IIoT machine data."""
    try:
        data = request.get_json()

        iiot_base = [
            "temperature", "vibration", "pressure", "humidity",
            "rotation_speed", "voltage", "current", "oil_level",
            "load", "motor_temperature", "gearbox_temperature",
            "sound_level", "fan_speed", "reactive_power", "active_power"
        ]

        features = {}
        for col in iiot_base:
            features[col] = float(data.get(col, 0))

        # Derived features
        features["temp_vibration_ratio"] = features["temperature"] / (features["vibration"] + 1e-6)
        features["power_factor"] = features["active_power"] / (
            np.sqrt(features["active_power"]**2 + features["reactive_power"]**2) + 1e-6
        )
        features["motor_gear_temp_diff"] = features["motor_temperature"] - features["gearbox_temperature"]
        features["current_voltage_ratio"] = features["current"] / (features["voltage"] + 1e-6)
        features["load_speed_ratio"] = features["load"] / (features["rotation_speed"] + 1e-6)

        all_features = config["iiot_features"]
        X = np.array([[features[c] for c in all_features]])
        X_scaled = scaler_iiot.transform(X)

        proba = model_iiot.predict_proba(X_scaled)[0]
        pred = int(model_iiot.predict(X_scaled)[0])

        fail_prob = float(proba[1])
        if fail_prob < 0.3:
            risk = "LOW"
        elif fail_prob < 0.6:
            risk = "MEDIUM"
        elif fail_prob < 0.85:
            risk = "HIGH"
        else:
            risk = "CRITICAL"

        return jsonify({
            "prediction": pred,
            "prediction_label": "FAILURE" if pred == 1 else "NORMAL",
            "confidence": round(float(max(proba)) * 100, 2),
            "failure_probability": round(fail_prob * 100, 2),
            "risk_level": risk,
            "probabilities": {
                "normal": round(float(proba[0]) * 100, 2),
                "failure": round(float(proba[1]) * 100, 2)
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/predict/batch", methods=["GET"])
def predict_batch():
    """Run predictions on all records from the datasets for dashboard visualization."""
    try:
        model_type = request.args.get("model", "field")

        if model_type == "field":
            df = pd.read_csv(os.path.join(BASE, "oilgas_predictive_maintenance_",
                                           "oilgas_predictive_maintenance_10000.csv"))
            # Re-do feature engineering
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df["hour"] = df["timestamp"].dt.hour
            df["day_of_week"] = df["timestamp"].dt.dayofweek
            df["month"] = df["timestamp"].dt.month

            for col in ["measurement_value", "Temp_p"]:
                df[col] = df[col].fillna(df[col].median())

            for col in config["cat_cols_main"]:
                le = label_encoders[col]
                df[col] = df[col].fillna("unknown")
                df[col] = df[col].apply(lambda x: le.transform([str(x)])[0]
                                         if str(x) in le.classes_ else 0)

            X = df[config["field_sensor_features"]].values
            X_scaled = scaler_field.transform(X)
            probas = model_field.predict_proba(X_scaled)[:, 1]
            preds = model_field.predict(X_scaled)

            # Sample 200 records for visualization
            sample_idx = np.linspace(0, len(df)-1, 200, dtype=int)
            results = []
            for idx in sample_idx:
                results.append({
                    "index": int(idx),
                    "failure_probability": round(float(probas[idx]) * 100, 2),
                    "prediction": int(preds[idx]),
                    "actual": int(df["failure_flag"].iloc[idx])
                })

            return jsonify({
                "total_records": len(df),
                "total_failures_predicted": int(preds.sum()),
                "total_failures_actual": int(df["failure_flag"].sum()),
                "avg_failure_probability": round(float(probas.mean()) * 100, 2),
                "results": results
            })
        else:
            df = pd.read_csv(os.path.join(BASE, "simulated_iiot_dataset.csv"))
            iiot_base = [
                "temperature", "vibration", "pressure", "humidity",
                "rotation_speed", "voltage", "current", "oil_level",
                "load", "motor_temperature", "gearbox_temperature",
                "sound_level", "fan_speed", "reactive_power", "active_power"
            ]
            X = df[iiot_base].copy()
            X["temp_vibration_ratio"] = X["temperature"] / (X["vibration"] + 1e-6)
            X["power_factor"] = X["active_power"] / (
                np.sqrt(X["active_power"]**2 + X["reactive_power"]**2) + 1e-6
            )
            X["motor_gear_temp_diff"] = X["motor_temperature"] - X["gearbox_temperature"]
            X["current_voltage_ratio"] = X["current"] / (X["voltage"] + 1e-6)
            X["load_speed_ratio"] = X["load"] / (X["rotation_speed"] + 1e-6)

            X_vals = X[config["iiot_features"]].values
            X_scaled = scaler_iiot.transform(X_vals)
            probas = model_iiot.predict_proba(X_scaled)[:, 1]
            preds = model_iiot.predict(X_scaled)

            sample_idx = np.linspace(0, len(df)-1, 200, dtype=int)
            results = []
            for idx in sample_idx:
                results.append({
                    "index": int(idx),
                    "failure_probability": round(float(probas[idx]) * 100, 2),
                    "prediction": int(preds[idx]),
                    "actual": int(df["machine_failure"].iloc[idx])
                })

            return jsonify({
                "total_records": len(df),
                "total_failures_predicted": int(preds.sum()),
                "total_failures_actual": int(df["machine_failure"].sum()),
                "avg_failure_probability": round(float(probas.mean()) * 100, 2),
                "results": results
            })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    print("\n🛢️  Oil & Gas Predictive Maintenance Dashboard")
    print(f"   → Open http://localhost:5500\n")
    app.run(host="0.0.0.0", port=5500, debug=False)
