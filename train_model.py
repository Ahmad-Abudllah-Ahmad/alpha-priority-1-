#!/usr/bin/env python3
"""
===============================================================================
OIL & GAS PREDICTIVE MAINTENANCE — INDUSTRIAL-GRADE MODEL TRAINING PIPELINE
===============================================================================
Trains an ensemble model (XGBoost + Random Forest + Gradient Boosting) on:
  1. oilgas_predictive_maintenance_10000.csv  (10,000 field sensor records)
  2. simulated_iiot_dataset.csv               (1,000 IIoT machine records)

Target: failure_flag / machine_failure (binary classification)

Features engineered:
  - Sensor measurements, operating state, component type, location
  - Temperature proxy (Temp_p)
  - IIoT telemetry (temperature, vibration, pressure, rotation_speed, etc.)
  - Time-based features (hour, day-of-week, month)
  - Statistical aggregates per equipment

Handles class imbalance via SMOTE + class weighting.
Outputs:  model/  directory with trained artifacts + metrics.
===============================================================================
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    average_precision_score
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    VotingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# 1.  LOAD & MERGE DATASETS
# ──────────────────────────────────────────────────────────────
print("=" * 70)
print("  OIL & GAS PREDICTIVE MAINTENANCE — TRAINING PIPELINE")
print("=" * 70)
print()

BASE = os.path.dirname(os.path.abspath(__file__))

print("[1/8]  Loading datasets …")
df_main = pd.read_csv(os.path.join(BASE, "oilgas_predictive_maintenance_",
                                    "oilgas_predictive_maintenance_10000.csv"))
df_iiot = pd.read_csv(os.path.join(BASE, "simulated_iiot_dataset.csv"))

print(f"  • Main dataset:  {df_main.shape[0]:,} rows × {df_main.shape[1]} cols")
print(f"  • IIoT dataset:  {df_iiot.shape[0]:,} rows × {df_iiot.shape[1]} cols")

# ──────────────────────────────────────────────────────────────
# 2.  FEATURE ENGINEERING — MAIN DATASET
# ──────────────────────────────────────────────────────────────
print("\n[2/8]  Engineering features (main dataset) …")

# Parse timestamp
df_main["timestamp"] = pd.to_datetime(df_main["timestamp"], errors="coerce")
df_main["hour"] = df_main["timestamp"].dt.hour
df_main["day_of_week"] = df_main["timestamp"].dt.dayofweek
df_main["month"] = df_main["timestamp"].dt.month

# Fill numeric NaNs with median
for col in ["measurement_value", "Temp_p", "downtime_duration", "production_loss"]:
    df_main[col] = df_main[col].fillna(df_main[col].median())

# Encode categoricals
label_encoders_main = {}
cat_cols_main = [
    "component_id", "sensor_tag", "unit", "operating_state",
    "operator_action", "intervention", "location", "field", "pad"
]
for col in cat_cols_main:
    le = LabelEncoder()
    df_main[col] = df_main[col].fillna("unknown")
    df_main[col] = le.fit_transform(df_main[col].astype(str))
    label_encoders_main[col] = le

# Select features for main dataset
feature_cols_main = [
    "measurement_value", "operating_state", "component_id",
    "sensor_tag", "unit", "operator_action", "intervention",
    "location", "field", "pad", "Temp_p",
    "hour", "day_of_week", "month"
]

X_main = df_main[feature_cols_main].copy()
y_main = df_main["failure_flag"].copy()

print(f"  • Features used: {len(feature_cols_main)}")
print(f"  • Class distribution: {dict(y_main.value_counts())}")

# ──────────────────────────────────────────────────────────────
# 3.  FEATURE ENGINEERING — IIoT DATASET
# ──────────────────────────────────────────────────────────────
print("\n[3/8]  Engineering features (IIoT dataset) …")

iiot_feature_cols = [
    "temperature", "vibration", "pressure", "humidity",
    "rotation_speed", "voltage", "current", "oil_level",
    "load", "motor_temperature", "gearbox_temperature",
    "sound_level", "fan_speed", "reactive_power", "active_power"
]

X_iiot = df_iiot[iiot_feature_cols].copy()
y_iiot = df_iiot["machine_failure"].copy()

# Add derived features
X_iiot["temp_vibration_ratio"] = X_iiot["temperature"] / (X_iiot["vibration"] + 1e-6)
X_iiot["power_factor"] = X_iiot["active_power"] / (
    np.sqrt(X_iiot["active_power"]**2 + X_iiot["reactive_power"]**2) + 1e-6
)
X_iiot["motor_gear_temp_diff"] = X_iiot["motor_temperature"] - X_iiot["gearbox_temperature"]
X_iiot["current_voltage_ratio"] = X_iiot["current"] / (X_iiot["voltage"] + 1e-6)
X_iiot["load_speed_ratio"] = X_iiot["load"] / (X_iiot["rotation_speed"] + 1e-6)

iiot_all_features = iiot_feature_cols + [
    "temp_vibration_ratio", "power_factor", "motor_gear_temp_diff",
    "current_voltage_ratio", "load_speed_ratio"
]

print(f"  • Features used: {len(iiot_all_features)}")
print(f"  • Class distribution: {dict(y_iiot.value_counts())}")

# ──────────────────────────────────────────────────────────────
# 4.  TRAIN MODEL A — MAIN FIELD SENSOR DATA
# ──────────────────────────────────────────────────────────────
print("\n[4/8]  Training Model A (field sensor data) …")

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_main, y_main, test_size=0.2, random_state=42, stratify=y_main
)

# Apply SMOTE for class imbalance
smote = SMOTE(random_state=42, sampling_strategy=0.5)
X_train_sm, y_train_sm = smote.fit_resample(X_train_m, y_train_m)
print(f"  • After SMOTE: {dict(pd.Series(y_train_sm).value_counts())}")

# Scale
scaler_main = RobustScaler()
X_train_sm_scaled = scaler_main.fit_transform(X_train_sm)
X_test_m_scaled = scaler_main.transform(X_test_m)

# Ensemble: XGBoost + Random Forest + Gradient Boosting
xgb_main = XGBClassifier(
    n_estimators=500, max_depth=8, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=len(y_train_m[y_train_m == 0]) / max(len(y_train_m[y_train_m == 1]), 1),
    eval_metric="logloss", random_state=42, use_label_encoder=False,
    reg_alpha=0.1, reg_lambda=1.0, min_child_weight=5
)
rf_main = RandomForestClassifier(
    n_estimators=500, max_depth=12, min_samples_split=10,
    min_samples_leaf=4, class_weight="balanced", random_state=42,
    n_jobs=-1
)
gb_main = GradientBoostingClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    subsample=0.8, min_samples_split=10, min_samples_leaf=5,
    random_state=42
)

# Stacking ensemble
stack_main = StackingClassifier(
    estimators=[
        ("xgb", xgb_main),
        ("rf", rf_main),
        ("gb", gb_main)
    ],
    final_estimator=LogisticRegression(C=1.0, max_iter=1000),
    cv=5, n_jobs=-1, passthrough=False
)

stack_main.fit(X_train_sm_scaled, y_train_sm)
y_pred_m = stack_main.predict(X_test_m_scaled)
y_proba_m = stack_main.predict_proba(X_test_m_scaled)[:, 1]

acc_m = accuracy_score(y_test_m, y_pred_m)
prec_m = precision_score(y_test_m, y_pred_m, zero_division=0)
rec_m = recall_score(y_test_m, y_pred_m, zero_division=0)
f1_m = f1_score(y_test_m, y_pred_m, zero_division=0)
auc_m = roc_auc_score(y_test_m, y_proba_m)
ap_m = average_precision_score(y_test_m, y_proba_m)

print(f"\n  Model A Results (Field Sensor):")
print(f"    Accuracy:  {acc_m:.4f}")
print(f"    Precision: {prec_m:.4f}")
print(f"    Recall:    {rec_m:.4f}")
print(f"    F1 Score:  {f1_m:.4f}")
print(f"    ROC AUC:   {auc_m:.4f}")
print(f"    PR AUC:    {ap_m:.4f}")
print(f"\n  Confusion Matrix:")
cm_m = confusion_matrix(y_test_m, y_pred_m)
print(f"    TN={cm_m[0][0]}  FP={cm_m[0][1]}")
print(f"    FN={cm_m[1][0]}  TP={cm_m[1][1]}")

# Cross-validation
cv_scores_m = cross_val_score(stack_main, X_train_sm_scaled, y_train_sm,
                               cv=StratifiedKFold(5), scoring="f1")
print(f"\n  5-Fold CV F1: {cv_scores_m.mean():.4f} ± {cv_scores_m.std():.4f}")

# ──────────────────────────────────────────────────────────────
# 5.  TRAIN MODEL B — IIoT MACHINE DATA
# ──────────────────────────────────────────────────────────────
print("\n[5/8]  Training Model B (IIoT machine data) …")

X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
    X_iiot, y_iiot, test_size=0.2, random_state=42, stratify=y_iiot
)

smote_i = SMOTE(random_state=42, sampling_strategy=0.5)
X_train_si, y_train_si = smote_i.fit_resample(X_train_i, y_train_i)
print(f"  • After SMOTE: {dict(pd.Series(y_train_si).value_counts())}")

scaler_iiot = RobustScaler()
X_train_si_scaled = scaler_iiot.fit_transform(X_train_si)
X_test_i_scaled = scaler_iiot.transform(X_test_i)

xgb_iiot = XGBClassifier(
    n_estimators=500, max_depth=8, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=len(y_train_i[y_train_i == 0]) / max(len(y_train_i[y_train_i == 1]), 1),
    eval_metric="logloss", random_state=42, use_label_encoder=False,
    reg_alpha=0.1, reg_lambda=1.0, min_child_weight=3
)
rf_iiot = RandomForestClassifier(
    n_estimators=500, max_depth=14, min_samples_split=8,
    min_samples_leaf=3, class_weight="balanced", random_state=42,
    n_jobs=-1
)
gb_iiot = GradientBoostingClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    subsample=0.8, min_samples_split=8, min_samples_leaf=4,
    random_state=42
)

stack_iiot = StackingClassifier(
    estimators=[
        ("xgb", xgb_iiot),
        ("rf", rf_iiot),
        ("gb", gb_iiot)
    ],
    final_estimator=LogisticRegression(C=1.0, max_iter=1000),
    cv=5, n_jobs=-1, passthrough=False
)

stack_iiot.fit(X_train_si_scaled, y_train_si)
y_pred_i = stack_iiot.predict(X_test_i_scaled)
y_proba_i = stack_iiot.predict_proba(X_test_i_scaled)[:, 1]

acc_i = accuracy_score(y_test_i, y_pred_i)
prec_i = precision_score(y_test_i, y_pred_i, zero_division=0)
rec_i = recall_score(y_test_i, y_pred_i, zero_division=0)
f1_i = f1_score(y_test_i, y_pred_i, zero_division=0)
auc_i = roc_auc_score(y_test_i, y_proba_i)
ap_i = average_precision_score(y_test_i, y_proba_i)

print(f"\n  Model B Results (IIoT Machine):")
print(f"    Accuracy:  {acc_i:.4f}")
print(f"    Precision: {prec_i:.4f}")
print(f"    Recall:    {rec_i:.4f}")
print(f"    F1 Score:  {f1_i:.4f}")
print(f"    ROC AUC:   {auc_i:.4f}")
print(f"    PR AUC:    {ap_i:.4f}")
print(f"\n  Confusion Matrix:")
cm_i = confusion_matrix(y_test_i, y_pred_i)
print(f"    TN={cm_i[0][0]}  FP={cm_i[0][1]}")
print(f"    FN={cm_i[1][0]}  TP={cm_i[1][1]}")

cv_scores_i = cross_val_score(stack_iiot, X_train_si_scaled, y_train_si,
                               cv=StratifiedKFold(5), scoring="f1")
print(f"\n  5-Fold CV F1: {cv_scores_i.mean():.4f} ± {cv_scores_i.std():.4f}")

# ──────────────────────────────────────────────────────────────
# 6.  SAVE ARTIFACTS
# ──────────────────────────────────────────────────────────────
print("\n[6/8]  Saving model artifacts …")

model_dir = os.path.join(BASE, "model")
os.makedirs(model_dir, exist_ok=True)

# Save models
joblib.dump(stack_main, os.path.join(model_dir, "model_field_sensor.joblib"))
joblib.dump(stack_iiot, os.path.join(model_dir, "model_iiot_machine.joblib"))

# Save scalers
joblib.dump(scaler_main, os.path.join(model_dir, "scaler_field_sensor.joblib"))
joblib.dump(scaler_iiot, os.path.join(model_dir, "scaler_iiot_machine.joblib"))

# Save label encoders
joblib.dump(label_encoders_main, os.path.join(model_dir, "label_encoders_main.joblib"))

# Save feature lists
config = {
    "field_sensor_features": feature_cols_main,
    "iiot_features": iiot_all_features,
    "cat_cols_main": cat_cols_main,
    "label_encoder_classes": {k: list(v.classes_) for k, v in label_encoders_main.items()},
    "trained_at": datetime.now().isoformat(),
    "main_dataset_rows": int(df_main.shape[0]),
    "iiot_dataset_rows": int(df_iiot.shape[0])
}
with open(os.path.join(model_dir, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

# Save metrics
metrics = {
    "field_sensor": {
        "accuracy": round(acc_m, 4),
        "precision": round(prec_m, 4),
        "recall": round(rec_m, 4),
        "f1_score": round(f1_m, 4),
        "roc_auc": round(auc_m, 4),
        "pr_auc": round(ap_m, 4),
        "confusion_matrix": cm_m.tolist(),
        "cv_f1_mean": round(cv_scores_m.mean(), 4),
        "cv_f1_std": round(cv_scores_m.std(), 4),
        "total_samples": int(len(y_main)),
        "failure_rate": round(float(y_main.mean()) * 100, 2),
        "test_samples": int(len(y_test_m))
    },
    "iiot_machine": {
        "accuracy": round(acc_i, 4),
        "precision": round(prec_i, 4),
        "recall": round(rec_i, 4),
        "f1_score": round(f1_i, 4),
        "roc_auc": round(auc_i, 4),
        "pr_auc": round(ap_i, 4),
        "confusion_matrix": cm_i.tolist(),
        "cv_f1_mean": round(cv_scores_i.mean(), 4),
        "cv_f1_std": round(cv_scores_i.std(), 4),
        "total_samples": int(len(y_iiot)),
        "failure_rate": round(float(y_iiot.mean()) * 100, 2),
        "test_samples": int(len(y_test_i))
    }
}
with open(os.path.join(model_dir, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

# ──────────────────────────────────────────────────────────────
# 7.  FEATURE IMPORTANCE
# ──────────────────────────────────────────────────────────────
print("\n[7/8]  Computing feature importance …")

# Get feature importance from the XGBoost sub-model for each
# Model A — field sensor
xgb_m_imp = stack_main.named_estimators_["xgb"].feature_importances_
rf_m_imp = stack_main.named_estimators_["rf"].feature_importances_
avg_m_imp = (xgb_m_imp + rf_m_imp) / 2
fi_main = sorted(zip(feature_cols_main, avg_m_imp.tolist()),
                 key=lambda x: x[1], reverse=True)
print("\n  Model A — Top features:")
for feat, imp in fi_main:
    print(f"    {feat:30s} {imp:.4f}")

# Model B — IIoT
xgb_i_imp = stack_iiot.named_estimators_["xgb"].feature_importances_
rf_i_imp = stack_iiot.named_estimators_["rf"].feature_importances_
avg_i_imp = (xgb_i_imp + rf_i_imp) / 2
fi_iiot = sorted(zip(iiot_all_features, avg_i_imp.tolist()),
                 key=lambda x: x[1], reverse=True)
print("\n  Model B — Top features:")
for feat, imp in fi_iiot:
    print(f"    {feat:30s} {imp:.4f}")

# Save feature importance
fi_data = {
    "field_sensor": [{"feature": f, "importance": round(i, 4)} for f, i in fi_main],
    "iiot_machine": [{"feature": f, "importance": round(i, 4)} for f, i in fi_iiot]
}
with open(os.path.join(model_dir, "feature_importance.json"), "w") as f:
    json.dump(fi_data, f, indent=2)

# ──────────────────────────────────────────────────────────────
# 8.  DATASET STATISTICS FOR UI
# ──────────────────────────────────────────────────────────────
print("\n[8/8]  Saving dataset statistics …")

# Compute statistics for the UI dashboard
stats = {
    "field_sensor": {
        "total_records": int(df_main.shape[0]),
        "total_features": len(feature_cols_main),
        "failure_count": int(y_main.sum()),
        "normal_count": int((y_main == 0).sum()),
        "failure_rate_pct": round(float(y_main.mean()) * 100, 2),
        "equipment_count": int(df_main["equipment_id"].nunique()) if "equipment_id" in df_main.columns else 0,
        "well_count": int(df_main["well_id"].nunique()) if "well_id" in df_main.columns else 0,
        "sensor_types": int(df_main["sensor_tag"].nunique()) if "sensor_tag" in df_main.columns else 0,
        "operating_states": {
            "run": int((df_main["operating_state"] == label_encoders_main["operating_state"].transform(["run"])[0]).sum()),
            "idle": int((df_main["operating_state"] == label_encoders_main["operating_state"].transform(["idle"])[0]).sum()),
            "stop": int((df_main["operating_state"] == label_encoders_main["operating_state"].transform(["stop"])[0]).sum()),
            "shutdown": int((df_main["operating_state"] == label_encoders_main["operating_state"].transform(["shutdown"])[0]).sum()),
            "startup": int((df_main["operating_state"] == label_encoders_main["operating_state"].transform(["startup"])[0]).sum()),
        },
        "measurement_stats": {
            "mean": round(float(df_main["measurement_value"].mean()), 2),
            "std": round(float(df_main["measurement_value"].std()), 2),
            "min": round(float(df_main["measurement_value"].min()), 2),
            "max": round(float(df_main["measurement_value"].max()), 2),
        },
        "temp_stats": {
            "mean": round(float(df_main["Temp_p"].mean()), 2),
            "std": round(float(df_main["Temp_p"].std()), 2),
            "min": round(float(df_main["Temp_p"].min()), 2),
            "max": round(float(df_main["Temp_p"].max()), 2),
        }
    },
    "iiot_machine": {
        "total_records": int(df_iiot.shape[0]),
        "total_features": len(iiot_all_features),
        "failure_count": int(y_iiot.sum()),
        "normal_count": int((y_iiot == 0).sum()),
        "failure_rate_pct": round(float(y_iiot.mean()) * 100, 2),
        "sensor_stats": {}
    }
}

# IIoT sensor statistics
for col in iiot_feature_cols:
    stats["iiot_machine"]["sensor_stats"][col] = {
        "mean": round(float(df_iiot[col].mean()), 2),
        "std": round(float(df_iiot[col].std()), 2),
        "min": round(float(df_iiot[col].min()), 2),
        "max": round(float(df_iiot[col].max()), 2)
    }

with open(os.path.join(model_dir, "dataset_stats.json"), "w") as f:
    json.dump(stats, f, indent=2)

print(f"\n  ✅ All artifacts saved to: {model_dir}/")

print("\n" + "=" * 70)
print("  TRAINING COMPLETE — PIPELINE SUMMARY")
print("=" * 70)
print(f"""
  Model A (Field Sensor):
    • Accuracy:  {acc_m:.4f}   F1: {f1_m:.4f}   ROC AUC: {auc_m:.4f}
    • CV F1:     {cv_scores_m.mean():.4f} ± {cv_scores_m.std():.4f}

  Model B (IIoT Machine):
    • Accuracy:  {acc_i:.4f}   F1: {f1_i:.4f}   ROC AUC: {auc_i:.4f}
    • CV F1:     {cv_scores_i.mean():.4f} ± {cv_scores_i.std():.4f}

  Artifacts saved:
    • model/model_field_sensor.joblib
    • model/model_iiot_machine.joblib
    • model/scaler_field_sensor.joblib
    • model/scaler_iiot_machine.joblib
    • model/label_encoders_main.joblib
    • model/config.json
    • model/metrics.json
    • model/feature_importance.json
    • model/dataset_stats.json
""")
