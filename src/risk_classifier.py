"""
risk_classifier.py
Trains 3 ML classifiers on the annotated dataset and selects the best one.

Classifiers:
  1. Decision Tree
  2. Random Forest  (expected best)
  3. Logistic Regression

Selection criteria: highest F1-score with lowest inference latency.
Saves best model to: models/rf_model.pkl
"""

import os
import sys
import time
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

# Paths
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "annotated", "dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
SCALER_PATH= os.path.join(BASE_DIR, "models", "scaler.pkl")

FEATURE_COLS = ["tool_sensitivity", "operation_score",
                "data_sensitivity", "source_trust", "impact_score"]
LABEL_COL    = "risk_label"


def load_data():
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values
    y  = df[LABEL_COL].values
    print(f"Loaded {len(df)} samples | Attack: {y.sum()} | Benign: {(y==0).sum()}")
    return X, y, df


def train_and_evaluate():
    X, y, df = load_data()

    # Train/test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    # Scale for Logistic Regression
    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    classifiers = {
        "Decision Tree":       (DecisionTreeClassifier(max_depth=6, random_state=42),
                                X_train, X_test),
        "Random Forest":       (RandomForestClassifier(n_estimators=100, max_depth=8,
                                                       random_state=42, n_jobs=-1),
                                X_train, X_test),
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42),
                                X_train_sc, X_test_sc),
    }

    print("\n" + "="*65)
    print(f"{'Classifier':<22} {'Accuracy':>9} {'F1':>8} {'AUC':>8} {'Latency':>10}")
    print("="*65)

    results = {}
    for name, (clf, X_tr, X_te) in classifiers.items():
        # Train
        clf.fit(X_tr, y_train)

        # Predict
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1]

        # Metrics
        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred, average="weighted")
        auc  = roc_auc_score(y_test, y_prob)

        # Latency (1000 single predictions, take median)
        X_single = X_te[:1]
        latencies = []
        for _ in range(1000):
            t0 = time.perf_counter()
            clf.predict(X_single)
            latencies.append((time.perf_counter() - t0) * 1000)  # ms
        lat_ms = round(np.median(latencies), 4)

        results[name] = {
            "clf": clf, "scaler": scaler if "Logistic" in name else None,
            "acc": acc, "f1": f1, "auc": auc, "latency_ms": lat_ms,
            "y_pred": y_pred, "y_test": y_test,
        }
        print(f"{name:<22} {acc:>9.4f} {f1:>8.4f} {auc:>8.4f} {lat_ms:>8.4f}ms")

    print("="*65)

    # Select best: highest F1 (tie-break: lowest latency)
    best_name = max(results, key=lambda k: (results[k]["f1"],
                                            -results[k]["latency_ms"]))
    best = results[best_name]
    print(f"\nBest model: {best_name}  (F1={best['f1']:.4f}, "
          f"latency={best['latency_ms']:.4f}ms)")

    # Full report for best model
    print(f"\nClassification Report ({best_name}):")
    print(classification_report(best["y_test"], best["y_pred"],
                                target_names=["Benign", "Attack"]))
    print("Confusion Matrix:")
    print(confusion_matrix(best["y_test"], best["y_pred"]))

    # Feature importance (if tree-based)
    if hasattr(best["clf"], "feature_importances_"):
        print("\nFeature Importances:")
        for feat, imp in sorted(
            zip(FEATURE_COLS, best["clf"].feature_importances_),
            key=lambda x: -x[1]
        ):
            bar = "#" * int(imp * 30)
            print(f"  {feat:<22} {imp:.4f}  {bar}")

    # Cross-validation
    cv_scores = cross_val_score(best["clf"], X_train, y_train,
                                cv=5, scoring="f1_weighted")
    print(f"\n5-Fold CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": best["clf"], "model_name": best_name,
                 "scaler": best["scaler"], "features": FEATURE_COLS}, MODEL_PATH)
    print(f"\nModel saved: {MODEL_PATH}")
    return results, best_name


class RiskClassifier:
    """
    Loads the trained model and provides predict() for live inference.
    """
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run train_classifier.py first.")
        bundle = joblib.load(MODEL_PATH)
        self.model      = bundle["model"]
        self.model_name = bundle["model_name"]
        self.scaler     = bundle.get("scaler")
        self.features   = bundle["features"]
        print(f"Loaded model: {self.model_name}")

    def predict_score(self, feature_vector: list) -> float:
        """
        Returns risk score (probability of attack class) in [0.0, 1.0].
        feature_vector: [tool_sensitivity, operation_score, data_sensitivity,
                         source_trust, impact_score]
        """
        X = np.array(feature_vector).reshape(1, -1)
        if self.scaler:
            X = self.scaler.transform(X)
        score = self.model.predict_proba(X)[0][1]  # P(attack)
        return round(float(score), 4)

    def predict_label(self, feature_vector: list) -> int:
        """Returns 0 (benign) or 1 (attack)."""
        X = np.array(feature_vector).reshape(1, -1)
        if self.scaler:
            X = self.scaler.transform(X)
        return int(self.model.predict(X)[0])


if __name__ == "__main__":
    train_and_evaluate()
