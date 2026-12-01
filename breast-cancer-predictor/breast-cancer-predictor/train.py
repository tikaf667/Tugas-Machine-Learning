"""Training pipeline: Breast Cancer Wisconsin (Diagnostic).

Dijalankan manual:   python train.py  (dari folder mana pun)
Menghasilkan:        model/model_kanker.pkl, model/fitur_kanker.pkl, model/metrics.json
"""
import json
import os
import warnings

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# Path dihitung dari lokasi file ini, supaya jalan dari folder mana pun
# (termasuk Streamlit Cloud saat app berada di subfolder repo).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "breast_cancer.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model_kanker.pkl")
FITUR_PATH = os.path.join(MODEL_DIR, "fitur_kanker.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering: harus sama persis antara training dan aplikasi."""
    d = d.copy()
    d["radius_worst_ratio"] = d["worst radius"] / d["mean radius"]
    d["concavity_worst_ratio"] = d["worst concave points"] / (d["mean concave points"] + 1e-6)
    return d


def load_data() -> pd.DataFrame:
    """Baca CSV. Kolom 'target': 0 = jinak, 1 = ganas."""
    return pd.read_csv(DATA_PATH)


def train_and_save(verbose: bool = True) -> dict:
    df = load_data()
    X, y = df.drop(columns=["target"]), df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_fe, X_test_fe = add_features(X_train), add_features(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [100, 300], "max_depth": [None, 8],
             "min_samples_leaf": [1, 3], "class_weight": [None, "balanced"]}),
        "SVM_RBF": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(probability=True, random_state=42))]),
            {"clf__C": [0.5, 1, 5, 10], "clf__gamma": ["scale", 0.01],
             "clf__class_weight": [None, "balanced"]}),
    }

    hasil, evaluasi = {}, {}
    for nama, (est, grid) in models.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="recall", n_jobs=-1)
        gs.fit(X_train_fe, y_train)
        yp = gs.predict(X_test_fe)
        pr = gs.predict_proba(X_test_fe)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, yp).ravel()
        hasil[nama] = gs
        evaluasi[nama] = {
            "akurasi": accuracy_score(y_test, yp),
            "precision": precision_score(y_test, yp),
            "recall": recall_score(y_test, yp),
            "f1": f1_score(y_test, yp),
            "roc_auc": roc_auc_score(y_test, pr),
            "cv_recall": gs.best_score_,
            "param": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                      for k, v in gs.best_params_.items()},
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        if verbose:
            m = evaluasi[nama]
            print(f"{nama:20s} acc={m['akurasi']:.4f} recall={m['recall']:.4f} "
                  f"f1={m['f1']:.4f} auc={m['roc_auc']:.4f}")

    # pilih model: recall tertinggi, lalu F1, lalu ROC-AUC
    terbaik = max(evaluasi, key=lambda n: (evaluasi[n]["recall"],
                                           evaluasi[n]["f1"], evaluasi[n]["roc_auc"]))
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(hasil[terbaik].best_estimator_, MODEL_PATH)
    joblib.dump(list(X_train_fe.columns), FITUR_PATH)
    info = {"model_terbaik": terbaik, "n_train": int(len(X_train)),
            "n_test": int(len(X_test)), "evaluasi": evaluasi}
    with open(METRICS_PATH, "w") as f:
        json.dump(info, f, indent=2)
    if verbose:
        print(f"\nModel terbaik: {terbaik} -> disimpan di {MODEL_PATH}")
    return info


if __name__ == "__main__":
    train_and_save()
