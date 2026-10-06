"""Evaluate both models and cache metrics to model_metrics.json for the Streamlit UI.

Run once:  python evaluate_models.py
"""

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import types


def _shim_cv2():
    """opencv-python is built against NumPy 1.x and raises _ARRAY_API under 2.x.

    Keras imports cv2 for visualisation utilities we never call, so a stub keeps
    the import chain alive without changing any model behaviour.
    """
    try:
        import cv2  # noqa: F401

        return
    except Exception:
        pass

    stub = types.ModuleType("cv2")
    stub.__getattr__ = lambda name: (_ for _ in ()).throw(
        AttributeError(f"cv2 stub: {name} unavailable")
    )
    sys.modules["cv2"] = stub


_shim_cv2()

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tensorflow.keras.models import load_model

CLASS_NAMES = [
    "Cellulitis", "Impetigo", "Athlete's Foot", "Nail Fungus",
    "Ringworm", "Cutaneous Larva Migrans", "Chickenpox", "Shingles",
]

FOLDER_TO_CLASS = {
    "BA- cellulitis": "Cellulitis",
    "BA-impetigo": "Impetigo",
    "FU-athlete-foot": "Athlete's Foot",
    "FU-nail-fungus": "Nail Fungus",
    "FU-ringworm": "Ringworm",
    "PA-cutaneous-larva-migrans": "Cutaneous Larva Migrans",
    "VI-chickenpox": "Chickenpox",
    "VI-shingles": "Shingles",
}

CSV_PATH = "skin_disease_v2_dataset.csv"
MODEL_PATH = "skin_disease_model.h5"
BUNDLE_PATH = "skin_disease_xgb_bundle.joblib"
OUT_PATH = "model_metrics.json"
DATA_ROOT = "skin-disease-datasaet"


def evaluate_cnn(batch_size=32):
    model = load_model(MODEL_PATH)
    y_pred = []
    y_true, batch_images, batch_labels = [], [], []

    def flush():
        if not batch_images:
            return
        batch = np.asarray(batch_images, dtype=float) / 255.0
        predictions = model.predict(batch, verbose=0)
        y_pred.extend(int(np.argmax(row)) for row in predictions)
        batch_images.clear()

    for split in ["train_set", "test_set"]:
        for folder, label in FOLDER_TO_CLASS.items():
            folder_path = os.path.join(DATA_ROOT, split, folder)
            if not os.path.isdir(folder_path):
                continue
            for filename in sorted(os.listdir(folder_path)):
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                image = Image.open(os.path.join(folder_path, filename)).convert("RGB")
                image = image.resize((150, 150))
                batch_images.append(np.asarray(image, dtype=float))
                batch_labels.append(CLASS_NAMES.index(label))
                if len(batch_images) >= batch_size:
                    y_true.extend(batch_labels)
                    batch_labels.clear()
                    flush()
    y_true.extend(batch_labels)
    flush()

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred).tolist()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_samples": int(len(y_true)),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "confusion_matrix": matrix,
        "labels": CLASS_NAMES,
    }


def evaluate_xgb():
    bundle = joblib.load(BUNDLE_PATH)
    features = bundle["features"]
    categorical = bundle.get("categorical", [])
    binary = bundle.get("binary", [])
    raw = pd.read_csv(CSV_PATH)[features + ["Disease"]]
    classes = list(bundle["encoder"].classes_)

    deduped = raw.drop_duplicates().reset_index(drop=True)
    for column in categorical:
        deduped[column] = deduped[column].astype("category")
    y = bundle["encoder"].transform(deduped["Disease"])
    X = deduped[features]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(bundle["model"], X, y, cv=cv, n_jobs=1)

    y_pred = bundle["model"].predict(X)
    report = classification_report(
        y, y_pred, target_names=classes, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y, y_pred).tolist()

    naive = raw.copy()
    for column in categorical:
        naive[column] = naive[column].astype("category")
    naive["Disease"] = bundle["encoder"].transform(naive["Disease"])
    naive_acc = float(
        accuracy_score(
            naive["Disease"], bundle["model"].predict(naive[features])
        )
    )

    importances = bundle["model"].feature_importances_

    return {
        "accuracy_cv": float(scores.mean()),
        "cv_std": float(scores.std()),
        "cv_folds": [float(s) for s in scores],
        "n_samples": int(len(deduped)),
        "raw_rows": int(len(raw)),
        "duplicates": int(len(raw) - len(deduped)),
        "accuracy_fit": float(accuracy_score(y, y_pred)),
        "naive_accuracy": naive_acc,
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in classes
        },
        "confusion_matrix": matrix,
        "labels": classes,
        "feature_importance": {
            name: float(value) for name, value in zip(features, importances)
        },
    }


def main():
    print("evaluating CNN on image dataset...")
    cnn = evaluate_cnn()
    print(f"  accuracy {cnn['accuracy']:.4f} on {cnn['n_samples']} images")

    print("evaluating XGBoost on symptom CSV...")
    xgb = evaluate_xgb()
    print(f"  cv accuracy {xgb['accuracy_cv']:.4f} on {xgb['n_samples']} rows")

    payload = {"cnn": cnn, "xgb": xgb, "class_names": CLASS_NAMES}
    with open(OUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()