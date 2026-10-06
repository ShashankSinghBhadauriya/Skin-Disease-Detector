"""Model loading and inference for the CNN and XGBoost models."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
import types


def _shim_cv2():
    """opencv-python is built against NumPy 1.x and raises _ARRAY_API under 2.x.

    Keras imports cv2 internally for visualisation helpers we never call, so a
    stub keeps the import chain alive without affecting model behaviour.
    """
    try:
        import cv2  # noqa: F401

        return
    except Exception:
        pass

    stub = types.ModuleType("cv2")

    def _unavailable(name):
        raise AttributeError(f"cv2 stub: {name} is unavailable")

    stub.__getattr__ = _unavailable
    sys.modules["cv2"] = stub


_shim_cv2()

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

from ui import CLASS_NAMES, MODEL_PATH, SYMPTOM_FIELDS, TARGET_SIZE, XGB_BUNDLE_PATH

CATEGORICAL_DEFAULTS = {
    "Age": "35-54",
    "Morphology": "Diffuse erythema",
    "Distribution": "Exposed skin",
    "Systemic": "No other symptoms",
    "Exposure": "No relevant contact",
    "Body_Area": "Small/Localized Area",
    "Speed": "Gradual",
    "Fever_flag": "Absent",
    "Days_Band": "1-4 weeks",
}


def days_to_band(days):
    """Bucket a raw day count the same way the dataset generator does."""
    if days <= 3:
        return "0-3 days"
    if days <= 7:
        return "4-7 days"
    if days <= 30:
        return "1-4 weeks"
    if days <= 180:
        return "1-6 months"
    return "6+ months"


@st.cache_resource(show_spinner="Loading the image model...")
def get_image_model():
    return load_model(MODEL_PATH)


@st.cache_resource(show_spinner="Loading the symptom model...")
def get_symptom_bundle():
    if not os.path.exists(XGB_BUNDLE_PATH):
        return None
    return joblib.load(XGB_BUNDLE_PATH)


def preprocess_image(image, target_size=TARGET_SIZE):
    image = image.convert("RGB").resize(target_size)
    array = np.asarray(image, dtype=float) / 255.0
    return np.expand_dims(array, axis=0)


def predict_image(model, image):
    with st.spinner("Analyzing the image..."):
        probabilities = model.predict(preprocess_image(image), verbose=0)[0]
    ranked = np.argsort(probabilities)[::-1]
    return [(CLASS_NAMES[i], float(probabilities[i])) for i in ranked]


def predict_symptoms(bundle, symptoms):
    """Build the feature frame the trained bundle expects, then predict."""
    features = bundle["features"]
    categorical = bundle.get("categorical", [])

    if "Days_Band" in features and "Days" in symptoms:
        symptoms = dict(symptoms, Days_Band=days_to_band(int(symptoms["Days"])))

    row = {name: symptoms.get(name) for name in features}

    for column in categorical:
        value = row.get(column)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            row[column] = CATEGORICAL_DEFAULTS.get(column)
        elif isinstance(value, str) and value.strip().lower() in {"none", "nan", "null", ""}:
            # XGBoost reads these as missing values, which breaks category lookup.
            row[column] = CATEGORICAL_DEFAULTS.get(column, "No other symptoms")

    frame = pd.DataFrame([row], columns=features)
    for column in categorical:
        frame[column] = frame[column].astype("category")
    for column in bundle.get("binary", []):
        frame[column] = frame[column].astype("int64")

    with st.spinner("Analyzing the symptoms..."):
        probabilities = bundle["model"].predict_proba(frame)[0]
    classes = list(bundle["encoder"].classes_)
    ranked = np.argsort(probabilities)[::-1]
    return [(classes[i], float(probabilities[i])) for i in ranked]


def to_vector(ranked, class_order):
    lookup = dict(ranked)
    return np.array([lookup[name] for name in class_order], dtype=float)


def fuse(image_ranked, symptom_ranked, weight=0.75):
    """Blend the two models' probability vectors over the CNN class order."""
    blended = weight * to_vector(image_ranked, CLASS_NAMES) + (
        1 - weight
    ) * to_vector(symptom_ranked, CLASS_NAMES)
    blended = blended / blended.sum()
    return sorted(zip(CLASS_NAMES, blended), key=lambda pair: pair[1], reverse=True)