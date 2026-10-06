"""Generate a richer, clinically-informed synthetic symptom dataset.

The original CSV uses six coarse features (Days, four binary flags, Body_Area)
where most combinations map to several diseases, capping any model near 51%.
This generator adds features that actually differentiate the eight conditions
in this project — age, lesion morphology, distribution, systemic signs and
exposure history.

NOTE ON VALIDITY: these are synthetic labels produced by rules written below.
A model trained on this can score highly because the rules are learnable.
That demonstrates the pipeline works; it is NOT evidence of clinical accuracy.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
ROWS_PER_CLASS = 2000

AGE_BANDS = ["0-12", "13-17", "18-34", "35-54", "55-74", "75+"]
MORPHOLOGY = [
    "Vesicles", "Pustules", "Honey-coloured crust", "Scaling ring",
    "Nail thickening", "Serpiginous track", "Diffuse erythema", "Grouped blisters",
]
DISTRIBUTION = [
    "Unilateral band", "Generalised", "Interdigital", "Nails only",
    "Circumferential", "Trunk and face", "Exposed skin",
]
SYSTEMIC = ["Fever present", "No other symptoms", "Fatigue", "Lymph node swelling"]
EXPOSURE = ["No relevant contact", "Wet footwear", "School contact", "Soil or sand", "Household contact"]
BODY_AREAS = ["Small/Localized Area", "Upper Body", "Lower Body", "Full Body", "Private Area"]
SPEED = ["Sudden", "Gradual"]
FEVER = ["Absent", "Present"]

# Weighted clinical profiles: (feature -> probability distribution)
PROFILES = {
    "Cellulitis": {
        "Age": [0.02, 0.03, 0.15, 0.30, 0.30, 0.20],
        "Itching": [0.20, 0.25, 0.50, 0.50, 0.55, 0.45],
        "Pus": [0.30, 0.45, 0.55, 0.55, 0.60, 0.50],
        "Pain": [0.75, 0.80, 0.90, 0.90, 0.85, 0.80],
        "Redness": [0.90, 0.95, 0.97, 0.97, 0.96, 0.92],
        "Morphology": [0.70, 0.10, 0.02, 0.02, 0.01, 0.01, 0.14, 0.00],
        "Distribution": [0.00, 0.10, 0.08, 0.00, 0.05, 0.12, 0.65],
        "Systemic": [0.35, 0.30, 0.20, 0.15],
        "Exposure": [0.70, 0.06, 0.04, 0.04, 0.16],
        "Body_Area": [0.20, 0.20, 0.35, 0.10, 0.15],
        "Speed": [0.65, 0.35],
        "Fever_flag": [0.35, 0.65],
    },
    "Impetigo": {
        "Age": [0.55, 0.20, 0.12, 0.08, 0.03, 0.02],
        "Itching": [0.35, 0.45, 0.55, 0.50, 0.45, 0.40],
        "Pus": [0.85, 0.88, 0.80, 0.72, 0.65, 0.60],
        "Pain": [0.25, 0.30, 0.35, 0.35, 0.35, 0.35],
        "Redness": [0.70, 0.75, 0.70, 0.68, 0.62, 0.58],
        "Morphology": [0.02, 0.10, 0.80, 0.03, 0.01, 0.00, 0.04, 0.00],
        "Distribution": [0.00, 0.15, 0.05, 0.00, 0.02, 0.55, 0.23],
        "Systemic": [0.12, 0.70, 0.10, 0.08],
        "Exposure": [0.15, 0.03, 0.65, 0.05, 0.12],
        "Body_Area": [0.25, 0.30, 0.20, 0.10, 0.15],
        "Speed": [0.70, 0.30],
        "Fever_flag": [0.80, 0.20],
    },
    "Athlete's Foot": {
        "Age": [0.05, 0.20, 0.30, 0.25, 0.15, 0.05],
        "Itching": [0.40, 0.70, 0.85, 0.85, 0.80, 0.70],
        "Pus": [0.25, 0.35, 0.40, 0.40, 0.35, 0.30],
        "Pain": [0.20, 0.30, 0.35, 0.35, 0.30, 0.30],
        "Redness": [0.35, 0.55, 0.65, 0.65, 0.60, 0.50],
        "Morphology": [0.02, 0.05, 0.03, 0.30, 0.25, 0.00, 0.05, 0.00],
        "Distribution": [0.00, 0.10, 0.60, 0.15, 0.05, 0.03, 0.07],
        "Systemic": [0.02, 0.90, 0.05, 0.03],
        "Exposure": [0.20, 0.62, 0.08, 0.03, 0.07],
        "Body_Area": [0.55, 0.05, 0.35, 0.02, 0.03],
        "Speed": [0.45, 0.55],
        "Fever_flag": [0.95, 0.05],
    },
    "Nail Fungus": {
        "Age": [0.01, 0.04, 0.18, 0.27, 0.32, 0.18],
        "Itching": [0.25, 0.35, 0.45, 0.45, 0.42, 0.40],
        "Pus": [0.10, 0.12, 0.15, 0.15, 0.14, 0.12],
        "Pain": [0.10, 0.12, 0.20, 0.20, 0.20, 0.18],
        "Redness": [0.12, 0.18, 0.25, 0.28, 0.28, 0.25],
        "Morphology": [0.00, 0.02, 0.01, 0.05, 0.88, 0.00, 0.02, 0.02],
        "Distribution": [0.00, 0.02, 0.20, 0.70, 0.02, 0.01, 0.05],
        "Systemic": [0.01, 0.96, 0.02, 0.01],
        "Exposure": [0.70, 0.18, 0.02, 0.02, 0.08],
        "Body_Area": [0.70, 0.05, 0.20, 0.02, 0.03],
        "Speed": [0.05, 0.95],
        "Fever_flag": [0.98, 0.02],
    },
    "Ringworm": {
        "Age": [0.10, 0.25, 0.28, 0.20, 0.12, 0.05],
        "Itching": [0.55, 0.75, 0.82, 0.78, 0.70, 0.60],
        "Pus": [0.10, 0.15, 0.18, 0.18, 0.15, 0.12],
        "Pain": [0.12, 0.18, 0.22, 0.22, 0.20, 0.18],
        "Redness": [0.45, 0.65, 0.70, 0.68, 0.62, 0.55],
        "Morphology": [0.00, 0.04, 0.02, 0.85, 0.01, 0.03, 0.05, 0.00],
        "Distribution": [0.00, 0.15, 0.15, 0.02, 0.55, 0.08, 0.05],
        "Systemic": [0.02, 0.88, 0.07, 0.03],
        "Exposure": [0.20, 0.10, 0.25, 0.05, 0.40],
        "Body_Area": [0.35, 0.20, 0.25, 0.08, 0.12],
        "Speed": [0.30, 0.70],
        "Fever_flag": [0.95, 0.05],
    },
    "Cutaneous Larva Migrans": {
        "Age": [0.08, 0.15, 0.35, 0.25, 0.12, 0.05],
        "Itching": [0.75, 0.82, 0.88, 0.85, 0.80, 0.70],
        "Pus": [0.05, 0.08, 0.10, 0.10, 0.08, 0.08],
        "Pain": [0.25, 0.30, 0.35, 0.35, 0.32, 0.30],
        "Redness": [0.35, 0.50, 0.58, 0.55, 0.50, 0.45],
        "Morphology": [0.00, 0.02, 0.00, 0.02, 0.01, 0.92, 0.03, 0.00],
        "Distribution": [0.00, 0.10, 0.05, 0.00, 0.03, 0.07, 0.75],
        "Systemic": [0.01, 0.92, 0.05, 0.02],
        "Exposure": [0.08, 0.08, 0.02, 0.78, 0.04],
        "Body_Area": [0.20, 0.10, 0.45, 0.10, 0.15],
        "Speed": [0.45, 0.55],
        "Fever_flag": [0.96, 0.04],
    },
    "Chickenpox": {
        "Age": [0.30, 0.35, 0.22, 0.08, 0.03, 0.02],
        "Itching": [0.75, 0.85, 0.82, 0.75, 0.70, 0.65],
        "Pus": [0.15, 0.18, 0.20, 0.18, 0.15, 0.15],
        "Pain": [0.35, 0.45, 0.45, 0.42, 0.40, 0.40],
        "Redness": [0.65, 0.75, 0.72, 0.68, 0.62, 0.58],
        "Morphology": [0.72, 0.08, 0.01, 0.01, 0.00, 0.00, 0.08, 0.10],
        "Distribution": [0.00, 0.70, 0.03, 0.00, 0.02, 0.22, 0.03],
        "Systemic": [0.55, 0.20, 0.18, 0.07],
        "Exposure": [0.10, 0.02, 0.60, 0.03, 0.25],
        "Body_Area": [0.10, 0.25, 0.25, 0.35, 0.05],
        "Speed": [0.85, 0.15],
        "Fever_flag": [0.35, 0.65],
    },
    "Shingles": {
        "Age": [0.00, 0.02, 0.10, 0.28, 0.38, 0.22],
        "Itching": [0.40, 0.42, 0.50, 0.48, 0.45, 0.42],
        "Pus": [0.08, 0.10, 0.12, 0.12, 0.12, 0.10],
        "Pain": [0.80, 0.88, 0.92, 0.93, 0.90, 0.85],
        "Redness": [0.60, 0.72, 0.78, 0.80, 0.78, 0.72],
        "Morphology": [0.25, 0.03, 0.00, 0.00, 0.00, 0.00, 0.05, 0.67],
        "Distribution": [0.80, 0.05, 0.01, 0.00, 0.01, 0.06, 0.07],
        "Systemic": [0.28, 0.35, 0.25, 0.12],
        "Exposure": [0.85, 0.02, 0.02, 0.02, 0.09],
        "Body_Area": [0.45, 0.30, 0.10, 0.05, 0.10],
        "Speed": [0.90, 0.10],
        "Fever_flag": [0.60, 0.40],
    },
}

CHOICES = {
    "Age": AGE_BANDS,
    "Morphology": MORPHOLOGY,
    "Distribution": DISTRIBUTION,
    "Systemic": SYSTEMIC,
    "Exposure": EXPOSURE,
    "Body_Area": BODY_AREAS,
    "Speed": SPEED,
    "Fever_flag": FEVER,
}


def sample_row(disease):
    profile = PROFILES[disease]
    row = {}

    for key, options in CHOICES.items():
        weights = np.asarray(profile[key], dtype=float)
        weights = weights / weights.sum()
        row[key] = RNG.choice(options, p=weights)

    # Binary symptoms vary by age band; interpolate the per-band weights.
    age_index = AGE_BANDS.index(row["Age"])
    age_axis = range(len(AGE_BANDS))
    for flag in ("Itching", "Pus", "Pain", "Redness"):
        probability = float(np.interp(age_index, age_axis, profile[flag]))
        row[flag] = int(RNG.random() < probability)

    days = int(np.clip(RNG.gamma(2.0, 40), 0, 365))
    row["Days"] = days
    row["Days_Band"] = (
        "0-3 days" if days <= 3 else
        "4-7 days" if days <= 7 else
        "1-4 weeks" if days <= 30 else
        "1-6 months" if days <= 180 else
        "6+ months"
    )
    row["Disease"] = disease
    return row


def build(rows_per_class=ROWS_PER_CLASS):
    records = []
    for disease in PROFILES:
        for _ in range(rows_per_class):
            records.append(sample_row(disease))
    frame = pd.DataFrame(records)
    return frame.sample(frac=1.0, random_state=42).reset_index(drop=True)


if __name__ == "__main__":
    out = "skin_disease_v2_dataset.csv"
    df = build()
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rows x {df.shape[1]} columns")
    print(df["Disease"].value_counts().to_string())
    print()
    print("duplicates:", df.duplicated().sum())