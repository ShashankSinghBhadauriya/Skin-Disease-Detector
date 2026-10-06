"""Train an XGBoost classifier on the synthetic skin-disease symptom dataset."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

CSV_PATH = "skin_disease_6000_synthetic_dataset.csv"
RANDOM_STATE = 42

FEATURES = ["Days", "Itching", "Pus", "Pain", "Redness", "Body_Area"]
TARGET = "Disease"


def load_data():
    df = pd.read_csv(CSV_PATH)
    df = df[FEATURES + [TARGET]].copy()
    df["Body_Area"] = df["Body_Area"].astype("category")
    return df


def build_model(n_classes):
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        enable_categorical=True,
    )


def evaluate(model, X, y, y_proba, label, encoder):
    predicted = y_proba.argmax(axis=1)
    print(f"\n{'=' * 60}")
    print(f"{label}")
    print("=" * 60)
    print(f"accuracy: {accuracy_score(y, predicted):.4f}")
    print()
    print(classification_report(y, predicted, target_names=encoder.classes_, zero_division=0))
    print("confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(
        confusion_matrix(y, predicted),
        index=encoder.classes_,
        columns=encoder.classes_,
    ).to_string())
    return accuracy_score(y, predicted)


def main():
    df = load_data()
    print(f"loaded {len(df)} rows, {len(df.drop_duplicates())} unique")

    deduped = df.drop_duplicates().reset_index(drop=True)
    print(f"training on {len(deduped)} deduplicated rows")

    encoder = LabelEncoder()
    deduped[TARGET] = encoder.fit_transform(deduped[TARGET])
    print(f"classes: {list(encoder.classes_)}")

    X = deduped[FEATURES]
    y = deduped[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\ntrain {len(X_train)} / test {len(X_test)}")

    model = build_model(len(encoder.classes_))
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)
    dedup_acc = evaluate(model, X_test, y_test, y_proba, "TEST SET (deduplicated)", encoder)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(build_model(len(encoder.classes_)), X, y, cv=cv, n_jobs=-1)
    print(f"\n{'=' * 60}")
    print("5-fold CV on deduplicated data")
    print("=" * 60)
    print(f"mean: {cv_scores.mean():.4f}  std: {cv_scores.std():.4f}")
    print(f"folds: {np.round(cv_scores, 4)}")

    full = df.copy()
    full[TARGET] = encoder.transform(full[TARGET])
    full_X, full_y = full[FEATURES], full[TARGET]
    leaky_model = build_model(len(encoder.classes_))
    leaky_model.fit(full_X, full_y)
    leaky_pred = leaky_model.predict(full_X)
    leaky_acc = accuracy_score(full_y, leaky_pred)

    print(f"\n{'=' * 60}")
    print("DUPLICATE-AWARE COMPARISON")
    print("=" * 60)
    print(f"deduplicated test accuracy: {dedup_acc:.4f}")
    print(f"naive (with duplicates):   {leaky_acc:.4f}")
    print(f"inflation from duplicates:  {leaky_acc - dedup_acc:+.4f}")

    importances = pd.Series(
        model.feature_importances_, index=FEATURES
    ).sort_values(ascending=False)
    print(f"\n{'=' * 60}")
    print("FEATURE IMPORTANCE (gain)")
    print("=" * 60)
    print(importances.to_string())

    model.save_model("skin_disease_xgb_model.json")
    print("\nsaved model -> skin_disease_xgb_model.json")

    import joblib

    joblib.dump(
        {"model": model, "encoder": encoder, "features": FEATURES},
        "skin_disease_xgb_bundle.joblib",
    )
    print("saved bundle -> skin_disease_xgb_bundle.joblib")


if __name__ == "__main__":
    main()