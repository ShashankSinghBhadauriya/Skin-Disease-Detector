"""Train the XGBoost symptom model on the richer v2 dataset."""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

CSV_PATH = "skin_disease_v2_dataset.csv"
RANDOM_STATE = 42

BINARY = ["Itching", "Pus", "Pain", "Redness"]
CATEGORICAL = ["Age", "Morphology", "Distribution", "Systemic", "Exposure",
               "Body_Area", "Speed", "Fever_flag", "Days_Band"]
TARGET = "Disease"

METADATA_COLUMNS = ["Disease"]


def load():
    df = pd.read_csv(CSV_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    for column in CATEGORICAL:
        df[column] = df[column].astype("category")
    return df


def features_of(df):
    return df[BINARY + CATEGORICAL]


def build_model(n_classes):
    return XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=600,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        enable_categorical=True,
    )


def main():
    df = load()
    print(f"rows: {len(df)}, features: {len(features_of(df).columns)}")

    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TARGET])
    X = features_of(df)
    print("classes:", list(encoder.classes_))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"train {len(X_train)} / test {len(X_test)}")

    model = build_model(len(encoder.classes_))
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTEST accuracy: {accuracy:.4f}")
    print()
    print(classification_report(
        y_test, y_pred, target_names=encoder.classes_, zero_division=0
    ))
    print("confusion matrix:")
    print(pd.DataFrame(
        confusion_matrix(y_test, y_pred),
        index=encoder.classes_, columns=encoder.classes_,
    ).to_string())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(build_model(len(encoder.classes_)), X, y, cv=cv, n_jobs=1)
    print(f"\n5-fold CV: {scores.mean():.4f} +/- {scores.std():.4f}")
    print("folds:", np.round(scores, 4))

    importances = pd.Series(
        model.feature_importances_, index=X.columns
    ).sort_values(ascending=False)
    print("\nFEATURE IMPORTANCE:")
    print(importances.to_string())

    final = build_model(len(encoder.classes_))
    final.fit(X, y)
    final.save_model("skin_disease_xgb_model.json")

    joblib.dump(
        {
            "model": final,
            "encoder": encoder,
            "features": list(X.columns),
            "binary": BINARY,
            "categorical": CATEGORICAL,
        },
        "skin_disease_xgb_bundle.joblib",
    )
    print("\nsaved bundle -> skin_disease_xgb_bundle.joblib")
    print(f"test accuracy was {accuracy:.4f}")


if __name__ == "__main__":
    main()