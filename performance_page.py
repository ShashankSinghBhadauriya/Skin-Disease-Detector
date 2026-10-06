"""Model performance page: accuracy, confusion matrices, and feature importance."""

import json
import os

import pandas as pd
import streamlit as st

from ui import METRICS_PATH, render_hero





def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    try:
        with open(METRICS_PATH, encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None


def section_header(title, subtitle):
    st.markdown(f"###### {title}")
    if subtitle:
        st.markdown(f'<div class="muted">{subtitle}</div>', unsafe_allow_html=True)


def per_class_table(per_class):
    rows = []
    for name, stats in per_class.items():
        rows.append({
            "Condition": name,
            "Precision": f"{stats['precision'] * 100:.1f}%",
            "Recall": f"{stats['recall'] * 100:.1f}%",
            "F1": f"{stats['f1'] * 100:.1f}%",
            "Support": stats["support"],
        })
    frame = pd.DataFrame(rows).set_index("Condition")
    return frame.style.background_gradient(
        cmap="Purples", axis=None
    ).format(precision=1)


def confusion_heatmap(matrix, labels, title):
    st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
    frame = pd.DataFrame(matrix, index=labels, columns=labels)
    total = frame.values.sum()
    st.dataframe(
        frame.style.background_gradient(cmap="Purples").format("{:.0f}"),
        use_container_width=True,
    )
    st.caption(
        f"{total} samples. Rows are the true condition, columns the prediction."
    )


def cnn_section(metrics):
    cnn = metrics["cnn"]
    st.markdown("### Image model — CNN")
    st.markdown(
        f'<div class="muted">Evaluated on {cnn["n_samples"]:,} labelled images '
        "from the train and test folders.</div>",
        unsafe_allow_html=True,
    )

    columns = st.columns(3)
    columns[0].metric("Accuracy", f"{cnn['accuracy'] * 100:.2f}%")
    macro_f1 = sum(v["f1"] for v in cnn["per_class"].values()) / len(cnn["per_class"])
    columns[1].metric("Macro F1", f"{macro_f1 * 100:.2f}%")
    columns[2].metric("Images tested", f"{cnn['n_samples']:,}")

    section_header("Per-class scores", "How the CNN performs on each condition.")
    st.dataframe(per_class_table(cnn["per_class"]), use_container_width=True)

    section_header("Confusion matrix", "Where the CNN confuses one condition for another.")
    confusion_heatmap(cnn["confusion_matrix"], cnn["labels"], "CNN confusion matrix")

    recall = {name: stats["recall"] for name, stats in cnn["per_class"].items()}
    best = max(recall, key=recall.get)
    worst = min(recall, key=recall.get)
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Reading the results</div>
            <div style="color:#e8eaf0;line-height:1.6;">
                Recall is highest on <strong>{best}</strong> ({recall[best] * 100:.0f}%)
                and lowest on <strong>{worst}</strong> ({recall[worst] * 100:.0f}%).
                Low recall on {worst} means the CNN often misses it or labels it as
                something else — treat that prediction cautiously.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def xgb_section(metrics):
    xgb = metrics["xgb"]
    st.markdown("### Symptom model — XGBoost")
    st.markdown(
        f'<div class="muted">5-fold cross-validation on {xgb["n_samples"]:,} '
        "deduplicated rows from the synthetic symptom dataset.</div>",
        unsafe_allow_html=True,
    )

    columns = st.columns(4)
    columns[0].metric("CV accuracy", f"{xgb['accuracy_cv'] * 100:.2f}%")
    columns[1].metric("Std dev", f"{xgb['cv_std'] * 100:.2f}%")
    columns[2].metric("Unique rows", f"{xgb['n_samples']:,}")
    columns[3].metric("Duplicate rows", f"{xgb['duplicates']:,}")

    section_header(
        "Cross-validation folds",
        "Each fold trains on 80% and validates on 20%.",
    )
    folds = pd.DataFrame({
        "Fold": [f"Fold {i + 1}" for i in range(len(xgb["cv_folds"]))],
        "Accuracy": [f"{score * 100:.2f}%" for score in xgb["cv_folds"]],
    }).set_index("Fold")
    st.bar_chart(folds["Accuracy"], color="#22d3ee", height=260)

    section_header(
        "Duplicate leakage",
        "Why deduplicating the data matters for honest accuracy.",
    )
    compare = pd.DataFrame({
        "Method": ["With duplicates", "Deduplicated"],
        "Accuracy": [
            f"{xgb['naive_accuracy'] * 100:.2f}%",
            f"{xgb['accuracy_cv'] * 100:.2f}%",
        ],
    }).set_index("Method")
    st.bar_chart(compare["Accuracy"], color="#f59e0b", height=260)
    st.markdown(
        f"""
        <div class="danger">
            The raw file repeats many rows. Scoring on it inflates accuracy from
            <strong>{xgb['accuracy_cv'] * 100:.1f}%</strong> to
            <strong>{xgb['naive_accuracy'] * 100:.1f}%</strong> because identical
            rows land in both training and evaluation sets. Always deduplicate first.
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header("Per-class scores", "Recall by condition.")
    st.dataframe(per_class_table(xgb["per_class"]), use_container_width=True)

    section_header("Feature importance", "Which symptom inputs the model relies on most.")
    importance = pd.DataFrame({
        "Feature": list(xgb["feature_importance"].keys()),
        "Importance": list(xgb["feature_importance"].values()),
    }).set_index("Feature").sort_values("Importance", ascending=False)
    st.bar_chart(importance["Importance"], color="#7c5cff", height=280)

    recall = {name: stats["recall"] for name, stats in xgb["per_class"].items()}
    chance = 1 / len(xgb["labels"])
    weakest = sorted(recall, key=recall.get)[:3]
    top_feature = max(
        xgb["feature_importance"], key=xgb["feature_importance"].get
    )
    st.markdown(
        f"""
        <div class="card" style="border-color:var(--warn);">
            <div class="card-title">Honest limitations</div>
            <div style="color:#e8eaf0;line-height:1.6;">
                The weakest classes are
                <strong>{', '.join(weakest)}</strong> (lowest recall
                {min(recall.values()) * 100:.0f}%, against a {chance * 100:.1f}% chance
                baseline). The model leans hardest on
                <strong>{top_feature}</strong>.
                <br><br>
                Critically, this data is synthetic: labels were generated from rules
                in <code>generate_dataset.py</code>. High accuracy proves the pipeline
                works, not that the model would diagnose a real patient.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def comparison_section(metrics):
    cnn = metrics["cnn"]
    xgb = metrics["xgb"]
    st.markdown("### Head-to-head")

    rows = []
    for name in cnn["labels"]:
        rows.append({
            "Condition": name,
            "CNN recall": f"{cnn['per_class'][name]['recall'] * 100:.1f}%",
            "XGBoost recall": f"{xgb['per_class'][name]['recall'] * 100:.1f}%",
        })
    frame = pd.DataFrame(rows).set_index("Condition")
    st.dataframe(frame, use_container_width=True)

    compare = pd.DataFrame({
        "Model": ["CNN (image)", "XGBoost (symptoms)"],
        "Accuracy": [
            f"{cnn['accuracy'] * 100:.2f}%",
            f"{xgb['accuracy_cv'] * 100:.2f}%",
        ],
    }).set_index("Model")
    st.bar_chart(compare["Accuracy"], color="#a78bfa", height=260)


def render():
    render_hero(
        "Model Performance",
        "Measured accuracy, confusion matrices and feature importance for both models.",
    )

    metrics = load_metrics()
    if metrics is None:
        st.warning(
            f"No metrics file found at `{METRICS_PATH}`."
        )
        st.markdown(
            "Generate it by running the evaluation script — it scores the CNN on "
            "every labelled image and cross-validates the XGBoost model:"
        )
        st.code("python evaluate_models.py", language="bash")
        st.info(
            "Results are cached to `model_metrics.json` so this page loads instantly "
            "after the first run."
        )
        return

    cnn_section(metrics)
    st.markdown("---")
    xgb_section(metrics)
    st.markdown("---")
    comparison_section(metrics)

    st.markdown(
        """
        <div class="disclaimer" style="margin-top:24px;">
            <strong>Read these numbers carefully.</strong> The CNN was trained on this
            same dataset, so its accuracy reflects the model recognising familiar
            images. The symptom model works on synthetic data whose labels are partly
            ambiguous. Neither number represents real-world clinical accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render()