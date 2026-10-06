"""Home page for the Skin Disease Detector."""

import os

import streamlit as st

from ui import (
    CLASS_NAMES,
    EXAMPLE_IMAGES,
    METRICS_PATH,
    inject_styles,
    render_hero,
    render_model_cards,
)


def load_metrics():
    import json

    if not os.path.exists(METRICS_PATH):
        return None
    try:
        with open(METRICS_PATH, encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None


def how_it_works():
    st.markdown("###### How it works")
    steps = [
        "Add a photo of the affected skin, or describe your symptoms.",
        "The matching model runs — a CNN for images, XGBoost for symptoms.",
        "Get a ranked prediction with treatment, self-care and red-flag guidance.",
    ]
    for index, step in enumerate(steps, start=1):
        st.markdown(
            f"""
            <div class="card">
                <span class="step-num">{index}</span>
                <span style="color:#e8eaf0;">{step}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def conditions_gallery():
    st.markdown("###### Conditions this app can identify")
    names = list(EXAMPLE_IMAGES)
    for row_start in range(0, len(names), 4):
        columns = st.columns(4)
        for column, name in zip(columns, names[row_start:row_start + 4]):
            path = EXAMPLE_IMAGES[name]
            with column:
                if os.path.exists(path):
                    st.image(path, caption=name, use_container_width=True)
                else:
                    st.caption(f"{name} — sample unavailable")


def render():
    metrics = load_metrics()

    render_hero(
        "Skin Disease Detector",
        "Identify skin conditions from a photo or a short set of symptoms.",
    )

    render_model_cards()
    st.markdown("")

    if metrics:
        cnn_acc = metrics["cnn"]["accuracy"]
        xgb_acc = metrics["xgb"]["accuracy_cv"]
        columns = st.columns(4)
        columns[0].metric("Accuracy (CNN)", f"{cnn_acc * 100:.1f}%")
        columns[1].metric("Accuracy (XGBoost)", f"{xgb_acc * 100:.1f}%")
        columns[2].metric("Conditions", len(CLASS_NAMES))
        columns[3].metric("Images evaluated", f"{metrics['cnn']['n_samples']:,}")
    else:
        st.info(
            "Model metrics have not been generated yet. "
            "Run `python evaluate_models.py` to populate the performance page."
        )

    how_it_works()
    conditions_gallery()

    st.markdown(
        """
        <div class="disclaimer" style="margin-top:22px;">
            <strong>Not medical advice.</strong> This tool is for education and
            research only. It cannot diagnose you. Always consult a licensed
            dermatologist for any skin concern.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.markdown(
        '<div class="muted" style="text-align:center;">'
        "Built with TensorFlow, XGBoost and Streamlit</div>",
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Skin Disease Detector",
        page_icon=None,
        layout="centered",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    import prediction_page
    import performance_page

    navigation = st.navigation(
        [
            st.Page(render, title="Home", icon="🏠", url_path="home", default=True),
            st.Page(
                prediction_page.render,
                title="Prediction",
                icon="🔍",
                url_path="prediction",
            ),
            st.Page(
                performance_page.render,
                title="Model Performance",
                icon="📊",
                url_path="performance",
            ),
        ]
    )
    navigation.run()


if __name__ == "__main__":
    main()