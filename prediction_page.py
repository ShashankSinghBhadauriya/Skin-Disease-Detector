"""Prediction page: image, symptom, and combined prediction modes."""

import streamlit as st

from predictors import (
    fuse,
    get_image_model,
    get_symptom_bundle,
    predict_image,
    predict_symptoms,
)
from ui import (
    AGE_BANDS,
    BODY_AREAS,
    DISTRIBUTION_OPTIONS,
    EXPOSURE_OPTIONS,
    FEVER_OPTIONS,
    FUSION_WEIGHT,
    MORPHOLOGY_OPTIONS,
    SPEED_OPTIONS,
    SYMPTOM_CONFIDENCE_THRESHOLD,
    SYSTEMIC_OPTIONS,
    XGB_BUNDLE_PATH,
    render_examples,
    render_hero,
    render_results,
)





def collect_image(key_prefix):
    """Return a PIL image or None."""
    from PIL import Image

    source = st.radio(
        "Image source", ["Upload", "Camera"],
        horizontal=True, key=f"{key_prefix}_src", label_visibility="collapsed",
    )
    if source == "Upload":
        uploaded = st.file_uploader(
            "Upload a clear image of the skin condition",
            type=["jpg", "jpeg", "png"], key=f"{key_prefix}_file",
        )
        return Image.open(uploaded) if uploaded is not None else None

    captured = st.camera_input(
        "Take a photo of the affected skin", key=f"{key_prefix}_cam"
    )
    return Image.open(captured) if captured is not None else None


def collect_symptoms(key_prefix):
    st.markdown("###### Timeline")
    left, right = st.columns(2)
    with left:
        days = st.number_input(
            "Days since it started", min_value=0, max_value=365, value=7, step=1,
            key=f"{key_prefix}_days",
        )
    with right:
        speed = st.selectbox(
            "How did it appear?", SPEED_OPTIONS,
            key=f"{key_prefix}_speed",
        )
    st.caption(f"About {days} day{'s' if days != 1 else ''} of symptoms.")

    st.markdown("###### Symptoms present")
    c1, c2 = st.columns(2)
    with c1:
        itching = st.checkbox("Itching", value=False, key=f"{key_prefix}_itch")
        redness = st.checkbox("Redness or swelling", value=True, key=f"{key_prefix}_red")
    with c2:
        pus = st.checkbox("Pus or discharge", value=False, key=f"{key_prefix}_pus")
        pain = st.checkbox("Pain or tenderness", value=False, key=f"{key_prefix}_pain")

    st.markdown("###### Appearance")
    c3, c4 = st.columns(2)
    with c3:
        morphology = st.selectbox(
            "What does it look like?", MORPHOLOGY_OPTIONS, key=f"{key_prefix}_morph"
        )
        distribution = st.selectbox(
            "How is it spread?", DISTRIBUTION_OPTIONS, key=f"{key_prefix}_dist"
        )
    with c4:
        fever_flag = st.selectbox(
            "Fever?", FEVER_OPTIONS, key=f"{key_prefix}_fever"
        )
        systemic = st.selectbox(
            "Other symptoms?", SYSTEMIC_OPTIONS, key=f"{key_prefix}_sys"
        )

    st.markdown("###### Person and location")
    c5, c6 = st.columns(2)
    with c5:
        age = st.selectbox("Age range", AGE_BANDS, key=f"{key_prefix}_age")
        body_area = st.selectbox(
            "Where on the body?", BODY_AREAS, key=f"{key_prefix}_area"
        )
    with c6:
        exposure = st.selectbox(
            "Relevant contact or exposure", EXPOSURE_OPTIONS,
            key=f"{key_prefix}_exp",
        )

    active = [name for name, on in (
        ("Itching", itching), ("Pus", pus), ("Pain", pain), ("Redness", redness)
    ) if on]
    chips = "".join(f'<span class="chip chip-on">{name}</span>' for name in active)
    chips += "".join(
        f'<span class="chip">{name}</span>'
        for name in ("Itching", "Pus", "Pain", "Redness") if name not in active
    )
    st.markdown(chips, unsafe_allow_html=True)

    return {
        "Itching": int(itching),
        "Pus": int(pus),
        "Pain": int(pain),
        "Redness": int(redness),
        "Age": age,
        "Morphology": morphology,
        "Distribution": distribution,
        "Systemic": systemic,
        "Exposure": exposure,
        "Body_Area": body_area,
        "Speed": speed,
        "Fever_flag": fever_flag,
        "Days": int(days),
    }


def require_bundle():
    bundle = get_symptom_bundle()
    if bundle is None:
        st.error(
            f"Model bundle not found at `{XGB_BUNDLE_PATH}`. "
            "Run `python train_xgb_v2.py` to generate it."
        )
    return bundle


def image_tab():
    render_examples()
    image = collect_image("img")

    if image is None:
        st.markdown(
            '<div class="card"><div class="muted">Add an image to run the CNN.</div></div>',
            unsafe_allow_html=True,
        )
        return

    st.image(image, caption="Input image", use_container_width=True)
    if st.button("Detect from image", type="primary"):
        render_results(predict_image(get_image_model(), image))


def symptom_tab():
    st.markdown(
        '<div class="card"><div class="muted">'
        "Use this when you have no photo. The symptom model is much weaker than "
        "the image model.</div></div>",
        unsafe_allow_html=True,
    )
    symptoms = collect_symptoms("sym")
    if st.button("Predict from symptoms", type="primary"):
        bundle = require_bundle()
        if bundle is None:
            return
        render_results(
            predict_symptoms(bundle, symptoms),
            threshold=SYMPTOM_CONFIDENCE_THRESHOLD,
            source="symptoms",
        )


def combined_tab():
    st.markdown(
        '<div class="card"><div class="muted">'
        "Provide both. Each model predicts independently, then the results are "
        "blended 75/25 toward the image model.</div></div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1])
    with left:
        st.markdown("###### Image")
        image = collect_image("combo")
        if image is not None:
            st.image(image, use_container_width=True)
    with right:
        st.markdown("###### Symptoms")
        symptoms = collect_symptoms("combo")

    if not st.button("Run both models", type="primary"):
        return

    bundle = require_bundle()
    if bundle is None:
        return
    if image is None:
        st.warning("Add an image so the CNN can run.")
        return

    image_ranked = predict_image(get_image_model(), image)
    symptom_ranked = predict_symptoms(bundle, symptoms)
    fused = fuse(image_ranked, symptom_ranked, FUSION_WEIGHT)

    image_class, image_conf = image_ranked[0]
    symptom_class, symptom_conf = symptom_ranked[0]

    st.markdown("###### What each model said")
    c1, c2 = st.columns(2)
    c1.metric("Image model (CNN)", image_class, f"{image_conf * 100:.1f}%")
    c2.metric("Symptom model (XGBoost)", symptom_class, f"{symptom_conf * 100:.1f}%")

    if image_class == symptom_class:
        st.markdown(
            f"""
            <div class="card" style="border-color:var(--success);">
                <div class="card-title">Consensus</div>
                <div style="color:#4ade80;font-weight:600;">
                    Both models agree on {image_class}.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="card" style="border-color:var(--warn);">
                <div class="card-title">Disagreement</div>
                <div style="color:#fbbf24;font-weight:600;">
                    CNN says {image_class}; XGBoost says {symptom_class}.
                </div>
                <div class="muted" style="margin-top:6px;">
                    The blended result leans on the image model, which is far more accurate.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_results(fused, threshold=40.0, source="combined")


def render():
    render_hero(
        "Prediction",
        "Upload a photo, describe your symptoms, or combine both for a blended result.",
    )

    image_mode, symptom_mode, combined_mode = st.tabs(
        ["Image", "Symptoms", "Combined"]
    )
    with image_mode:
        image_tab()
    with symptom_mode:
        symptom_tab()
    with combined_mode:
        combined_tab()


if __name__ == "__main__":
    render()