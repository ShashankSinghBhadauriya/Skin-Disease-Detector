"""Shared UI for the Skin Disease Detector: styles, constants, render helpers."""

import os

import streamlit as st

from care import CARE_GUIDE, WHEN_TO_SEE_DOCTOR

CLASS_NAMES = [
    "Cellulitis", "Impetigo", "Athlete's Foot", "Nail Fungus",
    "Ringworm", "Cutaneous Larva Migrans", "Chickenpox", "Shingles",
]

BODY_AREAS = [
    "Small/Localized Area", "Upper Body", "Lower Body", "Full Body", "Private Area",
]

SYMPTOM_FIELDS = ["Days", "Itching", "Pus", "Pain", "Redness", "Body_Area"]

AGE_BANDS = ["0-12", "13-17", "18-34", "35-54", "55-74", "75+"]
MORPHOLOGY_OPTIONS = [
    "Vesicles", "Pustules", "Honey-coloured crust", "Scaling ring",
    "Nail thickening", "Serpiginous track", "Diffuse erythema", "Grouped blisters",
]
DISTRIBUTION_OPTIONS = [
    "Unilateral band", "Generalised", "Interdigital", "Nails only",
    "Circumferential", "Trunk and face", "Exposed skin",
]
SYSTEMIC_OPTIONS = [
    "Fever present", "No other symptoms", "Fatigue", "Lymph node swelling",
]
EXPOSURE_OPTIONS = [
    "No relevant contact", "Wet footwear", "School contact",
    "Soil or sand", "Household contact",
]
SPEED_OPTIONS = ["Sudden", "Gradual"]
FEVER_OPTIONS = ["Absent", "Present"]

CONFIDENCE_THRESHOLD = 50.0
SYMPTOM_CONFIDENCE_THRESHOLD = 55.0
FUSION_WEIGHT = 0.75
TARGET_SIZE = (150, 150)

MODEL_PATH = "skin_disease_model.h5"
XGB_BUNDLE_PATH = "skin_disease_xgb_bundle.joblib"
METRICS_PATH = "model_metrics.json"

EXAMPLE_IMAGES = {
    "Cellulitis": "skin-disease-datasaet/train_set/BA- cellulitis/BA- cellulitis (2).jpeg",
    "Impetigo": "skin-disease-datasaet/train_set/BA-impetigo/4_BA-impetigo (34).jpg",
    "Athlete's Foot": "skin-disease-datasaet/train_set/FU-athlete-foot/FU-athlete-foot (2).jpg",
    "Nail Fungus": "skin-disease-datasaet/train_set/FU-nail-fungus/_4_1433.jpg",
    "Ringworm": "skin-disease-datasaet/train_set/FU-ringworm/6_FU-ringworm (9).jpg",
    "Cutaneous Larva Migrans": "skin-disease-datasaet/train_set/PA-cutaneous-larva-migrans/15_PA-cutaneous-larva-migrans (42).jpg",
    "Chickenpox": "skin-disease-datasaet/train_set/VI-chickenpox/7_VI-chickenpox (9).jpg",
    "Shingles": "skin-disease-datasaet/train_set/VI-shingles/9_VI-shingles (20).jpg",
}

MODEL_CARDS = [
    ("Image model (CNN)", "8-class CNN", "Reads lesion photos directly"),
    ("Symptom model (XGBoost)", "Gradient-boosted trees", "6 symptom features"),
    ("Combined mode", "Weighted fusion", "Both models vote together"),
]

DISEASE_INFO = {
    "Cellulitis": {
        "description": "Cellulitis is a bacterial infection of the skin and tissues beneath the skin.",
        "medications": ["Antibiotics like penicillin, amoxicillin, or cephalexin"],
        "precautions": [
            "Keep the affected area clean and dry.",
            "Avoid scratching or picking at the skin.",
            "Seek medical attention for worsening symptoms.",
        ],
    },
    "Impetigo": {
        "description": "Impetigo is a contagious bacterial skin infection, commonly affecting children.",
        "medications": ["Topical antibiotics like mupirocin, or oral antibiotics like erythromycin"],
        "precautions": [
            "Avoid close contact with others to prevent spreading.",
            "Wash hands regularly and maintain hygiene.",
            "Clean affected areas gently and cover them with a bandage.",
        ],
    },
    "Athlete's Foot": {
        "description": "Athlete's Foot is a fungal infection that usually begins between the toes.",
        "medications": ["Topical antifungals like terbinafine or clotrimazole"],
        "precautions": [
            "Keep your feet clean and dry.",
            "Avoid walking barefoot in communal areas.",
            "Change socks regularly to reduce moisture buildup.",
        ],
    },
    "Nail Fungus": {
        "description": "Nail fungus is a common condition that causes thickened, discolored, or brittle nails.",
        "medications": ["Topical treatments like ciclopirox or oral antifungals like itraconazole"],
        "precautions": [
            "Keep your nails trimmed and clean.",
            "Avoid sharing nail clippers or other personal items.",
            "Wear breathable shoes and avoid tight footwear.",
        ],
    },
    "Ringworm": {
        "description": "Ringworm is a common fungal infection that appears as a red, itchy, circular rash.",
        "medications": ["Antifungal creams like clotrimazole or terbinafine, or oral antifungals."],
        "precautions": [
            "Keep the affected area clean and dry.",
            "Avoid sharing personal items like towels or clothing.",
            "Wear breathable fabrics to reduce moisture buildup.",
        ],
    },
    "Cutaneous Larva Migrans": {
        "description": "A skin condition caused by hookworm larvae, typically acquired from contaminated soil or sand.",
        "medications": ["Antiparasitic drugs like albendazole or ivermectin"],
        "precautions": [
            "Avoid walking barefoot in sandy or moist soil.",
            "Wear protective footwear outdoors.",
            "Consult a doctor for antiparasitic treatment.",
        ],
    },
    "Chickenpox": {
        "description": "Chickenpox is a viral infection causing an itchy, blister-like rash.",
        "medications": ["Antiviral drugs like acyclovir, or antihistamines for itching."],
        "precautions": [
            "Avoid scratching the blisters to prevent infection.",
            "Stay hydrated and rest well.",
            "Isolate to prevent spreading the infection to others.",
        ],
    },
    "Shingles": {
        "description": "Shingles is a viral infection causing a painful rash, often in a single stripe on one side of the body.",
        "medications": ["Antiviral drugs like valacyclovir or acyclovir"],
        "precautions": [
            "Avoid close contact with others, especially those who haven't had chickenpox.",
            "Keep the rash clean and covered.",
            "Manage pain with prescribed medications or cold compresses.",
        ],
    },
}

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0f1117;
    --surface: #171a23;
    --surface-2: #1e2230;
    --border: #2a2f3f;
    --text: #e8eaf0;
    --muted: #939ab0;
    --accent: #7c5cff;
    --accent-2: #22d3ee;
    --success: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
}

.stApp { background: var(--bg); }
html, body, [class*="css"] { font-family: 'Inter', system-ui, -apple-system, sans-serif; }
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMetric"] {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.78rem; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-size: 1.5rem !important; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] {
    background: transparent; color: var(--muted);
    border-radius: 10px; padding: 8px 18px; font-weight: 600;
}
.stTabs [aria-selected="true"] { color: #fff !important; background: var(--accent); }
[data-testid="stExpander"] {
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface-2); border: 1.5px dashed var(--border); border-radius: 14px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); }
[data-testid="stButton"] > button {
    border-radius: 10px; font-weight: 600; border: 1px solid var(--border);
    transition: transform .12s ease, box-shadow .12s ease;
}
[data-testid="stButton"] > button:hover { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(0,0,0,.35); }
[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, var(--accent), #5b3df5); border: none; color: #fff;
}
.stProgress > div > div > div > div { background: linear-gradient(90deg, var(--accent), var(--accent-2)); }

.hero {
    background: linear-gradient(135deg, #7c5cff 0%, #22d3ee 100%);
    border-radius: 20px; padding: 34px 28px; margin-bottom: 22px;
    box-shadow: 0 12px 40px rgba(124,92,255,.28);
}
.hero h1 { color: #fff; font-size: 2.5rem; font-weight: 800; margin: 0; letter-spacing: -0.02em; }
.hero p { color: rgba(255,255,255,.92); font-size: 1.03rem; margin: 8px 0 0; font-weight: 400; }

.card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 20px 22px; margin-bottom: 14px;
}
.card-title {
    font-size: 0.75rem; font-weight: 700; letter-spacing: .09em;
    text-transform: uppercase; color: var(--muted); margin-bottom: 12px;
}
.result {
    background: linear-gradient(135deg, rgba(124,92,255,.16), rgba(34,211,238,.10));
    border: 1px solid var(--accent); border-radius: 18px;
    padding: 26px 24px; margin-bottom: 16px;
}
.result-name { color: #fff; font-size: 2.1rem; font-weight: 800; margin: 0; letter-spacing: -0.01em; }
.result-sub { color: var(--muted); font-size: 0.92rem; margin-top: 6px; }

.chip {
    display: inline-block; background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 999px; padding: 5px 13px; margin: 3px 5px 3px 0;
    font-size: 0.82rem; color: var(--text);
}
.chip-on { background: rgba(34,197,94,.16); border-color: var(--success); color: #86efac; }

.badge {
    display: inline-block; border-radius: 8px; padding: 3px 10px;
    font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
}
.badge-good { background: rgba(34,197,94,.18); color: #4ade80; }
.badge-warn { background: rgba(245,158,11,.18); color: #fbbf24; }
.badge-info { background: rgba(124,92,255,.20); color: #a78bfa; }

.muted { color: var(--muted); font-size: 0.88rem; }
.disclaimer {
    background: rgba(245,158,11,.08); border: 1px solid rgba(245,158,11,.35);
    border-radius: 12px; padding: 14px 16px; color: #fcd34d; font-size: 0.9rem;
}
.danger {
    background: rgba(239,68,68,.08); border: 1px solid rgba(239,68,68,.35);
    border-radius: 12px; padding: 14px 16px; color: #fca5a5; font-size: 0.9rem;
}
.stat-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }
.step-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 26px; height: 26px; border-radius: 50%;
    background: var(--accent); color: #fff; font-weight: 700; font-size: 0.82rem;
    margin-right: 10px;
}
</style>
"""


def inject_styles():
    st.markdown(STYLES, unsafe_allow_html=True)


def render_nav(active):
    """Sidebar navigation using markdown links.

    st.page_link raises KeyError('url_pathname') on some Streamlit builds, so
    plain links are used instead.
    """
    st.sidebar.markdown(
        """
        <div style="padding:4px 0 14px 0;">
            <div style="font-size:1.15rem;font-weight:800;color:#e8eaf0;">
                Skin Disease Detector
            </div>
            <div class="muted">Photo + symptom analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    items = [
        ("Home", "app.py", "🏠"),
        ("Prediction", "pages/1_Prediction.py", "🔍"),
        ("Model Performance", "pages/2_Performance.py", "📊"),
    ]
    for label, path, icon in items:
        prefix = "**" if label == active else ""
        suffix = "**" if label == active else ""
        st.sidebar.markdown(
            f"{prefix}{icon} [{label}]({path}){suffix}",
            unsafe_allow_html=False,
        )

    st.sidebar.markdown(
        """
        <div class="disclaimer" style="margin-top:18px;">
            <strong>Not medical advice.</strong> Results are informational only.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title="Skin Disease Detector", subtitle=None):
    subtitle = subtitle or (
        "Photo or symptom check &mdash; deep learning and gradient boosting, side by side."
    )
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_cards():
    st.markdown("#### How this works")
    columns = st.columns(3)
    for column, (name, subtitle, detail) in zip(columns, MODEL_CARDS):
        with column:
            st.markdown(
                f"""
                <div class="card">
                    <div class="card-title">{name}</div>
                    <div style="color:#e8eaf0;font-weight:600;font-size:.95rem;">{subtitle}</div>
                    <div class="muted" style="margin-top:6px;">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_examples():
    with st.expander("See examples of detectable conditions"):
        names = list(EXAMPLE_IMAGES)
        for row_start in range(0, len(names), 4):
            columns = st.columns(4)
            for column, name in zip(columns, names[row_start:row_start + 4]):
                path = EXAMPLE_IMAGES[name]
                if os.path.exists(path):
                    with column:
                        st.image(path, caption=name, use_container_width=True)
                else:
                    with column:
                        st.caption(f"{name} &mdash; sample image unavailable")


def confidence_badge(confidence, threshold):
    percent = confidence * 100
    if percent >= threshold:
        return '<span class="badge badge-good">High confidence</span>'
    if percent >= threshold * 0.6:
        return '<span class="badge badge-warn">Moderate</span>'
    return '<span class="badge badge-info">Low confidence</span>'


def list_html(items, color="#e8eaf0"):
    rows = "".join(f"<li style='margin:5px 0;'>{item}</li>" for item in items)
    return f"<ul style='margin:0;padding-left:20px;color:{color};'>{rows}</ul>"


def render_guidance(disease):
    """Suggestions and solutions shown after every prediction."""
    details = DISEASE_INFO.get(disease)
    care = CARE_GUIDE.get(disease)
    if not details and not care:
        return

    if details:
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">What it is</div>
                <div style="color:#e8eaf0;line-height:1.6;">{details['description']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("###### Treatment &amp; medication")
    st.markdown(
        f"""
        <div class="card" style="border-color:rgba(34,211,238,.35);">
            <div class="card-title">Recommended medication</div>
            {list_html(details['medications'])}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("###### Self-care &amp; prevention")
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Precautions to follow</div>
            {list_html(details['precautions'])}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if care:
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Home care you can try</div>
                {list_html(care['home_care'])}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Typical recovery</div>
                <div style="color:#e8eaf0;line-height:1.6;">{care['duration']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("###### When to get medical help")
        st.markdown(
            f"""
            <div class="danger">
                <strong>Seek urgent care if:</strong>
                {list_html(care['red_flags'], '#fca5a5')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="muted" style="margin-top:-6px;">{WHEN_TO_SEE_DOCTOR}</div>',
            unsafe_allow_html=True,
        )


def render_results(ranked, threshold=CONFIDENCE_THRESHOLD, source="image", show_chart=True):
    predicted_class, confidence = ranked[0]
    percent = confidence * 100

    st.markdown(
        f"""
        <div class="result">
            <div class="card-title">Most likely condition</div>
            <p class="result-name">{predicted_class}</p>
            <div class="result-sub">{percent:.1f}% confidence {confidence_badge(confidence, threshold)}</div>
            <div class="stat-row"><span class="chip">Confidence {percent:.1f}%</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if percent < threshold:
        st.warning(
            f"Low confidence ({percent:.1f}%). "
            + (
                "The model may not be able to identify this image. "
                "Try a clearer, closer photo of the affected skin."
                if source == "image"
                else "These symptoms match several conditions. Consider the ranked "
                     "list below, or see a doctor."
            )
        )

    if show_chart:
        st.markdown("###### Confidence by condition")
        st.bar_chart(
            {name: prob for name, prob in ranked},
            horizontal=True,
            y_label="Condition",
            x_label="Confidence",
            color="#7c5cff",
            height=280,
        )

    if source == "symptoms":
        st.warning(
            "The symptom model scores about 88% cross-validated accuracy on the "
            "synthetic training data. That figure reflects learnable synthetic "
            "rules, not real clinical performance — treat it as a starting point."
        )

    st.markdown("")
    render_guidance(predicted_class)

    st.markdown(
        """
        <div class="disclaimer" style="margin-top:18px;">
            <strong>Educational use only.</strong> This is not a medical diagnosis
            and the suggestions above are general information, not personalised advice.
            Always consult a licensed dermatologist.
        </div>
        """,
        unsafe_allow_html=True,
    )