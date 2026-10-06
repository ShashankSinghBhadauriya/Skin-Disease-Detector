# 🧬 Skin Disease Detector

A Streamlit web app that predicts **8 common skin conditions** from a photo, from
reported symptoms, or from both combined. Two models power it: a **TensorFlow CNN**
for lesion images and an **XGBoost** classifier for symptom data.

> ⚠️ **Educational use only.** This cannot diagnose anyone. Always consult a
> licensed dermatologist.

---

## 📊 Measured performance

| Model | Input | Accuracy | Samples |
|---|---|---|---|
| CNN | Lesion photos | **76.2%** | 1,157 images |
| XGBoost | 13 symptom features | **87.8%** (5-fold CV, ±0.5%) | 13,380 rows |
| XGBoost | naive, with duplicates | 99.3% *(inflated — see below)* | 16,000 rows |

The CNN is evaluated on both the `train_set` and `test_set` folders. Because it was
trained on that same data, its score reflects recognising familiar images, not
real-world clinical accuracy.

**On the duplicate warning:** the original 6,000-row CSV contained only 3,280 unique
rows. Scoring on it inflated accuracy from ~44% to ~73% purely because identical rows
landed in both the training and evaluation sets. Always deduplicate before measuring.

**Per-class recall, XGBoost:** 7 of 8 classes reach 0.97-1.00; the weakest is
Athlete's Foot at 0.97. The model leans hardest on lesion *morphology* (39% of
gain), *distribution* (19%) and *exposure history* (9%).

**A note on these numbers being high:** the symptom dataset is generated from
weighted rules per condition, so the classes are close to separable by design. That
is exactly why 87.8% should be read as "the pipeline works", not "the model works
on patients".

---

## 🧠 The two models

**Image model (CNN)** — `skin_disease_model.h5`
- Input: RGB image resized to 150×150, scaled to `[0, 1]`
- Output: 8 class probabilities

**Symptom model (XGBoost)** — `skin_disease_xgb_bundle.joblib`
- Input: 13 features — 4 binary flags (itching, pus, pain, redness) plus age band,
  lesion morphology, distribution, systemic signs, exposure history, body area,
  onset speed, fever, and a duration band
- Output: 8 class probabilities

**Combined mode** runs both and blends the probability vectors 75/25 toward the CNN,
then shows whether the two models agreed.

### The 13 symptom features

| Feature | Values |
|---|---|
| Itching, Pus, Pain, Redness | yes / no |
| Age | 0-12, 13-17, 18-34, 35-54, 55-74, 75+ |
| Morphology | Vesicles, Pustules, Honey-coloured crust, Scaling ring, Nail thickening, Serpiginous track, Diffuse erythema, Grouped blisters |
| Distribution | Unilateral band, Generalised, Interdigital, Nails only, Circumferential, Trunk and face, Exposed skin |
| Systemic | Fever present, No other symptoms, Fatigue, Lymph node swelling |
| Exposure | No relevant contact, Wet footwear, School contact, Soil or sand, Household contact |
| Body area | Small/Localized Area, Upper Body, Lower Body, Full Body, Private Area |
| Speed | Sudden, Gradual |
| Fever | Absent, Present |
| Duration band | 0-3 days, 4-7 days, 1-4 weeks, 1-6 months, 6+ months |

---

## 🦠 The 8 conditions

Every prediction returns a confidence score, a ranked list of all 8 scores, and the
guidance below for the detected condition.

### 1. Cellulitis

A bacterial infection of the skin and tissues beneath the skin.

- 💊 **Medication:** Antibiotics like penicillin, amoxicillin, or cephalexin
- 🛡️ **Precautions:** Keep the affected area clean and dry · Avoid scratching or
  picking at the skin · Seek medical attention for worsening symptoms
- 🏠 **Home care:** Elevate the affected limb and keep it moving gently · Apply a
  cool, damp compress for 15 minutes at a time · Mark the redness edge with a pen
  daily to track spread
- ⏱️ **Recovery:** Usually clears within 5-10 days of antibiotics
- 🚨 **Seek urgent care if:** Redness spreading quickly or streaking · Fever,
  chills, or feeling systemically unwell · Redness or swelling around the eye ·
  Condition not improving after 48 hours of antibiotics

### 2. Impetigo

A contagious bacterial skin infection, commonly affecting children.

- 💊 **Medication:** Topical antibiotics like mupirocin, or oral antibiotics like
  erythromycin
- 🛡️ **Precautions:** Avoid close contact with others to prevent spreading · Wash
  hands regularly and maintain hygiene · Clean affected areas gently and cover them
  with a bandage
- 🏠 **Home care:** Soak off crusts gently with warm water 2-3 times a day · Apply
  antibiotic ointment as prescribed, then cover loosely · Discourage scratching to
  limit spread and scarring
- ⏱️ **Recovery:** Typically resolves in 7-14 days with treatment
- 🚨 **Seek urgent care if:** Worsening redness, swelling, or pain · Fever or rapidly
  spreading infection · Dark urine or reduced urine output (possible kidney
  involvement) · No improvement after 5-7 days

### 3. Athlete's Foot

A fungal infection that usually begins between the toes.

- 💊 **Medication:** Topical antifungals like terbinafine or clotrimazole
- 🛡️ **Precautions:** Keep your feet clean and dry · Avoid walking barefoot in
  communal areas · Change socks regularly to reduce moisture buildup
- 🏠 **Home care:** Keep feet dry, especially between the toes · Change socks daily
  and alternate pairs · Wear sandals in communal showers and pools · Disinfect or
  rotate shoes to avoid reinfection
- ⏱️ **Recovery:** Topicals take 2-4 weeks; oral treatment may work faster
- 🚨 **Seek urgent care if:** Infection spreading beyond the feet · Diabetes or poor
  circulation in the legs · Nail thickening or spreading discoloration · No
  improvement after 2-4 weeks of antifungal

### 4. Nail Fungus

A common condition that causes thickened, discolored, or brittle nails.

- 💊 **Medication:** Topical treatments like ciclopirox or oral antifungals like
  itraconazole
- 🛡️ **Precautions:** Keep your nails trimmed and clean · Avoid sharing nail
  clippers or other personal items · Wear breathable shoes and avoid tight footwear
- 🏠 **Home care:** Trim nails straight across and keep them dry · Use breathable
  footwear and moisture-wicking socks · Disinfect nail tools between uses · Consider
  antifungal nail lacquer for mild cases
- ⏱️ **Recovery:** Nail regrowth takes 6-12 months; treatment must last that long
- 🚨 **Seek urgent care if:** Nail lifting or crumbling with surrounding skin damage
  · Diabetes, poor circulation, or a weakened immune system · Pain or swelling
  suggesting bacterial co-infection · No visible improvement after 6 months

### 5. Ringworm

A common fungal infection that appears as a red, itchy, circular rash.

- 💊 **Medication:** Antifungal creams like clotrimazole or terbinafine, or oral
  antifungals
- 🛡️ **Precautions:** Keep the affected area clean and dry · Avoid sharing personal
  items like towels or clothing · Wear breathable fabrics to reduce moisture buildup
- 🏠 **Home care:** Keep the area clean and thoroughly dry · Wear loose, breathable
  cotton clothing · Launder towels and bedding on a hot cycle · Do not share towels,
  razors, or clothing
- ⏱️ **Recovery:** Clears in 1-4 weeks; continue treatment one week past clearing
- 🚨 **Seek urgent care if:** Spreading rash or multiple lesions · Lesions on the
  scalp, face, or nails (harder to treat topically) · Diabetes or
  immunosuppression · No improvement after 2 weeks of treatment

### 6. Cutaneous Larva Migrans

A skin condition caused by hookworm larvae, typically acquired from contaminated
soil or sand.

- 💊 **Medication:** Antiparasitic drugs like albendazole or ivermectin
- 🛡️ **Precautions:** Avoid walking barefoot in sandy or moist soil · Wear protective
  footwear outdoors · Consult a doctor for antiparasitic treatment
- 🏠 **Home care:** Avoid scratching to prevent self-inoculation · Clean and cover
  the lesion to limit contact with others · Wear shoes on beaches and in sandy soil ·
  Wash hands after contact with contaminated sand or soil
- ⏱️ **Recovery:** Resolves within days to weeks after antiparasitic treatment
- 🚨 **Seek urgent care if:** Rapidly moving or spreading track-like lesion ·
  Widespread lesions suggesting auto-inoculation · Signs of secondary bacterial
  infection · Immunocompromised status

### 7. Chickenpox

A viral infection causing an itchy, blister-like rash.

- 💊 **Medication:** Antiviral drugs like acyclovir, or antihistamines for itching
- 🛡️ **Precautions:** Avoid scratching the blisters to prevent infection · Stay
  hydrated and rest well · Isolate to prevent spreading the infection to others
- 🏠 **Home care:** Calamine lotion or cool baths to ease itching · Antihistamines
  for itching (follow dosing on the label) · Trim nails short to reduce scarring
  from scratching · Stay hydrated and rest
- ⏱️ **Recovery:** New spots appear for about 5-7 days; all lesions crust by week 2
- 🚨 **Seek urgent care if:** Difficulty breathing, chest pain, or severe abdominal
  pain · Rash spreading rapidly in an adult · High fever, confusion, stiff neck, or
  severe headache · Stiffness or pain in the neck or back · Skin infection,
  redness, or pus on the blisters

### 8. Shingles

A viral infection causing a painful rash, often in a single stripe on one side of
the body.

- 💊 **Medication:** Antiviral drugs like valacyclovir or acyclovir
- 🛡️ **Precautions:** Avoid close contact with others, especially those who haven't
  had chickenpox · Keep the rash clean and covered · Manage pain with prescribed
  medications or cold compresses
- 🏠 **Home care:** Cool compresses or calamine for blister discomfort · Keep
  blisters clean, dry, and loose-covered · Wear loose cotton clothing over the rash ·
  Avoid scratching to prevent scarring
- ⏱️ **Recovery:** Shingles typically clear in 2-6 weeks; nerve pain may persist
  months
- 🚨 **Seek urgent care if:** Rash near the eyes or ears (urgent medical attention)
  · Facial or widespread rash · Fever, confusion, or severe headache (possible
  meningitis) · Weakness, numbness, or difficulty walking · Immunosuppression or
  pregnancy

---

## 🚀 Getting started

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

Three pages load at `/` (Home), `/prediction` and `/performance`.

### Retraining (optional)

```bash
python generate_dataset.py    # writes skin_disease_v2_dataset.csv (16,000 rows)
python train_xgb_v2.py        # trains and saves the XGBoost bundle
python evaluate_models.py     # scores both models -> model_metrics.json
```

`model_metrics.json` is what the Model Performance page reads. If it is missing,
that page explains how to generate it instead of erroring.

---

## ☁️ Deploying to Streamlit Community Cloud

Push to GitHub, then deploy from the Streamlit workspace. The repo is ~121 MB, well
under Cloud's 1 GB limit, and no file exceeds GitHub's 100 MB cap.

Already in place:

- `requirements.txt` with version ranges matching tested versions
- `.streamlit/config.toml` — dark theme and a 20 MB upload cap
- `.gitignore` — excludes caches and logs
- Pre-built artifacts committed (`skin_disease_model.h5`, the XGBoost bundle,
  `model_metrics.json`), so no training runs at startup
- Relative paths only, so the app runs from any working directory

To set the Python version, add `.streamlit/runtime.toml`:

```toml
pythonVersion = "3.13"
```

---

## 📁 Project structure

```
app.py                  Entry point + Home page, drives st.navigation
prediction_page.py      Image / Symptoms / Combined prediction modes
performance_page.py     Accuracy, confusion matrices, feature importance
ui.py                   Styles, constants, shared render helpers
care.py                 Home care, red flags, recovery guidance per condition
predictors.py           Model loading and inference (cached, cv2-safe)
generate_dataset.py     Synthetic dataset generator
train_xgb_v2.py         XGBoost training with cross-validation
evaluate_models.py      Batched evaluation -> model_metrics.json

skin_disease_model.h5            CNN weights (49 MB)
skin_disease_xgb_bundle.joblib   XGBoost model + encoder (23 MB)
skin_disease_v2_dataset.csv      Generated symptom dataset (2 MB)
model_metrics.json               Cached evaluation results
skin-disease-datasaet/           1,157 labelled images (17 MB)
.streamlit/config.toml           Theme and upload limit
```

---

## ⚠️ Honest limitations

1. **The symptom data is synthetic.** Labels come from rules written in
   `generate_dataset.py`. High accuracy on it shows the pipeline works — it is not
   evidence the model would diagnose a real patient. Validating against real
   clinical data is the next necessary step.
2. **The CNN was evaluated on its own training data**, so 76.2% is optimistic.
3. **Both models cover only 8 conditions.** Anything outside that set will be
   forced into the nearest class, so low-confidence results are shown as warnings
   rather than assertions.
4. **Three-way ambiguity remains between similar conditions** — ringworm vs
   athlete's foot, and cellulitis vs erysipelas are the common confusions.
5. **The medication guidance is generic reference information**, not personalised
   medical advice. It is not dosage-checked against age, allergies, pregnancy or
   drug interactions.

---

## 🛠 Possible next steps

- Validate both models against real labelled clinical images
- Add Grad-CAM visualisations to explain CNN predictions
- Train the CNN from scratch with augmentation for a fair test score
- Add image quality checks before inference
- Export patient history to PDF

---

## 📜 License

MIT