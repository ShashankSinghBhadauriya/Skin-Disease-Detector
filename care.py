"""Richer clinical guidance shown after every prediction."""

CARE_GUIDE = {
    "Cellulitis": {
        "home_care": [
            "Elevate the affected limb and keep it moving gently.",
            "Apply a cool, damp compress for 15 minutes at a time.",
            "Mark the redness edge with a pen daily to track spread.",
        ],
        "red_flags": [
            "Redness spreading quickly or streaking.",
            "Fever, chills, or feeling systemically unwell.",
            "Redness or swelling around the eye.",
            "Condition not improving after 48 hours of antibiotics.",
        ],
        "duration": "Usually clears within 5-10 days of antibiotics.",
    },
    "Impetigo": {
        "home_care": [
            "Soak off crusts gently with warm water 2-3 times a day.",
            "Apply antibiotic ointment as prescribed, then cover loosely.",
            "Discourage scratching to limit spread and scarring.",
        ],
        "red_flags": [
            "Worsening redness, swelling, or pain.",
            "Fever or rapidly spreading infection.",
            "Dark urine or reduced urine output (possible kidney involvement).",
            "No improvement after 5-7 days.",
        ],
        "duration": "Typically resolves in 7-14 days with treatment.",
    },
    "Athlete's Foot": {
        "home_care": [
            "Keep feet dry, especially between the toes.",
            "Change socks daily and alternate pairs.",
            "Wear sandals in communal showers and pools.",
            "Disinfect or rotate shoes to avoid reinfection.",
        ],
        "red_flags": [
            "Infection spreading beyond the feet.",
            "Diabetes or poor circulation in the legs.",
            "Nail thickening or spreading discoloration.",
            "No improvement after 2-4 weeks of antifungal.",
        ],
        "duration": "Topicals take 2-4 weeks; oral treatment may work faster.",
    },
    "Nail Fungus": {
        "home_care": [
            "Trim nails straight across and keep them dry.",
            "Use breathable footwear and moisture-wicking socks.",
            "Disinfect nail tools between uses.",
            "Consider antifungal nail lacquer for mild cases.",
        ],
        "red_flags": [
            "Nail lifting or crumbling with surrounding skin damage.",
            "Diabetes, poor circulation, or a weakened immune system.",
            "Pain or swelling suggesting bacterial co-infection.",
            "No visible improvement after 6 months.",
        ],
        "duration": "Nail regrowth takes 6-12 months; treatment must last that long.",
    },
    "Ringworm": {
        "home_care": [
            "Keep the area clean and thoroughly dry.",
            "Wear loose, breathable cotton clothing.",
            "Launder towels and bedding on a hot cycle.",
            "Do not share towels, razors, or clothing.",
        ],
        "red_flags": [
            "Spreading rash or multiple lesions.",
            "Lesions on the scalp, face, or nails (harder to treat topically).",
            "Diabetes or immunosuppression.",
            "No improvement after 2 weeks of treatment.",
        ],
        "duration": "Clears in 1-4 weeks; continue treatment one week past clearing.",
    },
    "Cutaneous Larva Migrans": {
        "home_care": [
            "Avoid scratching to prevent self-inoculation.",
            "Clean and cover the lesion to limit contact with others.",
            "Wear shoes on beaches and in sandy soil.",
            "Wash hands after contact with contaminated sand or soil.",
        ],
        "red_flags": [
            "Rapidly moving or spreading track-like lesion.",
            "Widespread lesions suggesting auto-inoculation.",
            "Signs of secondary bacterial infection.",
            "Immunocompromised status.",
        ],
        "duration": "Resolves within days to weeks after antiparasitic treatment.",
    },
    "Chickenpox": {
        "home_care": [
            "Calamine lotion or cool baths to ease itching.",
            "Antihistamines for itching (follow dosing on the label).",
            "Trim nails short to reduce scarring from scratching.",
            "Stay hydrated and rest.",
        ],
        "red_flags": [
            "Difficulty breathing, chest pain, or severe abdominal pain.",
            "Rash spreading rapidly in an adult.",
            "High fever, confusion, stiff neck, or severe headache.",
            "Stiffness or pain in the neck or back.",
            "Skin infection, redness, or pus on the blisters.",
        ],
        "duration": "New spots appear for about 5-7 days; all lesions crust by week 2.",
    },
    "Shingles": {
        "home_care": [
            "Cool compresses or calamine for blister discomfort.",
            "Keep blisters clean, dry, and loose-covered.",
            "Wear loose cotton clothing over the rash.",
            "Avoid scratching to prevent scarring.",
        ],
        "red_flags": [
            "Rash near the eyes or ears — urgent medical attention.",
            "Facial or widespread rash.",
            "Fever, confusion, or severe headache (possible meningitis).",
            "Weakness, numbness, or difficulty walking.",
            "Immunosuppression or pregnancy.",
        ],
        "duration": "Shingles typically clear in 2-6 weeks; nerve pain may persist months.",
    },
}

WHEN_TO_SEE_DOCTOR = (
    "See a doctor if the condition worsens, spreads, or does not improve within "
    "the expected timeframe. Seek urgent care for any red flag listed above, "
    "especially signs of spreading infection or systemic illness."
)