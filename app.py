from flask import Flask, render_template, request
import pickle
import numpy as np
import sqlite3
from datetime import datetime
import os
import secrets
import re
import csv
from collections import Counter, defaultdict

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32))

# Load trained model
model = pickle.load(open("model.pkl", "rb"))
symptoms_list = pickle.load(open("symptoms_list.pkl", "rb"))

TRACKED_DISEASES = set(model.classes_)

SYMPTOM_CATEGORIES = {
    "Fever & Infection": {
        "high_fever",
        "mild_fever",
        "chills",
        "fatigue",
        "malaise",
        "sweating",
        "swelled_lymph_nodes",
        "continuous_sneezing",
    },
    "Breathing & ENT": {
        "breathlessness",
        "chest_pain",
        "cough",
        "phlegm",
        "rusty_sputum",
        "blood_in_sputum",
        "congestion",
        "runny_nose",
        "sinus_pressure",
        "throat_irritation",
        "loss_of_smell",
        "redness_of_eyes",
        "pain_behind_the_eyes",
    },
    "Stomach & Digestion": {
        "abdominal_pain",
        "belly_pain",
        "constipation",
        "diarrhoea",
        "nausea",
        "vomiting",
        "loss_of_appetite",
    },
    "Pain & Body Weakness": {
        "back_pain",
        "joint_pain",
        "muscle_pain",
        "headache",
        "lethargy",
    },
    "Energy & Nerves": {
        "dizziness",
        "lack_of_concentration",
        "loss_of_balance",
        "restlessness",
        "fast_heart_rate",
    },
    "Metabolic Signs": {
        "excessive_hunger",
        "increased_appetite",
        "irregular_sugar_level",
        "obesity",
        "polyuria",
        "weight_loss",
        "blurred_and_distorted_vision",
    },
    "Skin & Visible Changes": {
        "red_spots_over_body",
        "skin_rash",
        "yellowing_of_eyes",
        "toxic_look_(typhos)",
    },
}


def format_symptom(symptom):
    cleaned = symptom.replace("_", " ")
    cleaned = re.sub(r"\((.*?)\)", r" \1 ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.title()


def get_prediction_strength(confidence):
    if confidence >= 70:
        return "High confidence"
    if confidence >= 45:
        return "Moderate confidence"
    return "Low confidence"


def build_disease_profiles():
    disease_counts = Counter()
    symptom_counts = defaultdict(Counter)

    with open("dataset.csv", newline="", encoding="utf-8") as dataset_file:
        rows = csv.reader(dataset_file)
        next(rows, None)
        for row in rows:
            row = [cell.strip() for cell in row]
            disease = row[0]
            if disease not in TRACKED_DISEASES:
                continue

            disease_counts[disease] += 1
            for symptom in row[1:]:
                if symptom:
                    symptom_counts[disease][symptom] += 1

    profiles = {}
    for disease, counts in symptom_counts.items():
        profiles[disease] = {
            symptom: counts[symptom] / disease_counts[disease]
            for symptom in counts
        }

    return profiles


DISEASE_PROFILES = build_disease_profiles()


def calculate_profile_scores(selected_symptoms):
    selected_set = set(selected_symptoms)
    scores = {}

    for disease in model.classes_:
        profile = DISEASE_PROFILES.get(disease, {})
        if not profile or not selected_set:
            scores[disease] = 0.0
            continue

        match_score = sum(profile.get(symptom, 0.0) for symptom in selected_set)
        normalized_score = match_score / len(selected_set)
        scores[disease] = normalized_score

    return scores


def build_symptom_sections():
    remaining = set(symptoms_list)
    sections = []

    for title, category_symptoms in SYMPTOM_CATEGORIES.items():
        matched = [symptom for symptom in symptoms_list if symptom in category_symptoms]
        if matched:
            sections.append({
                "title": title,
                "symptoms": [{"value": symptom, "label": format_symptom(symptom)} for symptom in matched],
            })
            remaining -= set(matched)

    if remaining:
        sections.append({
            "title": "Other Symptoms",
            "symptoms": [{"value": symptom, "label": format_symptom(symptom)} for symptom in symptoms_list if symptom in remaining],
        })

    return sections

# ---------------- DATABASE ----------------

def init_db():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symptoms TEXT,
        disease TEXT,
        confidence REAL,
        date TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()

# ---------------- HOME ----------------

@app.route("/")
@app.route("/home")
def home():
    return render_template("index.html", symptom_sections=build_symptom_sections())


# ---------------- PREDICT ----------------

@app.route("/predict", methods=["POST"])
def predict():
    selected = request.form.getlist("symptoms")

    if not selected:
        return render_template(
            "index.html",
            symptom_sections=build_symptom_sections(),
            error="Please select at least one symptom."
        )

    input_data = [0] * len(symptoms_list)

    for symptom in selected:
        if symptom in symptoms_list:
            index = symptoms_list.index(symptom)
            input_data[index] = 1

    input_array = np.array([input_data])

    model_probs = model.predict_proba(input_array)[0]
    classes = model.classes_
    profile_scores = calculate_profile_scores(selected)

    combined_predictions = []
    for index, disease_name in enumerate(classes):
        model_score = float(model_probs[index])
        profile_score = float(profile_scores.get(disease_name, 0.0))
        combined_score = (model_score * 0.35) + (profile_score * 0.65)
        combined_predictions.append({
            "disease": str(disease_name),
            "confidence": combined_score,
            "model_score": model_score,
            "profile_score": profile_score,
        })

    total_score = sum(item["confidence"] for item in combined_predictions)
    if total_score > 0:
        for item in combined_predictions:
            item["confidence"] = round((item["confidence"] / total_score) * 100, 2)
    else:
        equal_share = round(100 / len(combined_predictions), 2)
        for item in combined_predictions:
            item["confidence"] = equal_share

    combined_predictions.sort(key=lambda item: item["confidence"], reverse=True)

    disease = combined_predictions[0]["disease"]
    confidence = combined_predictions[0]["confidence"]
    prediction_strength = get_prediction_strength(confidence)
    top_predictions = combined_predictions[:3]

    # SAVE HISTORY
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("""
    INSERT INTO predictions (symptoms, disease, confidence, date)
    VALUES (?, ?, ?, ?)
    """, (
        ", ".join(selected),
        disease,
        confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

    return render_template("result.html",
                           disease=str(disease),
                           confidence=confidence,
                           prediction_strength=prediction_strength,
                           top_predictions=top_predictions,
                           symptoms=[format_symptom(symptom) for symptom in selected])


# ---------------- HISTORY ----------------

@app.route("/history")
def history():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("SELECT symptoms, disease, confidence, date FROM predictions ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()

    records = []
    for symptoms, disease, confidence, date in rows:
        formatted_symptoms = ", ".join(
            format_symptom(symptom.strip()) for symptom in symptoms.split(",") if symptom.strip()
        )
        records.append((formatted_symptoms, disease, confidence, date))

    return render_template("history.html", records=records)


@app.route("/clear-history", methods=["POST"])
def clear_history():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()
    return render_template("history.html", records=[])


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
