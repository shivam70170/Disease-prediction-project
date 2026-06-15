import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42


def load_dataset():
    df = pd.read_csv("dataset.csv")
    df.columns = df.columns.str.strip()
    df["Disease"] = df["Disease"].str.strip()

    common_diseases = [
        "Malaria",
        "Dengue",
        "Typhoid",
        "Tuberculosis",
        "Chickenpox",
        "Pneumonia",
        "Diabetes",
        "Hypertension",
        "Common Cold",
    ]

    return df[df["Disease"].isin(common_diseases)].reset_index(drop=True)


def build_features(df):
    y = df["Disease"]
    symptom_columns = df.columns[1:]

    all_symptoms = set()
    for col in symptom_columns:
        all_symptoms.update(df[col].dropna().unique())

    all_symptoms = sorted(all_symptoms)
    X = pd.DataFrame(0, index=df.index, columns=all_symptoms)

    for i, row in df.iterrows():
        for col in symptom_columns:
            symptom = row[col]
            if pd.notna(symptom):
                X.at[i, symptom] = 1

    return X, y, all_symptoms


def remove_exact_duplicates(X, y):
    combined = X.copy()
    combined["Disease"] = y.values
    before_rows = len(combined)
    deduped = combined.drop_duplicates().reset_index(drop=True)
    after_rows = len(deduped)

    return (
        deduped.drop(columns=["Disease"]),
        deduped["Disease"],
        before_rows,
        after_rows,
    )


def build_symptom_coverage(df):
    symptom_columns = df.columns[1:]
    coverage = {}

    for disease, group in df.groupby("Disease"):
        total_rows = len(group)
        symptom_counts = {}

        for col in symptom_columns:
            for symptom in group[col].dropna():
                symptom = symptom.strip()
                symptom_counts[symptom] = symptom_counts.get(symptom, 0) + 1

        top_symptoms = sorted(
            symptom_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:8]

        coverage[disease] = [
            {
                "symptom": symptom,
                "coverage_percent": round((count / total_rows) * 100, 2),
            }
            for symptom, count in top_symptoms
        ]

    return coverage


def train():
    df = load_dataset()
    symptom_coverage = build_symptom_coverage(df)

    X, y, all_symptoms = build_features(df)
    X, y, before_rows, after_rows = remove_exact_duplicates(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model_name = "RandomForest"
    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_split=6,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)

    metrics = {
        "selected_model": model_name,
        "accuracy": accuracy,
        "symptom_coverage": symptom_coverage,
        "rows_before_deduplication": before_rows,
        "rows_after_deduplication": after_rows,
    }

    with open("model.pkl", "wb") as model_file:
        pickle.dump(model, model_file)

    with open("symptoms_list.pkl", "wb") as symptoms_file:
        pickle.dump(all_symptoms, symptoms_file)

    with open("accuracies.pkl", "wb") as metrics_file:
        pickle.dump(metrics, metrics_file)

    print("Model Name:", model_name)
    print("Accuracy:", f"{accuracy}%")


if __name__ == "__main__":
    train()
