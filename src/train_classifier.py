"""Train baseline text classifiers for workflow triage."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


RANDOM_STATE = 42
DATA_PATH = Path("data") / "synthetic_requests.csv"
OUTPUT_DIR = Path("outputs")
MODEL_DIR = OUTPUT_DIR / "models"
TEST_SPLIT_PATH = OUTPUT_DIR / "test_split.csv"

TEXT_COLUMN = "request_text"
LABEL_COLUMNS = ["department", "privacy_risk", "ai_suitability"]
MODEL_PATHS = {
    "department": MODEL_DIR / "department_model.joblib",
    "privacy_risk": MODEL_DIR / "privacy_risk_model.joblib",
    "ai_suitability": MODEL_DIR / "ai_suitability_model.joblib",
}


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run python src/generate_dataset.py first."
        )

    dataset = pd.read_csv(DATA_PATH)
    required_columns = [TEXT_COLUMN] + LABEL_COLUMNS
    missing_columns = [col for col in required_columns if col not in dataset.columns]

    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    return dataset[required_columns].dropna().reset_index(drop=True)


def build_pipeline():
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )


def split_dataset(dataset):
    # Stratifying by all three labels keeps the test split balanced for this dataset.
    stratify_labels = dataset[LABEL_COLUMNS].agg(" | ".join, axis=1)

    try:
        return train_test_split(
            dataset,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=stratify_labels,
        )
    except ValueError:
        return train_test_split(
            dataset,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=dataset["privacy_risk"],
        )


def train_and_save_models(train_data):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trained_paths = {}

    for label in LABEL_COLUMNS:
        model = build_pipeline()
        model.fit(train_data[TEXT_COLUMN], train_data[label])

        model_path = MODEL_PATHS[label]
        joblib.dump(model, model_path)
        trained_paths[label] = model_path

    return trained_paths


def print_summary(dataset, train_data, test_data, trained_paths):
    print("Training complete.")
    print(f"Dataset size: {len(dataset)}")
    print(f"Train size: {len(train_data)}")
    print(f"Test size: {len(test_data)}")
    print()
    print("Labels trained:")
    for label in LABEL_COLUMNS:
        print(f"- {label}")
    print()
    print("Model output paths:")
    for label, path in trained_paths.items():
        print(f"- {label}: {path}")
    print(f"- test split: {TEST_SPLIT_PATH}")


def main():
    dataset = load_dataset()
    train_data, test_data = split_dataset(dataset)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(TEST_SPLIT_PATH, index=False)

    trained_paths = train_and_save_models(train_data)
    print_summary(dataset, train_data, test_data, trained_paths)


if __name__ == "__main__":
    main()
