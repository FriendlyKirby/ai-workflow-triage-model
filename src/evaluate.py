"""Evaluate the trained workflow triage classifiers."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report


OUTPUT_DIR = Path("outputs")
MODEL_DIR = OUTPUT_DIR / "models"
TEST_SPLIT_PATH = OUTPUT_DIR / "test_split.csv"
REPORT_PATH = OUTPUT_DIR / "evaluation_report.md"

TEXT_COLUMN = "request_text"
LABEL_COLUMNS = ["department", "privacy_risk", "ai_suitability"]
MODEL_PATHS = {
    "department": MODEL_DIR / "department_model.joblib",
    "privacy_risk": MODEL_DIR / "privacy_risk_model.joblib",
    "ai_suitability": MODEL_DIR / "ai_suitability_model.joblib",
}


def load_test_data():
    if not TEST_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Test split not found at {TEST_SPLIT_PATH}. Run python src/train_classifier.py first."
        )

    return pd.read_csv(TEST_SPLIT_PATH)


def load_model(label):
    model_path = MODEL_PATHS[label]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run python src/train_classifier.py first."
        )

    return joblib.load(model_path)


def evaluate_label(test_data, label):
    model = load_model(label)
    actual = test_data[label]
    predicted = model.predict(test_data[TEXT_COLUMN])

    accuracy = accuracy_score(actual, predicted)
    report = classification_report(actual, predicted, zero_division=0)
    prediction_counts = pd.Series(predicted).value_counts().sort_index()

    return {
        "accuracy": accuracy,
        "report": report,
        "prediction_counts": prediction_counts,
    }


def markdown_counts(counts):
    lines = ["| Predicted Label | Count |", "| --- | ---: |"]
    for label, count in counts.items():
        lines.append(f"| {label} | {count} |")
    return "\n".join(lines)


def build_report(test_data, results):
    sections = [
        "# Evaluation Report",
        "## Dataset Summary",
        f"- Test examples: {len(test_data)}",
        f"- Columns evaluated: {', '.join(LABEL_COLUMNS)}",
        "- Dataset source: synthetic fictional staff-request examples only.",
        "## Model Approach",
        (
            "This baseline uses three separate local scikit-learn pipelines. "
            "Each pipeline combines TF-IDF text features with Logistic Regression."
        ),
    ]

    titles = {
        "department": "Department Classifier Results",
        "privacy_risk": "Privacy Risk Classifier Results",
        "ai_suitability": "AI Suitability Classifier Results",
    }

    for label in LABEL_COLUMNS:
        sections.extend(
            [
                f"## {titles[label]}",
                f"Accuracy: {results[label]['accuracy']:.3f}",
                "```text",
                results[label]["report"].strip(),
                "```",
            ]
        )

    sections.append("## Confusion Matrix Summary or Simple Prediction Counts")
    for label in LABEL_COLUMNS:
        sections.extend(
            [
                f"### {titles[label]}",
                markdown_counts(results[label]["prediction_counts"]),
            ]
        )

    sections.extend(
        [
        "## Interpretation",
        (
            "The baseline currently performs very strongly on this synthetic dataset. "
            "Privacy risk and AI suitability are easier for this dataset because many examples "
            "include clear risk cues. Department classification is harder because several "
            "requests share similar language across teams. Strong results should be interpreted "
            "carefully because the examples are synthetic, template-generated, and simpler than "
            "real workplace requests."
        ),
        "## Limitations",
        "- The dataset is synthetic.",
        "- The examples are template-generated.",
        "- The dataset is small.",
            "- The labels are simplified for a beginner-readable portfolio project.",
            "- This is not production-ready.",
            "- Human review is required for sensitive or high-impact cases.",
            "- A privacy policy should not rely only on model prediction.",
        "## Responsible AI Notes",
        (
            "This model is decision support only. High-risk or sensitive requests should be "
            "escalated to a manager, privacy lead, or approved internal process. The classifier "
            "should help route and flag requests, not make final decisions. The shared safety "
            "override is intentional because privacy protection should not depend only on model "
            "predictions."
        ),
        ]
    )

    return "\n\n".join(sections) + "\n"


def main():
    test_data = load_test_data()
    results = {}

    for label in LABEL_COLUMNS:
        results[label] = evaluate_label(test_data, label)
        print(f"{label} accuracy: {results[label]['accuracy']:.3f}")
        print(results[label]["report"])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report(test_data, results), encoding="utf-8")
    print(f"Evaluation report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
