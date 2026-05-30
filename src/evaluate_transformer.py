"""Evaluate available fine-tuned transformer classifiers."""

import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging


hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


OUTPUT_DIR = Path("outputs")
MODEL_DIR = OUTPUT_DIR / "transformer_models"
TEST_SPLIT_PATH = OUTPUT_DIR / "transformer_test_split.csv"
BASELINE_REPORT_PATH = OUTPUT_DIR / "evaluation_report.md"
REPORT_PATH = OUTPUT_DIR / "transformer_evaluation_report.md"

TEXT_COLUMN = "request_text"
LABEL_COLUMNS = ["department", "privacy_risk", "ai_suitability"]


def load_test_data():
    if not TEST_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Transformer test split not found at {TEST_SPLIT_PATH}. "
            "Run python src/train_transformer.py first."
        )

    return pd.read_csv(TEST_SPLIT_PATH)


def model_is_available(label):
    model_path = MODEL_DIR / label
    return (model_path / "label_mapping.json").exists()


def load_label_mapping(label):
    mapping_path = MODEL_DIR / label / "label_mapping.json"
    return json.loads(mapping_path.read_text(encoding="utf-8"))


def predict_texts(model, tokenizer, texts):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    predictions = []
    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=128,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            predictions.append(int(torch.argmax(logits, dim=1).item()))

    return predictions


def evaluate_label(test_data, label):
    model_path = MODEL_DIR / label
    mapping = load_label_mapping(label)
    id_to_label = mapping["id_to_label"]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    predicted_ids = predict_texts(model, tokenizer, test_data[TEXT_COLUMN].tolist())
    predicted = [id_to_label[str(label_id)] for label_id in predicted_ids]
    actual = test_data[label]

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


def baseline_summary():
    if BASELINE_REPORT_PATH.exists():
        return (
            "A baseline evaluation report is available at "
            "`outputs/evaluation_report.md`. In the current synthetic test split, both approaches "
            "are strong, and the baseline remains an important benchmark for checking whether "
            "transformer fine-tuning is actually helping. Compare accuracy and error patterns "
            "rather than treating either model as a production safety system."
        )
    return (
        "No baseline evaluation report was found. Run `python src/evaluate.py` after "
        "baseline training to create one."
    )


def build_report(test_data, results, skipped_labels):
    sections = [
        "# Transformer Evaluation Report",
        "## Dataset Summary",
        f"- Test examples: {len(test_data)}",
        f"- Evaluated labels: {', '.join(results.keys()) if results else 'None'}",
        "- Dataset source: synthetic fictional staff-request examples only.",
        "## Transformer Model Approach",
        (
            "This optional pipeline fine-tunes separate small transformer sequence "
            "classifiers for each label. It is slower than the baseline and may require "
            "a pretrained model download before training."
        ),
    ]

    titles = {
        "department": "Department Classifier Results",
        "privacy_risk": "Privacy Risk Classifier Results",
        "ai_suitability": "AI Suitability Classifier Results",
    }

    for label in LABEL_COLUMNS:
        sections.append(f"## {titles[label]}")
        if label in results:
            sections.extend(
                [
                    f"Accuracy: {results[label]['accuracy']:.3f}",
                    "```text",
                    results[label]["report"].strip(),
                    "```",
                    "Prediction counts:",
                    markdown_counts(results[label]["prediction_counts"]),
                ]
            )
        else:
            sections.append("Skipped because the transformer model folder was not found.")

    sections.extend(
        [
            "## Comparison With Baseline",
            baseline_summary(),
            "## Interpretation",
            (
                "The transformer has been fine-tuned and evaluated, but performance can differ "
                "by label. The department task is harder than privacy risk or AI suitability "
                "because departments can share similar wording. On this small synthetic dataset, "
                "high scores may reflect template patterns instead of robust real-world "
                "understanding."
            ),
            "## Limitations",
            "- The dataset is synthetic.",
            "- The examples are template-generated.",
            "- The dataset is small for transformer fine-tuning.",
            "- Missing model folders are skipped during evaluation.",
            "- The baseline remains an important benchmark for the synthetic department classification task.",
            "- The transformer pipeline demonstrates fine-tuning and evaluation, while also showing why baseline comparisons are important.",
            "- This is not production-ready.",
            "- Human review is required for sensitive or high-impact cases.",
            "- Privacy policy should not rely only on model prediction.",
            "## Responsible AI Notes",
            (
                "This model is decision support only. High-risk or sensitive requests should be "
                "escalated to a manager, privacy lead, or approved internal process. The keyword "
                "safety override remains important because privacy protection should not rely only "
                "on classifier output."
            ),
        ]
    )

    if skipped_labels:
        sections.append(f"Skipped labels: {', '.join(skipped_labels)}")

    return "\n\n".join(sections) + "\n"


def main():
    test_data = load_test_data()
    results = {}
    skipped_labels = []

    for label in LABEL_COLUMNS:
        if not model_is_available(label):
            print(f"Skipping {label}: train it first with python src/train_transformer.py --label {label}")
            skipped_labels.append(label)
            continue

        results[label] = evaluate_label(test_data, label)
        print(f"{label} accuracy: {results[label]['accuracy']:.3f}")
        print(results[label]["report"])

    REPORT_PATH.write_text(
        build_report(test_data, results, skipped_labels),
        encoding="utf-8",
    )
    print(f"Transformer evaluation report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
