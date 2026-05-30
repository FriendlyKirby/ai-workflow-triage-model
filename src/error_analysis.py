"""Create a simple department error analysis report."""

import json
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging


hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

OUTPUT_DIR = Path("outputs")
BASELINE_MODEL_PATH = OUTPUT_DIR / "models" / "department_model.joblib"
BASELINE_TEST_PATH = OUTPUT_DIR / "test_split.csv"
TRANSFORMER_MODEL_PATH = OUTPUT_DIR / "transformer_models" / "department"
TRANSFORMER_TEST_PATH = OUTPUT_DIR / "transformer_test_split.csv"
REPORT_PATH = OUTPUT_DIR / "error_analysis.md"

TEXT_COLUMN = "request_text"
LABEL_COLUMN = "department"


def predict_transformer_texts(model, tokenizer, id_to_label, texts):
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
            label_id = int(torch.argmax(logits, dim=1).item())
            predictions.append(id_to_label[str(label_id)])

    return predictions


def baseline_department_results():
    if not BASELINE_MODEL_PATH.exists() or not BASELINE_TEST_PATH.exists():
        return None

    test_data = pd.read_csv(BASELINE_TEST_PATH)
    model = joblib.load(BASELINE_MODEL_PATH)
    predictions = model.predict(test_data[TEXT_COLUMN])
    return build_result_frame(test_data, predictions)


def transformer_department_results():
    mapping_path = TRANSFORMER_MODEL_PATH / "label_mapping.json"
    if not mapping_path.exists() or not TRANSFORMER_TEST_PATH.exists():
        return None

    test_data = pd.read_csv(TRANSFORMER_TEST_PATH)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_MODEL_PATH)
    predictions = predict_transformer_texts(
        model,
        tokenizer,
        mapping["id_to_label"],
        test_data[TEXT_COLUMN].tolist(),
    )
    return build_result_frame(test_data, predictions)


def build_result_frame(test_data, predictions):
    result = test_data[[TEXT_COLUMN, LABEL_COLUMN]].copy()
    result["predicted_department"] = predictions
    result["is_correct"] = result[LABEL_COLUMN] == result["predicted_department"]
    return result


def accuracy_for(results):
    if results is None or len(results) == 0:
        return None
    return results["is_correct"].mean()


def confusion_pairs(results):
    if results is None:
        return []

    mistakes = results[~results["is_correct"]]
    pairs = Counter(
        (row[LABEL_COLUMN], row["predicted_department"])
        for _, row in mistakes.iterrows()
    )
    return pairs.most_common(10)


def example_misclassifications(results, limit=8):
    if results is None:
        return []

    mistakes = results[~results["is_correct"]]
    examples = []
    for _, row in mistakes.head(limit).iterrows():
        examples.append(
            {
                "request": row[TEXT_COLUMN],
                "actual": row[LABEL_COLUMN],
                "predicted": row["predicted_department"],
            }
        )
    return examples


def markdown_accuracy(name, results):
    accuracy = accuracy_for(results)
    if accuracy is None:
        return f"- {name}: not available"
    return f"- {name}: {accuracy:.3f}"


def markdown_confusions(name, results):
    pairs = confusion_pairs(results)
    if not pairs:
        return f"### {name}\n\nNo department misclassifications found or results are unavailable."

    lines = [
        f"### {name}",
        "",
        "| Actual Department | Predicted Department | Count |",
        "| --- | --- | ---: |",
    ]
    for (actual, predicted), count in pairs:
        lines.append(f"| {actual} | {predicted} | {count} |")
    return "\n".join(lines)


def markdown_examples(name, results):
    examples = example_misclassifications(results)
    if not examples:
        return f"### {name}\n\nNo examples available."

    lines = [f"### {name}"]
    for item in examples:
        lines.extend(
            [
                "",
                f"- Request: {item['request']}",
                f"  Actual: {item['actual']}",
                f"  Predicted: {item['predicted']}",
            ]
        )
    return "\n".join(lines)


def build_report(baseline_results, transformer_results):
    sections = [
        "# Error Analysis",
        "## Scope",
        (
            "This report focuses on department classification errors because department "
            "routing is currently harder than privacy risk or AI suitability on the synthetic dataset."
        ),
        "## Accuracy Summary",
        markdown_accuracy("Baseline department classifier", baseline_results),
        markdown_accuracy("Transformer department classifier", transformer_results),
        "## Most Confused Department Pairs",
        markdown_confusions("Baseline", baseline_results),
        markdown_confusions("Transformer", transformer_results),
        "## Example Misclassifications",
        markdown_examples("Baseline", baseline_results),
        markdown_examples("Transformer", transformer_results),
        "## Interpretation",
        (
            "Department classification is harder because several departments use overlapping language. "
            "For example, anonymous survey comments can appear in Volunteer Coordination or Program "
            "Reporting, and public campaign language can appear in Donor Relations or Marketing."
        ),
        "## Recommended Future Improvements",
        "- Add more natural paraphrases for departments with overlapping language.",
        "- Review confusion pairs after each dataset change.",
        "- Keep the TF-IDF baseline as a benchmark for transformer changes.",
        "- Consider more realistic evaluation examples before adding any production-style claims.",
        "- Keep the safety override separate from model scoring so obvious high-risk prompts remain protected.",
    ]
    return "\n\n".join(sections) + "\n"


def main():
    baseline_results = baseline_department_results()
    transformer_results = transformer_department_results()

    REPORT_PATH.write_text(
        build_report(baseline_results, transformer_results),
        encoding="utf-8",
    )
    print(f"Error analysis report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
