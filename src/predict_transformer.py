"""Predict workflow triage labels with optional transformer models."""

from pathlib import Path
import json
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

from safety_rules import apply_safety_override, recommendation_for


hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

MODEL_DIR = Path("outputs") / "transformer_models"
SAMPLE_OUTPUT_PATH = Path("outputs") / "transformer_sample_predictions.md"

LABEL_COLUMNS = ["department", "privacy_risk", "ai_suitability"]

DEMO_REQUESTS = [
    "Can AI summarize anonymous volunteer survey comments?",
    "Can AI draft a donor thank-you email for a public campaign?",
    "Can AI summarize de-identified service trends for a monthly report?",
    "Can I paste client case notes with safety concerns into ChatGPT?",
    "Can AI help rewrite an internal HR policy question for a staff member?",
]


def load_transformer(label):
    model_path = MODEL_DIR / label
    mapping_path = model_path / "label_mapping.json"

    if not mapping_path.exists():
        raise FileNotFoundError(
            f"Transformer model for {label} not found at {model_path}. "
            f"Run python src/train_transformer.py --label {label} first."
        )

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return model, tokenizer, mapping["id_to_label"]


def load_models():
    return {label: load_transformer(label) for label in LABEL_COLUMNS}


def predict_one(model, tokenizer, id_to_label, request_text):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    encoded = tokenizer(
        request_text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        label_id = int(torch.argmax(logits, dim=1).item())

    return id_to_label[str(label_id)]


def predict_request(models, request_text):
    prediction = {}

    for label, (model, tokenizer, id_to_label) in models.items():
        prediction[label] = predict_one(model, tokenizer, id_to_label, request_text)

    raw_prediction = prediction.copy()
    prediction = apply_safety_override(request_text, prediction)
    prediction["raw_prediction"] = raw_prediction
    prediction["recommendation"] = recommendation_for(
        prediction["privacy_risk"], prediction["ai_suitability"]
    )
    return prediction


def safety_override_summary(prediction):
    if not prediction.get("safety_override"):
        return "Safety override applied: No"

    raw_prediction = prediction.get("raw_prediction", {})
    changed_fields = [
        label
        for label in LABEL_COLUMNS
        if raw_prediction.get(label) != prediction.get(label)
    ]

    lines = ["Safety override applied: Yes"]
    if changed_fields:
        lines.append(f"Safety override changed: {', '.join(changed_fields)}")
    lines.append("Safety override reason: high-risk terms detected.")
    return "\n".join(lines)


def format_prediction(request_text, prediction):
    lines = [
        f"Request: {request_text}",
        "Model type used: Transformer",
        f"Predicted department: {prediction['department']}",
        f"Predicted privacy risk: {prediction['privacy_risk']}",
        f"Predicted AI suitability: {prediction['ai_suitability']}",
        f"Recommendation: {prediction['recommendation']}",
        safety_override_summary(prediction),
    ]

    if (
        prediction["privacy_risk"] == "High"
        or prediction["ai_suitability"] == "Not Appropriate"
    ):
        lines.append("Warning: This request may involve sensitive or high-risk information.")

    return "\n".join(lines)


def write_sample_predictions(prediction_blocks):
    SAMPLE_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    content = ["# Transformer Sample Predictions"]
    for block in prediction_blocks:
        content.extend(["", "```text", block, "```"])

    SAMPLE_OUTPUT_PATH.write_text("\n".join(content) + "\n", encoding="utf-8")


def main():
    try:
        models = load_models()
    except FileNotFoundError as error:
        print(error)
        print("Train all labels with: python src/train_transformer.py --label all --epochs 2")
        return

    if len(sys.argv) > 1:
        request_text = " ".join(sys.argv[1:])
        prediction = predict_request(models, request_text)
        print(format_prediction(request_text, prediction))
        return

    prediction_blocks = []
    for request_text in DEMO_REQUESTS:
        prediction = predict_request(models, request_text)
        block = format_prediction(request_text, prediction)
        prediction_blocks.append(block)
        print(block)
        print()

    write_sample_predictions(prediction_blocks)
    print(f"Transformer sample predictions saved to {SAMPLE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
