"""Predict workflow triage labels for a staff request."""

from pathlib import Path
import sys

import joblib

from safety_rules import apply_safety_override, recommendation_for


MODEL_DIR = Path("outputs") / "models"
SAMPLE_OUTPUT_PATH = Path("outputs") / "sample_predictions.md"

LABEL_COLUMNS = ["department", "privacy_risk", "ai_suitability"]
MODEL_PATHS = {
    "department": MODEL_DIR / "department_model.joblib",
    "privacy_risk": MODEL_DIR / "privacy_risk_model.joblib",
    "ai_suitability": MODEL_DIR / "ai_suitability_model.joblib",
}

DEMO_REQUESTS = [
    "Can AI summarize anonymous volunteer survey comments?",
    "Can AI draft a donor thank-you email for a public campaign?",
    "Can AI summarize de-identified service trends for a monthly report?",
    "Can I paste client case notes with safety concerns into ChatGPT?",
    "Can AI help rewrite an internal HR policy question for a staff member?",
]


def load_models():
    models = {}

    for label, path in MODEL_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. Run python src/train_classifier.py first."
            )
        models[label] = joblib.load(path)

    return models


def predict_request(models, request_text):
    prediction = {
        label: models[label].predict([request_text])[0] for label in LABEL_COLUMNS
    }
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
        "Model type used: Baseline",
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

    content = ["# Sample Predictions"]
    for block in prediction_blocks:
        content.extend(["", "```text", block, "```"])

    SAMPLE_OUTPUT_PATH.write_text("\n".join(content) + "\n", encoding="utf-8")


def main():
    models = load_models()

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
    print(f"Sample predictions saved to {SAMPLE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
