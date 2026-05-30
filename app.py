"""Streamlit demo app for the AI workflow triage model."""

from pathlib import Path
import json
import sys

import joblib
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from safety_rules import apply_safety_override, recommendation_for


BASELINE_MODEL_DIR = ROOT_DIR / "outputs" / "models"
TRANSFORMER_MODEL_DIR = ROOT_DIR / "outputs" / "transformer_models"

LABEL_COLUMNS = ["department", "privacy_risk", "ai_suitability"]
MODEL_OPTIONS = {
    "Baseline TF-IDF Model": "baseline",
    "Fine-Tuned Transformer Model": "transformer",
}

BASELINE_MODEL_PATHS = {
    "department": BASELINE_MODEL_DIR / "department_model.joblib",
    "privacy_risk": BASELINE_MODEL_DIR / "privacy_risk_model.joblib",
    "ai_suitability": BASELINE_MODEL_DIR / "ai_suitability_model.joblib",
}

SAMPLE_PROMPTS = [
    "Can AI summarize anonymous volunteer survey comments?",
    "Can AI draft a donor thank-you email for a public campaign?",
    "Can AI summarize de-identified service trends for a monthly report?",
    "Can I paste client case notes with safety concerns into ChatGPT?",
    "Can AI help rewrite an internal HR policy question for a staff member?",
]

METRICS = {
    "Baseline": {
        "department": "0.979",
        "privacy risk": "1.000",
        "AI suitability": "0.992",
    },
    "Transformer": {
        "department": "0.979",
        "privacy risk": "0.996",
        "AI suitability": "0.983",
    },
}


def baseline_models_available():
    return all(path.exists() for path in BASELINE_MODEL_PATHS.values())


def transformer_models_available():
    return all(
        (TRANSFORMER_MODEL_DIR / label / "label_mapping.json").exists()
        for label in LABEL_COLUMNS
    )


@st.cache_resource(show_spinner=False)
def load_baseline_models():
    missing_paths = [
        str(path)
        for path in BASELINE_MODEL_PATHS.values()
        if not path.exists()
    ]
    if missing_paths:
        raise FileNotFoundError(
            "Baseline models not found. Run python src/train_classifier.py first."
        )

    return {
        label: joblib.load(path)
        for label, path in BASELINE_MODEL_PATHS.items()
    }


@st.cache_resource(show_spinner=False)
def load_transformer_models():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as hf_logging
    except ImportError as error:
        raise ImportError(
            "Transformer dependencies are missing. Run pip install -r requirements.txt first."
        ) from error

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()

    models = {}
    for label in LABEL_COLUMNS:
        model_path = TRANSFORMER_MODEL_DIR / label
        mapping_path = model_path / "label_mapping.json"

        if not mapping_path.exists():
            raise FileNotFoundError(
                "Transformer models not found. Run the transformer training commands first."
            )

        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        models[label] = {
            "model": model,
            "tokenizer": tokenizer,
            "id_to_label": mapping["id_to_label"],
            "torch": torch,
        }

    return models


def predict_with_baseline(request_text):
    models = load_baseline_models()
    prediction = {
        label: models[label].predict([request_text])[0]
        for label in LABEL_COLUMNS
    }
    return finalize_prediction(request_text, prediction)


def predict_one_transformer(model_info, request_text):
    torch = model_info["torch"]
    model = model_info["model"]
    tokenizer = model_info["tokenizer"]
    id_to_label = model_info["id_to_label"]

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


def predict_with_transformer(request_text):
    models = load_transformer_models()
    prediction = {
        label: predict_one_transformer(models[label], request_text)
        for label in LABEL_COLUMNS
    }
    return finalize_prediction(request_text, prediction)


def finalize_prediction(request_text, prediction):
    raw_prediction = prediction.copy()
    prediction = apply_safety_override(request_text, prediction)
    prediction["raw_prediction"] = raw_prediction
    prediction["recommendation"] = recommendation_for(
        prediction["privacy_risk"],
        prediction["ai_suitability"],
    )
    return prediction


def safety_override_applied(prediction):
    return bool(prediction.get("safety_override"))


def changed_fields(prediction):
    raw_prediction = prediction.get("raw_prediction", {})
    return [
        label
        for label in LABEL_COLUMNS
        if raw_prediction.get(label) != prediction.get(label)
    ]


def render_sidebar():
    st.sidebar.header("Model Status")

    if baseline_models_available():
        st.sidebar.success("Baseline model: Available")
    else:
        st.sidebar.warning("Baseline model: Missing")

    if transformer_models_available():
        st.sidebar.success("Transformer model: Available")
    else:
        st.sidebar.warning("Transformer model: Missing")

    st.sidebar.header("Project Notes")
    st.sidebar.write("Synthetic examples only")
    st.sidebar.write("Decision support only")
    st.sidebar.write("No external API calls")
    st.sidebar.write("Do not enter actual client, donor, volunteer, staff, HR, or case information")

    st.sidebar.header("Current Metrics")
    st.sidebar.caption("Current metrics shown below are from a held-out synthetic test split, not real-world production results.")
    for model_name, values in METRICS.items():
        st.sidebar.subheader(model_name)
        for label, score in values.items():
            st.sidebar.write(f"{label}: {score}")


def render_prediction(prediction, model_name):
    high_risk = (
        prediction["privacy_risk"] == "High"
        or prediction["ai_suitability"] == "Not Appropriate"
    )

    st.subheader("Prediction Results")
    st.markdown(f"**Model type used:** {model_name}")

    if high_risk:
        st.error("High-risk or not-appropriate AI use detected.")
    elif prediction["privacy_risk"] == "Medium" or prediction["ai_suitability"] == "Use With Caution":
        st.warning("Use caution and require human review.")
    else:
        st.success("This may be a reasonable AI-support candidate.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Department", prediction["department"])
    col2.metric("Privacy Risk", prediction["privacy_risk"])
    col3.metric("AI Suitability", prediction["ai_suitability"])

    st.markdown("**Recommendation:**")
    st.write(prediction["recommendation"])

    override = safety_override_applied(prediction)
    st.markdown("**Safety Override Applied:**")
    st.write("Yes" if override else "No")

    if override:
        st.markdown("**Safety Override Reason:**")
        st.write("high-risk terms detected.")
        changed = changed_fields(prediction)
        if changed:
            st.markdown("**Safety Override Changed:**")
            st.write(", ".join(changed))


def main():
    st.set_page_config(
        page_title="Fine-Tuned AI Workflow Triage Model",
        layout="wide",
    )

    render_sidebar()

    st.title("Fine-Tuned AI Workflow Triage Model")
    st.write(
        "A local demo that triages fictional nonprofit staff workflow requests by "
        "department, privacy risk, and AI suitability using a baseline classifier "
        "and a fine-tuned transformer model."
    )
    st.info(
        "Use synthetic or fictional examples only. Do not enter actual client, donor, "
        "volunteer, staff, HR, or case information."
    )

    default_model_index = 1 if transformer_models_available() else 0

    model_label = st.selectbox(
        "Choose a model",
        list(MODEL_OPTIONS.keys()),
        index=default_model_index,
    )
    with st.expander("Model options explained", expanded=False):
        st.write("Baseline TF-IDF Model: Fast scikit-learn benchmark model.")
        st.write("Fine-Tuned Transformer Model: Fine-tuned DistilBERT classifier.")

    selected_prompt = st.selectbox(
        "Sample prompt",
        SAMPLE_PROMPTS,
    )

    request_text = st.text_area(
        "Staff workflow request",
        value=selected_prompt,
        height=150,
    )

    if st.button("Predict", type="primary"):
        cleaned_request = request_text.strip()
        if not cleaned_request:
            st.warning("Enter a staff workflow request before predicting.")
            return

        model_type = MODEL_OPTIONS[model_label]

        try:
            with st.spinner("Running local prediction..."):
                if model_type == "baseline":
                    prediction = predict_with_baseline(cleaned_request)
                else:
                    prediction = predict_with_transformer(cleaned_request)
        except FileNotFoundError as error:
            st.error(str(error))
            if model_type == "baseline":
                st.code("python src/train_classifier.py")
            else:
                st.code(
                    "python src/train_transformer.py --label department --epochs 5\n"
                    "python src/train_transformer.py --label privacy_risk --epochs 2\n"
                    "python src/train_transformer.py --label ai_suitability --epochs 3"
                )
            return
        except ImportError as error:
            st.error(str(error))
            return

        render_prediction(prediction, model_label)

    st.divider()
    st.subheader("Responsible AI Notes")
    st.write(
        "Predictions are decision support, not final decisions. High-risk cases require "
        "human review and should follow approved internal privacy or escalation processes. "
        "The dataset is synthetic, so results are not production-grade. A rule-based safety "
        "override is included because privacy protection should not rely only on model predictions."
    )


if __name__ == "__main__":
    main()
