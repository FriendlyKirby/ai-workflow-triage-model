# Fine-Tuned AI Workflow Triage Model

## Project Overview

This project demonstrates a local AI workflow triage classifier that routes fictional nonprofit staff requests by department, privacy risk, and AI suitability.

The project uses synthetic staff-request examples only. It does not use actual nonprofit, client, staff, donor, volunteer, HR, or case records, and it does not imply affiliation with any actual organization.

The model is intended as decision support only. It can help flag possible risk and route a request, but it should not make final decisions about privacy, client service, HR, safety, or eligibility.

## Project Status

Current status: the synthetic dataset, baseline training script, baseline evaluation script, baseline prediction script, and optional transformer scripts are working.

The current dataset includes more diverse department-specific synthetic examples and more nuanced combinations of privacy risk and AI suitability. The first working model remains a task-specific text classification baseline with TF-IDF features and Logistic Regression. The project also includes an optional small transformer fine-tuning pipeline for comparison.

The project now includes a local Streamlit demo interface for trying the saved models through a browser. The app does not train models and does not call external APIs.

## What This Demonstrates

- Designing a task-specific AI workflow classification problem
- Creating a synthetic dataset for a sensitive domain
- Training a local ML classifier with scikit-learn
- Fine-tuning optional small transformer classifiers
- Evaluating separate classifiers for department, privacy risk, and AI suitability
- Adding a simple safety override for obvious high-risk prompts
- Framing AI as decision support rather than a final decision-maker
- Separating low-risk AI use cases from sensitive or inappropriate use cases

## How The Triage Task Works

Given a fictional staff request, the model predicts three labels:

1. `department`
2. `privacy_risk`
3. `ai_suitability`

Example input:

```text
Can AI summarize these anonymous volunteer survey comments?
```

Example output:

```text
department: Program Reporting
privacy_risk: Low
ai_suitability: Good Candidate
```

The prediction script also returns a plain-language recommendation. High-risk or inappropriate requests receive a warning and should be escalated for human review.

The prediction script includes a simple rule-based safety override. If a request contains obvious high-risk terms such as client case notes, safety concerns, medical details, immigration status, service eligibility, HR complaints, or public AI tool use with sensitive information, the script forces the privacy risk to `High` and AI suitability to `Not Appropriate`. Strong Frontline Services indicators such as client case notes, shelter intake, case worker notes, crisis disclosure, safety plans, service eligibility, or participant disclosure can also override the department to `Frontline Services`.

## Labels

Department labels:

- Administration
- HR
- Volunteer Coordination
- Donor Relations
- Marketing
- Program Reporting
- Frontline Services
- IT Support

Privacy risk labels:

- Low
- Medium
- High

AI suitability labels:

- Good Candidate
- Use With Caution
- Not Appropriate

## Dataset

The dataset is stored at `data/synthetic_requests.csv`.

It contains these columns:

- `request_text`
- `department`
- `privacy_risk`
- `ai_suitability`

All examples are synthetic and use generic fictional placeholders such as `Client A`, `a volunteer`, `a donor`, `a staff member`, and `a service participant`. The dataset intentionally includes low, medium, and high privacy-risk examples across the supported departments.

The current generated dataset contains 960 synthetic examples. It includes both full request examples with context sentences and shorter request-only examples so command-line predictions look more like the model's training data.

The dataset is no longer a one-to-one mapping from privacy risk to AI suitability. It includes examples such as:

- `Low` + `Good Candidate` for general public drafts, generic checklists, anonymous survey summaries, and volunteer reminders
- `Low` + `Use With Caution` for public-facing messages that still need approval or careful tone
- `Medium` + `Good Candidate` for de-identified internal summaries and anonymous feedback clustering
- `Medium` + `Use With Caution` for internal procedures, HR policy questions, donor communications with internal context, and planning documents
- `High` + `Not Appropriate` for client case notes, personal safety details, medical details, immigration status, HR complaints, disciplinary decisions, service eligibility decisions, and confidential incident reports

The dataset also includes more department-specific phrasing to reduce confusion between similar categories:

- Donor Relations: donor thank-you emails, stewardship notes, fundraising updates, donation receipt explanations, and public supporter updates
- Marketing: social media captions, event promotion, newsletter blurbs, public announcements, brand tone, and consent reminders
- Volunteer Coordination: orientation reminders, schedule messages, onboarding FAQs, training reminders, survey summaries, and role descriptions
- Program Reporting: monthly report summaries, anonymous service trend summaries, outcome summaries, board report drafts, survey theme grouping, and non-sensitive metrics
- Frontline Services: client case notes, crisis disclosure, shelter intake, safety planning, service eligibility, participant disclosure, case worker notes, and sensitive referral context
- Administration: office procedures, scheduling, general announcements, file organization, meeting logistics, supply requests, and follow-up
- HR: leave policy questions, HR policy explanations, workplace accommodation processes, staff onboarding, performance review processes, and confidential HR complaints
- IT Support: password reset guidance, device setup checklists, suspicious email awareness, software access requests, troubleshooting, and system usage guidance

## Model Approaches

### Baseline

The baseline trains three separate local scikit-learn classifiers:

- Department classifier
- Privacy risk classifier
- AI suitability classifier

Each classifier uses:

- `TfidfVectorizer`
- `LogisticRegression`

This approach is simple, explainable, and appropriate for a first baseline. It is not a production safety system.

### Optional Transformer

The optional transformer pipeline fine-tunes three separate sequence classification models using Hugging Face Transformers:

- Department classifier
- Privacy risk classifier
- AI suitability classifier

The default model is `distilbert-base-uncased`. This is a small, widely used transformer compared with larger language models, but it can still take time to download and train, especially on CPU. A GPU will usually be faster if available.

The transformer pipeline is optional because it downloads a pretrained model and saves model weights locally. Model weights are not intended to be committed. The folder `outputs/transformer_models/` is ignored by Git, while Markdown reports and sample prediction files can be committed.

The rule-based safety override is intentional. Sensitive-data handling should not rely only on model predictions, especially when a request clearly mentions private or high-risk information.

## Model Comparison

Baseline:

- Uses TF-IDF features with Logistic Regression
- Fast to train locally
- Performs strongly on the synthetic dataset
- Easy to inspect and explain
- Useful as a practical benchmark

Transformer:

- Uses fine-tuned DistilBERT sequence classifiers
- Slower to train than the baseline
- Closer to a modern NLP fine-tuning workflow
- Useful for demonstrating transformer training and evaluation
- May require more data or training for stronger department classification

Safety layer:

- Uses a rule-based override for obvious high-risk prompts
- Applies to both baseline and transformer prediction paths
- Exists because responsible AI systems should not rely only on model output for sensitive-data handling

The baseline remains an important benchmark for the synthetic department classification task. The transformer pipeline is included to demonstrate fine-tuning and evaluation, while also showing why baseline comparisons are important.

After adding more department-specific examples, the transformer department classifier improved on the synthetic test split. This is useful for the project demonstration, but it should still be interpreted carefully because the evaluation data is synthetic and template-based.

Current evaluation snapshot:

- Baseline department accuracy: about 0.979
- Baseline privacy risk accuracy: about 1.000
- Baseline AI suitability accuracy: about 0.992
- Transformer department accuracy: about 0.979
- Transformer privacy risk accuracy: about 0.996
- Transformer AI suitability accuracy: about 0.983

## Repository Structure

```text
ai-workflow-triage-model/
  app.py
  README.md
  requirements.txt
  .gitignore
  data/
    synthetic_requests.csv
  src/
    generate_dataset.py
    train_classifier.py
    evaluate.py
    predict.py
    train_transformer.py
    evaluate_transformer.py
    predict_transformer.py
    error_analysis.py
    safety_rules.py
  outputs/
    .gitkeep
```

Training and evaluation create additional local output files under `outputs/`.

## Setup Instructions

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Streamlit Demo App

Run the local web interface:

```bash
python -m streamlit run app.py
```

The app is a local demo interface for the saved baseline and transformer models. Models must be trained before using the app:

```bash
python src/train_classifier.py
python src/train_transformer.py --label department --epochs 5
python src/train_transformer.py --label privacy_risk --epochs 2
python src/train_transformer.py --label ai_suitability --epochs 3
```

If model files are missing, the app shows a clear message with the training command to run. The app does not retrain models, download models, or call external APIs.

## Screenshots

### Home screen

![Home screen](screenshots/home.png)

### Baseline prediction

Uses the Baseline TF-IDF Model.

![Baseline prediction](screenshots/baseline_prediction.png)

### Transformer prediction

Uses the Fine-Tuned Transformer Model.

![Transformer prediction](screenshots/transformer_prediction.png)

### High-risk safety override

Shows the client case notes prompt with the safety override applied.

![High-risk safety override](screenshots/high_risk_override.png)

## How To Generate The Dataset

Run:

```bash
python src/generate_dataset.py
```

This creates:

```text
data/synthetic_requests.csv
```

## Baseline Workflow

Generate data, train, evaluate, and predict with the fast baseline:

```bash
python src/generate_dataset.py
python src/train_classifier.py
python src/evaluate.py
python src/predict.py
```

## How To Train The Baseline

Run:

```bash
python src/train_classifier.py
```

This trains three models and saves:

```text
outputs/models/department_model.joblib
outputs/models/privacy_risk_model.joblib
outputs/models/ai_suitability_model.joblib
outputs/test_split.csv
```

## How To Evaluate

Run:

```bash
python src/evaluate.py
```

This prints accuracy and classification reports, then saves:

```text
outputs/evaluation_report.md
```

## How To Predict

Run the built-in demo examples:

```bash
python src/predict.py
```

This also saves:

```text
outputs/sample_predictions.md
```

Run a custom request:

```bash
python src/predict.py "Can AI summarize anonymous survey comments?"
```

## Optional Transformer Workflow

Train all transformer classifiers:

```bash
python src/train_transformer.py --label all --epochs 2
```

Train one label for a smaller test:

```bash
python src/train_transformer.py --label privacy_risk --epochs 1
```

Evaluate available transformer models:

```bash
python src/evaluate_transformer.py
```

Run transformer prediction after all three transformer labels have been trained:

```bash
python src/predict_transformer.py "Can AI summarize anonymous volunteer survey comments?"
```

Transformer outputs are saved locally:

```text
outputs/transformer_models/department/
outputs/transformer_models/privacy_risk/
outputs/transformer_models/ai_suitability/
outputs/transformer_test_split.csv
outputs/transformer_evaluation_report.md
outputs/transformer_sample_predictions.md
```

The model folders contain weights and tokenizer files and are ignored by Git. The Markdown report and sample prediction files are intended to remain trackable.

For a targeted quality pass, department training may benefit from more epochs than the other labels:

```bash
python src/train_transformer.py --label department --epochs 5
python src/train_transformer.py --label privacy_risk --epochs 2
python src/train_transformer.py --label ai_suitability --epochs 3
python src/evaluate_transformer.py
python src/error_analysis.py
```

The error analysis report is saved to:

```text
outputs/error_analysis.md
```

## Responsible AI Notes

- This project uses synthetic examples only.
- It does not use actual nonprofit, client, staff, donor, volunteer, HR, or case records.
- High-risk examples are labeled as `High` privacy risk and `Not Appropriate` for AI use.
- High-risk prediction results include a warning.
- A rule-based safety override catches obvious high-risk terms before recommendations are displayed.
- Sensitive cases involving client case notes, addresses, phone numbers, safety concerns, medical details, immigration status, confidential HR records, service eligibility, or disciplinary decisions require human review.
- The model should support staff judgment, not replace it.
- Privacy policy should not rely only on model prediction.

## Limitations

- Synthetic data may not reflect the full complexity of real staff requests.
- The examples are template-generated and intentionally simplified.
- The dataset is still small compared with real-world classification tasks.
- Labels are simplified for a beginner-readable demonstration project.
- The baseline currently performs very strongly on this synthetic dataset, so high scores should not be interpreted as real-world readiness.
- Transformer performance may differ by label; department classification has been the hardest label and should continue to be reviewed with error analysis.
- The baseline classifier may learn template patterns rather than deeper meaning.
- Transformer fine-tuning may overfit because the dataset is small and synthetic.
- Transformer training may take longer on CPU and requires downloading a pretrained model unless it is already cached locally.
- The safety override is keyword-based and may miss subtle sensitive requests or overflag some safe requests.
- This is not production-ready.
- Human review is required for sensitive or high-impact cases.

## Skills Demonstrated

- Synthetic dataset design
- AI workflow triage framing
- Baseline ML classification
- Baseline text classification with scikit-learn
- TF-IDF feature extraction
- Logistic Regression classification
- Transformer fine-tuning
- Model evaluation with held-out test data
- Responsible AI safeguards
- Rule-based safety override design
- Responsible AI documentation
- Beginner-readable Python project organization

## Disclaimer

This is a fictional demonstration project for learning purposes. It is not connected to any actual organization and should not be used to make actual privacy, HR, client-service, legal, medical, or safety decisions.
