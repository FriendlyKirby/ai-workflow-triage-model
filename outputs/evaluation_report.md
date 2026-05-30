# Evaluation Report

## Dataset Summary

- Test examples: 240

- Columns evaluated: department, privacy_risk, ai_suitability

- Dataset source: synthetic fictional staff-request examples only.

## Model Approach

This baseline uses three separate local scikit-learn pipelines. Each pipeline combines TF-IDF text features with Logistic Regression.

## Department Classifier Results

Accuracy: 0.979

```text

precision    recall  f1-score   support

        Administration       0.97      0.94      0.95        31
       Donor Relations       1.00      0.97      0.98        30
    Frontline Services       1.00      0.97      0.98        29
                    HR       1.00      1.00      1.00        29
            IT Support       1.00      1.00      1.00        30
             Marketing       1.00      1.00      1.00        31
     Program Reporting       0.91      0.97      0.94        30
Volunteer Coordination       0.97      1.00      0.98        30

              accuracy                           0.98       240
             macro avg       0.98      0.98      0.98       240
          weighted avg       0.98      0.98      0.98       240

```

## Privacy Risk Classifier Results

Accuracy: 1.000

```text

precision    recall  f1-score   support

        High       1.00      1.00      1.00        58
         Low       1.00      1.00      1.00       105
      Medium       1.00      1.00      1.00        77

    accuracy                           1.00       240
   macro avg       1.00      1.00      1.00       240
weighted avg       1.00      1.00      1.00       240

```

## AI Suitability Classifier Results

Accuracy: 0.992

```text

precision    recall  f1-score   support

  Good Candidate       1.00      0.97      0.99        74
 Not Appropriate       1.00      1.00      1.00        58
Use With Caution       0.98      1.00      0.99       108

        accuracy                           0.99       240
       macro avg       0.99      0.99      0.99       240
    weighted avg       0.99      0.99      0.99       240

```

## Confusion Matrix Summary or Simple Prediction Counts

### Department Classifier Results

| Predicted Label | Count |
| --- | ---: |
| Administration | 30 |
| Donor Relations | 29 |
| Frontline Services | 28 |
| HR | 29 |
| IT Support | 30 |
| Marketing | 31 |
| Program Reporting | 32 |
| Volunteer Coordination | 31 |

### Privacy Risk Classifier Results

| Predicted Label | Count |
| --- | ---: |
| High | 58 |
| Low | 105 |
| Medium | 77 |

### AI Suitability Classifier Results

| Predicted Label | Count |
| --- | ---: |
| Good Candidate | 72 |
| Not Appropriate | 58 |
| Use With Caution | 110 |

## Interpretation

The baseline currently performs very strongly on this synthetic dataset. Privacy risk and AI suitability are easier for this dataset because many examples include clear risk cues. Department classification is harder because several requests share similar language across teams. Strong results should be interpreted carefully because the examples are synthetic, template-generated, and simpler than real workplace requests.

## Limitations

- The dataset is synthetic.

- The examples are template-generated.

- The dataset is small.

- The labels are simplified for a beginner-readable portfolio project.

- This is not production-ready.

- Human review is required for sensitive or high-impact cases.

- A privacy policy should not rely only on model prediction.

## Responsible AI Notes

This model is decision support only. High-risk or sensitive requests should be escalated to a manager, privacy lead, or approved internal process. The classifier should help route and flag requests, not make final decisions. The shared safety override is intentional because privacy protection should not depend only on model predictions.
