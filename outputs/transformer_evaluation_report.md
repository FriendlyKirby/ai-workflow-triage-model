# Transformer Evaluation Report

## Dataset Summary

- Test examples: 240

- Evaluated labels: department, privacy_risk, ai_suitability

- Dataset source: synthetic fictional staff-request examples only.

## Transformer Model Approach

This optional pipeline fine-tunes separate small transformer sequence classifiers for each label. It is slower than the baseline and may require a pretrained model download before training.

## Department Classifier Results

Accuracy: 0.979

```text

precision    recall  f1-score   support

        Administration       1.00      0.94      0.97        31
       Donor Relations       1.00      0.97      0.98        30
    Frontline Services       1.00      0.97      0.98        29
                    HR       1.00      1.00      1.00        29
            IT Support       1.00      1.00      1.00        30
             Marketing       0.97      1.00      0.98        31
     Program Reporting       0.91      0.97      0.94        30
Volunteer Coordination       0.97      1.00      0.98        30

              accuracy                           0.98       240
             macro avg       0.98      0.98      0.98       240
          weighted avg       0.98      0.98      0.98       240

```

Prediction counts:

| Predicted Label | Count |
| --- | ---: |
| Administration | 29 |
| Donor Relations | 29 |
| Frontline Services | 28 |
| HR | 29 |
| IT Support | 30 |
| Marketing | 32 |
| Program Reporting | 32 |
| Volunteer Coordination | 31 |

## Privacy Risk Classifier Results

Accuracy: 0.996

```text

precision    recall  f1-score   support

        High       1.00      1.00      1.00        58
         Low       0.99      1.00      1.00       105
      Medium       1.00      0.99      0.99        77

    accuracy                           1.00       240
   macro avg       1.00      1.00      1.00       240
weighted avg       1.00      1.00      1.00       240

```

Prediction counts:

| Predicted Label | Count |
| --- | ---: |
| High | 58 |
| Low | 106 |
| Medium | 76 |

## AI Suitability Classifier Results

Accuracy: 0.983

```text

precision    recall  f1-score   support

  Good Candidate       1.00      0.95      0.97        74
 Not Appropriate       1.00      1.00      1.00        58
Use With Caution       0.96      1.00      0.98       108

        accuracy                           0.98       240
       macro avg       0.99      0.98      0.98       240
    weighted avg       0.98      0.98      0.98       240

```

Prediction counts:

| Predicted Label | Count |
| --- | ---: |
| Good Candidate | 70 |
| Not Appropriate | 58 |
| Use With Caution | 112 |

## Comparison With Baseline

A baseline evaluation report is available at `outputs/evaluation_report.md`. In the current synthetic test split, both approaches are strong, and the baseline remains an important benchmark for checking whether transformer fine-tuning is actually helping. Compare accuracy and error patterns rather than treating either model as a production safety system.

## Interpretation

The transformer has been fine-tuned and evaluated, but performance can differ by label. The department task is harder than privacy risk or AI suitability because departments can share similar wording. On this small synthetic dataset, high scores may reflect template patterns instead of robust real-world understanding.

## Limitations

- The dataset is synthetic.

- The examples are template-generated.

- The dataset is small for transformer fine-tuning.

- Missing model folders are skipped during evaluation.

- The baseline remains an important benchmark for the synthetic department classification task.

- The transformer pipeline demonstrates fine-tuning and evaluation, while also showing why baseline comparisons are important.

- This is not production-ready.

- Human review is required for sensitive or high-impact cases.

- Privacy policy should not rely only on model prediction.

## Responsible AI Notes

This model is decision support only. High-risk or sensitive requests should be escalated to a manager, privacy lead, or approved internal process. The keyword safety override remains important because privacy protection should not rely only on classifier output.
