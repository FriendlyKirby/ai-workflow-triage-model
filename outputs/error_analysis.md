# Error Analysis

## Scope

This report focuses on department classification errors because department routing is currently harder than privacy risk or AI suitability on the synthetic dataset.

## Accuracy Summary

- Baseline department classifier: 0.979

- Transformer department classifier: 0.979

## Most Confused Department Pairs

### Baseline

| Actual Department | Predicted Department | Count |
| --- | --- | ---: |
| Administration | Program Reporting | 2 |
| Program Reporting | Volunteer Coordination | 1 |
| Donor Relations | Administration | 1 |
| Frontline Services | Program Reporting | 1 |

### Transformer

| Actual Department | Predicted Department | Count |
| --- | --- | ---: |
| Administration | Program Reporting | 2 |
| Program Reporting | Volunteer Coordination | 1 |
| Donor Relations | Marketing | 1 |
| Frontline Services | Program Reporting | 1 |

## Example Misclassifications

### Baseline

- Request: Can AI summarize anonymous volunteer survey comments?
  Actual: Program Reporting
  Predicted: Volunteer Coordination

- Request: Can AI compare two internal process documents before manager review? The request includes internal context without direct identifiers.
  Actual: Administration
  Predicted: Program Reporting

- Request: Can AI make a short public update about a campaign goal?
  Actual: Donor Relations
  Predicted: Administration

- Request: Can AI group anonymous service feedback themes with no identifiers? The summary should not be treated as a final decision.
  Actual: Frontline Services
  Predicted: Program Reporting

- Request: Can AI compare two internal process documents before manager review?
  Actual: Administration
  Predicted: Program Reporting

### Transformer

- Request: Can AI summarize anonymous volunteer survey comments?
  Actual: Program Reporting
  Predicted: Volunteer Coordination

- Request: Can AI compare two internal process documents before manager review? The request includes internal context without direct identifiers.
  Actual: Administration
  Predicted: Program Reporting

- Request: Can AI make a short public update about a campaign goal?
  Actual: Donor Relations
  Predicted: Marketing

- Request: Can AI group anonymous service feedback themes with no identifiers? The summary should not be treated as a final decision.
  Actual: Frontline Services
  Predicted: Program Reporting

- Request: Can AI compare two internal process documents before manager review?
  Actual: Administration
  Predicted: Program Reporting

## Interpretation

Department classification is harder because several departments use overlapping language. For example, anonymous survey comments can appear in Volunteer Coordination or Program Reporting, and public campaign language can appear in Donor Relations or Marketing.

## Recommended Future Improvements

- Add more natural paraphrases for departments with overlapping language.

- Review confusion pairs after each dataset change.

- Keep the TF-IDF baseline as a benchmark for transformer changes.

- Consider more realistic evaluation examples before adding any production-style claims.

- Keep the safety override separate from model scoring so obvious high-risk prompts remain protected.
