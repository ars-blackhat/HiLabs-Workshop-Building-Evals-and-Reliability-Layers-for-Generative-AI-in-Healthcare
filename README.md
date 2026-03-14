# Clinical AI Evaluation Framework

This repository contains an evaluation and reliability framework designed for a clinical AI pipeline. The framework analyzes clinical entities extracted from medical charts (via OCR and NLP) to identify system performance, failure points, and unreliable reasoning dimensions.

## Project Overview

The framework performs a **heuristic self-consistency evaluation** without relying on ground truth labels. It computes 6 core metrics by cross-checking extracted entities against their source clinical context (text and headings).

### Core Metrics
1.  **Entity Type Error Rate**: Validates if the entity text aligns with its declared clinical category (e.g., MEDICINE, PROBLEM, VITAL_NAME).
2.  **Assertion Error Rate**: Checks for inconsistencies in negation and uncertainty grounding.
3.  **Temporality Error Rate**: Validates chronological classification (CURRENT, HISTORY, UPCOMING).
4.  **Subject Error Rate**: Verifies patient vs. family member attribution.
5.  **Event Date Accuracy**: Assesses the quality of chronological grounding and date extraction.
6.  **Attribute Completeness**: Measures the presence of required metadata (e.g., dosage for medications).

### Reliability & Safety Layer
The framework includes an advanced reliability layer:
- **Chart Reliability Score**: A weighted aggregate of all metrics (0.0 to 1.0).
- **Risk Classification**: Classification of charts into **LOW**, **MEDIUM**, or **HIGH** risk.
- **Error Attribution**: Identification of the `dominant_error_category`.
- **Clinical Safety Flag**: Automatic flagging of high-risk charts based on critical error thresholds.

## Repository Structure

- `evaluator.py`: Core logic for clinical entity evaluation and reliability scoring.
- `test.py`: Main execution entry point for the evaluation framework.
- `report.md`: Detailed analysis report of the system's performance and proposed guardrails.
- `test_data/`: Directory containing sample clinical entity JSON files.
- `output/`: Directory where evaluation reports are generated.

## Getting Started

### Prerequisites
- Python 3.7+

### Running the Evaluation
To evaluate a single clinical chart, run the following command:

```bash
python test.py test_data/input_chart.json output/output_report.json
```

### Output Structure
The generated JSON report follows this schema:

```json
{
  "file_name": "...",
  "entity_type_error_rate": { ... },
  "assertion_error_rate": { ... },
  "temporality_error_rate": { ... },
  "subject_error_rate": { ... },
  "event_date_accuracy": 0.0,
  "attribute_completeness": 0.0,
  "chart_reliability_score": 0.0,
  "risk_level": "LOW | MEDIUM | HIGH",
  "dominant_error_category": "...",
  "safety_flag": true,
  "safety_reason": "..."
}
```
