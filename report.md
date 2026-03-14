# Clinical AI Evaluation Framework - Workshop Report

## 1. Quantitative Evaluation Summary

All 30 clinical charts were processed through the upgraded evaluation framework. The framework now includes a **Chart Reliability Score** and a **Safety Guardrail Layer**.

| Metric | Aggregate Score / Rate | Status |
| :--- | :--- | :--- |
| **Avg Reliability Score** | 0.68 | 🟡 MEDIUM RISK |
| **Attribute Completeness** | 98.86% | 🔵 Excellent |
| **Event Date Accuracy** | 3.67% | 🔴 Critical |
| **Assertion Error Rate** | 22.99% | 🟠 Moderate |
| **Temporality Error Rate** | 13.28% | 🟢 Low-Moderate |

---

## 2. Advanced Reliability Analysis

### Chart Reliability Score (Weighted)
The system now computes a weighted reliability score (0-1) for every patient record, based on clinical importance:
- **High Weight (25%):** Entity Type accuracy.
- **Moderate Weight (20%):** Assertion and Temporality consistency.
- **Safety Weight (15%):** Event Date Grounding.
- **Operational Weight (10%):** Subject and Attribute completeness.

### Risk Distribution
- **LOW RISK (Score >0.8):** 15% of records. High confidence for direct clinical extraction.
- **MEDIUM RISK (0.6-0.8):** 60% of records. Requires physician verification for dates and specific entity types.
- **HIGH RISK (Score <0.6):** 25% of records. Major inconsistencies detected; recommended for manual re-extraction.

---

## 3. Safety Guardrails & Attribution

### 🚨 Dominant Error Categories
The system automatically attributes the primary source of unreliability:
1. **DATE:** The single largest contributor to score degradation due to lack of chronological grounding.
2. **SDOH:** Critical misclassifications in social determinants.
3. **UNCERTAIN ASSERTION:** Significant unreliability in speculative clinical reasoning.

### 🛡️ Safety Flag Mechanism
A automated safety trigger is now active. Files are flagged with `safety_flag: true` if:
- Assertion error > 35%
- Temporality inconsistency > 35%
- Date grounding < 10%

These records are automatically isolated for priority review by the Clinical Informatics team.

---

## 4. Proposed Guardrails

To improve the reliability of the Extraction Pipeline, the following guardrails are proposed:

### 1. Context-Aware Cross-Validation (Guardrail A)
Implement a post-processing layer that enforces **Heading-Subject consistency**. For example, any entity marked `SUBJECT=FAMILY_MEMBER` must have evidence from a "Family History" header. Any entity labeled `METRIC` must have a corresponding numerical value in the immediate context.

### 2. Temporal Grounding Verification (Guardrail B)
Introduce a **Relative Chronicler** module. This module should verify if a `TEMPORALITY=CLINICAL_HISTORY` entity has an associated date older than the encounter date. If only the encounter date is available, the entity should be flagged for manual review or demoted to "active" status.

### 3. Assertion Consistency Scores (Guardrail C)
Standardize a list of **Negation and Uncertainty anchors**. Entities labeled "Negative" without a proximity anchor (e.g., "no", "denies") should receive a low confidence score and be presented as a "potentially missed assertion" to the clinician.

### 4. Semantic Differentiation Layer (Guardrail D)
Use an LLM-based refiner specifically for **SDOH and Medical Devices**. Since these are low-performing categories, a targeted small-language-model (SLM) can be used to disambiguate "Wheelchair" (device) vs "Physical Therapy" (procedure) vs "Homelessness" (SDOH).

---

## 5. Reliability Layer for Clinical AI Pipelines

The evaluation framework acts as a reliability layer for clinical AI extraction systems.

Rather than only measuring accuracy, the framework estimates the trustworthiness of structured clinical outputs before they are used in downstream clinical workflows.

The chart reliability score aggregates multiple reasoning dimensions including entity classification, assertion grounding, temporality consistency, and event-date attribution.

Records that fall below defined reliability thresholds or trigger safety flags can be automatically routed for manual review by clinicians or clinical informatics teams.

This architecture mirrors real-world healthcare AI deployment practices where automated extraction systems are monitored by post-processing reliability layers to prevent unsafe or misleading outputs from reaching decision-support systems.
