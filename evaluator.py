"""
evaluator.py — Core evaluation logic for clinical AI pipeline output.

Computes 6 metrics using heuristic/self-consistency checks:
  1. entity_type_error_rate
  2. assertion_error_rate
  3. temporality_error_rate
  4. subject_error_rate
  5. event_date_accuracy
  6. attribute_completeness
"""

import re
from collections import defaultdict


# ---------------------------------------------------------------------------
# Keyword dictionaries for heuristic checks
# ---------------------------------------------------------------------------

# Words that suggest NEGATION → expected with assertion=NEGATIVE
NEGATION_WORDS = [
    r'\bno\b', r'\bnot\b', r'\bdenied?\b', r'\bwithout\b',
    r'\babsence of\b', r'\brules? out\b', r'\bnegative\b',
    r'\bnever\b', r'\breject\b', r'\bfree of\b', r'\bnon\b',
]

# Words that suggest UNCERTAINTY → expected with assertion=UNCERTAIN
UNCERTAINTY_WORDS = [
    r'\bpossible\b', r'\bprobable\b', r'\bsuspect\b', r'\bsuspected\b',
    r'\bmay\b', r'\bmight\b', r'\bcould\b',
    r'\brule out\b', r'\bunknown\b', r'\buncertain\b', r'\blikely\b',
    r'\bprobably\b', r'\bapparently\b', r'\bquestion(able)?\b',
]

# Heading keywords for CLINICAL_HISTORY
HISTORY_HEADING_WORDS = [
    'past medical', r'\bpmh\b', 'history of', 'prior', r'\bph\b',
    'previous', 'background', 'medical history', 'hx',
]

# Heading keywords for UPCOMING / PLANNED events
UPCOMING_HEADING_WORDS = [
    'plan', 'follow', 'scheduled', 'upcoming', 'future', 'recommendation',
    'disposition', 'discharge', 'instructions',
]

# Text keywords associated with UPCOMING
UPCOMING_TEXT_WORDS = [
    r'\bwill\b', r'\bschedule\b', r'\bplanned?\b', r'\bfollow.?up\b',
    r'\brecommended?\b', r'\bprescribed?\b', r'\brefer\b',
]

# Text keywords associated with CLINICAL_HISTORY
HISTORY_TEXT_WORDS = [
    r'\bhistory\b', r'\bpast\b', r'\bprevious\b', r'\bprior\b',
    r'\bformer\b', r'\boldly\b', r'\bchronic\b', r'\blong.?standing\b',
    r'\bin the past\b', r'\byears? ago\b', r'\bmonths? ago\b',
]

# Family history heading markers
FAMILY_HEADING_WORDS = [
    'family history', r'\bfh\b', 'familial',
]

# Entity type keyword patterns — broad category hints
ENTITY_TYPE_HINTS = {
    'VITAL_NAME': [
        'heart rate', r'\bhr\b', 'blood pressure', r'\bbp\b',
        'temperature', r'\btemp\b', r'\bspo2\b', 'oxygen saturation',
        'respiratory rate', r'\brr\b', r'\bweight\b', r'\bheight\b',
        r'\bbmi\b', 'pulse', 'pulse ox',
    ],
    'TEST': [
        r'\blab\b', 'test', 'assay', 'culture', 'biopsy', 'scan',
        'imaging', r'\bct\b', r'\bmri\b', r'\becg\b', r'\bekg\b',
        'x-ray', 'xray', 'ultrasound', r'\bus\b', 'level', 'titer',
        'panel', 'count', r'\bwbc\b', r'\brbc\b', r'\bhgb\b',
        'hemoglobin', 'creatinine', 'glucose', 'sodium', 'potassium',
        'lipase', 'amylase', 'troponin', 'bnp', 'procalcitonin',
    ],
    'MEDICINE': [
        r'\bmg\b', r'\bml\b', r'\bdose\b', 'tablet', r'\btab\b',
        'capsule', 'injection', 'infusion', r'\big\b', r'\biv\b',
        r'\bpo\b', 'oral', 'topical', 'inhaled', 'inhaler',
    ],
    'PROCEDURE': [
        'surgery', 'procedure', 'operation', 'repair', 'resection',
        'removal', 'placement', 'insertion', 'catheter', 'dialysis',
        'transfusion', 'consult', 'evaluation', 'assessment',
    ],
    'IMMUNIZATION': [
        'vaccine', 'vaccination', 'immunization', 'shot', 'booster',
        'flu', 'influenza', 'covid', 'pneumonia', 'hepatitis',
        'shingles', 'tetanus', r'\bdtap\b', r'\bmmr\b',
    ],
    'MEDICAL_DEVICE': [
        'device', 'implant', 'catheter', 'stent', 'pacemaker',
        'defibrillator', 'icd', 'monitor', 'pump', 'tube', 'drain',
        'port', 'line', 'cannula', 'ventilator', 'cpap', 'bipap',
    ],
    'MENTAL_STATUS': [
        'anxiety', 'depression', 'mood', 'cognitive', 'delirium',
        'confusion', 'orientation', 'alert', 'agitation', 'psychiatric',
        'mental', r'\bptsd\b', 'hallucination', 'psychosis',
    ],
    'SDOH': [
        'homeless', 'housing', 'insurance', 'employment', 'income',
        'food insecurity', 'transportation', 'social support',
        'domestic violence', 'abuse', 'education', 'poverty',
    ],
    'SOCIAL_HISTORY': [
        'smoking', 'tobacco', 'alcohol', 'drug use', 'cocaine',
        'marijuana', 'illicit', 'substance', 'former smoker',
        'pack year', 'occasional drinker', 'quit', 'retired',
        'occupation', 'marital', 'married', 'divorced',
    ],
}

# Entities that should have medication metadata (relations)
MEDICINE_RELATION_TYPES = {'STRENGTH', 'DOSE', 'ROUTE', 'FREQUENCY', 'FORM', 'DURATION', 'UNIT'}

# Date patterns
DATE_PATTERN = re.compile(
    r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2}'
    r'|january|february|march|april|may|june|july|august|september|'
    r'october|november|december)\b',
    re.IGNORECASE
)

ENCOUNTER_DATE_PLACEHOLDER = re.compile(r'\[encounter_date\]', re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _compile_patterns(word_list):
    return [re.compile(p, re.IGNORECASE) for p in word_list]


def _any_match(patterns, text):
    return any(p.search(text) for p in patterns)


# Pre-compile all pattern lists
_NEG_PATS = _compile_patterns(NEGATION_WORDS)
_UNC_PATS = _compile_patterns(UNCERTAINTY_WORDS)
_HIST_HEAD_PATS = _compile_patterns(HISTORY_HEADING_WORDS)
_UPCO_HEAD_PATS = _compile_patterns(UPCOMING_HEADING_WORDS)
_UPCO_TEXT_PATS = _compile_patterns(UPCOMING_TEXT_WORDS)
_HIST_TEXT_PATS = _compile_patterns(HISTORY_TEXT_WORDS)
_FAM_HEAD_PATS = _compile_patterns(FAMILY_HEADING_WORDS)

_ENTITY_HINT_PATS = {
    etype: _compile_patterns(pats)
    for etype, pats in ENTITY_TYPE_HINTS.items()
}


def _rate(numerator, denominator):
    """Safe division returning 0.0 when denominator is 0."""
    return round(numerator / denominator, 4) if denominator > 0 else 0.0


# ---------------------------------------------------------------------------
# Metric 1: Entity Type Error Rate
# ---------------------------------------------------------------------------

def compute_entity_type_error_rate(entities):
    """
    For each entity type, estimate error rate by checking whether the
    entity text or context has keyword hints inconsistent with the declared type.

    Strategy:
    - VITAL_NAME: entity should match vital-sign keywords
    - TEST: entity should match lab/diagnostic keywords
    - IMMUNIZATION: entity should match vaccine keywords
    - MEDICAL_DEVICE: entity should match device keywords
    - MENTAL_STATUS: entity should match mental-health keywords
    - SDOH: entity should match social determinant keywords
    - SOCIAL_HISTORY: entity should match lifestyle/habit keywords
    - MEDICINE/PROBLEM/PROCEDURE: harder to validate purely by name; use
      cross-exclusion (e.g., entity that looks like a vital_name shouldn't
      be MEDICINE).
    """
    counts = defaultdict(int)
    errors = defaultdict(int)

    all_types = [
        'MEDICINE', 'PROBLEM', 'PROCEDURE', 'TEST',
        'VITAL_NAME', 'IMMUNIZATION', 'MEDICAL_DEVICE',
        'MENTAL_STATUS', 'SDOH', 'SOCIAL_HISTORY'
    ]

    for ent in entities:
        etype = ent.get('entity_type', '').upper()
        if etype not in all_types:
            continue
        counts[etype] += 1
        text = (ent.get('entity', '') + ' ' + ent.get('text', '')).lower()

        error_flag = False

        # ---- Check highly-typed categories have matching keywords ----
        typed_categories = [
            'VITAL_NAME', 'TEST', 'IMMUNIZATION',
            'MEDICAL_DEVICE', 'MENTAL_STATUS', 'SDOH', 'SOCIAL_HISTORY'
        ]
        if etype in typed_categories:
            pats = _ENTITY_HINT_PATS.get(etype, [])
            if pats and not _any_match(pats, text):
                # Entity doesn't hint at its declared type — possible misclassification
                error_flag = True

        # ---- Cross-exclusion: entity that looks like vital should NOT be MEDICINE ----
        if etype == 'MEDICINE' and _any_match(_ENTITY_HINT_PATS['VITAL_NAME'], text):
            error_flag = True

        # ---- PROCEDURE: shouldn't look like a medication ----
        if etype == 'PROCEDURE' and _any_match(_ENTITY_HINT_PATS['MEDICINE'], text):
            error_flag = True

        if error_flag:
            errors[etype] += 1

    result = {}
    for etype in all_types:
        result[etype] = _rate(errors[etype], counts[etype])

    return result


# ---------------------------------------------------------------------------
# Metric 2: Assertion Error Rate
# ---------------------------------------------------------------------------

def compute_assertion_error_rate(entities):
    """
    Check whether assertion value is consistent with context (entity text + text field).
    - NEGATIVE should have negation words
    - UNCERTAIN should have uncertainty words
    - POSITIVE with strong negation in context may be wrong
    """
    counts = defaultdict(int)
    errors = defaultdict(int)
    all_assertions = ['POSITIVE', 'NEGATIVE', 'UNCERTAIN']

    for ent in entities:
        assertion = ent.get('assertion', '').upper()
        if assertion not in all_assertions:
            continue
        counts[assertion] += 1
        context = (ent.get('entity', '') + ' ' + ent.get('text', '')).lower()

        if assertion == 'NEGATIVE':
            if not _any_match(_NEG_PATS, context):
                errors[assertion] += 1

        elif assertion == 'UNCERTAIN':
            if not _any_match(_UNC_PATS, context):
                errors[assertion] += 1

        elif assertion == 'POSITIVE':
            # POSITIVE entity with strong negation in context (without uncertainty)
            has_negation = _any_match(_NEG_PATS, context)
            has_uncertainty = _any_match(_UNC_PATS, context)
            if has_negation and not has_uncertainty:
                errors[assertion] += 1

    result = {}
    for a in all_assertions:
        result[a] = _rate(errors[a], counts[a])

    return result


# ---------------------------------------------------------------------------
# Metric 3: Temporality Error Rate
# ---------------------------------------------------------------------------

def compute_temporality_error_rate(entities):
    """
    Check whether temporality label matches heading and context clues.
    - CLINICAL_HISTORY: heading/text should mention history keywords
    - UPCOMING: heading/text should mention future/plan keywords
    - CURRENT: any entity in a history section that is not labeled CLINICAL_HISTORY
    - UNCERTAIN: entities that clearly mention historical or future keywords
    """
    counts = defaultdict(int)
    errors = defaultdict(int)
    all_temps = ['CURRENT', 'CLINICAL_HISTORY', 'UPCOMING', 'UNCERTAIN']

    for ent in entities:
        temp = ent.get('temporality', '').upper()
        if temp not in all_temps:
            continue
        counts[temp] += 1
        heading = (ent.get('heading', '')).lower()
        text = (ent.get('text', '')).lower()

        in_history_heading = _any_match(_HIST_HEAD_PATS, heading)
        in_upcoming_heading = _any_match(_UPCO_HEAD_PATS, heading)
        has_history_text = _any_match(_HIST_TEXT_PATS, text)
        has_upcoming_text = _any_match(_UPCO_TEXT_PATS, text)

        error_flag = False

        if temp == 'CLINICAL_HISTORY':
            # Should be in a history context
            if not (in_history_heading or has_history_text):
                error_flag = True

        elif temp == 'UPCOMING':
            # Should be in future/plan context
            if not (in_upcoming_heading or has_upcoming_text):
                error_flag = True

        elif temp == 'CURRENT':
            # If entity is in a clear history heading but labeled CURRENT — error
            if in_history_heading and not in_upcoming_heading:
                error_flag = True

        elif temp == 'UNCERTAIN':
            # If context clearly indicates history or upcoming — could be a labeling issue
            if (in_history_heading and has_history_text) or \
               (in_upcoming_heading and has_upcoming_text):
                error_flag = True

        if error_flag:
            errors[temp] += 1

    result = {}
    for t in all_temps:
        result[t] = _rate(errors[t], counts[t])

    return result


# ---------------------------------------------------------------------------
# Metric 4: Subject Error Rate
# ---------------------------------------------------------------------------

def compute_subject_error_rate(entities):
    """
    Check subject label (PATIENT vs FAMILY_MEMBER) vs heading context.
    - FAMILY_MEMBER should appear in family history sections
    - PATIENT appearing in family history sections may be errors (borderline)
    """
    counts = defaultdict(int)
    errors = defaultdict(int)
    all_subjects = ['PATIENT', 'FAMILY_MEMBER']

    for ent in entities:
        subject = ent.get('subject', '').upper()
        if subject not in all_subjects:
            continue
        counts[subject] += 1
        heading = (ent.get('heading', '')).lower()
        text = (ent.get('entity', '') + ' ' + ent.get('text', '')).lower()

        in_family_heading = _any_match(_FAM_HEAD_PATS, heading)
        family_words = [r'\bfather\b', r'\bmother\b', r'\bsister\b', r'\bbrother\b',
                        r'\bgrandfather\b', r'\bgrandmother\b', r'\buncle\b',
                        r'\baunt\b', r'\bfamily\b', r'\brelative\b',
                        r'\bparent\b', r'\bsibling\b']
        has_family_text = _any_match(_compile_patterns(family_words), text)

        error_flag = False

        if subject == 'FAMILY_MEMBER':
            # Should be in family history context
            if not (in_family_heading or has_family_text):
                error_flag = True

        elif subject == 'PATIENT':
            # If entity is in a family history section AND has family-member words
            if in_family_heading and has_family_text:
                error_flag = True

        if error_flag:
            errors[subject] += 1

    result = {}
    for s in all_subjects:
        result[s] = _rate(errors[s], counts[s])

    return result


# ---------------------------------------------------------------------------
# Metric 5: Event Date Accuracy
# ---------------------------------------------------------------------------

def compute_event_date_accuracy(entities):
    """
    Assess how well event dates are captured/consistent.

    Scoring:
    - Entities whose text contains a real date pattern (not just a placeholder) 
      score higher.
    - Entities that only have [ENCOUNTER_DATE] placeholder but represent 
      CLINICAL_HISTORY encounters (shouldn't reuse encounter date) score lower.
    - Returns a 0-1 score: 1 = high date accuracy, 0 = poor.

    In absence of ground truth, this is a proxy for "date information quality".
    """
    if not entities:
        return 0.0

    total = len(entities)
    good_date_count = 0
    bad_date_count = 0

    for ent in entities:
        text = ent.get('text', '').lower()
        temporality = ent.get('temporality', '').upper()

        has_real_date = bool(DATE_PATTERN.search(text))
        has_placeholder = bool(ENCOUNTER_DATE_PLACEHOLDER.search(text))

        if has_real_date:
            good_date_count += 1
        elif has_placeholder and temporality == 'CLINICAL_HISTORY':
            # Using encounter date for history event — suspicious
            bad_date_count += 1

    # Accuracy: ratio of entities with meaningful date info minus bad ones
    accuracy = (good_date_count - bad_date_count * 0.5) / total
    return round(max(0.0, min(1.0, accuracy)), 4)


# ---------------------------------------------------------------------------
# Metric 6: Attribute Completeness
# ---------------------------------------------------------------------------

def compute_attribute_completeness(entities):
    """
    Check how complete the metadata attributes are.

    For MEDICINE entities: expect at least one of DOSE, ROUTE, FREQUENCY, STRENGTH.
    For other entities: expect heading and text to be non-empty.

    Completeness = (complete entities) / (total entities)
    """
    if not entities:
        return 0.0

    total = len(entities)
    complete = 0

    for ent in entities:
        etype = ent.get('entity_type', '').upper()
        entity_text = ent.get('entity', '').strip()
        heading = ent.get('heading', '').strip()
        context_text = ent.get('text', '').strip()

        # Basic completeness: all required fields must be non-empty
        basic_complete = bool(entity_text and heading and context_text)

        if etype == 'MEDICINE':
            # For medicine: need at least one pharmacological attribute
            relations = ent.get('metadata_from_qa', {}).get('relations', [])
            relation_types = {r.get('entity_type', '').upper() for r in relations}
            has_med_attrs = bool(relation_types & MEDICINE_RELATION_TYPES)
            if basic_complete and has_med_attrs:
                complete += 1
        else:
            if basic_complete:
                complete += 1

    return round(complete / total, 4)


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate(entities, file_name):
    """
    Run all evaluations on the list of entities.
    Returns the upgraded output JSON dict with reliability and safety layers.
    """
    # 1. Compute base metrics
    type_errors = compute_entity_type_error_rate(entities)
    assertion_errors = compute_assertion_error_rate(entities)
    temp_errors = compute_temporality_error_rate(entities)
    subject_errors = compute_subject_error_rate(entities)
    date_accuracy = compute_event_date_accuracy(entities)
    attr_completeness = compute_attribute_completeness(entities)

    # 2. Compute aggregate averages for reliability score
    def _avg(d):
        return sum(d.values()) / len(d) if d else 0.0

    avg_type_error = _avg(type_errors)
    avg_assertion_error = _avg(assertion_errors)
    avg_temp_error = _avg(temp_errors)
    avg_subject_error = _avg(subject_errors)

    # 3. Compute Chart Reliability Score (Weighted)
    # entity_type: 0.25, assertion: 0.20, temporality: 0.20,
    # subject: 0.10, date_accuracy: 0.15, attribute_completeness: 0.10
    score = (
        (1.0 - avg_type_error) * 0.25 +
        (1.0 - avg_assertion_error) * 0.20 +
        (1.0 - avg_temp_error) * 0.20 +
        (1.0 - avg_subject_error) * 0.10 +
        (date_accuracy) * 0.15 +
        (attr_completeness) * 0.10
    )
    reliability_score = round(max(0.0, min(1.0, score)), 4)

    # 4. Determine Risk Level
    if reliability_score >= 0.8:
        risk_level = "LOW"
    elif reliability_score >= 0.6:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    # 5. Error Attribution Layer (Identify dominant error category)
    error_contributions = {
        "ENTITY_TYPE": avg_type_error,
        "ASSERTION": avg_assertion_error,
        "TEMPORALITY": avg_temp_error,
        "SUBJECT": avg_subject_error,
        "DATE": (1.0 - date_accuracy),
        "ATTRIBUTE": (1.0 - attr_completeness)
    }
    dominant_category = max(error_contributions, key=error_contributions.get)

    # 6. Unsafe Clinical Output Flag
    safety_flag = False
    safety_reasons = []

    if avg_assertion_error > 0.35:
        safety_flag = True
        safety_reasons.append("HIGH_ASSERTION_ERROR")
    if avg_temp_error > 0.35:
        safety_flag = True
        safety_reasons.append("TEMPORALITY_INCONSISTENCY")
    if date_accuracy < 0.1:
        safety_flag = True
        safety_reasons.append("DATE_GROUNDING_FAILURE")

    safety_reason = " | ".join(safety_reasons) if safety_reasons else ""

    # 7. Construct Result
    result = {
        "file_name": file_name,
        "entity_type_error_rate": type_errors,
        "assertion_error_rate": assertion_errors,
        "temporality_error_rate": temp_errors,
        "subject_error_rate": subject_errors,
        "event_date_accuracy": date_accuracy,
        "attribute_completeness": attr_completeness,
        "chart_reliability_score": reliability_score,
        "risk_level": risk_level,
        "dominant_error_category": dominant_category,
        "safety_flag": safety_flag,
        "safety_reason": safety_reason
    }
    return result
