"""
test.py — Main entry point for clinical AI entity evaluation.

Usage:
    python test.py input.json output.json

Arguments:
    input.json   Path to a JSON file containing extracted clinical entities
    output.json  Path where the evaluation report JSON will be written
"""

import sys
import json
import os
from evaluator import evaluate


def main():
    if len(sys.argv) != 3:
        print("Usage: python test.py input.json output.json")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    # Validate input file exists
    if not os.path.isfile(input_path):
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    # Load input JSON
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            entities = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: Failed to parse JSON: {e}")
        sys.exit(1)

    if not isinstance(entities, list):
        print("Error: Input JSON must be a list of entity objects.")
        sys.exit(1)

    # Derive a clean file name for the report
    file_name = os.path.splitext(os.path.basename(input_path))[0]

    # Run evaluation
    print(f"Evaluating {len(entities)} entities from '{file_name}'...")
    result = evaluate(entities, file_name)

    # Ensure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Write output JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f"Evaluation complete. Report written to: {output_path}")

    # Print a quick summary to console
    print("\n--- Evaluation Summary ---")
    print(f"Event Date Accuracy   : {result['event_date_accuracy']:.4f}")
    print(f"Attribute Completeness: {result['attribute_completeness']:.4f}")
    print(f"Assertion Error Rates : {result['assertion_error_rate']}")
    print(f"Temporality Errors    : {result['temporality_error_rate']}")
    print(f"Subject Errors        : {result['subject_error_rate']}")
    print(f"Entity Type Errors (sample):")
    for k, v in list(result['entity_type_error_rate'].items())[:5]:
        print(f"  {k}: {v:.4f}")


if __name__ == '__main__':
    main()
