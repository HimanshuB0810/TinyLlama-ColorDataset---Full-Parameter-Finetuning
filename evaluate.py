"""Evaluate ChromaGen on a held-out JSONL file.

Each line must be an object with:
{"description": "A deep ocean blue", "color": "#123456"}

The reference file must contain examples not used for training.
"""

import argparse
import json
import statistics
from pathlib import Path

from chromagen import delta_e_76, extract_hex, generate_color, load_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned ChromaGen checkpoint.")
    parser.add_argument("--model-path", default="./checkpoints/chromagen-full-ft")
    parser.add_argument("--data", required=True, help="Path to held-out JSONL examples.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    tokenizer, model = load_model(args.model_path)
    rows = []
    with Path(args.data).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("description"), str) or not isinstance(row.get("color"), str):
                raise ValueError(
                    f"Line {line_number} must contain string fields 'description' and 'color'."
                )
            rows.append(row)

    if not rows:
        raise ValueError("The evaluation file contains no examples.")

    exact_matches = 0
    valid_predictions = 0
    distances = []

    for row in rows:
        output = generate_color(
            row["description"], tokenizer, model, max_new_tokens=args.max_new_tokens
        )
        predicted = extract_hex(output)
        reference = row["color"].strip().upper()
        if not reference.startswith("#"):
            reference = "#" + reference

        if predicted is not None:
            valid_predictions += 1
            exact_matches += int(predicted == reference)
            distances.append(delta_e_76(predicted, reference))

    total = len(rows)
    print(f"Examples: {total}")
    print(f"Valid HEX rate: {valid_predictions / total:.3f}")
    print(f"Exact HEX accuracy: {exact_matches / total:.3f}")
    if distances:
        print(f"Mean Delta-E 1976 (valid predictions): {statistics.mean(distances):.3f}")
    else:
        print("Mean Delta-E 1976: unavailable (no valid HEX predictions)")


if __name__ == "__main__":
    main()
