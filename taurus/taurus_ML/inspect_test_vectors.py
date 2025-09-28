from __future__ import annotations

import json
from pathlib import Path

MODEL_JSON = Path("model_params.json")
TEST_VECTORS = Path("rtl/test_vectors.txt")


def main() -> None:
    model = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    weights = model["weights"]
    bias = model["bias"]

    with TEST_VECTORS.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            parts = [int(value) for value in line.strip().split()]
            if not parts:
                continue
            features = parts[:-1]
            label = parts[-1]
            scores = [
                sum(weights[class_idx][f] * features[f] for f in range(len(features)))
                + bias[class_idx]
                for class_idx in range(len(weights))
            ]
            pred = max(range(len(scores)), key=lambda i: scores[i])
            print(
                f"line {idx:02d}: scores={scores} pred={pred} label={label} match={pred == label}"
            )


if __name__ == "__main__":
    main()
