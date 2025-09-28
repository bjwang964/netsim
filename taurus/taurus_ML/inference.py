from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

from features import FEATURE_NAMES, extract_features, parse_packet_line

MODEL_JSON = Path("model_params.json")
DATA_PATH = Path("packet_vector.log")


def load_model() -> Dict[str, object]:
    if not MODEL_JSON.exists():
        raise FileNotFoundError("Model file not found. Run train.py first.")
    with MODEL_JSON.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def dot(weights: Sequence[int], features: Sequence[int], bias: int) -> int:
    total = bias
    for w, x in zip(weights, features):
        total += w * x
    return total


def infer(features: Sequence[int], model: Dict[str, object]) -> int:
    weights: List[List[int]] = model["weights"]  # type: ignore[assignment]
    bias: List[int] = model["bias"]  # type: ignore[assignment]
    scores = [dot(weights[c], features, bias[c]) for c in range(len(weights))]
    return max(range(len(scores)), key=lambda idx: scores[idx])


def main() -> None:
    model = load_model()
    label_map: Dict[str, int] = model["label_map"]  # type: ignore[assignment]
    reverse_map = {v: k for k, v in label_map.items()}

    total = 0
    correct = 0
    with DATA_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            record = parse_packet_line(line)
            ptype = record["ptype"]
            if ptype not in label_map:
                continue
            features = extract_features(record)
            pred_label = infer(features, model)
            total += 1
            if reverse_map[pred_label] == ptype:
                correct += 1
    accuracy = correct / total if total else 0.0
    print(f"Evaluated {total} packets. Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
