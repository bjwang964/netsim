from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from features import FEATURE_NAMES, extract_features, parse_packet_line

DATA_PATH = Path("packet_vector.log")
MODEL_JSON = Path("model_params.json")
RTL_PARAM_HEADER = Path("rtl/model_params.vh")
TEST_VECTOR_PATH = Path("rtl/test_vectors.txt")
NUM_CLASSES = 3
LABEL_MAP = {"M": 0, "N": 1, "T": 2}
REVERSE_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
EPOCHS = 80
CLAMP_VALUE = 2047
# Increase this value to dump more packets per class into rtl/test_vectors.txt
TEST_SAMPLES_PER_CLASS = 16
DATA_WIDTH = 16
WEIGHT_WIDTH = 16
ACC_WIDTH = 32
CLASS_WEIGHT_POWER = 2.2


@dataclass
class Sample:
    features: List[int]
    label: int


def clamp(value: int, limit: int = CLAMP_VALUE) -> int:
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


def format_signed_constant(value: int, width: int) -> str:
    magnitude = abs(value)
    literal = f"{width}'sd{magnitude}"
    return literal if value >= 0 else f"-{literal}"


def load_dataset() -> List[Sample]:
    samples: List[Sample] = []
    with DATA_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            record = parse_packet_line(line)
            ptype = str(record["ptype"])
            if ptype not in LABEL_MAP:
                continue
            label = LABEL_MAP[ptype]
            features = extract_features(record)
            samples.append(Sample(features=features, label=label))
    return samples


def compute_class_weights(samples: Sequence[Sample]) -> List[int]:
    counts = [0 for _ in range(NUM_CLASSES)]
    for sample in samples:
        counts[sample.label] += 1
    if not samples:
        return [1 for _ in range(NUM_CLASSES)]
    max_count = max(counts) if max(counts) > 0 else 1
    weights: List[int] = []
    for count in counts:
        if count <= 0:
            weights.append(1)
        else:
            ratio = max_count / count
            weight = math.ceil(ratio ** CLASS_WEIGHT_POWER)
            weights.append(max(1, weight))
    return weights


def quantize_model(
    weights: Sequence[Sequence[float]], bias: Sequence[float]
) -> Tuple[List[List[int]], List[int], int]:
    flat_values = [abs(value) for row in weights for value in row]
    flat_values.extend(abs(value) for value in bias)
    max_abs = max(flat_values) if flat_values else 0.0
    if max_abs == 0:
        return [[0 for _ in row] for row in weights], [0 for _ in bias], 1

    scale = max(1, int(math.floor(CLAMP_VALUE / max_abs)))

    def quantize_value(value: float) -> int:
        quantized = int(round(value * scale))
        return clamp(quantized)

    quantized_weights = [
        [quantize_value(value) for value in row]
        for row in weights
    ]
    quantized_bias = [quantize_value(value) for value in bias]
    return quantized_weights, quantized_bias, scale


LEARNING_RATE = 5e-7
L2_REG = 1e-6


def dot(weights: Sequence[float], features: Sequence[int], bias: float) -> float:
    total = float(bias)
    for w, x in zip(weights, features):
        total += w * x
    return total


def train_perceptron(
    samples: Sequence[Sample], num_features: int, class_weights: Sequence[int]
) -> Tuple[List[List[float]], List[float]]:
    weights = [[0.0 for _ in range(num_features)] for _ in range(NUM_CLASSES)]
    bias = [0.0 for _ in range(NUM_CLASSES)]

    indices = list(range(len(samples)))
    for epoch in range(EPOCHS):
        random.shuffle(indices)
        for idx in indices:
            sample = samples[idx]
            features = sample.features
            logits = [
                dot(weights[c], features, bias[c]) for c in range(NUM_CLASSES)
            ]
            max_logit = max(logits)
            exp_values = [math.exp(logit - max_logit) for logit in logits]
            sum_exp = sum(exp_values)
            if sum_exp == 0:
                continue
            probs = [value / sum_exp for value in exp_values]
            sample_weight = class_weights[sample.label]

            for class_idx in range(NUM_CLASSES):
                target = 1.0 if class_idx == sample.label else 0.0
                error = (probs[class_idx] - target) * sample_weight
                for feat_idx in range(num_features):
                    grad = error * features[feat_idx] + L2_REG * weights[class_idx][feat_idx]
                    weights[class_idx][feat_idx] -= LEARNING_RATE * grad
                bias[class_idx] -= LEARNING_RATE * error

        if (epoch + 1) % 5 == 0:
            acc = evaluate(samples, weights, bias)
            print(f"Epoch {epoch+1}: accuracy={acc:.4f}")
    return weights, bias


def evaluate(
    samples: Sequence[Sample], weights: Sequence[Sequence[float]], bias: Sequence[float]
) -> float:
    if not samples:
        return 0.0
    correct = 0
    for sample in samples:
        pred = infer(sample.features, weights, bias)
        correct += int(pred == sample.label)
    return correct / len(samples)


def infer(features: Sequence[int], weights: Sequence[Sequence[float]], bias: Sequence[float]) -> int:
    scores = [dot(weights[c], features, bias[c]) for c in range(NUM_CLASSES)]
    return max(range(NUM_CLASSES), key=lambda c: scores[c])


def save_model(
    weights: Sequence[Sequence[int]], bias: Sequence[int], scale: int
) -> None:
    MODEL_JSON.write_text(
        json.dumps(
            {
                "feature_names": FEATURE_NAMES,
                "weights": weights,
                "bias": list(bias),
                "label_map": LABEL_MAP,
                "data_width": DATA_WIDTH,
                "weight_width": WEIGHT_WIDTH,
                "acc_width": ACC_WIDTH,
                "scale": scale,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def write_model_header(weights: Sequence[Sequence[int]], bias: Sequence[int]) -> None:
    RTL_PARAM_HEADER.parent.mkdir(parents=True, exist_ok=True)
    with RTL_PARAM_HEADER.open("w", encoding="utf-8") as fh:
        fh.write("// Auto-generated by train.py\n")
        fh.write("`ifndef MODEL_PARAMS_VH\n`define MODEL_PARAMS_VH\n")
        fh.write(f"localparam integer NUM_FEATURES = {len(FEATURE_NAMES)};\n")
        fh.write(f"localparam integer NUM_CLASSES = {NUM_CLASSES};\n")
        fh.write(f"localparam integer DATA_WIDTH = {DATA_WIDTH};\n")
        fh.write(f"localparam integer WEIGHT_WIDTH = {WEIGHT_WIDTH};\n")
        fh.write(f"localparam integer ACC_WIDTH = {ACC_WIDTH};\n")
        for class_idx, row in enumerate(weights):
            for feat_idx, value in enumerate(row):
                fh.write(
                    f"localparam signed [WEIGHT_WIDTH-1:0] W_{class_idx}_{feat_idx} = {format_signed_constant(value, WEIGHT_WIDTH)};\n"
                )
        for class_idx, value in enumerate(bias):
            fh.write(
                f"localparam signed [WEIGHT_WIDTH-1:0] B_{class_idx} = {format_signed_constant(value, WEIGHT_WIDTH)};\n"
            )
        fh.write("`endif // MODEL_PARAMS_VH\n")


def select_test_vectors(samples: Sequence[Sample]) -> List[Sample]:
    per_class: Dict[int, List[Sample]] = {c: [] for c in range(NUM_CLASSES)}
    for sample in samples:
        bucket = per_class[sample.label]
        if len(bucket) < TEST_SAMPLES_PER_CLASS:
            bucket.append(sample)
        if all(len(v) >= TEST_SAMPLES_PER_CLASS for v in per_class.values()):
            break
    combined: List[Sample] = []
    for class_id in range(NUM_CLASSES):
        combined.extend(per_class[class_id])
    return combined


def write_test_vectors(samples: Sequence[Sample], weights: Sequence[Sequence[int]], bias: Sequence[int]) -> None:
    TEST_VECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TEST_VECTOR_PATH.open("w", encoding="utf-8") as fh:
        for sample in samples:
            feature_str = " ".join(str(value) for value in sample.features)
            fh.write(f"{feature_str} {sample.label}\n")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    random.seed(42)
    samples = load_dataset()
    if not samples:
        raise RuntimeError("No usable samples found in packet_vector.log")

    num_features = len(FEATURE_NAMES)
    class_weights = compute_class_weights(samples)
    print(f"Using class weights: {class_weights}")
    weights_raw, bias_raw = train_perceptron(samples, num_features, class_weights)
    raw_accuracy = evaluate(samples, weights_raw, bias_raw)
    quantized_weights, quantized_bias, scale = quantize_model(weights_raw, bias_raw)
    accuracy = evaluate(samples, quantized_weights, quantized_bias)
    print(f"Final training accuracy (raw weights): {raw_accuracy:.4f}")
    print(f"Final training accuracy (quantized): {accuracy:.4f} with scale={scale}")

    save_model(quantized_weights, quantized_bias, scale)
    write_model_header(quantized_weights, quantized_bias)
    test_vectors = select_test_vectors(samples)
    write_test_vectors(test_vectors, quantized_weights, quantized_bias)

    print(f"Model written to {MODEL_JSON}")
    print(f"RTL parameters written to {RTL_PARAM_HEADER}")
    print(f"Hardware test vectors written to {TEST_VECTOR_PATH}")


if __name__ == "__main__":
    main()
