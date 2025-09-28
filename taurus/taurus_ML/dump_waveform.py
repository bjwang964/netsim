from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class SignalDef:
    name: str
    width: int


@dataclass
class Capture:
    index: int
    time: int
    label: int
    class_id: int
    scores: List[int]
    features: List[int]


LABEL_NAMES = {0: "M", 1: "N", 2: "T"}


def parse_vcd(path: Path) -> List[Capture]:
    scope_stack: List[str] = []
    id_to_signal: Dict[str, SignalDef] = {}

    target_paths = {
        "done": "tb_mapreduce_classifier.done",
        "class_id": "tb_mapreduce_classifier.class_id",
        "score0": "tb_mapreduce_classifier.score0",
        "score1": "tb_mapreduce_classifier.score1",
        "score2": "tb_mapreduce_classifier.score2",
        "features": "tb_mapreduce_classifier.features_flat",
        "label": "tb_mapreduce_classifier.label",
    }
    signal_ids: Dict[str, str] = {}

    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()

    # First pass: build signal definitions and locate target IDs
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if line.startswith("$scope"):
            parts = line.split()
            scope_stack.append(parts[2])
        elif line.startswith("$upscope"):
            if scope_stack:
                scope_stack.pop()
        elif line.startswith("$var"):
            parts = line.split()
            width = int(parts[2])
            symbol = parts[3]
            name = parts[4]
            hier = ".".join(scope_stack + [name])
            id_to_signal[symbol] = SignalDef(name=hier, width=width)
            for key, target in target_paths.items():
                if hier == target:
                    signal_ids[key] = symbol
                    break
        elif line.startswith("$enddefinitions"):
            idx += 1
            break
        idx += 1

    required_missing = [key for key in target_paths if key not in signal_ids]
    if required_missing:
        missing = ", ".join(required_missing)
        raise RuntimeError(f"Missing signals in VCD: {missing}")

    # Helper functions
    def update_value(raw_value: str, width: int) -> Optional[str]:
        if raw_value[0] in {"b", "B"}:
            value = raw_value[1:].strip()
            return value.rjust(width, "0") if "x" not in value and "z" not in value else None
        if raw_value[0] in {"0", "1"}:
            return raw_value[0].rjust(width, raw_value[0])
        if raw_value[0] in {"x", "X", "z", "Z"}:
            return None
        return None

    def bits_to_signed(value: str) -> int:
        width = len(value)
        result = int(value, 2)
        if value[0] == "1":
            result -= 1 << width
        return result

    current_time = 0
    current_values: Dict[str, str] = {}
    captures: List[Capture] = []
    prev_done = "0" * 1
    vector_index = 0

    # Continue parsing value changes
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line.startswith("#"):
            current_time = int(line[1:])
        else:
            if line[0] in {"b", "B"}:
                value_part, symbol = line.split()
            else:
                value_part = line[0]
                symbol = line[1:]
            if symbol in id_to_signal:
                sig_def = id_to_signal[symbol]
                value = update_value(value_part, sig_def.width)
                if value is not None:
                    current_values[symbol] = value

                    if symbol == signal_ids["done"]:
                        prev = prev_done
                        prev_done = value
                        if prev != "1" and value == "1":
                            capture = create_capture(
                                vector_index,
                                current_time,
                                current_values,
                                signal_ids,
                                id_to_signal,
                                bits_to_signed,
                            )
                            captures.append(capture)
                            vector_index += 1
        idx += 1

    return captures


def create_capture(
    vector_index: int,
    time_ps: int,
    current_values: Dict[str, str],
    signal_ids: Dict[str, str],
    id_to_signal: Dict[str, SignalDef],
    bits_to_signed,
) -> Capture:
    required = ["class_id", "score0", "score1", "score2", "features", "label"]
    missing = [key for key in required if signal_ids[key] not in current_values]
    if missing:
        missing_str = ", ".join(missing)
        raise RuntimeError(f"Missing values for capture: {missing_str}")

    class_bits = current_values[signal_ids["class_id"]]
    class_id = int(class_bits, 2)

    score_bits = [current_values[signal_ids[f"score{i}"]] for i in range(3)]
    scores = [bits_to_signed(bits) for bits in score_bits]

    label_bits = current_values[signal_ids["label"]]
    label = bits_to_signed(label_bits)

    feature_bits = current_values[signal_ids["features"]]
    features = extract_features_from_bits(feature_bits, id_to_signal[signal_ids["features"]].width, bits_to_signed)

    return Capture(
        index=vector_index + 1,
        time=time_ps,
        label=label,
        class_id=class_id,
        scores=scores,
        features=features,
    )


def extract_features_from_bits(bits: str, width: int, bits_to_signed) -> List[int]:
    if len(bits) < width:
        bits = bits.rjust(width, "0")
    elif len(bits) > width:
        bits = bits[-width:]

    data_width = 16
    total = width // data_width
    value_int = int(bits, 2)
    mask = (1 << data_width) - 1
    features: List[int] = []
    for idx in range(total):
        raw = (value_int >> (idx * data_width)) & mask
        chunk = format(raw, f"0{data_width}b")
        features.append(bits_to_signed(chunk))
    return features


def main() -> None:
    vcd_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("mapreduce_tb.vcd")
    if not vcd_path.exists():
        raise FileNotFoundError(f"VCD file not found: {vcd_path}")

    captures = parse_vcd(vcd_path)

    print(f"Parsed {len(captures)} inference cycles from {vcd_path}.")
    header = (
        f"{'idx':>3} {'time(ps)':>10} {'label':>5} {'pred':>5} "
        f"{'score0':>12} {'score1':>12} {'score2':>12} "
        f"features (9 x int16)"
    )
    print(header)
    print("-" * len(header))
    for capture in captures:
        label_str = LABEL_NAMES.get(capture.label, str(capture.label))
        pred_str = LABEL_NAMES.get(capture.class_id, str(capture.class_id))
        feature_str = ", ".join(str(val) for val in capture.features)
        print(
            f"{capture.index:3d} {capture.time:10d} {label_str:>5} {pred_str:>5} "
            f"{capture.scores[0]:12d} {capture.scores[1]:12d} {capture.scores[2]:12d} "
            f"[{feature_str}]"
        )


if __name__ == "__main__":
    main()
