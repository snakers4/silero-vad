#!/usr/bin/env python3
"""Split a Silero VAD sequence ONNX model into its encoder and recurrent parts."""

import argparse
from pathlib import Path
from typing import Tuple

import onnx
import onnx.utils


REPOSITORY = Path(__file__).resolve().parents[2]


def split_model(source: Path) -> Tuple[Path, Path]:
    recurrent_nodes = [
        node for node in onnx.load(str(source)).graph.node if node.op_type == "LSTM"
    ]
    if len(recurrent_nodes) != 1:
        raise RuntimeError("Expected one LSTM node, found %d" % len(recurrent_nodes))
    features = recurrent_nodes[0].input[0]

    encoder = source.with_name(source.stem + "_encoder.onnx")
    recurrent = source.with_name(source.stem + "_recurrent.onnx")
    onnx.utils.extract_model(str(source), str(encoder), ["input"], [features])
    onnx.utils.extract_model(
        str(source),
        str(recurrent),
        [features, "h", "c"],
        ["speech_probs", "hn", "cn"],
    )
    return encoder, recurrent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=REPOSITORY / "src" / "silero_vad" / "data" / "silero_vad_16k_sequence.onnx",
        help="sequence ONNX model (default: the packaged 16 kHz model)",
    )
    return parser.parse_args()


def main() -> None:
    for output in split_model(parse_args().source.resolve(strict=True)):
        print("Wrote %s" % output)


if __name__ == "__main__":
    main()
