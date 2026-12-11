#!/usr/bin/env python3
"""Check that the NumPy model gives the same results as the packaged models.

Needs PyTorch, ONNX Runtime and the silero_vad package (installed, or this
repository's src/ directory). Exits with an error if a probability differs by
more than --atol or the speech timestamps differ.

    python examples/numpy/check_parity.py [--wav path/to/16k.wav]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(HERE))
try:
    import silero_vad  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPOSITORY / "src"))

from silero_vad import get_speech_timestamps, get_speech_timestamps_from_probs, load_silero_vad  # noqa: E402
from silero_vad_numpy import CHUNK_SAMPLES, SileroVADNumpy, read_wav  # noqa: E402


def chunks(audio):
    """512-sample chunks, the last one zero-padded, as get_speech_timestamps makes them."""
    padded = np.zeros(-(-audio.size // CHUNK_SAMPLES) * CHUNK_SAMPLES, dtype=np.float32)
    padded[:audio.size] = audio
    return padded.reshape(-1, CHUNK_SAMPLES)


def streamed(model, audio):
    model.reset_states()
    return np.array([model(torch.from_numpy(chunk.copy()), 16000).item() for chunk in chunks(audio)])


def check(name, audio, numpy_vad, references, atol):
    batch = numpy_vad.audio_forward(audio)
    numpy_vad.reset_states()
    stream = np.array([numpy_vad(chunk) for chunk in chunks(audio)])
    ok = True
    print(f"{name}: {audio.size / 16000:.2f} s, {batch.size} frames")
    for label, model in references.items():
        reference = streamed(model, audio)
        for mode, probabilities in (("audio_forward", batch), ("streaming", stream)):
            error = float(np.abs(probabilities - reference).max())
            ok &= error <= atol
            print(f"  NumPy {mode:13} vs {label:4}: max |difference| {error:.2e}")

    expected = get_speech_timestamps(torch.from_numpy(audio), references["jit"])
    actual = get_speech_timestamps_from_probs(batch.tolist(), audio_length_samples=audio.size)
    same = actual == expected
    ok &= same
    print(f"  speech timestamps: {len(expected)} segments, {'identical' if same else 'DIFFERENT'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wav", type=Path, default=REPOSITORY / "tests" / "data" / "test.wav",
                        help="16 kHz PCM16 WAV file (default: the repository's test.wav)")
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()

    references = {"jit": load_silero_vad(), "onnx": load_silero_vad(onnx=True)}
    numpy_vad = SileroVADNumpy()
    speech = read_wav(args.wav)
    noise = np.random.default_rng(0).normal(0, 0.05, 10 * 16000 + 123).astype(np.float32)

    ok = check(args.wav.name, speech, numpy_vad, references, args.atol)
    ok &= check("white noise", noise, numpy_vad, references, args.atol)
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
