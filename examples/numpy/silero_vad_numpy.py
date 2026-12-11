#!/usr/bin/env python3
"""Silero VAD (16 kHz) in plain NumPy, without PyTorch or ONNX Runtime.

The weights come from ``silero_vad_16k.safetensors``, read with the standard
library, so NumPy is the only dependency. The network is the one in the
packaged models: an STFT done as a convolution, four convolutions, an LSTM cell
and a 1x1 convolution with a sigmoid.

Streaming, one 512-sample chunk (32 ms) at a time, like the packaged models::

    vad = SileroVADNumpy()
    for chunk in chunks:            # float32, 16 kHz, 512 samples each
        probability = vad(chunk)
    vad.reset_states()              # before the next recording

A whole recording at once, one probability per 512-sample frame::

    probabilities = SileroVADNumpy().audio_forward(audio)

From the command line, for a 16 kHz PCM16 WAV file::

    python examples/numpy/silero_vad_numpy.py audio.wav
"""

import argparse
import json
import struct
import wave
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SAMPLING_RATE = 16000
CHUNK_SAMPLES = 512  # 32 ms at 16 kHz
CONTEXT_SAMPLES = 64  # the end of the previous chunk, prepended to each chunk
HIDDEN = 128
DEFAULT_WEIGHTS = (Path(__file__).resolve().parents[2]
                   / "src" / "silero_vad" / "data" / "silero_vad_16k.safetensors")


def load_safetensors(path):
    """Read a float32 safetensors file into a dict of NumPy arrays.

    The format is an 8-byte little-endian header size, a JSON header with each
    tensor's dtype, shape and byte range, then the raw tensor data.
    """
    data = Path(path).read_bytes()
    (header_size,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + header_size])
    body = memoryview(data)[8 + header_size:]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"{name}: expected F32, got {info['dtype']}")
        start, end = info["data_offsets"]
        tensors[name] = np.frombuffer(body[start:end], dtype="<f4").reshape(info["shape"])
    return tensors


def _conv1d(x, weight, bias=None, stride=1, padding=0):
    """1-D convolution of x (batch, channels, length) with weight (out, channels, kernel)."""
    if padding:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    out_channels, in_channels, kernel = weight.shape
    windows = sliding_window_view(x, kernel, axis=2)[:, :, ::stride]  # (batch, channels, steps, kernel)
    batch, _, steps, _ = windows.shape
    columns = windows.transpose(0, 2, 1, 3).reshape(batch * steps, in_channels * kernel)
    out = columns @ weight.reshape(out_channels, -1).T
    if bias is not None:
        out += bias
    return out.reshape(batch, steps, out_channels).transpose(0, 2, 1)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class SileroVADNumpy:
    """The 16 kHz Silero VAD with the same streaming interface as the packaged models."""

    def __init__(self, weights_path=DEFAULT_WEIGHTS):
        self.weights = load_safetensors(weights_path)
        self.reset_states()

    def reset_states(self):
        """Forget the previous audio. Call it before each new recording."""
        self._h = np.zeros((1, HIDDEN), dtype=np.float32)
        self._c = np.zeros((1, HIDDEN), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def _encode(self, frames):
        """Features of independent frames: (n, 64 + 512) samples -> (n, 128)."""
        w = self.weights
        x = np.pad(frames, ((0, 0), (0, CONTEXT_SAMPLES)), mode="reflect")[:, None, :]
        x = _conv1d(x, w["stft_conv.weight"], stride=128)  # (n, 258, 4)
        half = x.shape[1] // 2
        x = np.sqrt(x[:, :half] ** 2 + x[:, half:] ** 2)  # magnitude, (n, 129, 4)
        x = np.maximum(_conv1d(x, w["conv1.weight"], w["conv1.bias"], padding=1), 0)
        x = np.maximum(_conv1d(x, w["conv2.weight"], w["conv2.bias"], stride=2, padding=1), 0)
        x = np.maximum(_conv1d(x, w["conv3.weight"], w["conv3.bias"], stride=2, padding=1), 0)
        x = np.maximum(_conv1d(x, w["conv4.weight"], w["conv4.bias"], padding=1), 0)
        return x[:, :, 0]  # one step is left after the two stride-2 convolutions

    def _input_gates(self, features):
        """The LSTM gate inputs that do not depend on the recurrent state."""
        w = self.weights
        return features @ w["lstm_cell.weight_ih"].T + w["lstm_cell.bias_ih"] + w["lstm_cell.bias_hh"]

    def _lstm_step(self, input_gates, h, c):
        gates = input_gates + h @ self.weights["lstm_cell.weight_hh"].T
        i, f, g, o = np.split(gates, 4, axis=-1)  # PyTorch's gate order
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        h = _sigmoid(o) * np.tanh(c)
        return h, c

    def _decode(self, h):
        """Speech probabilities from LSTM outputs h (n, 128)."""
        w = self.weights
        logits = np.maximum(h, 0) @ w["final_conv.weight"][0, :, 0] + w["final_conv.bias"][0]
        return _sigmoid(logits)

    def __call__(self, chunk):
        """Speech probability of one 512-sample float32 chunk at 16 kHz.

        The LSTM state and the last 64 samples are kept for the next call.
        """
        chunk = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        if chunk.shape[1] != CHUNK_SAMPLES:
            raise ValueError(f"expected {CHUNK_SAMPLES} samples at {SAMPLING_RATE} Hz, got {chunk.shape[1]}")
        frame = np.concatenate([self._context, chunk], axis=1)
        self._h, self._c = self._lstm_step(self._input_gates(self._encode(frame)), self._h, self._c)
        self._context = frame[:, -CONTEXT_SAMPLES:]
        return float(self._decode(self._h)[0])

    def audio_forward(self, audio, block_frames=4096):
        """Speech probability of every 512-sample frame of a recording.

        The last frame is zero-padded. Each frame depends only on its own
        samples and the previous frame's last 64, so the convolutions run on
        blocks of frames at once and only the LSTM runs frame by frame. The
        result matches calling the model chunk by chunk from a fresh state;
        the streaming state of this object is left untouched.
        """
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        frame_count = -(-audio.size // CHUNK_SAMPLES)
        padded = np.zeros(CONTEXT_SAMPLES + frame_count * CHUNK_SAMPLES, dtype=np.float32)
        padded[CONTEXT_SAMPLES:CONTEXT_SAMPLES + audio.size] = audio
        frames = sliding_window_view(padded, CONTEXT_SAMPLES + CHUNK_SAMPLES)[::CHUNK_SAMPLES]

        h = np.zeros((1, HIDDEN), dtype=np.float32)
        c = np.zeros((1, HIDDEN), dtype=np.float32)
        outputs = np.empty((frame_count, HIDDEN), dtype=np.float32)
        for first in range(0, frame_count, block_frames):
            input_gates = self._input_gates(self._encode(frames[first:first + block_frames]))
            for offset, gates in enumerate(input_gates):
                h, c = self._lstm_step(gates[None], h, c)
                outputs[first + offset] = h[0]
        return self._decode(outputs)


def read_wav(path):
    """Read a 16 kHz PCM16 WAV file as float32 in [-1, 1), averaging the channels."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {8 * wav.getsampwidth()}-bit")
        if wav.getframerate() != SAMPLING_RATE:
            raise ValueError(f"{path}: expected {SAMPLING_RATE} Hz, got {wav.getframerate()} Hz; "
                             f"convert it first, e.g. ffmpeg -i in.wav -ar 16000 -ac 1 out.wav")
        channels = wav.getnchannels()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return (samples.reshape(-1, channels).mean(axis=1) / 32768.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("wav", type=Path, help="16 kHz PCM16 WAV file")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    probabilities = SileroVADNumpy(args.weights).audio_forward(read_wav(args.wav))
    print("seconds\tspeech_probability")
    for index, probability in enumerate(probabilities):
        print(f"{index * CHUNK_SAMPLES / SAMPLING_RATE:.3f}\t{probability:.4f}")


if __name__ == "__main__":
    main()
