"""Parity test: sequence VAD path vs stock streaming get_speech_timestamps.

The sequence ONNX model is bit-exact with the stock model at the probability
level, so the derived speech timestamps must match exactly across a range of
post-processing parameters.

Run with: pytest tests/test_sequence_parity.py
"""
import functools
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

import silero_vad
from silero_vad import (
    load_silero_vad,
    get_speech_timestamps,
    get_speech_timestamps_sequence,
)


def read_audio(path, sampling_rate=16000):
    """Read any soundfile-supported audio as mono float32 at sampling_rate.

    Parity only requires that both the stock and sequence paths receive the
    exact same samples, so a simple deterministic linear resample is sufficient
    here (audio quality is irrelevant to the equality check).
    """
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:  # down-mix to mono
        audio = audio.mean(axis=1).astype(np.float32)
    if sr != sampling_rate:
        n_out = int(round(audio.size * sampling_rate / sr))
        x = np.linspace(0.0, 1.0, audio.size, endpoint=False, dtype=np.float64)
        xn = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float64)
        audio = np.interp(xn, x, audio).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
# Self-contained test audio shipped under tests/data/ (wav/opus/mp3).
WAVS = [
    os.path.join(DATA_DIR, "test.wav"),
    os.path.join(DATA_DIR, "test.opus"),
    os.path.join(DATA_DIR, "test.mp3"),
]

PARAM_SETS = [
    dict(),
    dict(threshold=0.3),
    dict(return_seconds=True),
    dict(return_seconds=True, time_resolution=2),
    dict(min_speech_duration_ms=100, min_silence_duration_ms=50),
    dict(speech_pad_ms=0),
    dict(speech_pad_ms=100),
    dict(max_speech_duration_s=5.0),
    dict(max_speech_duration_s=5.0, use_max_poss_sil_at_max_speech=False),
    dict(max_speech_duration_s=3.0, min_silence_at_max_speech=50),
]


@functools.lru_cache(maxsize=1)
def _load_models():
    # Cached so the models are loaded once and reused across all parametrized
    # cases instead of being reloaded for each.
    stock = load_silero_vad()  # jit streaming model
    seq = load_silero_vad(sequence=True)
    return stock, seq


def _cases():
    for wav in WAVS:
        for params in PARAM_SETS:
            yield wav, params


@pytest.mark.parametrize("wav,params", list(_cases()))
def test_parity(wav, params):
    stock, seq = _load_models()
    assert os.path.exists(wav), f"missing test audio: {wav}"
    audio = read_audio(wav, sampling_rate=16000)
    expected = get_speech_timestamps(audio, stock, sampling_rate=16000, **params)
    actual = get_speech_timestamps_sequence(audio, seq, sampling_rate=16000, **params)
    assert actual == expected, f"mismatch for {os.path.basename(wav)} {params}\n{actual}\n!=\n{expected}"


def test_multichannel_audio_is_rejected_like_stock():
    stock, seq = _load_models()
    audio = read_audio(WAVS[0], sampling_rate=16000)[:16000 * 5]
    expected = get_speech_timestamps(audio, stock, sampling_rate=16000)
    assert get_speech_timestamps_sequence(audio[None, :], seq, sampling_rate=16000) == expected

    for stereo in (np.stack([audio, audio]), np.stack([audio, audio], axis=1)):
        with pytest.raises(ValueError, match="More than one dimension"):
            get_speech_timestamps(stereo, stock, sampling_rate=16000)
        with pytest.raises(ValueError, match="More than one dimension"):
            get_speech_timestamps_sequence(stereo, seq, sampling_rate=16000)


@pytest.mark.parametrize("num_threads,max_frames", [(2, 512), (3, 7), (8, 1), (4, 100000)])
def test_threaded_probabilities_are_bit_exact(num_threads, max_frames):
    _, seq = _load_models()
    threaded = load_silero_vad(sequence=True, num_threads=num_threads, max_frames=max_frames)
    for wav in WAVS:
        audio = read_audio(wav, sampling_rate=16000)
        assert np.array_equal(threaded.audio_forward(audio), seq.audio_forward(audio)), os.path.basename(wav)
        assert get_speech_timestamps_sequence(audio, threaded) == get_speech_timestamps_sequence(audio, seq)

    audio = read_audio(WAVS[0], sampling_rate=16000)
    for samples in (audio[:0], audio[:300], audio[:16000 * 5 + 1]):
        assert np.array_equal(threaded.audio_forward(samples), seq.audio_forward(samples))


def test_packaged_split_models_match_a_fresh_split(tmp_path):
    onnx = pytest.importorskip("onnx")
    packaged = os.path.join(os.path.dirname(silero_vad.__file__), "data")
    source = shutil.copy(os.path.join(packaged, "silero_vad_16k_sequence.onnx"), str(tmp_path))
    script = os.path.join(HERE, "..", "examples", "onnx_sequence", "split.py")
    subprocess.run([sys.executable, script, source], check=True)
    for name in ("silero_vad_16k_sequence_encoder.onnx", "silero_vad_16k_sequence_recurrent.onnx"):
        fresh = onnx.load(os.path.join(str(tmp_path), name)).graph
        shipped = onnx.load(os.path.join(packaged, name)).graph
        assert list(fresh.node) == list(shipped.node), name
        assert list(fresh.initializer) == list(shipped.initializer), name
