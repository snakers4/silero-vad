import inspect
import wave

import pytest
import torch

from silero_vad import VADIterator, load_silero_vad, get_speech_timestamps
from silero_vad.utils_vad import get_speech_timestamps_from_probs

from conftest import WAV

torch.set_num_threads(1)

# 16 kHz, 512-sample frames: speech in frames 10-29 and 40-59 of 80
WINDOW = 512
PROBS = [0.0] * 10 + [1.0] * 20 + [0.0] * 10 + [1.0] * 20 + [0.0] * 20
RAW = [(10 * WINDOW, 30 * WINDOW), (40 * WINDOW, 60 * WINDOW)]


def _ts(probs=PROBS, **kwargs):
    return [(s['start'], s['end']) for s in get_speech_timestamps_from_probs(probs, **kwargs)]


def _ms(ms):
    return int(16000 * ms / 1000)


def _read_wav(path):
    with wave.open(path) as f:
        frames = f.readframes(f.getnframes())
    return torch.frombuffer(bytearray(frames), dtype=torch.int16).float() / 32768


@pytest.mark.parametrize("pad", [0, 30, 200])
def test_defaults_match_symmetric_pad(pad):
    assert _ts(speech_pad_ms=pad) == _ts(speech_pad_ms=pad, speech_pad_start_ms=pad, speech_pad_end_ms=pad)


def test_symmetric_pad_unchanged():
    # values produced by the symmetric implementation before the split into start / end pads
    assert _ts() == [(4640, 15840), (20000, 31200)]
    assert _ts(speech_pad_ms=200) == [(1920, 17920), (17920, 33920)]


def test_asymmetric_pad():
    (s1, e1), (s2, e2) = RAW
    assert _ts(speech_pad_start_ms=50, speech_pad_end_ms=-20) == [
        (s1 - _ms(50), e1 - _ms(20)),
        (s2 - _ms(50), e2 - _ms(20)),
    ]


def test_overlapping_pads_split_in_proportion():
    # 5120 samples of silence, 4800 + 1600 samples of padding: split 3:1
    assert _ts(speech_pad_start_ms=300, speech_pad_end_ms=100) == [(5120 - 4800, 16640), (16640, 60 * WINDOW + 1600)]


def test_start_pad_never_overlaps_trimmed_end():
    (_, e1), _ = RAW
    ts = _ts(speech_pad_start_ms=400, speech_pad_end_ms=-20)
    assert ts[0][1] == e1 - _ms(20)
    assert ts[1][0] == ts[0][1]


def test_negative_end_pad_never_inverts():
    for start, end in _ts(speech_pad_end_ms=-2000):
        assert start < end


def test_pads_clamped_to_audio_bounds():
    probs = [1.0] * 20 + [0.0] * 10 + [1.0] * 20
    ts = _ts(probs, speech_pad_start_ms=500, speech_pad_end_ms=500)
    assert ts[0][0] == 0
    assert ts[-1][1] == len(probs) * WINDOW


def test_negative_start_pad_rejected():
    with pytest.raises(ValueError):
        _ts(speech_pad_start_ms=-10)
    with pytest.raises(ValueError):
        VADIterator(load_silero_vad(), speech_pad_start_ms=-10)


@pytest.mark.parametrize("onnx", [False, True])
def test_get_speech_timestamps_end_pad(onnx):
    model = load_silero_vad(onnx=onnx)
    audio = _read_wav(WAV)
    default = get_speech_timestamps(audio, model)
    assert default == get_speech_timestamps(audio, model, speech_pad_start_ms=30, speech_pad_end_ms=30)

    trimmed = get_speech_timestamps(audio, model, speech_pad_end_ms=-20)
    assert [s['start'] for s in trimmed] == [s['start'] for s in default]
    raw_ends = [s['end'] for s in get_speech_timestamps(audio, model, speech_pad_ms=0)]
    assert [s['end'] for s in trimmed] == [max(e - _ms(20), s['start'] + 1) for e, s in zip(raw_ends, trimmed)]


def _iterate(vad_iterator, audio):
    events = []
    for i in range(0, len(audio) - WINDOW + 1, WINDOW):
        speech_dict = vad_iterator(audio[i:i + WINDOW])
        if speech_dict:
            events.append(speech_dict)
    return events


def test_vad_iterator_asymmetric_pad():
    model = load_silero_vad()
    audio = _read_wav(WAV)
    default = _iterate(VADIterator(model), audio)
    shifted = _iterate(VADIterator(model, speech_pad_start_ms=50, speech_pad_end_ms=-20), audio)

    assert len(default) == len(shifted) and any('end' in e for e in default)
    for d, s in zip(default, shifted):
        if 'start' in d:
            assert s['start'] == max(0, d['start'] - _ms(20))
        else:
            assert s['end'] == d['end'] - _ms(50)


@pytest.mark.parametrize("func", [get_speech_timestamps, get_speech_timestamps_from_probs, VADIterator])
def test_new_arguments_are_last(func):
    # anywhere else they would shift the arguments of positional callers
    assert list(inspect.signature(func).parameters)[-2:] == ['speech_pad_start_ms', 'speech_pad_end_ms']


def test_get_speech_timestamps_runs_without_grad():
    class Model:
        def reset_states(self):
            pass

        def __call__(self, chunk, sampling_rate):
            assert not torch.is_grad_enabled()
            return torch.tensor([0.0])

    assert get_speech_timestamps(torch.zeros(4 * WINDOW), Model()) == []
