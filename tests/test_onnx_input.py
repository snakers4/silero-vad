import pytest
import torch

from silero_vad.utils_vad import OnnxWrapper


@pytest.mark.parametrize("shape", [(0,), (1, 0), (2, 0)])
def test_empty_audio_is_too_short(shape):
    wrapper = OnnxWrapper.__new__(OnnxWrapper)
    wrapper.sample_rates = [8000, 16000]
    with pytest.raises(ValueError, match="too short"):
        wrapper._validate_input(torch.empty(shape), 16000)


@pytest.mark.parametrize("rate", [8000, 16000])
def test_minimum_chunk_accepted(rate):
    wrapper = OnnxWrapper.__new__(OnnxWrapper)
    wrapper.sample_rates = [8000, 16000]
    audio, sr = wrapper._validate_input(torch.zeros(rate * 32 // 1000), rate)
    assert sr == rate
    assert audio.shape == (1, rate * 32 // 1000)
