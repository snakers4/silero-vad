"""Minimum duration filtering for the probability-based state machine."""
import pytest

from silero_vad import get_speech_timestamps_from_probs


@pytest.mark.parametrize("sampling_rate,window", [(8000, 256), (16000, 512)])
@pytest.mark.parametrize("tail", [[], [0.1] * 5], ids=["eof", "following-silence"])
@pytest.mark.parametrize("frames", [7, 8, 9])
def test_minimum_speech_duration_is_inclusive(sampling_rate, window, tail, frames):
    segments = get_speech_timestamps_from_probs(
        [0.9] * frames + tail,
        sampling_rate=sampling_rate,
        min_speech_duration_ms=256,
        speech_pad_ms=0,
    )

    expected = [] if frames < 8 else [{'start': 0, 'end': frames * window}]
    assert segments == expected


def test_exact_minimum_stays_in_original_sample_coordinates():
    segments = get_speech_timestamps_from_probs(
        [0.9] * 8, min_speech_duration_ms=256, speech_pad_ms=0, step=3
    )

    assert segments == [{'start': 0, 'end': 12288}]


@pytest.mark.parametrize("use_max_poss_sil_at_max_speech", [True, False])
def test_exact_minimum_retains_the_tail_after_a_forced_split(
    use_max_poss_sil_at_max_speech,
):
    segments = get_speech_timestamps_from_probs(
        [0.9] * 16,
        min_speech_duration_ms=256,
        max_speech_duration_s=0.256,
        speech_pad_ms=0,
        use_max_poss_sil_at_max_speech=use_max_poss_sil_at_max_speech,
    )

    assert segments == [
        {'start': 0, 'end': 4096},
        {'start': 4096, 'end': 8192},
    ]


def test_zero_minimum_does_not_emit_an_empty_span():
    segments = get_speech_timestamps_from_probs(
        [0.9], min_speech_duration_ms=0, speech_pad_ms=0, audio_length_samples=0
    )

    assert segments == []
