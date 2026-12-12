"""Rounding to seconds must not move a speech start beyond the clip."""

import pytest

from silero_vad import get_speech_timestamps_from_probs


@pytest.mark.parametrize("sampling_rate", [8000, 16000])
@pytest.mark.parametrize("resolution,quiet,speech", [(0, 18, 9), (1, 33, 1)])
def test_rounded_start_past_clip_keeps_trailing_speech(sampling_rate, resolution, quiet, speech):
    # Each frame spans 32 ms. The onset rounds to 1.0 or 1.1 s, past the
    # actual end of the recording (0.864 or 1.088 s respectively).
    segments = get_speech_timestamps_from_probs(
        [0.0] * quiet + [0.9] * speech,
        sampling_rate=sampling_rate,
        min_speech_duration_ms=0,
        speech_pad_ms=0,
        return_seconds=True,
        time_resolution=resolution,
    )

    assert segments == [{'start': quiet * 32 / 1000, 'end': (quiet + speech) * 32 / 1000}]


def test_rounding_preserves_separate_segments_near_clip_end():
    # At whole-second resolution, the first end and the second start
    # both round above the clip duration. They must stay in order.
    segments = get_speech_timestamps_from_probs(
        [0.9] * 18 + [0.0] * 5 + [0.9] * 8,
        speech_pad_ms=0,
        return_seconds=True,
        time_resolution=0,
    )

    assert segments == [{'start': 0.0, 'end': 0.576}, {'start': 0.736, 'end': 0.992}]


def test_rounding_inside_clip_still_uses_requested_precision():
    segments = get_speech_timestamps_from_probs(
        [0.0] * 5 + [0.9] * 10 + [0.0] * 5,
        speech_pad_ms=0,
        return_seconds=True,
        time_resolution=1,
    )

    assert segments == [{'start': 0.2, 'end': 0.5}]
