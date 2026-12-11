# Silero VAD in NumPy

This example runs the 16 kHz Silero VAD with NumPy only: no PyTorch and no ONNX Runtime. It reads the weights from the packaged [`silero_vad_16k.safetensors`](../../src/silero_vad/data/silero_vad_16k.safetensors) with the standard library, so it does not need the `safetensors` package either. Python 3.8+ and NumPy 1.20+ are enough.

It runs the same network as the packaged models: an STFT done as a convolution, four convolutions, an LSTM cell and a 1x1 convolution with a sigmoid. Only the 16 kHz weights are published in safetensors format, so only 16 kHz audio is supported.

## Usage

Speech probability for every 32 ms frame of a 16 kHz PCM16 WAV file:

```bash
python -m pip install numpy
python examples/numpy/silero_vad_numpy.py path/to/audio.wav
```

From Python, streaming one 512-sample chunk at a time:

```python
from silero_vad_numpy import SileroVADNumpy

vad = SileroVADNumpy()
for chunk in chunks:          # float32 arrays of 512 samples at 16 kHz
    probability = vad(chunk)
vad.reset_states()            # before the next recording
```

Or a whole recording at once, one probability per 512-sample frame (the last frame is zero-padded):

```python
probabilities = SileroVADNumpy().audio_forward(audio)
```

`audio_forward` gives the same probabilities as calling the model chunk by chunk. It runs the convolutions on blocks of frames at once and only the LSTM frame by frame, which is much faster than streaming in NumPy.

The example returns frame probabilities. To turn them into speech timestamps, pass them to `get_speech_timestamps_from_probs(probabilities.tolist(), audio_length_samples=len(audio))`. It gives the same timestamps as `get_speech_timestamps` with the packaged models.

## Parity with the packaged models

`check_parity.py` compares the NumPy model with the TorchScript and ONNX models. It needs PyTorch and ONNX Runtime, and fails if a probability differs by more than `1e-5` or the speech timestamps differ:

```bash
python -m pip install torch onnxruntime numpy
python examples/numpy/check_parity.py
```

On the repository's 60-second `tests/data/test.wav` and on 10 seconds of white noise:

| Input | vs TorchScript | vs ONNX | Speech timestamps |
| --- | ---: | ---: | --- |
| `tests/data/test.wav`, 1875 frames | 8.9e-07 | 1.6e-06 | 21 segments, identical |
| White noise, 313 frames | 1.7e-07 | 1.3e-07 | none, identical |

The numbers are the largest absolute difference in speech probability, for both `audio_forward` and streaming. They are float32 rounding differences.
