"""Batched ("sequence") TorchScript front-end for Silero VAD.

The stock streaming TorchScript model (``silero_vad.jit``) processes audio one
frame (32 ms / 512 samples at 16 kHz) at a time in a Python loop, holding the
GIL between frames.

This module builds a batched ``nn.Module`` from the exact weights shipped in
``silero_vad.jit`` and compiles the full framing + block loop with
``torch.jit.script``. Running an entire clip therefore executes in a single
TorchScript C++ call with one GIL release, without requiring ``onnxruntime`` or
``numpy``.
"""

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

# (state_dict_prefix, frame_samples, context_samples) per supported sample rate.
TORCH_RATE_CONFIG = {
    8000: ("_model_8k", 256, 32),
    16000: ("_model", 512, 64),
}
STATE_SIZE = 128
# Default max frames per conv/LSTM block. 512 frames ~= 16.4 s at 16 kHz.
DEFAULT_MAX_FRAMES = 512
# CUDA ReflectionPad1d and cuDNN LSTM both cap the batch dimension at 65,535.
MAX_BLOCK_FRAMES = 65535


class _STFT(nn.Module):
    def __init__(self, sample_rate: int):
        super().__init__()
        filter_length = int(sample_rate / 62.5)
        self.filter_length = filter_length
        self.hop_length = filter_length // 2
        self.cutoff = filter_length // 2 + 1
        self.padding = nn.ReflectionPad1d(filter_length // 2)
        self.register_buffer(
            "forward_basis_buffer",
            torch.zeros(filter_length + 2, 1, filter_length),
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        audio = self.padding(audio).unsqueeze(1)
        transform = F.conv1d(
            audio,
            self.forward_basis_buffer,
            stride=self.hop_length,
        )
        real = transform[:, : self.cutoff, 1:]
        imaginary = transform[:, self.cutoff :, 1:]
        return torch.sqrt(real.pow(2) + imaginary.pow(2))


class _SequenceVadModule(nn.Module):
    def __init__(self, sample_rate: int):
        super().__init__()
        _, frame_samples, context_samples = TORCH_RATE_CONFIG[sample_rate]
        self.frame_samples = frame_samples
        self.context_samples = context_samples
        self.window_samples = frame_samples + context_samples
        self.state_size = STATE_SIZE
        self.max_block_frames = MAX_BLOCK_FRAMES

        input_channels = int(sample_rate / 125) + 1
        self.stft = _STFT(sample_rate)
        self.encoder = nn.ModuleList(
            [
                nn.Conv1d(input_channels, 128, 3, padding=1),
                nn.Conv1d(128, 64, 3, stride=2, padding=1),
                nn.Conv1d(64, 64, 3, stride=2, padding=1),
                nn.Conv1d(64, 128, 3, padding=1),
            ]
        )
        self.recurrent = nn.LSTM(STATE_SIZE, STATE_SIZE)
        self.output = nn.Conv1d(STATE_SIZE, 1, 1)

    def forward(self, audio: torch.Tensor, max_frames: int = DEFAULT_MAX_FRAMES) -> torch.Tensor:
        target_device = self.output.weight.device
        num_samples = audio.numel()
        if num_samples == 0:
            return torch.empty(0, dtype=torch.float32, device=target_device)
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if max_frames > self.max_block_frames:
            max_frames = self.max_block_frames

        frame_count = (num_samples + self.frame_samples - 1) // self.frame_samples

        hidden = torch.zeros((1, 1, self.state_size), dtype=torch.float32, device=target_device)
        cell = torch.zeros((1, 1, self.state_size), dtype=torch.float32, device=target_device)
        probs: List[torch.Tensor] = []

        for first_frame in range(0, frame_count, max_frames):
            end_frame = min(first_frame + max_frames, frame_count)
            start_sample = first_frame * self.frame_samples - self.context_samples
            end_sample = end_frame * self.frame_samples

            pad_left = -start_sample if start_sample < 0 else 0
            src_start = start_sample if start_sample > 0 else 0
            src_end = end_sample if end_sample < num_samples else num_samples
            pad_right = end_sample - num_samples if end_sample > num_samples else 0

            chunk = audio[src_start:src_end]
            if chunk.device != target_device or chunk.dtype != torch.float32:
                chunk = chunk.to(device=target_device, dtype=torch.float32)
            if pad_left > 0 or pad_right > 0:
                chunk = F.pad(chunk, (pad_left, pad_right))

            block = chunk.unfold(0, self.window_samples, self.frame_samples).contiguous()
            encoded = self.stft(block)
            for layer in self.encoder:
                encoded = F.relu(layer(encoded))
            decoded, (hidden, cell) = self.recurrent(
                encoded.permute(0, 2, 1),
                (hidden, cell),
            )
            block_probs = torch.sigmoid(
                self.output(F.relu(decoded).permute(1, 2, 0))
            ).reshape(-1)
            probs.append(block_probs)

        return torch.cat(probs, dim=0)


def _weight_mapping(prefix: str) -> Dict[str, str]:
    mapping = {
        "stft.forward_basis_buffer": f"{prefix}.stft.forward_basis_buffer",
        "recurrent.weight_ih_l0": f"{prefix}.decoder.rnn.weight_ih",
        "recurrent.weight_hh_l0": f"{prefix}.decoder.rnn.weight_hh",
        "recurrent.bias_ih_l0": f"{prefix}.decoder.rnn.bias_ih",
        "recurrent.bias_hh_l0": f"{prefix}.decoder.rnn.bias_hh",
        "output.weight": f"{prefix}.decoder.decoder.2.weight",
        "output.bias": f"{prefix}.decoder.decoder.2.bias",
    }
    for index in range(4):
        for parameter in ("weight", "bias"):
            mapping[f"encoder.{index}.{parameter}"] = (
                f"{prefix}.encoder.{index}.reparam_conv.{parameter}"
            )
    return mapping


def _load_weights(
    model: nn.Module,
    source: torch.jit.ScriptModule,
    prefix: str,
) -> None:
    source_state = source.state_dict()
    target_state = model.state_dict()
    mapping = _weight_mapping(prefix)
    branch_names = {name for name in source_state if name.startswith(prefix + ".")}
    if branch_names != set(mapping.values()):
        raise RuntimeError(
            "Source model architecture differs from SequenceVad: "
            f"missing={sorted(set(mapping.values()) - branch_names)} "
            f"unexpected={sorted(branch_names - set(mapping.values()))}"
        )
    remapped = {}
    for target_name, source_name in mapping.items():
        value = source_state[source_name]
        if value.shape != target_state[target_name].shape:
            raise RuntimeError(
                f"Unexpected shape for {source_name}: "
                f"expected {tuple(target_state[target_name].shape)}, "
                f"got {tuple(value.shape)}"
            )
        remapped[target_name] = value.detach().clone()
    model.load_state_dict(remapped, strict=True)


def _to_torch_1d(audio) -> torch.Tensor:
    """Convert audio (torch.Tensor, numpy array, or sequence) to a 1-D tensor.

    Leaves ``audio`` on its current device and dtype so ``_SequenceVadModule``
    can stream blocks onto the model device without staging the entire
    recording in device memory.
    """
    if isinstance(audio, torch.Tensor):
        tensor = audio.detach()
    else:
        tensor = torch.as_tensor(audio)
    while tensor.ndim > 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim > 1:
        raise ValueError(
            "More than one dimension in audio. Are you trying to process audio with 2 channels?"
        )
    return tensor.reshape(-1)


class SileroVADSequenceTorch:
    """TorchScript sequence VAD model compiled from ``silero_vad.jit``.

    Parameters
    ----------
    path: str
        Path to the ``silero_vad.jit`` weights archive.
    sampling_rate: int (default - 16000)
        Target sample rate (8000 or 16000).
    max_frames: int (default - 512)
        Maximum frames processed per conv/LSTM block inside the compiled loop.
    device: torch.device or str, optional (default - cpu)
        Device to run the scripted model on.
    """

    def __init__(
        self,
        path: str,
        sampling_rate: int = 16000,
        max_frames: int = DEFAULT_MAX_FRAMES,
        device: Optional[torch.device] = None,
    ):
        if sampling_rate not in TORCH_RATE_CONFIG:
            raise ValueError(
                f"Unsupported sampling_rate {sampling_rate}; "
                f"supported: {sorted(TORCH_RATE_CONFIG)}"
            )
        self.device = torch.device("cpu") if device is None else torch.device(device)
        prefix, _, _ = TORCH_RATE_CONFIG[sampling_rate]

        source = torch.jit.load(str(path), map_location=self.device)
        source.eval()

        module = _SequenceVadModule(sampling_rate)
        _load_weights(module, source, prefix)
        module.to(self.device)
        module.eval()

        self.model = torch.jit.script(module)
        self.sampling_rate = sampling_rate
        self.max_frames = max_frames

    def audio_forward(
        self,
        audio,
        sampling_rate: Optional[int] = None,
        max_frames: Optional[int] = None,
    ) -> torch.Tensor:
        """Return a 1-D float32 tensor of per-frame speech probabilities."""
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        if sampling_rate != self.sampling_rate:
            raise ValueError(
                f"Model was initialized for sampling_rate={self.sampling_rate}, "
                f"got {sampling_rate}"
            )
        if max_frames is None:
            max_frames = self.max_frames

        tensor = _to_torch_1d(audio)
        with torch.inference_mode():
            return self.model(tensor, max_frames)
