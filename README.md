# reuse-metal

**Speech restoration on Apple Silicon that keeps laughter, native C++20 + Metal 4.1.** `reuse` runs NVIDIA's
RE-USE-laughter (NemotronLabs, SEMamba: dense convolutional encoder, 30 bidirectional time-frequency Mamba blocks,
magnitude and phase decoders) at 44.1 kHz as one binary with no Python.

- **12x faster than the PyTorch model on the same Mac:** one 10 s chunk in ~0.3 s on an M5 Max (1.8 s per audio
  minute on short clips, the corpus case), against 23 s per audio minute for the official code on MPS.
- **Same model, same output:** given the same STFT input, every stage matches the PyTorch fp32 reference and the
  restored audio agrees at 62 dB SNR. From raw audio the remaining difference comes from FFT rounding in the
  model's phase input, the same effect that separates PyTorch's own CPU and MPS runs.
- **Restoration that keeps the performance:** removes noise, reverberation and other degradation from dialogue
  while laughs, breaths and sighs survive. That's what the laughter checkpoint was trained for.
- **Simple to deploy:** one binary, one metallib, one 38 MB weights file. Reads any WAV, writes 32-bit float WAV.

Use it to clean dialogue after vocal separation ([melband-metal](https://github.com/Fornace/melband-metal)), to
restore noisy or reverberant speech before ASR, TTS training or voice cloning, and as a quality pass on dubbed or
podcast voice.

## Install

On a Fornace Mac, through the model registry (binary, metallib and weights, BLAKE3-verified):

```bash
cd ~/works/repos/fornace-models && ./install.sh reuse-laughter
~/Models/reuse-laughter-current/bin/reuse restore speech.wav restored.wav
```

From source (macOS 27+, Xcode 27, Apple Silicon):

```bash
make
mkdir -p models && curl -L -o models/model.safetensors \
  https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/reuse-laughter-20261107/models/model.safetensors
build/reuse restore speech.wav restored.wav --weights models/model.safetensors
```

## Use

```bash
reuse restore IN.wav OUT.wav [--hop 0.5] [--weights W] [--metallib M]
```

- **Input:** WAV at 44.1 kHz, PCM 16/24/32-bit or float. Stereo is mixed to mono as 0.70710678 (L + R).
- **Output:** mono float WAV, same length as the input.
- **Long files:** processed in 10 s chunks with Hann-weighted overlap-add, as NVIDIA's demo Space does.
  `--hop 0.5` (default) is the Space's 50% overlap. Clips of 10 s or less run as one chunk.
- **Weights lookup:** `--weights`, then `$REUSE_WEIGHTS`, then `../models/model.safetensors` next to the binary,
  then `~/Models/reuse-laughter-current/models/model.safetensors`.

Dialogue from a mix in two steps:

```bash
melband separate episode.wav vocals.wav && reuse restore vocals.wav dialogue.wav
```

## How it works

Every stage is a Metal 4.1 kernel on an `MTL4CommandQueue`:

- **STFT:** sampling-frequency-independent at 44.1 kHz (n_fft 1764, hop 220), direct fp32 DFT.
- **Dense encoder:** dilated 3x3 convolutions as implicit GEMMs over shifted views of padded NHWC maps with `matmul2d`,
  InstanceNorm with Welford/Chan statistics.
- **Mamba blocks:** one fused kernel per block runs both directions of a sequence: input projection, causal conv,
  x-projection, the selective scan in fp32, gating and output projection on chip, with the LayerNorm and residual in
  the backward pass's epilogue.
- **Decoders:** sub-pixel transposed convolutions, InstanceNorm + PReLU, and the magnitude and phase heads.
- **Output:** inverse STFT as an fp32 GEMM against a windowed basis, overlap-add.
- **Precision:** the scan state and residual stream are fp32; the scan output is staged as bfloat16 because its range
  exceeds fp16 on real audio.

## Verify

```bash
~/works/scratch/pipeline-search/.venv-restore/bin/python -I tools/reuse_reference.py stereo.wav START_S taps.safetensors
build/reuse taps taps.safetensors                 # SNR per stage
RU_TEACHER=1 build/reuse taps taps.safetensors    # same, with the reference STFT fed in
REUSE_PROFILE=1 build/reuse restore in.wav out.wav   # GPU time per kernel
```

## Files

| Path | What |
|---|---|
| `kernels/reuse.metal` | all kernels (MSL 4.1) |
| `src/reuse.cpp` | weight packing, buffers, the per-chunk dispatch sequence and overlap-add |
| `src/main.cpp` | CLI and WAV I/O |
| `host/` | shared host files, git subtree of `Fornace/metal-audio-host`: Metal 4 runtime (MTL4 queue, residency set, argument table, parameter ring), mmap safetensors, WAV I/O |
| `tools/reuse_reference.py` | PyTorch reference taps (official model code) |
| `third_party/metal-cpp` | Apple metal-cpp (macOS 27.0.1), Apache-2.0 |

Weights: [`reuse-laughter-20261107`](https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/reuse-laughter-20261107/release.json)
on Cloudflare R2, byte-identical to `nvidia/NVIDIA-NemotronLabs-RE-USE-laughter` at revision `1b1521dd` (OpenMDW-1.1).

## The family

Four native Metal 4.1 speech tools, installed the same way and covered by one team skill, `fornace-speech`.

| Tool | Does | Repo | Install |
|---|---|---|---|
| kim-vocals (`melband`) | vocals and dialogue out of a mix | [melband-metal](https://github.com/Fornace/melband-metal) | `./install.sh kim-vocals` |
| reuse-laughter (`reuse`) | speech restoration that keeps laughs and breaths | [reuse-metal](https://github.com/Fornace/reuse-metal) | `./install.sh reuse-laughter` |
| orukeet | transcription with word times, SRT and VTT, diarization, VAD | [orukeet-metal](https://github.com/Fornace/orukeet-metal) | `./install.sh orukeet` |
| ears (`ears`) | voice quality, emotion, vocal bursts, speaker vectors | [ears-metal](https://github.com/Fornace/ears-metal) | `./install.sh ears` |
