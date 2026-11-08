# reuse-metal handoff

This code was developed inside melband-metal (kim port) and split out on 2026-11-07 (melband-metal commit
d74135d). The log below is the shared history; RE-USE sections apply here, kim sections to melband-metal.

Goal (Francesco, 2026-11-07): native C++20 + Metal 4.1 port of the Kim Mel-Band RoFormer vocal separator
(the separator he picked by blind listening, `~/works/artifacts/realtime-ming/pipeline-search/decisions.md`),
end to end at least 2x faster than the htdemucs MLX port (`demucs-mlx-swift`) on the same audio.

## Contract

- Reference: audio-separator 0.48.0 MDXC path in `~/works/scratch/pipeline-search/.venv`, model code
  `audio_separator/separator/uvr_lib_v5/roformer/mel_band_roformer.py`, fp32, `use_autocast=False`.
- Chunking as audio-separator runs kim: chunk = stft_hop 441 * (inference.dim_t 1101 - 1) = 485100 samples, overlap 1
  (step = chunk), Hamming-weighted average only where the tail chunk (start = len - chunk) overlaps. Input peak
  normalised to 0.9 when above it; output the same.
- Parity target: our vocals vs the PyTorch fp32 model on the same chunk, SNR reported per tap; end to end vs the
  audio-separator files in `~/works/scratch/pipeline-search/variants/kim/dev/*.wav` (40 dev clips).
- Speed target: wall time of the CLI on the same long stereo 44.1 kHz file, both tools process-cold and warm,
  >= 2x faster than `demucs-mlx-swift separate --model htdemucs --two-stems vocals`.

## Model facts (from the yaml and code)

dim 384, depth 6 blocks of (time transformer, freq transformer), each transformer = 1 x (gated attention with
rotary on full head dim 64, 8 heads; FF 384->1536 GELU ->384) + output RMSNorm. RMSNorm = x/max(|x|,1e-12)*sqrt(d)*g.
60 mel bands (librosa mel, [0][0] and [-1][-1] forced 1), freq index order f*2+s (stereo interleaved), band input =
for each freq in band, for s in 0,1: (re, im). Mask estimator per band: Linear 384->1536 tanh, 1536->1536 tanh,
1536->2*dim_in, GLU. Masks averaged over bands per freq, complex-multiplied with the STFT, iSTFT (hann 2048, hop 441,
center, reflect pad).

## Homes

| What | Where |
|---|---|
| Code | `~/works/repos/melband-metal` |
| Weights (converted) | `~/Models/kim-vocals-current/models/` |
| metal-cpp (read-only) | `~/works/reference/metal-cpp-macOS27.0.1` |
| Scratch (bench input, taps) | `~/works/scratch/melband-metal/` |

## Status

See the log at the end of this file; update it at each milestone.

## Log

- 2026-11-07 v0 (exact fp16 path): all stages run on MTL4 with matmul2d GEMMs (64x128, 4 SG, fused epilogues) and a
  rotary-fused flash attention. Parity on one 11 s chunk vs PyTorch fp32 CPU: output SNR 79.9 dB (max |d| 1.6e-5),
  STFT 135 dB, transformer taps 59-69 dB. 10 min stereo (`bench10.wav`, Il Post): 7.7 s end to end (0.77 s per
  audio minute, load 0.5 s), vs audio-separator kim 17 s/min and demucs-mlx-swift htdemucs 4.2 s (0.42 s/min) on the
  same file. GEMM probe: fp16 matmul2d 47-55 TFLOP/s on kim shapes (64x128 tiles). Kim is ~25 TFLOP per audio minute.
- 2026-11-07 parity on the voted outputs: `tools/parity_dev.py`, 40 dev windows vs audio-separator kim
  (`variants/kim/dev`, MPS fp32): SNR min 60.6, median 66.9, max 72.6 dB, max |d| ~1e-4.
- 2026-11-07 profile (`melband profile TAPS`), one full chunk 124 ms: attention 28 ms, GEMMs 82 ms (QKV 21, FF1 24,
  FF2 24, out 13), RMSNorm 18 ms, gates 3.6 ms, STFT/iSTFT/band/mask < 4 ms.
- Target analysis: htdemucs (demucs-mlx-swift) is 0.42 s per audio minute on long audio (the earlier 5 s/min was
  startup over short clips). 2x faster = 0.21 s/min = ~38 ms per kim chunk, below the int8 GEMM floor alone
  (3.6 TOP at the measured 68-102 TOP/s int8 matmul2d). fp16 matmul2d measured 47-55 TFLOP/s, relaxed precision no
  faster. Estimated ceilings: exact fp16 with fused norms / coalesced epilogues / better attention ~0.6 s/min;
  W8A8 int8 (needs a listening check) ~0.45-0.5 s/min. Not started: those optimisations, RE-USE port.

## RE-USE-laughter port (started 2026-11-07)

Owner's restoration choice: `nvidia/NVIDIA-NemotronLabs-RE-USE-laughter` (OpenMDW-1.1), weights and code in
`~/works/reference/NVIDIA-NemotronLabs-RE-USE-laughter`. Reference runner: the sibling session's
`~/works/scratch/pipeline-search/restore-work/reuse.py` (official model code, Mamba scan on CPU loop or Metal,
parity 116-141 dB vs fp32), applied as the HF Space does: 10 s chunks, 50% hop, Hann-weighted OLA, sweep guard
(frames with > 50% zero magnitude zeroed), SFI STFT at 44.1 kHz: n_fft = win = 1764, hop 220, F = 883.
Owner's goal: faster than kim's 0.77 s per audio minute. Today (sibling's MPS port) 23 s per audio minute.

Architecture (cfg identical across the three RE-USE repos): input [2, T+2, F+2] (log1p mag, phase, 2 zero rows/cols)
-> DenseEncoder (1x1 2->64, IN+PReLU; DenseBlock 4 x 3x3 convs dilated (1,2,4,8) in time, dense concat
64..256 -> 64, IN+PReLU each; conv (1,3) stride (4,2) -> [64, T'=502, F'=442] per 10 s) -> 30 TFMamba blocks
(time then freq bidirectional Mamba: d_model 64, d_inner 256, d_state 16, dt_rank 4, d_conv 4; out =
LN(Linear(128->64)(cat(fw+x, bw+x))) + x) -> mag and phase decoders (DenseBlock at T'xF', SPConvTranspose (1,3)
r=2 in freq then r=4 in time, IN+PReLU, 1x1 to mag / atan2(r, i)).

Cost per audio minute without chunk overlap: Mamba projections ~20 TFLOP (small K: 64 and 256), scan ~650 G exp
+ ~2.6 T FMA (A_log is trained far from log(n+1): no closed form), convolutions ~10 TFLOP (encoder DenseBlock
at full resolution dominates). Measured on M5 Max: exp2 3.7 T/s (fp32 = fp16), FMA 6.5 T/s, fp16 matmul2d
47-55 TFLOP/s, int8 68-102 TOP/s. Realistic exact floor ~1-1.3 s per audio minute; the Space's 50% overlap
doubles it.
- 2026-11-07 RE-USE v0: all stages native (`kernels/reuse.metal`, `src/reuse.cpp`), `melband restore IN OUT [--hop 0.5]`,
  `melband reuse-taps TAPS` (parity vs `tools/reuse_reference.py`). One 10 s chunk: 436 ms GPU; per-kernel
  (`MELBAND_PROFILE=1`): fused Mamba 314 ms (60 calls, 5.2 ms each, ~3x off the ALU floor), ln_combine 60 ms,
  conv3x3 34 ms (~44 TFLOP/s), IN stats/apply ~22 ms, direct-DFT STFT/iSTFT 6 ms each.
- 2026-11-07 RE-USE parity: end to end vs PyTorch fp32 CPU 47.0 dB (the sibling's MPS port is 53.7 dB vs the same
  reference); with the reference STFT fed in (`RU_TEACHER=1`) every stage 55-74 dB, output 67.2 dB, so the kernels
  are exact to fp16 level and the end-to-end gap is the phase feature (angle near +-pi flips with FFT rounding).
- Fix: Mamba scan output y overflowed fp16 on some chunks (whole-chunk NaN from block ~2 on, first seen at 117 s of
  the Il Post file); y is now staged as bfloat16 for the out matmul (parity 47.21 -> 46.97 dB).
- Mamba kernel history (one 10 s chunk, 60 calls): v1 16-row blocks 312 ms (in_proj 123, scan 122); v2 32 rows with
  z in device scratch 403 ms (scattered device stores); v3 32 rows, x and z in two phases through one threadgroup
  buffer 255 ms (in_proj 48, scan ~120) = default `ru_mamba3`; v4 half-precision scan 238 ms but teacher-forced
  output 47.9 dB instead of 67.2: rejected. v1 to v4 and the split LN combine kernels are deleted; the RU_SKIP
  ablation bitmask remains on `ru_mamba5`.
- Speed: ~330 ms per 10 s chunk (~358 ms late in a sustained run). 10 min of kim output: hop 0.9 2.33 s per audio
  minute, hop 0.5 (the Space) 4.59 s/min; sibling's MPS port 23 s/min (short clips = one chunk each, ~2.0 s/min
  here). Chunking is not a free knob: hop 0.9 vs 0.5 outputs differ (SNR 12.9 dB overall, per-second median 26.9,
  p10 7.0, min -38.7 dB), so keep the Space's 0.5 unless the owner listens and accepts another.
- `melband clean IN OUT` runs kim (audio-separator settings) -> mono 0.70710678(L+R) -> RE-USE in one process.

## Push plan (owner, 2026-11-07: "use everything else too. you have a goal, reach it")

Goals: kim <= 0.21 s per audio minute (2x htdemucs' 0.42); RE-USE faster than kim's 0.77 s/min. Quantized paths
are allowed as candidates; each must report parity vs the exact path and go to the owner's ears before it becomes the
default. Low-precision matmul2d on M5 Max (kim shapes, 64x128 tiles, 4 SG): fp16 58-61 TFLOP/s (fp16 out), int8
66-103 TOP/s (int32 out; 103 when K=1536), fp8 e4m3 ~65, fp4 e2m1 ~56, fp16 x int4 ~59: only int8 is a compute win.
Block-scaled operands exist in the MPP impl (scale datatype + block sizes, e8m0) but the public API for attaching
scales is not mapped yet.

Order (gain per effort):
1. RE-USE: fold the LN combine into the Mamba pass (P half / fused), FFT STFT/iSTFT, IN stats in conv epilogues,
   scan/matmul overlap by simdgroup specialisation, int8 convs and Mamba projections, half-scan only if listening
   accepts it.
2. kim: W8A8 int8 GEMMs (rmsnorm emits int8 + per-row scale for QKV/FF1/mask-in; tanh outputs fixed scale 1/127;
   GELU and attention outputs block-scaled along K), norm fusion, gates into QKV, int8 QK attention.
3. Both: ANE (Core AI) for a slice of work in parallel with the GPU if the GPU path stalls short of the goal.
- 2026-11-07 RE-USE: 16-row Mamba blocks (13 KB threadgroup memory) beat 32 rows (229 vs 255 ms per chunk: occupancy
  matters more than weight traffic); fast softplus -4 ms. Chunk ~300 ms: scan ~110 ms (16 exp2 + 4 FMA per state,
  ~87% of the measured ALU floor), other Mamba ~115, LN combine 41 (fp16 P overflows like y; bf16 not tried; the
  pass is not traffic-bound: fp16 P saved 1 ms), conv3x3 34, IN ~22, DFTs 12. Per audio minute: 1.8 s (no overlap),
  ~2.0 (hop 0.9), ~3.6 (hop 0.5).
- Limits with every remaining lever (estimates from the measurements above): kim ~100 ms per chunk = ~0.63 s/min
  (int8 helps little: QKV/FF1 have K=384 where int8 66 TOP/s ~ fp16 61; only FF2/mask (K=1536) gain, ~8% of kim);
  RE-USE >= ~1.3 s/min with an fp32 scan. Neither goal (kim 0.21, RE-USE < 0.77) is reachable with these exact
  models on the M5 Max. Route that can: a distilled student (one network doing separation + restoration, trained on
  kim -> RE-USE outputs generated with these ports), needs GPU training and the owner's listening gate.

## Exact-only push (owner, 2026-11-07: "don't decrease quality. keep hammering both of them exact optimisations")

No int8 / half-scan defaults; anything that loses parity stays opt-in. Checkpoints (10 min Il Post file, M5 Max):
- kim: 0.77 -> 0.65-0.68 s per audio minute (chunk 124 -> ~107 ms; output vs v0 84 dB). Wins: cooperative
  load/store epilogues (library-ordered residual RMW and fp16 stores), bias via library load (row-broadcast stride-0
  view) for GELU/tanh, gates folded into QKV (N 1544, sigmoid in the attention store), fused out/in RMSNorm chain,
  attention K/V staging 8 halves per thread (time attention 26 -> 22.5 ms), parallel tiled weight prep (load
  0.5 -> 0.15 s). Rejected: fp16 residual increments folded into the norms (-0.7 ms, -0.3 dB; KIM_FUSED_RESID),
  128-query attention tiles (no gain).
- RE-USE: hop 0.5 4.59 -> 4.47 s/min (single chunk ~300 ms; sustained ~370 ms, thermal). Wins: fused
  bidirectional Mamba with in-epilogue LN (`ru_mamba5`, 265 -> 251 ms per chunk), parallel IN finaliser. Rejected:
  fp16 P (overflow). Chunk profile: Mamba 251 (77%), conv3x3 34, IN stats/apply 18, direct DFTs 12, rest ~10.
- Next: warp-specialised Mamba (producer simdgroups run in_proj/conv/x_proj for block b+1 while consumers scan
  block b; tensor units and ALUs overlap), conv epilogue via library store + halo-column fix, IN stats in conv
  epilogue, FFT STFT/iSTFT, kim attention (freq attention latency, double-buffered K/V).
- 2026-11-07 later: kim 0.64-0.67 s per audio minute (10 min in 6.4-6.7 s). RE-USE 4.42 s/min at hop 0.5, 2.32 s/min
  without overlap (sustained ~0.38 s per 10 s chunk vs ~0.30 s single-chunk: thermal). Added: inverse STFT as an fp32
  GEMM (5.7 -> 1.3 ms). Rejected with evidence: forward STFT as an fp32 GEMM (matmul2d fp32 runs at reduced internal
  precision: magnitude 67 vs 121 dB, -4 dB end to end; code deleted); warp-specialised Mamba (`ru_mamba6`, deleted, bit-identical, 2x
  slower: 8-position blocks are barrier-bound; 16-position double buffering needs ~46 KB > 32 KB); lower threadgroup
  memory for occupancy (no change). Overlap probe: matmul2d on some simdgroups and ALU on others in one threadgroup
  overlap 70-85%, so a coarser producer/consumer split is the remaining structural idea for Mamba.
- Where RE-USE time goes now (per 10 s chunk ~296 ms): fused Mamba ~251 (scan ~110 at ~87% of the ALU floor; in_proj
  ~35, x_proj/out ~30, loads/conv/LN/barriers ~75), conv3x3 34 (~48 TFLOP/s), IN stats/apply ~18, forward DFT 6.
  Small exact items left: FFT forward STFT (~5 ms), IN stats in the conv epilogue (~4 ms), conv epilogue via library
  store (~3 ms). Kim (~107 ms per chunk): attention 22.7 + 4, GEMMs ~75 (70-80% of probe peak), norms ~10.
- 2026-11-07 RE-USE search for the owner's "< 1 s per audio minute": web (past 90 days) has no published way to cut
  Mamba-1 selective-scan arithmetic; fp32 matmul2d is reduced-precision internally (Rigel 2606.12765 on M4 Max;
  confirmed here: forward GEMM STFT 67 dB). Fused Mamba ablation (per chunk): full 257 ms = scan 101 + in_proj/x_proj 67
  + out/Wxsum ~35 + conv/LN/loads/barriers ~50: the parts add, nothing overlaps. Tried for overlap: 2 GPU queues with
  independent chunks (-3.5%), warp specialisation (2x slower), ping-pong two-team schedule (`ru_mamba7`, deleted, 1.65x slower, offset helps
  only 6% vs lockstep), lower threadgroup memory (no change), 4-way partial sums in y (same speed: scan is
  throughput-bound, ~exp 0.48 + FMA 1.1 ms per call). Floor with an exact fp32 scan: ~100 ms per 10 s chunk for the scan
  alone (0.6 s per audio minute); with the rest of the network at today's cost the chunk is ~300 ms (1.8 s/min
  standalone, ~2.3 sustained).
