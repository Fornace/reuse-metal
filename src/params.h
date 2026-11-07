// Kernel parameter blocks shared by the C++ host and the Metal kernels.
#pragma once
#ifdef __METAL_VERSION__
typedef uint u32;
#else
#include <cstdint>
typedef uint32_t u32;
#endif

#define MB_DIM 384
#define MB_HEADS 8
#define MB_DHEAD 64
#define MB_INNER 512
#define MB_FF 1536
#define MB_BANDS 60
#define MB_NFFT 2048
#define MB_HOP 441
#define MB_FREQS 1025
#define MB_MAXBANDS_PER_FREQ 4

struct StftP { u32 len, frames; };                 // samples per channel, frames = 1 + len / hop
struct NormP { u32 rows; float eps; };
struct BandP { u32 frames, total_in; };            // total_in = sum over bands of 4 * freqs_in_band
// GEMM: C = epilogue(A[M,K] * B[K,N]); grouped by grid.z with per-group tables (or one group).
struct GemmP {
    u32 M, K, N;
    u32 lda, ldb, ldc;
    u32 a_group, b_group, c_group, bias_group;     // element offsets per grid.z (uniform groups)
};
struct GroupEntry { u32 a_off, b_off, c_off, bias_off, N, ldb, ldc, pad; };  // per-group (variable N)
struct AttnP {
    u32 seq_len, seq_stride_rows, seq_base_stride; // element i of sequence s is row s * seq_base_stride + i * seq_stride_rows
    u32 num_seq;
    float scale_log2;
};
struct GateP { u32 rows; };
struct MaskP { u32 frames, total_out; };           // total_out = 2 * total_in (pre-GLU columns)
struct IstftP { u32 frames, out_len; };
