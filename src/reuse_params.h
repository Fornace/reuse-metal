// RE-USE (SEMamba time_d4) kernel parameter blocks shared by host and Metal.
#pragma once
#include "params.h"

#define RU_C 64          // hid_feature
#define RU_DI 256        // d_inner
#define RU_DS 16         // d_state
#define RU_DTR 4         // dt_rank
#define RU_XP 48         // x_proj outputs (36) padded to 48
#define RU_NFFT 1764
#define RU_HOP 220
#define RU_F 883         // n_fft / 2 + 1
#define RU_HALO 8        // halo rows (max time dilation)
#define RU_BLK 16        // Mamba positions per step

struct RuStftP { u32 len, frames, W; };                    // W = F + 2 feature columns
// padded NHWC map: logical (h, w) of an H x W map sits at ((h + halo) * Wp + w + 1) * 64
struct RuMapP { u32 H, W, Wp, halo; };
struct RuConvP { u32 H, W, Wp, halo, dil, nseg; };
struct RuStatsP { u32 H, W, row_pitch, col0, row0, rows_per_group, groups; };   // element (h, w, c) at ((h + row0) * row_pitch + w + col0) * 64 + c
struct RuStrideP { u32 Hin, Win, Wp_in, halo_in, Hout, Wout; };
struct RuMambaP { u32 L, seq_stride, base_stride, nseq, flags; };   // flags: timing ablations (0 in production)  // token (seq s, pos l) is row s * base_stride + l * seq_stride
struct RuUpP { u32 H, W, Wp_in, halo_in, Wout, halo_out; };
struct RuOutP { u32 frames, F, Fpad_cols, len_out; };
