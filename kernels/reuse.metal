// RE-USE-laughter (SEMamba, time_d4) on Metal 4.1.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "reuse_params.h"
using namespace metal;
using namespace mpp::tensor_ops;

static inline float log1p_acc(float x) { const float u = 1.0f + x; return u == 1.0f ? x : precise::log(u) * x / (u - 1.0f); }
static inline float expm1_acc(float x) {
    if (fabs(x) < 1e-5f) return x + 0.5f * x * x;
    return precise::exp(x) - 1.0f;
}
static inline float prelu(float v, float a) { return v >= 0.0f ? v : a * v; }

// ---------------------------------------------------------------- STFT: features [T+2][F+2][2] = (log1p |X|, angle X)
kernel void ru_stft(device const float *audio [[buffer(0)]], device const float *win [[buffer(1)]],
                    device const float2 *tw [[buffer(2)]], device float2 *feat [[buffer(3)]],
                    constant RuStftP &p [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float fr[RU_NFFT];
    threadgroup float2 tws[RU_NFFT];
    for (uint k = tid; k < RU_NFFT; k += 256) {
        int n = int(t) * RU_HOP - RU_NFFT / 2 + int(k);
        if (n < 0) n = -n;
        if (n >= int(p.len)) n = 2 * (int(p.len) - 1) - n;
        fr[k] = audio[n] * win[k];
        tws[k] = tw[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < RU_F; k += 256) {
        float re = 0.0f, im = 0.0f;
        uint idx = 0;
        for (uint n = 0; n < RU_NFFT; ++n) {
            const float2 w = tws[idx];
            re = fma(fr[n], w.x, re);
            im = fma(fr[n], w.y, im);
            idx += k;
            if (idx >= RU_NFFT) idx -= RU_NFFT;
        }
        const float mag = precise::sqrt(re * re + im * im);
        feat[t * p.W + k] = float2(log1p_acc(mag), precise::atan2(im, re));
    }
}

// dense_conv_1: 1x1 conv 2 -> 64 into a padded map (pre-norm)
kernel void ru_conv1(device const float2 *feat [[buffer(0)]], device const float *w [[buffer(1)]], device const float *b [[buffer(2)]],
                     device half *out [[buffer(3)]], constant RuMapP &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, px = gid.y;
    if (px >= p.H * p.W) return;
    const uint h = px / p.W, ww = px - h * p.W;
    const float2 f = feat[px];
    out[(ulong(h + p.halo) * p.Wp + ww + 1) * RU_C + c] = half(fma(w[c * 2], f.x, fma(w[c * 2 + 1], f.y, b[c])));
}

// ---------------------------------------------------------------- InstanceNorm: Welford partials, Chan combine, apply + PReLU
template <typename T>
kernel void ru_stats(device const T *x [[buffer(0)]], device float4 *part [[buffer(1)]], constant RuStatsP &p [[buffer(2)]],
                     uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float3 sh[4][RU_C];
    const uint c = tid & 63, lane = tid >> 6;
    const uint h0 = g * p.rows_per_group, h1 = min(p.H, h0 + p.rows_per_group);
    float n = 0.0f, mean = 0.0f, m2 = 0.0f;
    for (uint h = h0; h < h1; ++h) {
        device const T *row = x + (ulong(h + p.row0) * p.row_pitch + p.col0) * RU_C + c;
        for (uint ww = lane; ww < p.W; ww += 4) {
            const float v = float(row[ulong(ww) * RU_C]);
            n += 1.0f;
            const float d = v - mean;
            mean += d / n;
            m2 = fma(d, v - mean, m2);
        }
    }
    sh[lane][c] = float3(n, mean, m2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (uint l = 1; l < 4; ++l) {
            const float3 o = sh[l][c];
            if (o.x == 0.0f) continue;
            const float nn = n + o.x, d = o.y - mean;
            mean += d * o.x / nn;
            m2 += o.z + d * d * n * o.x / nn;
            n = nn;
        }
        part[g * RU_C + c] = float4(n, mean, m2, 0.0f);
    }
}
template [[host_name("ru_stats_h")]] kernel void ru_stats<half>(device const half *, device float4 *, constant RuStatsP &, uint, uint);
template [[host_name("ru_stats_f")]] kernel void ru_stats<float>(device const float *, device float4 *, constant RuStatsP &, uint, uint);

kernel void ru_stats_final(device const float4 *part [[buffer(0)]], device const float *gamma [[buffer(1)]], device const float *beta [[buffer(2)]],
                           device float2 *ss [[buffer(3)]], constant RuStatsP &p [[buffer(4)]], uint c [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    // one threadgroup per channel: 256 threads combine strided partials (Chan), then a tree over threadgroup memory
    threadgroup float3 sh[256];
    float n = 0.0f, mean = 0.0f, m2 = 0.0f;
    for (uint g = tid; g < p.groups; g += 256) {
        const float4 o = part[g * RU_C + c];
        if (o.x == 0.0f) continue;
        const float nn = n + o.x, d = o.y - mean;
        mean += d * o.x / nn;
        m2 += o.z + d * d * n * o.x / nn;
        n = nn;
    }
    sh[tid] = float3(n, mean, m2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float3 a = sh[tid], b = sh[tid + s];
            if (b.x > 0.0f) {
                const float nn = a.x + b.x, d = b.y - a.y;
                sh[tid] = a.x > 0.0f ? float3(nn, a.y + d * b.x / nn, a.z + b.z + d * d * a.x * b.x / nn) : b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        const float3 r = sh[0];
        const float rstd = 1.0f / precise::sqrt(r.z / r.x + 1e-5f);
        const float scale = rstd * gamma[c];
        ss[c] = float2(scale, beta[c] - r.y * scale);
    }
}

template <typename T>
kernel void ru_norm_apply(device T *x [[buffer(0)]], device const float2 *ss [[buffer(1)]], device const float *alpha [[buffer(2)]],
                          constant RuStatsP &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, px = gid.y;
    if (px >= p.H * p.W) return;
    const uint h = px / p.W, ww = px - h * p.W;
    const ulong i = (ulong(h + p.row0) * p.row_pitch + ww + p.col0) * RU_C + c;
    const float2 s = ss[c];
    x[i] = T(prelu(fma(float(x[i]), s.x, s.y), alpha[c]));
}
template [[host_name("ru_norm_apply_h")]] kernel void ru_norm_apply<half>(device half *, device const float2 *, device const float *, constant RuStatsP &, uint2);
template [[host_name("ru_norm_apply_f")]] kernel void ru_norm_apply<float>(device float *, device const float2 *, device const float *, constant RuStatsP &, uint2);

// ---------------------------------------------------------------- dilated 3x3 conv (dense block layer): implicit GEMM
// Output tile = 64 consecutive padded-row pixels x 64 channels; A for each (tap, segment) is a shifted contiguous view.
using Tile64 = tensor<device half, extents<int32_t, 64, 64>, tensor_inline>;
kernel void ru_conv3x3(device half *s0 [[buffer(0)]], device half *s1 [[buffer(1)]], device half *s2 [[buffer(2)]],
                       device half *s3 [[buffer(3)]], device half *s4 [[buffer(4)]], device half *wt [[buffer(5)]],
                       device const float *bias [[buffer(6)]], device half *out [[buffer(7)]], constant RuConvP &p [[buffer(8)]],
                       uint tg [[threadgroup_position_in_grid]]) {
    const int Wp = int(p.Wp), q0 = int(tg) * 64, base = int(p.halo) * Wp;
    constexpr auto d = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    device half *src[5] = {s0, s1, s2, s3, s4};
    Tile64 A0(s0, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    Tile64 B0(wt, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    auto cT = op.template get_destination_cooperative_tensor<decltype(A0), decltype(B0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const int off = (i - 1) * int(p.dil) * Wp + (j - 1);
            for (uint s = 0; s < p.nseg; ++s) {
                Tile64 A(src[s] + long(base + q0 + off) * RU_C, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
                Tile64 B(wt + long((i * 3 + j) * int(p.nseg) + int(s)) * 4096, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
                op.run(A, B, cT);
            }
        }
    const int total = int(p.H) * Wp;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const int c = idx[0], q = q0 + idx[1];
        if (q >= total) continue;
        const int ww = q % Wp;
        const float v = (ww >= 1 && ww <= int(p.W)) ? cT[i] + bias[c] : 0.0f;
        out[long(base + q) * RU_C + c] = half(v);
    }
}

// dense_conv_2: conv (1,3) stride (4,2) -> trunk x [Hout][Wout][64] fp32 (pre-norm)
kernel void ru_conv_stride(device half *src [[buffer(0)]], device half *wt [[buffer(1)]], device const float *bias [[buffer(2)]],
                           device float *x [[buffer(3)]], constant RuStrideP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) {
    const int f0 = int(tg.x) * 64, t = int(tg.y);
    constexpr auto d = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    using TA = tensor<device half, extents<int32_t, 64, 64>, tensor_inline>;
    TA A0(src, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 128});
    TA B0(wt, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    auto cT = op.template get_destination_cooperative_tensor<decltype(A0), decltype(B0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const long rowbase = long(4 * t + int(p.halo_in)) * int(p.Wp_in);
    for (int j = 0; j < 3; ++j) {
        TA A(src + (rowbase + 2 * f0 + j + 1) * RU_C, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 128});
        TA B(wt + j * 4096, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
        op.run(A, B, cT);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const int c = idx[0], f = f0 + idx[1];
        if (f < int(p.Wout)) x[(long(t) * p.Wout + f) * RU_C + c] = cT[i] + bias[c];
    }
}

// ---------------------------------------------------------------- fused bidirectional Mamba (one sequence x one direction per threadgroup)
// per-direction weight block (bytes): w_in [64][512] h | conv_w [256][4] f | conv_b [256] f | w_x [256][48] h |
// w_dt [256][4] f | b_dt [256] f | a2 [256][16] f (-exp(A_log) * log2 e) | D [256] f | w_comb [256][64] h
#define MW_WIN 0
#define MW_CONVW 65536
#define MW_CONVB 69632
#define MW_WX 70656
#define MW_WDT 95232
#define MW_BDT 99328
#define MW_A2 100352
#define MW_D 116736
#define MW_WCOMB 117760
#define MW_SIZE 150528

template <int MODE>   // 0 full; 1 skip scan; 2 skip matmuls (timing probes only)
kernel void ru_mamba(device const float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *P [[buffer(2)]],
                     constant RuMambaP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xt[RU_BLK * RU_C];
    threadgroup half xz[RU_BLK * 512];
    threadgroup float dbl[RU_BLK * RU_XP];
    const uint seq = tg.x, dir = tg.y;
    device const uchar *w = wts + ulong(dir) * MW_SIZE;
    device half *w_in = (device half *)(w + MW_WIN);
    device const float *conv_w = (device const float *)(w + MW_CONVW);
    device const float *conv_b = (device const float *)(w + MW_CONVB);
    device half *w_x = (device half *)(w + MW_WX);
    device const float *w_dt = (device const float *)(w + MW_WDT);
    device const float *b_dt = (device const float *)(w + MW_BDT);
    device const float *a2 = (device const float *)(w + MW_A2);
    device const float *Dv = (device const float *)(w + MW_D);
    device half *w_comb = (device half *)(w + MW_WCOMB);
    device float *Pd = P + ulong(dir) * ulong(p.nseq) * p.L * RU_C;

    const uint d = tid;                       // inner channel owned by this thread in the scan
    float h[RU_DS];
    for (uint n = 0; n < RU_DS; ++n) h[n] = 0.0f;
    float a2d[RU_DS];
    for (uint n = 0; n < RU_DS; ++n) a2d[n] = a2[d * RU_DS + n];
    const float4 cw = *(device const float4 *)(conv_w + d * 4);
    const float cb = conv_b[d], bdt = b_dt[d], Dd = Dv[d];
    const float4 wdt = *(device const float4 *)(w_dt + d * 4);
    float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;  // previous conv inputs in processing order

    const ulong row0 = ulong(seq) * p.base_stride;
    const uint L = p.L;
    for (uint blk = 0; blk * RU_BLK < L; ++blk) {
        const uint nvalid = min(uint(RU_BLK), L - blk * RU_BLK);
        // 1. x tile (processing order)
        for (uint e = tid; e < RU_BLK * RU_C; e += 256) {
            const uint k = e >> 6, c = e & 63;
            float v = 0.0f;
            if (k < nvalid) {
                const uint l = blk * RU_BLK + k, pos = dir ? L - 1 - l : l;
                v = x[(row0 + ulong(pos) * p.seq_stride) * RU_C + c];
            }
            xt[e] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 2. in_proj: [16 x 64] x [64 x 512]; simdgroup sg computes columns [64 sg, 64 sg + 64)
        if (MODE != 2 && !(p.flags & 1)) {
            constexpr auto dsc = matmul2d_descriptor(RU_BLK, 64, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup float, extents<int32_t, 64, RU_BLK>, tensor_inline> A(xt, extents<int32_t, 64, RU_BLK>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 64, 64>, tensor_inline> B(w_in + sg * 64, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xz[idx[1] * 512 + sg * 64 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 3. causal depthwise conv (k=4) + SiLU; u kept in registers and written over the x half of xz
        float u[RU_BLK];
        for (uint k = 0; k < RU_BLK; ++k) {
            const float xv = float(xz[k * 512 + d]);
            const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
            hx0 = hx1; hx1 = hx2; hx2 = xv;
            const float uv = cv / (1.0f + fast::exp(-cv));
            u[k] = uv;
            xz[k * 512 + d] = half(uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 4. x_proj: [16 x 256] x [256 x 48] on simdgroups 0..2
        if (MODE != 2 && !(p.flags & 2) && sg < 3) {
            constexpr auto dsc = matmul2d_descriptor(RU_BLK, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 256, RU_BLK>, tensor_inline> A(xz, extents<int32_t, 256, RU_BLK>(), array<int32_t, 2>{1, 512});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + sg * 16, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                dbl[idx[1] * RU_XP + sg * 16 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 5. selective scan over the block; y * silu(z) written over u
        #pragma unroll
        for (uint k = 0; k < RU_BLK; ++k) {
            if (MODE == 1 || k >= nvalid || (p.flags & 4)) break;
            threadgroup const float *r = dbl + k * RU_XP;
            float dt = fma(r[0], wdt.x, fma(r[1], wdt.y, fma(r[2], wdt.z, fma(r[3], wdt.w, bdt))));
            dt = dt > 20.0f ? dt : precise::log(1.0f + precise::exp(dt));
            const float dtu = dt * u[k];
            float y = 0.0f;
            #pragma unroll
            for (uint n = 0; n < RU_DS; ++n) {
                const float dA = fast::exp2(dt * a2d[n]);
                h[n] = fma(dA, h[n], dtu * r[4 + n]);
                y = fma(r[20 + n], h[n], y);
            }
            y = fma(u[k], Dd, y);
            const float z = float(xz[k * 512 + 256 + d]);
            y *= z / (1.0f + fast::exp(-z));
            xz[k * 512 + d] = half(y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 6. P_dir = y @ (W_op_dir W_out)^T : [16 x 256] x [256 x 64] on simdgroups 0..3
        if (MODE != 2 && !(p.flags & 8) && sg < 4) {
            constexpr auto dsc = matmul2d_descriptor(RU_BLK, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 256, RU_BLK>, tensor_inline> A(xz, extents<int32_t, 256, RU_BLK>(), array<int32_t, 2>{1, 512});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + sg * 16, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                const uint k = idx[1];
                if (k >= nvalid) continue;
                const uint l = blk * RU_BLK + k, pos = dir ? L - 1 - l : l;
                Pd[(row0 + ulong(pos) * p.seq_stride) * RU_C + sg * 16 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("ru_mamba")]] kernel void ru_mamba<0>(device const float *, device const uchar *, device float *, constant RuMambaP &, uint2, uint, uint);
template [[host_name("ru_mamba_noscan")]] kernel void ru_mamba<1>(device const float *, device const uchar *, device float *, constant RuMambaP &, uint2, uint, uint);
template [[host_name("ru_mamba_nomm")]] kernel void ru_mamba<2>(device const float *, device const uchar *, device float *, constant RuMambaP &, uint2, uint, uint);

// x += LayerNorm(P_fw + P_bw + Wxsum x + b_op); one simdgroup per token, 2 channels per lane
kernel void ru_ln_combine(device float *x [[buffer(0)]], device const float *P [[buffer(1)]], device const float *wxs [[buffer(2)]],
                          device const float *bop [[buffer(3)]], device const float *lnw [[buffer(4)]], device const float *lnb [[buffer(5)]],
                          constant RuMambaP &p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong rows = ulong(p.nseq) * p.L;
    const ulong row = ulong(tg) * 8 + sg;
    if (row >= rows) return;
    device float *xr = x + row * RU_C;
    const float x0 = xr[lane], x1 = xr[lane + 32];
    float a0 = P[row * RU_C + lane] + P[(rows + row) * RU_C + lane] + bop[lane];
    float a1 = P[row * RU_C + lane + 32] + P[(rows + row) * RU_C + lane + 32] + bop[lane + 32];
    for (uint k = 0; k < 32; ++k) {
        const float xa = simd_shuffle(x0, ushort(k)), xb = simd_shuffle(x1, ushort(k));
        a0 = fma(wxs[lane * RU_C + k], xa, fma(wxs[lane * RU_C + k + 32], xb, a0));
        a1 = fma(wxs[(lane + 32) * RU_C + k], xa, fma(wxs[(lane + 32) * RU_C + k + 32], xb, a1));
    }
    const float mean = simd_sum(a0 + a1) / 64.0f;
    const float d0 = a0 - mean, d1 = a1 - mean;
    const float var = simd_sum(d0 * d0 + d1 * d1) / 64.0f;
    const float rstd = 1.0f / precise::sqrt(var + 1e-5f);
    xr[lane] = x0 + fma(d0 * rstd, lnw[lane], lnb[lane]);
    xr[lane + 32] = x1 + fma(d1 * rstd, lnw[lane + 32], lnb[lane + 32]);
}


// x += LayerNorm(P_fw + P_bw + b_op + x Wxsum^T): 64 tokens per threadgroup, matmul2d for the 64x64 projection
kernel void ru_ln_mm(device float *x [[buffer(0)]], device float *P [[buffer(1)]], device half *wxsTh [[buffer(2)]],
                     device float *bop [[buffer(3)]], device const float *lnw [[buffer(4)]], device const float *lnb [[buffer(5)]],
                     constant RuMambaP &p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float pre[64 * 64];
    const int rows = int(p.nseq * p.L), r0 = int(tg) * 64;
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tX(x, dextents<int32_t, 2>(64, rows), array<int32_t, 2>{1, 64});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tF(P, dextents<int32_t, 2>(64, rows), array<int32_t, 2>{1, 64});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tB(P + ulong(rows) * 64, dextents<int32_t, 2>(64, rows), array<int32_t, 2>{1, 64});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tBias(bop, dextents<int32_t, 2>(64, rows), array<int32_t, 2>{1, 0});
    tensor<device half, extents<int32_t, 64, 64>, tensor_inline> W(wxsTh, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    constexpr auto d = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto mX = tX.slice(0, r0); auto mF = tF.slice(0, r0); auto mB = tB.slice(0, r0); auto mBias = tBias.slice(0, r0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX), decltype(W), float>();
    auto t1 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(W), float>();
    auto t2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(W), float>();
    cT.load(mF); t1.load(mB); t2.load(mBias);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] += t1[i] + t2[i];
    op.run(mX, W, cT);
    tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline> tPre(pre, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    cT.store(tPre);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int rr = 0; rr < 16; ++rr) {
        const int lr = int(sg) * 16 + rr, row = r0 + lr;
        if (row >= rows) break;
        const float a0 = pre[lr * 64 + lane], a1 = pre[lr * 64 + lane + 32];
        const float mean = simd_sum(a0 + a1) / 64.0f;
        const float d0 = a0 - mean, d1 = a1 - mean;
        const float rstd = 1.0f / precise::sqrt(simd_sum(d0 * d0 + d1 * d1) / 64.0f + 1e-5f);
        device float *xr = x + ulong(row) * 64;
        xr[lane] += fma(d0 * rstd, lnw[lane], lnb[lane]);
        xr[lane + 32] += fma(d1 * rstd, lnw[lane + 32], lnb[lane + 32]);
    }
}

// trunk x [H][W][64] fp32 -> padded half map
kernel void ru_to_padded(device const float *x [[buffer(0)]], device half *out [[buffer(1)]], constant RuMapP &p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, px = gid.y;
    if (px >= p.H * p.W) return;
    const uint h = px / p.W, ww = px - h * p.W;
    out[(ulong(h + p.halo) * p.Wp + ww + 1) * RU_C + c] = half(x[ulong(px) * RU_C + c]);
}

// SPConvTranspose2d (1,3), r=2 along freq: padded map [H][W] -> up [H + 2 halo rows][2W][64] (pre-norm)
kernel void ru_upconv_f(device half *src [[buffer(0)]], device half *wt [[buffer(1)]], device const float *bias [[buffer(2)]],
                        device half *up [[buffer(3)]], constant RuUpP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) {
    const int f0 = int(tg.x) * 64, t = int(tg.y);
    constexpr auto d = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    using TA = tensor<device half, extents<int32_t, 64, 64>, tensor_inline>;
    using TB = tensor<device half, extents<int32_t, 128, 64>, tensor_inline>;
    TA A0(src, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    TB B0(wt, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 128});
    auto cT = op.template get_destination_cooperative_tensor<decltype(A0), decltype(B0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const long rowbase = long(t + int(p.halo_in)) * int(p.Wp_in);
    for (int j = 0; j < 3; ++j) {
        TA A(src + (rowbase + f0 + j) * RU_C, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
        TB B(wt + j * 64 * 128, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 128});
        op.run(A, B, cT);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const int co = idx[0], f = f0 + idx[1];
        if (f >= int(p.W)) continue;
        const int k = co >> 6, c = co & 63;
        up[(long(t + int(p.halo_out)) * p.Wout + 2 * f + k) * RU_C + c] = half(cT[i] + bias[co]);
    }
}

// SPConvTranspose2d (1,3), r=4 along time: up [H + 2][W][64] -> full [4H][W][64] (pre-norm); grid.z = output half (128 cols)
kernel void ru_upconv_t(device half *up [[buffer(0)]], device half *wt [[buffer(1)]], device const float *bias [[buffer(2)]],
                        device half *full [[buffer(3)]], constant RuUpP &p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int f0 = int(tg.x) * 64, t = int(tg.y), z = int(tg.z);
    constexpr auto d = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    using TA = tensor<device half, extents<int32_t, 64, 64>, tensor_inline>;
    using TB = tensor<device half, extents<int32_t, 128, 64>, tensor_inline>;
    TA A0(up, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    TB B0(wt, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 256});
    auto cT = op.template get_destination_cooperative_tensor<decltype(A0), decltype(B0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    for (int j = 0; j < 3; ++j) {
        TA A(up + (long(t + j) * p.W + f0) * RU_C, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
        TB B(wt + j * 64 * 256 + z * 128, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 256});
        op.run(A, B, cT);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const int co = z * 128 + idx[0], f = f0 + idx[1];
        if (f >= int(p.W)) continue;
        const int k = co >> 6, c = co & 63;
        full[(long(4 * t + k) * p.W + f) * RU_C + c] = half(cT[i] + bias[co]);
    }
}

// decoder head: InstanceNorm apply + PReLU + 1x1 conv; MODE 0 magnitude, MODE 1 phase = atan2(i, r). out [frames][F]
template <int MODE>
kernel void ru_head(device const half *full [[buffer(0)]], device const float2 *ss [[buffer(1)]], device const float *alpha [[buffer(2)]],
                    device const float *w [[buffer(3)]], device const float *b [[buffer(4)]], device float *out [[buffer(5)]],
                    constant RuOutP &p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const uint f = gid.x, t = gid.y;
    if (f >= p.F || t >= p.frames) return;
    device const half4 *v = (device const half4 *)(full + (ulong(t) * p.Fpad_cols + f) * RU_C);
    float r = b[0], im = MODE ? b[1] : 0.0f;
    for (uint q = 0; q < 16; ++q) {
        const float4 hv = float4(v[q]);
        for (uint j = 0; j < 4; ++j) {
            const uint c = q * 4 + j;
            const float2 s = ss[c];
            const float a = prelu(fma(hv[j], s.x, s.y), alpha[c]);
            r = fma(w[c], a, r);
            if (MODE) im = fma(w[RU_C + c], a, im);
        }
    }
    out[ulong(t) * p.F + f] = MODE ? precise::atan2(im, r) : r;
}
template [[host_name("ru_head_mag")]] kernel void ru_head<0>(device const half *, device const float2 *, device const float *, device const float *, device const float *, device float *, constant RuOutP &, uint2);
template [[host_name("ru_head_pha")]] kernel void ru_head<1>(device const half *, device const float2 *, device const float *, device const float *, device const float *, device float *, constant RuOutP &, uint2);

// ---------------------------------------------------------------- output: sweep guard, expm1(relu), c2r inverse DFT, window
kernel void ru_istft_frames(device const float *amp [[buffer(0)]], device const float *pha [[buffer(1)]], device const float *win [[buffer(2)]],
                            device const float2 *tw [[buffer(3)]], device float *frames [[buffer(4)]], constant RuOutP &p [[buffer(5)]],
                            uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 X[RU_F];
    threadgroup float2 tws[RU_NFFT];
    threadgroup uint zc[8];
    uint zeros = 0;
    for (uint k = tid; k < RU_F; k += 256) zeros += amp[ulong(t) * RU_F + k] <= 0.0f ? 1u : 0u;
    zeros = simd_sum(zeros);
    if (lane == 0) zc[sg] = zeros;
    for (uint k = tid; k < RU_NFFT; k += 256) tws[k] = tw[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0;
    for (uint i = 0; i < 8; ++i) tot += zc[i];
    const bool kill = float(tot) / float(RU_F) > 0.5f;
    for (uint k = tid; k < RU_F; k += 256) {
        const float a = kill ? 0.0f : amp[ulong(t) * RU_F + k];
        const float m = expm1_acc(max(a, 0.0f)), ph = pha[ulong(t) * RU_F + k];
        X[k] = float2(m * precise::cos(ph), m * precise::sin(ph));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = tid; n < RU_NFFT; n += 256) {
        float acc = 0.0f;
        uint idx = n;
        for (uint k = 1; k < RU_F - 1; ++k) {
            const float2 w = tws[idx];               // exp(-i 2 pi k n / N): cos, -sin
            acc = fma(X[k].x, w.x, fma(X[k].y, w.y, acc));
            idx += n;
            if (idx >= RU_NFFT) idx -= RU_NFFT;
        }
        const float v = (X[0].x + ((n & 1) ? -X[RU_F - 1].x : X[RU_F - 1].x) + 2.0f * acc) / float(RU_NFFT);
        frames[ulong(t) * RU_NFFT + n] = v * win[n];
    }
}

kernel void ru_ola(device const float *frames [[buffer(0)]], device const float *win [[buffer(1)]], device float *out [[buffer(2)]],
                   constant RuOutP &p [[buffer(3)]], uint n [[thread_position_in_grid]]) {
    if (n >= p.len_out) return;
    const int m = int(n) + RU_NFFT / 2;
    const int t_hi = min(m / RU_HOP, int(p.frames) - 1);
    const int t_lo = m >= RU_NFFT - 1 ? (m - (RU_NFFT - 1) + RU_HOP - 1) / RU_HOP : 0;
    float acc = 0.0f, env = 0.0f;
    for (int t = t_lo; t <= t_hi; ++t) {
        const int k = m - t * RU_HOP;
        acc += frames[ulong(t) * RU_NFFT + k];
        env += win[k] * win[k];
    }
    out[n] = env > 1e-11f ? acc / env : 0.0f;
}

// ---------------------------------------------------------------- Mamba v2: 32-position blocks, z through a cache-resident scratch
#define M2_R 32
kernel void ru_mamba2(device const float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *P [[buffer(2)]],
                      device half *zs [[buffer(3)]], constant RuMambaP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half xt[M2_R * RU_C];          // 4 KB
    threadgroup half xb[M2_R * RU_DI];         // 16 KB: x part -> u -> y
    threadgroup float dbl[M2_R * RU_XP];       // 6 KB
    const uint seq = tg.x, dir = tg.y;
    device const uchar *w = wts + ulong(dir) * MW_SIZE;
    device half *w_in = (device half *)(w + MW_WIN);
    device half *w_x = (device half *)(w + MW_WX);
    device half *w_comb = (device half *)(w + MW_WCOMB);
    device float *Pd = P + ulong(dir) * ulong(p.nseq) * p.L * RU_C;
    device half *z = zs + (ulong(dir) * p.nseq + seq) * (M2_R * RU_DI);

    const uint d = tid;
    float h[RU_DS], a2d[RU_DS];
    for (uint n = 0; n < RU_DS; ++n) { h[n] = 0.0f; a2d[n] = ((device const float *)(w + MW_A2))[d * RU_DS + n]; }
    const float4 cw = *(device const float4 *)(w + MW_CONVW + d * 16);
    const float4 wdt = *(device const float4 *)(w + MW_WDT + d * 16);
    const float cb = ((device const float *)(w + MW_CONVB))[d], bdt = ((device const float *)(w + MW_BDT))[d];
    const float Dd = ((device const float *)(w + MW_D))[d];
    float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
    const ulong row0 = ulong(seq) * p.base_stride;
    const uint L = p.L;
    for (uint blk = 0; blk * M2_R < L; ++blk) {
        const uint nvalid = min(uint(M2_R), L - blk * M2_R);
        for (uint e = tid; e < M2_R * RU_C / 4; e += 256) {
            const uint k = e >> 4, c4 = e & 15;
            float4 v = 0.0f;
            if (k < nvalid) {
                const uint l = blk * M2_R + k, pos = dir ? L - 1 - l : l;
                v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4);
            }
            *(threadgroup half4 *)(xt + k * RU_C + c4 * 4) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj: SG 0..3 -> x part (threadgroup), SG 4..7 -> z part (scratch); 32 x 64 each
            constexpr auto dsc = matmul2d_descriptor(M2_R, 64, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, M2_R>, tensor_inline> A(xt, extents<int32_t, 64, M2_R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 64, 64>, tensor_inline> B(w_in + sg * 64, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                const uint col = (sg & 3) * 64 + idx[0];
                if (sg < 4) xb[idx[1] * RU_DI + col] = half(cT[i]);
                else z[idx[1] * RU_DI + col] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        float u[M2_R];
        for (uint k = 0; k < M2_R; ++k) {
            const float xv = float(xb[k * RU_DI + d]);
            const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
            hx0 = hx1; hx1 = hx2; hx2 = xv;
            const float uv = cv / (1.0f + fast::exp(-cv));
            u[k] = uv;
            xb[k * RU_DI + d] = half(uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 2) && sg < 6) {   // x_proj: 6 simdgroups = 2 row halves x 3 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 3) * 16, c0 = (sg % 3) * 16;
            tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                dbl[(r0 + idx[1]) * RU_XP + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < M2_R; ++k) {
            if (k >= nvalid || (p.flags & 4)) break;
            threadgroup const float4 *r = (threadgroup const float4 *)(dbl + k * RU_XP);
            const float4 dr = r[0];
            float dt = fma(dr.x, wdt.x, fma(dr.y, wdt.y, fma(dr.z, wdt.z, fma(dr.w, wdt.w, bdt))));
            dt = dt > 20.0f ? dt : precise::log(1.0f + precise::exp(dt));
            const float dtu = dt * u[k];
            float y = 0.0f;
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                const float4 Bq = r[1 + q], Cq = r[5 + q];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = q * 4 + j;
                    const float dA = fast::exp2(dt * a2d[n]);
                    h[n] = fma(dA, h[n], dtu * Bq[j]);
                    y = fma(Cq[j], h[n], y);
                }
            }
            y = fma(u[k], Dd, y);
            const float zv = float(z[k * RU_DI + d]);
            y *= zv / (1.0f + fast::exp(-zv));
            xb[k * RU_DI + d] = half(y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 8)) {   // out: 8 simdgroups = 2 row halves x 4 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 4) * 16, c0 = (sg % 4) * 16;
            tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                const uint k = r0 + idx[1];
                if (k >= nvalid) continue;
                const uint l = blk * M2_R + k, pos = dir ? L - 1 - l : l;
                Pd[(row0 + ulong(pos) * p.seq_stride) * RU_C + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ru_mamba3(device const float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *P [[buffer(2)]],
                      device half *zs [[buffer(3)]], constant RuMambaP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half xt[M2_R * RU_C];          // 4 KB
    threadgroup half xb[M2_R * RU_DI];         // 16 KB: x part -> u -> y
    threadgroup float dbl[M2_R * RU_XP];       // 6 KB
    threadgroup bfloat *yb = (threadgroup bfloat *)xb;   // y reuses the u/z buffer in bfloat (fp16 can overflow)
    const uint seq = tg.x, dir = tg.y;
    device const uchar *w = wts + ulong(dir) * MW_SIZE;
    device half *w_in = (device half *)(w + MW_WIN);
    device half *w_x = (device half *)(w + MW_WX);
    device half *w_comb = (device half *)(w + MW_WCOMB);
    device float *Pd = P + ulong(dir) * ulong(p.nseq) * p.L * RU_C;

    const uint d = tid;
    float h[RU_DS], a2d[RU_DS];
    for (uint n = 0; n < RU_DS; ++n) { h[n] = 0.0f; a2d[n] = ((device const float *)(w + MW_A2))[d * RU_DS + n]; }
    const float4 cw = *(device const float4 *)(w + MW_CONVW + d * 16);
    const float4 wdt = *(device const float4 *)(w + MW_WDT + d * 16);
    const float cb = ((device const float *)(w + MW_CONVB))[d], bdt = ((device const float *)(w + MW_BDT))[d];
    const float Dd = ((device const float *)(w + MW_D))[d];
    float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
    const ulong row0 = ulong(seq) * p.base_stride;
    const uint L = p.L;
    for (uint blk = 0; blk * M2_R < L; ++blk) {
        const uint nvalid = min(uint(M2_R), L - blk * M2_R);
        for (uint e = tid; e < M2_R * RU_C / 4; e += 256) {
            const uint k = e >> 4, c4 = e & 15;
            float4 v = 0.0f;
            if (k < nvalid) {
                const uint l = blk * M2_R + k, pos = dir ? L - 1 - l : l;
                v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4);
            }
            *(threadgroup half4 *)(xt + k * RU_C + c4 * 4) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj x part: 8 simdgroups x 32 columns
            constexpr auto dsc = matmul2d_descriptor(M2_R, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, M2_R>, tensor_inline> A(xt, extents<int32_t, 64, M2_R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u[M2_R];
        for (uint k = 0; k < M2_R; ++k) {
            const float xv = float(xb[k * RU_DI + d]);
            const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
            hx0 = hx1; hx1 = hx2; hx2 = xv;
            const float uv = cv / (1.0f + fast::exp(-cv));
            u[k] = uv;
            xb[k * RU_DI + d] = half(uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 2) && sg < 6) {   // x_proj: 6 simdgroups = 2 row halves x 3 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 3) * 16, c0 = (sg % 3) * 16;
            tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                dbl[(r0 + idx[1]) * RU_XP + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj z part over u (u lives in registers now)
            constexpr auto dsc = matmul2d_descriptor(M2_R, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, M2_R>, tensor_inline> A(xt, extents<int32_t, 64, M2_R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + 256 + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < M2_R; ++k) {
            if (k >= nvalid || (p.flags & 4)) break;
            threadgroup const float4 *r = (threadgroup const float4 *)(dbl + k * RU_XP);
            const float4 dr = r[0];
            float dt = fma(dr.x, wdt.x, fma(dr.y, wdt.y, fma(dr.z, wdt.z, fma(dr.w, wdt.w, bdt))));
            dt = dt > 20.0f ? dt : precise::log(1.0f + precise::exp(dt));
            const float dtu = dt * u[k];
            float y = 0.0f;
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                const float4 Bq = r[1 + q], Cq = r[5 + q];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = q * 4 + j;
                    const float dA = fast::exp2(dt * a2d[n]);
                    h[n] = fma(dA, h[n], dtu * Bq[j]);
                    y = fma(Cq[j], h[n], y);
                }
            }
            y = fma(u[k], Dd, y);
            const float zv = float(xb[k * RU_DI + d]);
            y *= zv / (1.0f + fast::exp(-zv));
            yb[k * RU_DI + d] = bfloat(y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 8)) {   // out: 8 simdgroups = 2 row halves x 4 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 4) * 16, c0 = (sg % 4) * 16;
            tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline> A(yb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                const uint k = r0 + idx[1];
                if (k >= nvalid) continue;
                const uint l = blk * M2_R + k, pos = dir ? L - 1 - l : l;
                Pd[(row0 + ulong(pos) * p.seq_stride) * RU_C + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int R>
kernel void ru_mamba3t(device const float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *P [[buffer(2)]],
                      device half *zs [[buffer(3)]], constant RuMambaP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half xt[R * RU_C];          // 4 KB
    threadgroup half xb[R * RU_DI];         // 16 KB: x part -> u -> y
    threadgroup float dbl[R * RU_XP];       // 6 KB
    threadgroup bfloat *yb = (threadgroup bfloat *)xb;   // y reuses the u/z buffer in bfloat (fp16 can overflow)
    const uint seq = tg.x, dir = tg.y;
    device const uchar *w = wts + ulong(dir) * MW_SIZE;
    device half *w_in = (device half *)(w + MW_WIN);
    device half *w_x = (device half *)(w + MW_WX);
    device half *w_comb = (device half *)(w + MW_WCOMB);
    device float *Pd = P + ulong(dir) * ulong(p.nseq) * p.L * RU_C;

    const uint d = tid;
    float h[RU_DS], a2d[RU_DS];
    for (uint n = 0; n < RU_DS; ++n) { h[n] = 0.0f; a2d[n] = ((device const float *)(w + MW_A2))[d * RU_DS + n]; }
    const float4 cw = *(device const float4 *)(w + MW_CONVW + d * 16);
    const float4 wdt = *(device const float4 *)(w + MW_WDT + d * 16);
    const float cb = ((device const float *)(w + MW_CONVB))[d], bdt = ((device const float *)(w + MW_BDT))[d];
    const float Dd = ((device const float *)(w + MW_D))[d];
    float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
    const ulong row0 = ulong(seq) * p.base_stride;
    const uint L = p.L;
    for (uint blk = 0; blk * R < L; ++blk) {
        const uint nvalid = min(uint(R), L - blk * R);
        for (uint e = tid; e < R * RU_C / 4; e += 256) {
            const uint k = e >> 4, c4 = e & 15;
            float4 v = 0.0f;
            if (k < nvalid) {
                const uint l = blk * R + k, pos = dir ? L - 1 - l : l;
                v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4);
            }
            *(threadgroup half4 *)(xt + k * RU_C + c4 * 4) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj x part: 8 simdgroups x 32 columns
            constexpr auto dsc = matmul2d_descriptor(R, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, R>, tensor_inline> A(xt, extents<int32_t, 64, R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u[R];
        for (uint k = 0; k < R; ++k) {
            const float xv = float(xb[k * RU_DI + d]);
            const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
            hx0 = hx1; hx1 = hx2; hx2 = xv;
            const float uv = cv / (1.0f + fast::exp(-cv));
            u[k] = uv;
            xb[k * RU_DI + d] = half(uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 2) && sg < (R / 16) * 3) {   // x_proj: row halves x 3 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 3) * 16, c0 = (sg % 3) * 16;
            tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                dbl[(r0 + idx[1]) * RU_XP + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj z part over u (u lives in registers now)
            constexpr auto dsc = matmul2d_descriptor(R, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, R>, tensor_inline> A(xt, extents<int32_t, 64, R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + 256 + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < R; ++k) {
            if (k >= nvalid || (p.flags & 4)) break;
            threadgroup const float4 *r = (threadgroup const float4 *)(dbl + k * RU_XP);
            const float4 dr = r[0];
            float dt = fma(dr.x, wdt.x, fma(dr.y, wdt.y, fma(dr.z, wdt.z, fma(dr.w, wdt.w, bdt))));
            dt = dt > 20.0f ? dt : fast::log(1.0f + fast::exp(dt));
            const float dtu = dt * u[k];
            float y = 0.0f;
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                const float4 Bq = r[1 + q], Cq = r[5 + q];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = q * 4 + j;
                    const float dA = fast::exp2(dt * a2d[n]);
                    h[n] = fma(dA, h[n], dtu * Bq[j]);
                    y = fma(Cq[j], h[n], y);
                }
            }
            y = fma(u[k], Dd, y);
            const float zv = float(xb[k * RU_DI + d]);
            y *= zv / (1.0f + fast::exp(-zv));
            yb[k * RU_DI + d] = bfloat(y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 8) && sg < (R / 16) * 4) {   // out: row halves x 4 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 4) * 16, c0 = (sg % 4) * 16;
            tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline> A(yb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                const uint k = r0 + idx[1];
                if (k >= nvalid) continue;
                const uint l = blk * R + k, pos = dir ? L - 1 - l : l;
                Pd[(row0 + ulong(pos) * p.seq_stride) * RU_C + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// both directions of one sequence per threadgroup; the backward pass finishes the block: x += LN(Pf + Pb + x Wxsum^T + b_op)
kernel void ru_mamba5(device float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *Pf [[buffer(2)]],
                      device half *wxsTh [[buffer(3)]], device const float *bop [[buffer(4)]], device const float *lnw [[buffer(5)]],
                      device const float *lnb [[buffer(6)]], constant RuMambaP &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half xt[16 * RU_C];          // 4 KB
    threadgroup half xb[16 * RU_DI];         // 16 KB: x part -> u -> y
    threadgroup float dblpre[16 * RU_C];     // x_proj outputs (16 x 48) during the scan, then the LN input (16 x 64)
    threadgroup float *dbl = dblpre;
    threadgroup float *pre = dblpre;
    threadgroup bfloat *yb = (threadgroup bfloat *)xb;   // y reuses the u/z buffer in bfloat (fp16 can overflow)
    const uint seq = tg.x;
    for (uint dir = 0; dir < 2; ++dir) {
    device const uchar *w = wts + ulong(dir) * MW_SIZE;
    device half *w_in = (device half *)(w + MW_WIN);
    device half *w_x = (device half *)(w + MW_WX);
    device half *w_comb = (device half *)(w + MW_WCOMB);

    const uint d = tid;
    float h[RU_DS], a2d[RU_DS];
    for (uint n = 0; n < RU_DS; ++n) { h[n] = 0.0f; a2d[n] = ((device const float *)(w + MW_A2))[d * RU_DS + n]; }
    const float4 cw = *(device const float4 *)(w + MW_CONVW + d * 16);
    const float4 wdt = *(device const float4 *)(w + MW_WDT + d * 16);
    const float cb = ((device const float *)(w + MW_CONVB))[d], bdt = ((device const float *)(w + MW_BDT))[d];
    const float Dd = ((device const float *)(w + MW_D))[d];
    float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
    const ulong row0 = ulong(seq) * p.base_stride;
    const uint L = p.L;
    for (uint blk = 0; blk * 16 < L; ++blk) {
        const uint nvalid = min(16u, L - blk * 16);
        for (uint e = tid; e < 16 * RU_C / 4; e += 256) {
            const uint k = e >> 4, c4 = e & 15;
            float4 v = 0.0f;
            if (k < nvalid && !(p.flags & 64)) {
                const uint l = blk * 16 + k, pos = dir ? L - 1 - l : l;
                v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4);
            }
            *(threadgroup half4 *)(xt + k * RU_C + c4 * 4) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj x part: 8 simdgroups x 32 columns
            constexpr auto dsc = matmul2d_descriptor(16, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline> A(xt, extents<int32_t, 64, 16>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u[16];
        for (uint k = 0; k < 16; ++k) {
            const float xv = float(xb[k * RU_DI + d]);
            const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
            hx0 = hx1; hx1 = hx2; hx2 = xv;
            const float uv = cv / (1.0f + fast::exp(-cv));
            u[k] = uv;
            xb[k * RU_DI + d] = half(uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 2) && sg < 1 * 3) {   // x_proj: row halves x 3 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 3) * 16, c0 = (sg % 3) * 16;
            tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                dbl[(r0 + idx[1]) * RU_XP + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj z part over u (u lives in registers now)
            constexpr auto dsc = matmul2d_descriptor(16, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline> A(xt, extents<int32_t, 64, 16>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + 256 + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            if (k >= nvalid || (p.flags & 4)) break;
            threadgroup const float4 *r = (threadgroup const float4 *)(dbl + k * RU_XP);
            const float4 dr = r[0];
            float dt = fma(dr.x, wdt.x, fma(dr.y, wdt.y, fma(dr.z, wdt.z, fma(dr.w, wdt.w, bdt))));
            dt = dt > 20.0f ? dt : fast::log(1.0f + fast::exp(dt));
            const float dtu = dt * u[k];
            float4 y4 = 0.0f;   // four partial sums: breaks the 16-long dependent FMA chain
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                const float4 Bq = r[1 + q], Cq = r[5 + q];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint n = q * 4 + j;
                    const float dA = fast::exp2(dt * a2d[n]);
                    h[n] = fma(dA, h[n], dtu * Bq[j]);
                    y4[j] = fma(Cq[j], h[n], y4[j]);
                }
            }
            float y = (y4.x + y4.y) + (y4.z + y4.w);
            y = fma(u[k], Dd, y);
            const float zv = float(xb[k * RU_DI + d]);
            y *= zv / (1.0f + fast::exp(-zv));
            yb[k * RU_DI + d] = bfloat(y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4 && !(p.flags & 8)) {   // P = y Wcomb (16 x 64, four 16-column tiles)
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint c0 = sg * 16;
            tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline> A(yb, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                const uint kk = idx[1];
                if (dir == 0) {
                    if (kk >= nvalid) continue;
                    const uint l = blk * 16 + kk;
                    Pf[(row0 + ulong(l) * p.seq_stride) * RU_C + c0 + idx[0]] = cT[i];
                } else pre[kk * RU_C + c0 + idx[0]] = cT[i];
            }
        }
        {   // x Wxsum^T on simdgroups 4..7 (backward pass), added into pre after a uniform barrier
            constexpr auto dsc = matmul2d_descriptor(16, 16, 64);
            matmul2d<dsc, execution_simdgroup> op;
            const uint c0 = (sg & 3) * 16;
            tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline> A(xt, extents<int32_t, 64, 16>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 16, 64>, tensor_inline> B(wxsTh + c0, extents<int32_t, 16, 64>(), array<int32_t, 2>{1, 64});
            auto wT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            const bool act = dir == 1 && sg >= 4 && !(p.flags & 8);
            if (act) op.run(A, B, wT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act) {
                #pragma unroll
                for (uint16_t i = 0; i < wT.get_capacity(); ++i) {
                    if (!wT.is_valid_element(i)) continue;
                    auto idx = wT.get_multidimensional_index(i);
                    pre[idx[1] * RU_C + c0 + idx[0]] += wT[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (dir == 1 && !(p.flags & 16)) {   // LayerNorm + residual, two rows per simdgroup
            for (uint q = 0; q < 2; ++q) {
                const uint kk = sg * 2 + q;
                if (kk >= nvalid) continue;
                const uint l = blk * 16 + kk, pos = L - 1 - l;
                const ulong row = row0 + ulong(pos) * p.seq_stride;
                const float a0 = pre[kk * RU_C + lane] + Pf[row * RU_C + lane] + bop[lane];
                const float a1 = pre[kk * RU_C + lane + 32] + Pf[row * RU_C + lane + 32] + bop[lane + 32];
                const float mean = simd_sum(a0 + a1) / 64.0f;
                const float d0 = a0 - mean, d1 = a1 - mean;
                const float rstd = 1.0f / precise::sqrt(simd_sum(d0 * d0 + d1 * d1) / 64.0f + 1e-5f);
                device float *xr = x + row * RU_C;
                xr[lane] += fma(d0 * rstd, lnw[lane], lnb[lane]);
                xr[lane + 32] += fma(d1 * rstd, lnw[lane + 32], lnb[lane + 32]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);   // forward outputs visible to the backward pass
    }
}


template [[host_name("ru_mamba3_r16")]] kernel void ru_mamba3t<16>(device const float *, device const uchar *, device float *, device half *, constant RuMambaP &, uint2, uint, uint);
template [[host_name("ru_mamba3_r32")]] kernel void ru_mamba3t<32>(device const float *, device const uchar *, device float *, device half *, constant RuMambaP &, uint2, uint, uint);
kernel void ru_mamba4(device const float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *P [[buffer(2)]],
                      device half *zs [[buffer(3)]], constant RuMambaP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half xt[M2_R * RU_C];          // 4 KB
    threadgroup half xb[M2_R * RU_DI];         // 16 KB: x part -> u -> y
    threadgroup float dbl[M2_R * RU_XP];       // 6 KB
    const uint seq = tg.x, dir = tg.y;
    device const uchar *w = wts + ulong(dir) * MW_SIZE;
    device half *w_in = (device half *)(w + MW_WIN);
    device half *w_x = (device half *)(w + MW_WX);
    device half *w_comb = (device half *)(w + MW_WCOMB);
    device float *Pd = P + ulong(dir) * ulong(p.nseq) * p.L * RU_C;

    const uint d = tid;
    half2 h2[8];
    float2 a2p[8];
    for (uint q = 0; q < 8; ++q) { h2[q] = half2(0.0h); a2p[q] = *(device const float2 *)(w + MW_A2 + (d * RU_DS + 2 * q) * 4); }
    const float4 cw = *(device const float4 *)(w + MW_CONVW + d * 16);
    const float4 wdt = *(device const float4 *)(w + MW_WDT + d * 16);
    const float cb = ((device const float *)(w + MW_CONVB))[d], bdt = ((device const float *)(w + MW_BDT))[d];
    const float Dd = ((device const float *)(w + MW_D))[d];
    float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
    const ulong row0 = ulong(seq) * p.base_stride;
    const uint L = p.L;
    for (uint blk = 0; blk * M2_R < L; ++blk) {
        const uint nvalid = min(uint(M2_R), L - blk * M2_R);
        for (uint e = tid; e < M2_R * RU_C / 4; e += 256) {
            const uint k = e >> 4, c4 = e & 15;
            float4 v = 0.0f;
            if (k < nvalid) {
                const uint l = blk * M2_R + k, pos = dir ? L - 1 - l : l;
                v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4);
            }
            *(threadgroup half4 *)(xt + k * RU_C + c4 * 4) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj x part: 8 simdgroups x 32 columns
            constexpr auto dsc = matmul2d_descriptor(M2_R, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, M2_R>, tensor_inline> A(xt, extents<int32_t, 64, M2_R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u[M2_R];
        for (uint k = 0; k < M2_R; ++k) {
            const float xv = float(xb[k * RU_DI + d]);
            const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
            hx0 = hx1; hx1 = hx2; hx2 = xv;
            const float uv = cv / (1.0f + fast::exp(-cv));
            u[k] = uv;
            xb[k * RU_DI + d] = half(uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 2) && sg < 6) {   // x_proj: 6 simdgroups = 2 row halves x 3 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 3) * 16, c0 = (sg % 3) * 16;
            tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                dbl[(r0 + idx[1]) * RU_XP + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 1)) {   // in_proj z part over u (u lives in registers now)
            constexpr auto dsc = matmul2d_descriptor(M2_R, 32, 64);
            matmul2d<dsc, execution_simdgroup> op;
            tensor<threadgroup half, extents<int32_t, 64, M2_R>, tensor_inline> A(xt, extents<int32_t, 64, M2_R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + 256 + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < M2_R; ++k) {
            if (k >= nvalid || (p.flags & 4)) break;
            threadgroup const float4 *r = (threadgroup const float4 *)(dbl + k * RU_XP);
            const float4 dr = r[0];
            float dt = fma(dr.x, wdt.x, fma(dr.y, wdt.y, fma(dr.z, wdt.z, fma(dr.w, wdt.w, bdt))));
            dt = dt > 20.0f ? dt : precise::log(1.0f + precise::exp(dt));
            const half dtu = half(dt * u[k]);
            half2 y2 = half2(0.0h);
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                const half4 Bq = half4(r[1 + q]) * dtu, Cq = half4(r[5 + q]);
                const half2 dA0 = half2(fast::exp2(dt * a2p[2 * q])), dA1 = half2(fast::exp2(dt * a2p[2 * q + 1]));
                h2[2 * q] = fma(dA0, h2[2 * q], Bq.xy);
                h2[2 * q + 1] = fma(dA1, h2[2 * q + 1], Bq.zw);
                y2 = fma(Cq.xy, h2[2 * q], y2);
                y2 = fma(Cq.zw, h2[2 * q + 1], y2);
            }
            float y = float(y2.x) + float(y2.y);
            y = fma(u[k], Dd, y);
            const float zv = float(xb[k * RU_DI + d]);
            y *= zv / (1.0f + fast::exp(-zv));
            xb[k * RU_DI + d] = half(y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(p.flags & 8)) {   // out: 8 simdgroups = 2 row halves x 4 column groups of 16
            constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
            matmul2d<dsc, execution_simdgroup> op;
            const uint r0 = (sg / 4) * 16, c0 = (sg % 4) * 16;
            tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb + r0 * RU_DI, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
            tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
            auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                const uint k = r0 + idx[1];
                if (k >= nvalid) continue;
                const uint l = blk * M2_R + k, pos = dir ? L - 1 - l : l;
                Pd[(row0 + ulong(pos) * p.seq_stride) * RU_C + c0 + idx[0]] = cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// x += LayerNorm(P_fw + P_bw + Wxsum x + b_op); 8 tokens per threadgroup, x rows staged; wxsT [k][c] coalesced
kernel void ru_ln_combine2(device float *x [[buffer(0)]], device const float *P [[buffer(1)]], device const float *wxsT [[buffer(2)]],
                           device const float *bop [[buffer(3)]], device const float *lnw [[buffer(4)]], device const float *lnb [[buffer(5)]],
                           constant RuMambaP &p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[8][64];
    const ulong rows = ulong(p.nseq) * p.L;
    const ulong row = ulong(tg) * 8 + sg;
    const bool ok = row < rows;
    device float *xr = x + min(row, rows - 1) * RU_C;
    const float x0 = xr[lane], x1 = xr[lane + 32];
    xs[sg][lane] = x0; xs[sg][lane + 32] = x1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!ok) return;
    float a0 = P[row * RU_C + lane] + P[(rows + row) * RU_C + lane] + bop[lane];
    float a1 = P[row * RU_C + lane + 32] + P[(rows + row) * RU_C + lane + 32] + bop[lane + 32];
    for (uint k = 0; k < 64; ++k) {
        const float xv = xs[sg][k];
        a0 = fma(wxsT[k * RU_C + lane], xv, a0);
        a1 = fma(wxsT[k * RU_C + lane + 32], xv, a1);
    }
    const float mean = simd_sum(a0 + a1) / 64.0f;
    const float d0 = a0 - mean, d1 = a1 - mean;
    const float var = simd_sum(d0 * d0 + d1 * d1) / 64.0f;
    const float rstd = 1.0f / precise::sqrt(var + 1e-5f);
    xr[lane] = x0 + fma(d0 * rstd, lnw[lane], lnb[lane]);
    xr[lane + 32] = x1 + fma(d1 * rstd, lnw[lane + 32], lnb[lane + 32]);
}

// ---------------------------------------------------------------- warp-specialised Mamba (8-position blocks, 512 threads)
// simdgroups 8..15 (producer): front of block t (x tile, in_proj x, conv -> u, x_proj, in_proj z) and back of block t-2
// (out projection, x Wxsum, LayerNorm + residual); simdgroups 0..7 (consumer): conv -> u and the selective scan of
// block t-1. Five uniform barriers per tick; buffers double-buffered by block parity where both roles touch them.
#define W6_R 8
kernel void ru_mamba6(device float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *Pf [[buffer(2)]],
                      device half *wxsTh [[buffer(3)]], device const float *bop [[buffer(4)]], device const float *lnw [[buffer(5)]],
                      device const float *lnb [[buffer(6)]], constant RuMambaP &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half XT[2][W6_R * RU_C];
    threadgroup half XP[W6_R * RU_DI];
    threadgroup half U[W6_R * RU_DI];
    threadgroup float DBL[2][W6_R * RU_XP];
    threadgroup half Z[W6_R * RU_DI];
    threadgroup bfloat Y[2][W6_R * RU_DI];
    threadgroup float PRE[W6_R * RU_C];
    const bool prod = sg >= 8;
    const uint psg = sg - 8, ch = prod ? tid - 256 : tid;   // channel owned in conv / scan
    const uint seq = tg.x, L = p.L;
    const ulong row0 = ulong(seq) * p.base_stride;
    const uint nb = (L + W6_R - 1) / W6_R;
    for (uint dir = 0; dir < 2; ++dir) {
        device const uchar *w = wts + ulong(dir) * MW_SIZE;
        device half *w_in = (device half *)(w + MW_WIN);
        device half *w_x = (device half *)(w + MW_WX);
        device half *w_comb = (device half *)(w + MW_WCOMB);
        const float4 cw = *(device const float4 *)(w + MW_CONVW + ch * 16);
        const float cb = ((device const float *)(w + MW_CONVB))[ch];
        const float4 wdt = *(device const float4 *)(w + MW_WDT + ch * 16);
        const float bdt = ((device const float *)(w + MW_BDT))[ch], Dd = ((device const float *)(w + MW_D))[ch];
        float a2d[RU_DS], h[RU_DS];
        for (uint n = 0; n < RU_DS; ++n) { h[n] = 0.0f; a2d[n] = ((device const float *)(w + MW_A2))[ch * RU_DS + n]; }
        float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
        float u[W6_R], zr[W6_R];
        for (uint t = 0; t < nb + 2; ++t) {
            const int bf = int(t), bc = int(t) - 1, bb = int(t) - 2;
            const bool front = bf < int(nb), cons = bc >= 0 && bc < int(nb), back = bb >= 0;
            const uint nv_c = cons ? min(uint(W6_R), L - uint(bc) * W6_R) : 0u;
            const uint nv_b = back ? min(uint(W6_R), L - uint(bb) * W6_R) : 0u;
            const uint nv_f = front ? min(uint(W6_R), L - uint(bf) * W6_R) : 0u;
            // ---- phase 1: producer back(bb) matmuls | consumer conv of bc + z to registers + scan 0..1
            constexpr auto dsc_out = matmul2d_descriptor(W6_R, 16, 256);
            matmul2d<dsc_out, execution_simdgroup> op_out;
            constexpr auto dsc_wx = matmul2d_descriptor(W6_R, 16, 64);
            matmul2d<dsc_wx, execution_simdgroup> op_wx;
            tensor<threadgroup half, extents<int32_t, 64, W6_R>, tensor_inline> Awx(XT[(t + 2) & 1], extents<int32_t, 64, W6_R>(), array<int32_t, 2>{1, 64});
            tensor<device half, extents<int32_t, 16, 64>, tensor_inline> Bwx(wxsTh + (psg & 3) * 16, extents<int32_t, 16, 64>(), array<int32_t, 2>{1, 64});
            auto wT = op_wx.template get_destination_cooperative_tensor<decltype(Awx), decltype(Bwx), float>();
            if (prod) {
                if (back && psg < 4) {
                    const uint c0 = psg * 16;
                    tensor<threadgroup bfloat, extents<int32_t, 256, W6_R>, tensor_inline> A(Y[bb & 1], extents<int32_t, 256, W6_R>(), array<int32_t, 2>{1, RU_DI});
                    tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
                    auto cT = op_out.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
                    op_out.run(A, B, cT);
                    #pragma unroll
                    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                        if (!cT.is_valid_element(i)) continue;
                        auto idx = cT.get_multidimensional_index(i);
                        const uint kk = idx[1];
                        if (dir == 0) {
                            if (kk < nv_b) Pf[(row0 + ulong(uint(bb) * W6_R + kk) * p.seq_stride) * RU_C + c0 + idx[0]] = cT[i];
                        } else PRE[kk * RU_C + c0 + idx[0]] = cT[i];
                    }
                } else if (back && dir == 1) op_wx.run(Awx, Bwx, wT);
            } else if (cons) {
                #pragma unroll
                for (uint k = 0; k < W6_R; ++k) {
                    const float xv = float(XP[k * RU_DI + ch]);
                    const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
                    hx0 = hx1; hx1 = hx2; hx2 = xv;
                    u[k] = cv / (1.0f + fast::exp(-cv));
                    zr[k] = float(Z[k * RU_DI + ch]);
                }
            }
#define W6_SCAN(K0)                                                                                              \
            if (!prod && cons) {                                                                                 \
                _Pragma("unroll")                                                                                \
                for (uint k = K0; k < K0 + 2; ++k) {                                                             \
                    if (k >= nv_c) break;                                                                        \
                    threadgroup const float4 *r = (threadgroup const float4 *)(DBL[bc & 1] + k * RU_XP);         \
                    const float4 dr = r[0];                                                                      \
                    float dt = fma(dr.x, wdt.x, fma(dr.y, wdt.y, fma(dr.z, wdt.z, fma(dr.w, wdt.w, bdt))));      \
                    dt = dt > 20.0f ? dt : fast::log(1.0f + fast::exp(dt));                                      \
                    const float dtu = dt * u[k];                                                                 \
                    float y = 0.0f;                                                                              \
                    _Pragma("unroll")                                                                            \
                    for (uint q = 0; q < 4; ++q) {                                                               \
                        const float4 Bq = r[1 + q], Cq = r[5 + q];                                               \
                        _Pragma("unroll")                                                                        \
                        for (uint j = 0; j < 4; ++j) {                                                           \
                            const uint n = q * 4 + j;                                                            \
                            const float dA = fast::exp2(dt * a2d[n]);                                            \
                            h[n] = fma(dA, h[n], dtu * Bq[j]);                                                   \
                            y = fma(Cq[j], h[n], y);                                                             \
                        }                                                                                        \
                    }                                                                                            \
                    y = fma(u[k], Dd, y);                                                                        \
                    y *= zr[k] / (1.0f + fast::exp(-zr[k]));                                                     \
                    Y[bc & 1][k * RU_DI + ch] = bfloat(y);                                                       \
                }                                                                                                \
            }
            W6_SCAN(0)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // ---- phase 2: producer adds x Wxsum into PRE, loads x tile of bf | consumer scan 2..3
            if (prod) {
                if (back && dir == 1 && psg >= 4) {
                    const uint c0 = (psg & 3) * 16;
                    #pragma unroll
                    for (uint16_t i = 0; i < wT.get_capacity(); ++i) {
                        if (!wT.is_valid_element(i)) continue;
                        auto idx = wT.get_multidimensional_index(i);
                        PRE[idx[1] * RU_C + c0 + idx[0]] += wT[i];
                    }
                }
                if (front) {
                    for (uint e = tid - 256; e < W6_R * RU_C / 4; e += 256) {
                        const uint k = e >> 4, c4 = e & 15;
                        float4 v = 0.0f;
                        if (k < nv_f) {
                            const uint l = uint(bf) * W6_R + k, pos = dir ? L - 1 - l : l;
                            v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4);
                        }
                        *(threadgroup half4 *)(XT[bf & 1] + k * RU_C + c4 * 4) = half4(v);
                    }
                }
            }
            W6_SCAN(2)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // ---- phase 3: producer LayerNorm of bb (backward), in_proj x of bf | consumer scan 4..5
            if (prod) {
                if (back && dir == 1 && psg < nv_b) {
                    const uint kk = psg, l = uint(bb) * W6_R + kk, pos = L - 1 - l;
                    const ulong row = row0 + ulong(pos) * p.seq_stride;
                    const float a0 = PRE[kk * RU_C + lane] + Pf[row * RU_C + lane] + bop[lane];
                    const float a1 = PRE[kk * RU_C + lane + 32] + Pf[row * RU_C + lane + 32] + bop[lane + 32];
                    const float mean = simd_sum(a0 + a1) / 64.0f;
                    const float d0 = a0 - mean, d1 = a1 - mean;
                    const float rstd = 1.0f / precise::sqrt(simd_sum(d0 * d0 + d1 * d1) / 64.0f + 1e-5f);
                    device float *xr = x + row * RU_C;
                    xr[lane] += fma(d0 * rstd, lnw[lane], lnb[lane]);
                    xr[lane + 32] += fma(d1 * rstd, lnw[lane + 32], lnb[lane + 32]);
                }
                if (front) {
                    constexpr auto dsc = matmul2d_descriptor(W6_R, 32, 64);
                    matmul2d<dsc, execution_simdgroup> op;
                    tensor<threadgroup half, extents<int32_t, 64, W6_R>, tensor_inline> A(XT[bf & 1], extents<int32_t, 64, W6_R>(), array<int32_t, 2>{1, 64});
                    tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + psg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
                    auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
                    op.run(A, B, cT);
                    #pragma unroll
                    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                        if (!cT.is_valid_element(i)) continue;
                        auto idx = cT.get_multidimensional_index(i);
                        XP[idx[1] * RU_DI + psg * 32 + idx[0]] = half(cT[i]);
                    }
                }
            }
            W6_SCAN(4)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // ---- phase 4: producer conv of bf -> U | consumer scan 6..7
            if (prod && front) {
                #pragma unroll
                for (uint k = 0; k < W6_R; ++k) {
                    const float xv = float(XP[k * RU_DI + ch]);
                    const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
                    hx0 = hx1; hx1 = hx2; hx2 = xv;
                    U[k * RU_DI + ch] = half(cv / (1.0f + fast::exp(-cv)));
                }
            }
            W6_SCAN(6)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // ---- phase 5: producer x_proj (U -> DBL[bf]) and in_proj z (-> Z) | consumer idle
            if (prod && front) {
                if (psg < 3) {
                    constexpr auto dsc = matmul2d_descriptor(W6_R, 16, 256);
                    matmul2d<dsc, execution_simdgroup> op;
                    tensor<threadgroup half, extents<int32_t, 256, W6_R>, tensor_inline> A(U, extents<int32_t, 256, W6_R>(), array<int32_t, 2>{1, RU_DI});
                    tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + psg * 16, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
                    auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
                    op.run(A, B, cT);
                    #pragma unroll
                    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                        if (!cT.is_valid_element(i)) continue;
                        auto idx = cT.get_multidimensional_index(i);
                        DBL[bf & 1][idx[1] * RU_XP + psg * 16 + idx[0]] = cT[i];
                    }
                }
                constexpr auto dsz = matmul2d_descriptor(W6_R, 32, 64);
                matmul2d<dsz, execution_simdgroup> opz;
                tensor<threadgroup half, extents<int32_t, 64, W6_R>, tensor_inline> A(XT[bf & 1], extents<int32_t, 64, W6_R>(), array<int32_t, 2>{1, 64});
                tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + 256 + psg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
                auto zT = opz.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
                opz.run(A, B, zT);
                #pragma unroll
                for (uint16_t i = 0; i < zT.get_capacity(); ++i) {
                    if (!zT.is_valid_element(i)) continue;
                    auto idx = zT.get_multidimensional_index(i);
                    Z[idx[1] * RU_DI + psg * 32 + idx[0]] = half(zT[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

// ---------------------------------------------------------------- STFT / iSTFT as fp32 GEMMs against DFT bases
kernel void ru_frames(device const float *audio [[buffer(0)]], device const float *win [[buffer(1)]], device float *fr [[buffer(2)]],
                      constant RuStftP &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint k = gid.x, t = gid.y;
    if (k >= RU_NFFT || t >= p.frames) return;
    int n = int(t) * RU_HOP - RU_NFFT / 2 + int(k);
    if (n < 0) n = -n;
    if (n >= int(p.len)) n = 2 * (int(p.len) - 1) - n;
    fr[ulong(t) * RU_NFFT + k] = audio[n] * win[k];
}
kernel void ru_gemm_f32(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *C [[buffer(2)]],
                        constant GemmP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(p.N, p.K), array<int32_t, 2>{1, int(p.ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(p.N, p.M), array<int32_t, 2>{1, int(p.ldc)});
    constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int(tg.y) * 64); auto mB = tB.slice(int(tg.x) * 64, 0); auto mC = tC.slice(int(tg.x) * 64, int(tg.y) * 64);
    op.run(mA, mB, mC);
}
// spectrum [frames][2F] (re, im) -> features (log1p |X|, angle X)
kernel void ru_magpha(device const float2 *X [[buffer(0)]], device float2 *feat [[buffer(1)]], constant RuStftP &p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint f = gid.x, t = gid.y;
    if (f >= RU_F || t >= p.frames) return;
    const float2 z = X[ulong(t) * RU_F + f];
    feat[t * p.W + f] = float2(log1p_acc(precise::sqrt(z.x * z.x + z.y * z.y)), precise::atan2(z.y, z.x));
}
// sweep guard + expm1(relu(amp)) + polar -> spectrum [frames][2F]
kernel void ru_spec(device const float *amp [[buffer(0)]], device const float *pha [[buffer(1)]], device float2 *X [[buffer(2)]],
                    constant RuOutP &p [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint zc[8];
    uint zeros = 0;
    for (uint k = tid; k < RU_F; k += 256) zeros += amp[ulong(t) * RU_F + k] <= 0.0f ? 1u : 0u;
    zeros = simd_sum(zeros);
    if (lane == 0) zc[sg] = zeros;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0;
    for (uint i = 0; i < 8; ++i) tot += zc[i];
    const bool kill = float(tot) / float(RU_F) > 0.5f;
    for (uint k = tid; k < RU_F; k += 256) {
        const float a = kill ? 0.0f : amp[ulong(t) * RU_F + k];
        const float m = expm1_acc(max(a, 0.0f)), ph = pha[ulong(t) * RU_F + k];
        X[ulong(t) * RU_F + k] = float2(m * precise::cos(ph), m * precise::sin(ph));
    }
}

// ---------------------------------------------------------------- ping-pong Mamba: two 256-thread teams per threadgroup
// Each team runs one sequence (both directions) through the same 11-phase block program; team 1 runs OFF phases behind
// team 0 so one team's scan quarters overlap the other team's matmul phases. Math identical to ru_mamba5.
template <int OFF>
kernel void ru_mamba7(device float *x [[buffer(0)]], device const uchar *wts [[buffer(1)]], device float *Pf [[buffer(2)]],
                      device half *wxsTh [[buffer(3)]], device const float *bop [[buffer(4)]], device const float *lnw [[buffer(5)]],
                      device const float *lnb [[buffer(6)]], constant RuMambaP &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sgg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half XT[2][16 * RU_C];
    threadgroup half XB[2][16 * RU_DI];
    threadgroup float DP[2][16 * RU_C];
    const uint team = sgg >> 3, sg = sgg & 7, d = tid & 255;
    const uint seq = tg.x * 2 + team, L = p.L;
    const bool live = seq < p.nseq;
    threadgroup half *xt = XT[team];
    threadgroup half *xb = XB[team];
    threadgroup bfloat *yb = (threadgroup bfloat *)XB[team];
    threadgroup float *dbl = DP[team];
    threadgroup float *pre = DP[team];
    const ulong row0 = ulong(live ? seq : 0) * p.base_stride;
    const uint nb = (L + 15) / 16;
    const uint PB = 11, PD = 2 + PB * nb, PT = 2 * PD;
    // per-team state
    float h[RU_DS], a2d[RU_DS], u[16];
    float4 cw = 0.0f, wdt = 0.0f;
    float cb = 0.0f, bdt = 0.0f, Dd = 0.0f, hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
    device const uchar *w = wts;
    constexpr auto dsc_wx = matmul2d_descriptor(16, 16, 64);
    matmul2d<dsc_wx, execution_simdgroup> op_wx;
    tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline> Awx(xt, extents<int32_t, 64, 16>(), array<int32_t, 2>{1, 64});
    tensor<device half, extents<int32_t, 16, 64>, tensor_inline> Bwx(wxsTh + (sg & 3) * 16, extents<int32_t, 16, 64>(), array<int32_t, 2>{1, 64});
    auto wT = op_wx.template get_destination_cooperative_tensor<decltype(Awx), decltype(Bwx), float>();
    for (uint phi = 0; phi < PT + OFF; ++phi) {
        const int pi = int(phi) - int(team * OFF);
        if (live && pi >= 0 && pi < int(PT)) {
            const uint dir = uint(pi) / PD, r = uint(pi) % PD;
            if (r == 0 || r == PD - 1) {
                if (r == 0) {   // direction init: registers + first x tile
                    w = wts + ulong(dir) * MW_SIZE;
                    for (uint n = 0; n < RU_DS; ++n) { h[n] = 0.0f; a2d[n] = ((device const float *)(w + MW_A2))[d * RU_DS + n]; }
                    cw = *(device const float4 *)(w + MW_CONVW + d * 16);
                    wdt = *(device const float4 *)(w + MW_WDT + d * 16);
                    cb = ((device const float *)(w + MW_CONVB))[d]; bdt = ((device const float *)(w + MW_BDT))[d]; Dd = ((device const float *)(w + MW_D))[d];
                    hx0 = hx1 = hx2 = 0.0f;
                    for (uint e = d; e < 16 * RU_C / 4; e += 256) {
                        const uint k = e >> 4, c4 = e & 15;
                        float4 v = 0.0f;
                        if (k < min(16u, L)) { const uint pos = dir ? L - 1 - k : k; v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4); }
                        *(threadgroup half4 *)(xt + k * RU_C + c4 * 4) = half4(v);
                    }
                }
            } else {
                const uint blk = (r - 1) / PB, ph = (r - 1) % PB;
                const uint nvalid = min(16u, L - blk * 16);
                device half *w_in = (device half *)(w + MW_WIN);
                device half *w_x = (device half *)(w + MW_WX);
                device half *w_comb = (device half *)(w + MW_WCOMB);
                if (ph == 0 || ph == 3) {   // in_proj x part (ph 0) / z part (ph 3), 8 simdgroups x 32 columns
                    constexpr auto dsc = matmul2d_descriptor(16, 32, 64);
                    matmul2d<dsc, execution_simdgroup> op;
                    tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline> A(xt, extents<int32_t, 64, 16>(), array<int32_t, 2>{1, 64});
                    tensor<device half, extents<int32_t, 32, 64>, tensor_inline> B(w_in + (ph == 3 ? 256 : 0) + sg * 32, extents<int32_t, 32, 64>(), array<int32_t, 2>{1, 512});
                    auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
                    op.run(A, B, cT);
                    #pragma unroll
                    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                        if (!cT.is_valid_element(i)) continue;
                        auto idx = cT.get_multidimensional_index(i);
                        xb[idx[1] * RU_DI + sg * 32 + idx[0]] = half(cT[i]);
                    }
                } else if (ph == 1) {       // conv + SiLU
                    #pragma unroll
                    for (uint k = 0; k < 16; ++k) {
                        const float xv = float(xb[k * RU_DI + d]);
                        const float cv = fma(cw.x, hx0, fma(cw.y, hx1, fma(cw.z, hx2, fma(cw.w, xv, cb))));
                        hx0 = hx1; hx1 = hx2; hx2 = xv;
                        u[k] = cv / (1.0f + fast::exp(-cv));
                        xb[k * RU_DI + d] = half(u[k]);
                    }
                } else if (ph == 2) {       // x_proj on simdgroups 0..2
                    if (sg < 3) {
                        constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
                        matmul2d<dsc, execution_simdgroup> op;
                        tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline> A(xb, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
                        tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_x + sg * 16, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, RU_XP});
                        auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
                        op.run(A, B, cT);
                        #pragma unroll
                        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                            if (!cT.is_valid_element(i)) continue;
                            auto idx = cT.get_multidimensional_index(i);
                            dbl[idx[1] * RU_XP + sg * 16 + idx[0]] = cT[i];
                        }
                    }
                } else if (ph >= 4 && ph <= 7) {   // scan quarter (static indices keep u[] in registers)
#define PP_SCANQ(K0)                                                                                             \
                    _Pragma("unroll")                                                                            \
                    for (uint kk = 0; kk < 4; ++kk) {                                                            \
                        const uint k = K0 + kk;                                                                  \
                        if (k >= nvalid) break;                                                                  \
                        threadgroup const float4 *rr = (threadgroup const float4 *)(dbl + k * RU_XP);            \
                        const float4 dr = rr[0];                                                                 \
                        float dt = fma(dr.x, wdt.x, fma(dr.y, wdt.y, fma(dr.z, wdt.z, fma(dr.w, wdt.w, bdt))));  \
                        dt = dt > 20.0f ? dt : fast::log(1.0f + fast::exp(dt));                                  \
                        const float dtu = dt * u[k];                                                             \
                        float4 y4 = 0.0f;                                                                        \
                        _Pragma("unroll")                                                                        \
                        for (uint q = 0; q < 4; ++q) {                                                           \
                            const float4 Bq = rr[1 + q], Cq = rr[5 + q];                                         \
                            _Pragma("unroll")                                                                    \
                            for (uint j = 0; j < 4; ++j) {                                                       \
                                const uint n = q * 4 + j;                                                        \
                                const float dA = fast::exp2(dt * a2d[n]);                                        \
                                h[n] = fma(dA, h[n], dtu * Bq[j]);                                               \
                                y4[j] = fma(Cq[j], h[n], y4[j]);                                                 \
                            }                                                                                    \
                        }                                                                                        \
                        float y = (y4.x + y4.y) + (y4.z + y4.w);                                                 \
                        y = fma(u[k], Dd, y);                                                                    \
                        const float zv = float(xb[k * RU_DI + d]);                                               \
                        y *= zv / (1.0f + fast::exp(-zv));                                                       \
                        yb[k * RU_DI + d] = bfloat(y);                                                           \
                    }
                    if (ph == 4) { PP_SCANQ(0) } else if (ph == 5) { PP_SCANQ(4) } else if (ph == 6) { PP_SCANQ(8) } else { PP_SCANQ(12) }
                } else if (ph == 8) {       // out projection (sg 0..3) and x Wxsum (sg 4..7, backward)
                    if (sg < 4) {
                        constexpr auto dsc = matmul2d_descriptor(16, 16, 256);
                        matmul2d<dsc, execution_simdgroup> op;
                        const uint c0 = sg * 16;
                        tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline> A(yb, extents<int32_t, 256, 16>(), array<int32_t, 2>{1, RU_DI});
                        tensor<device half, extents<int32_t, 16, 256>, tensor_inline> B(w_comb + c0, extents<int32_t, 16, 256>(), array<int32_t, 2>{1, 64});
                        auto cT = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
                        op.run(A, B, cT);
                        #pragma unroll
                        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                            if (!cT.is_valid_element(i)) continue;
                            auto idx = cT.get_multidimensional_index(i);
                            const uint kk = idx[1];
                            if (dir == 0) {
                                if (kk < nvalid) Pf[(row0 + ulong(blk * 16 + kk) * p.seq_stride) * RU_C + c0 + idx[0]] = cT[i];
                            } else pre[kk * RU_C + c0 + idx[0]] = cT[i];
                        }
                    } else if (dir == 1) op_wx.run(Awx, Bwx, wT);
                } else if (ph == 9) {       // add x Wxsum into pre (backward)
                    if (dir == 1 && sg >= 4) {
                        const uint c0 = (sg & 3) * 16;
                        #pragma unroll
                        for (uint16_t i = 0; i < wT.get_capacity(); ++i) {
                            if (!wT.is_valid_element(i)) continue;
                            auto idx = wT.get_multidimensional_index(i);
                            pre[idx[1] * RU_C + c0 + idx[0]] += wT[i];
                        }
                    }
                } else {                    // ph 10: LayerNorm + residual (backward), then load the next x tile
                    if (dir == 1) {
                        for (uint q = 0; q < 2; ++q) {
                            const uint kk = sg * 2 + q;
                            if (kk >= nvalid) continue;
                            const uint l = blk * 16 + kk, pos = L - 1 - l;
                            const ulong row = row0 + ulong(pos) * p.seq_stride;
                            const float a0 = pre[kk * RU_C + lane] + Pf[row * RU_C + lane] + bop[lane];
                            const float a1 = pre[kk * RU_C + lane + 32] + Pf[row * RU_C + lane + 32] + bop[lane + 32];
                            const float mean = simd_sum(a0 + a1) / 64.0f;
                            const float d0 = a0 - mean, d1 = a1 - mean;
                            const float rstd = 1.0f / precise::sqrt(simd_sum(d0 * d0 + d1 * d1) / 64.0f + 1e-5f);
                            device float *xr = x + row * RU_C;
                            xr[lane] += fma(d0 * rstd, lnw[lane], lnb[lane]);
                            xr[lane + 32] += fma(d1 * rstd, lnw[lane + 32], lnb[lane + 32]);
                        }
                    }
                    if (blk + 1 < nb) {
                        const uint nb1 = blk + 1, nv1 = min(16u, L - nb1 * 16);
                        for (uint e = d; e < 16 * RU_C / 4; e += 256) {
                            const uint k = e >> 4, c4 = e & 15;
                            float4 v = 0.0f;
                            if (k < nv1) { const uint l = nb1 * 16 + k, pos = dir ? L - 1 - l : l; v = *(device const float4 *)(x + (row0 + ulong(pos) * p.seq_stride) * RU_C + c4 * 4); }
                            *(threadgroup half4 *)(xt + k * RU_C + c4 * 4) = half4(v);
                        }
                    }
                }
            }
        }
        // device fence only where either team just finished a direction (forward Pf -> backward LN)
        const int p0 = int(phi), p1 = int(phi) - int(OFF);
        const bool fence = (p0 >= 0 && p0 < int(PT) && uint(p0) % PD == PD - 1) || (p1 >= 0 && p1 < int(PT) && uint(p1) % PD == PD - 1);
        if (fence) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("ru_mamba7_o5")]] kernel void ru_mamba7<5>(device float *, device const uchar *, device float *, device half *, device const float *, device const float *, device const float *, constant RuMambaP &, uint2, uint, uint, uint);
template [[host_name("ru_mamba7_o6")]] kernel void ru_mamba7<6>(device float *, device const uchar *, device float *, device half *, device const float *, device const float *, device const float *, constant RuMambaP &, uint2, uint, uint, uint);
template [[host_name("ru_mamba7_o7")]] kernel void ru_mamba7<7>(device float *, device const uchar *, device float *, device half *, device const float *, device const float *, device const float *, constant RuMambaP &, uint2, uint, uint, uint);
template [[host_name("ru_mamba7_o0")]] kernel void ru_mamba7<0>(device float *, device const uchar *, device float *, device half *, device const float *, device const float *, device const float *, constant RuMambaP &, uint2, uint, uint, uint);
