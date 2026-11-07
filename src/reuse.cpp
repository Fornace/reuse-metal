#include "reuse.h"
#include "safetensors.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {
uint16_t f2h(float f) { _Float16 x = (_Float16)f; uint16_t h; std::memcpy(&h, &x, 2); return h; }
uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
constexpr uint32_t kHalo = RU_HALO, kRowsPerGroup = 4;
constexpr uint32_t kMaxFrames = 1 + ReUse::kChunk / RU_HOP;          // 2005
constexpr uint32_t kH = kMaxFrames + 2, kW = RU_F + 2, kWp = kW + 2;  // 2007 x 885 (+halo cols)
constexpr uint32_t kT2 = (kH - 1) / 4 + 1, kF2 = (kW - 3) / 2 + 1;   // 502 x 442
constexpr uint32_t kWpm = kF2 + 2;
size_t map_bytes(uint32_t H, uint32_t Wp) { return size_t(H + 2 * kHalo + 1) * Wp * RU_C * 2; }
}  // namespace

ReUse::ReUse(Gpu &g, const std::string &path) : g_(g) {
    SafeTensors w(path);
    auto f32buf = [&](const std::string &name, int64_t n) { Buf b = g.alloc(size_t(n) * 4); std::memcpy(b.ptr(), w.f32(name, n), size_t(n) * 4); return b; };
    auto norm = [&](const std::string &pre) { return Norm{f32buf(pre + ".1.weight", RU_C), f32buf(pre + ".1.bias", RU_C), f32buf(pre + ".2.weight", RU_C)}; };
    // conv weight [co][ci][kh][kw] -> per (tap, segment): [ci 64][co] half; taps ordered kh * kw_n + kw
    auto conv_pack = [&](const std::string &name, uint32_t co_n, uint32_t ci_n, uint32_t kh_n, uint32_t kw_n) {
        const float *src = w.f32(name, int64_t(co_n) * ci_n * kh_n * kw_n);
        Buf b = g.alloc(size_t(co_n) * ci_n * kh_n * kw_n * 2);
        uint16_t *d = b.as<uint16_t>();
        for (uint32_t co = 0; co < co_n; ++co)
            for (uint32_t ci = 0; ci < ci_n; ++ci)
                for (uint32_t i = 0; i < kh_n; ++i)
                    for (uint32_t j = 0; j < kw_n; ++j)
                        d[(size_t(i * kw_n + j) * ci_n + ci) * co_n + co] = f2h(src[((size_t(co) * ci_n + ci) * kh_n + i) * kw_n + j]);
        return b;
    };
    auto dense = [&](const std::string &pre) {
        Dense d;
        for (int i = 0; i < 4; ++i) {
            const std::string p = pre + ".dense_block." + std::to_string(i);
            d.w[i] = conv_pack(p + ".0.weight", RU_C, RU_C * (i + 1), 3, 3);
            d.b[i] = f32buf(p + ".0.bias", RU_C);
            d.n[i] = norm(p);
        }
        return d;
    };

    win_ = g.alloc(RU_NFFT * 4);
    tw_ = g.alloc(RU_NFFT * 8);
    for (int k = 0; k < RU_NFFT; ++k) {
        win_.as<float>()[k] = float(0.5 - 0.5 * std::cos(2.0 * M_PI * k / RU_NFFT));
        tw_.as<float>()[2 * k] = float(std::cos(2.0 * M_PI * k / RU_NFFT));
        tw_.as<float>()[2 * k + 1] = float(-std::sin(2.0 * M_PI * k / RU_NFFT));
    }
    // DFT bases (double, rounded once): forward [k][2f] = (cos, -sin)(2 pi f k / N); inverse [2f + c][n] = c2r weight
    // (1, 2, ..., 2, 1)/N times (cos, -sin)(2 pi f n / N) times the window (imaginary DC and Nyquist rows zero)
    bfwd_ = g.alloc(size_t(RU_NFFT) * 2 * RU_F * 4);
    binv_ = g.alloc(size_t(2) * RU_F * RU_NFFT * 4);
    for (int k = 0; k < RU_NFFT; ++k)
        for (int f = 0; f < RU_F; ++f) {
            const double a = 2.0 * M_PI * double((long(f) * k) % RU_NFFT) / RU_NFFT;
            bfwd_.as<float>()[size_t(k) * 2 * RU_F + 2 * f] = float(std::cos(a));
            bfwd_.as<float>()[size_t(k) * 2 * RU_F + 2 * f + 1] = float(-std::sin(a));
            const double wf = (f == 0 || f == RU_F - 1) ? 1.0 : 2.0, wk = 0.5 - 0.5 * std::cos(2.0 * M_PI * k / RU_NFFT);
            binv_.as<float>()[size_t(2 * f) * RU_NFFT + k] = float(wf * std::cos(a) / RU_NFFT * wk);
            binv_.as<float>()[size_t(2 * f + 1) * RU_NFFT + k] = (f == 0 || f == RU_F - 1) ? 0.0f : float(-wf * std::sin(a) / RU_NFFT * wk);
        }
    c1w_ = f32buf("dense_encoder.dense_conv_1.0.weight", RU_C * 2);
    c1b_ = f32buf("dense_encoder.dense_conv_1.0.bias", RU_C);
    c1n_ = norm("dense_encoder.dense_conv_1");
    enc_ = dense("dense_encoder.dense_block");
    c2w_ = conv_pack("dense_encoder.dense_conv_2.0.weight", RU_C, RU_C, 1, 3);
    c2b_ = f32buf("dense_encoder.dense_conv_2.0.bias", RU_C);
    c2n_ = norm("dense_encoder.dense_conv_2");

    const double log2e = 1.4426950408889634;
    for (int blk = 0; blk < 30; ++blk)
        for (int m = 0; m < 2; ++m) {
            const std::string pre = "TSMamba." + std::to_string(blk) + (m == 0 ? ".time_mamba" : ".freq_mamba");
            const float *wop = w.f32(pre + ".output_proj.weight", 64 * 128);
            Buf mw = g.alloc(2 * 150528);
            for (int dir = 0; dir < 2; ++dir) {
                const std::string q = pre + (dir == 0 ? ".forward_blocks" : ".backward_blocks");
                uint8_t *base = static_cast<uint8_t *>(mw.ptr()) + dir * 150528;
                uint16_t *win = reinterpret_cast<uint16_t *>(base + 0);
                const float *inw = w.f32(q + ".in_proj.weight", 512 * 64);
                for (int n = 0; n < 512; ++n) for (int k = 0; k < 64; ++k) win[k * 512 + n] = f2h(inw[n * 64 + k]);
                const float *cw = w.f32(q + ".conv1d.weight", 256 * 4);
                std::memcpy(base + 65536, cw, 256 * 4 * 4);
                std::memcpy(base + 69632, w.f32(q + ".conv1d.bias", 256), 1024);
                uint16_t *wx = reinterpret_cast<uint16_t *>(base + 70656);
                const float *xp = w.f32(q + ".x_proj.weight", 36 * 256);
                for (int k = 0; k < 256; ++k) for (int n = 0; n < RU_XP; ++n) wx[k * RU_XP + n] = n < 36 ? f2h(xp[n * 256 + k]) : 0;
                std::memcpy(base + 95232, w.f32(q + ".dt_proj.weight", 256 * 4), 4096);
                std::memcpy(base + 99328, w.f32(q + ".dt_proj.bias", 256), 1024);
                float *a2 = reinterpret_cast<float *>(base + 100352);
                const float *alog = w.f32(q + ".A_log", 256 * 16);
                for (int i = 0; i < 256 * 16; ++i) a2[i] = float(-std::exp(double(alog[i])) * log2e);
                std::memcpy(base + 116736, w.f32(q + ".D", 256), 1024);
                // w_comb[k][n] = sum_j W_op[n][dir*64 + j] * W_out[j][k]
                const float *wout = w.f32(q + ".out_proj.weight", 64 * 256);
                uint16_t *wc = reinterpret_cast<uint16_t *>(base + 117760);
                for (int k = 0; k < 256; ++k)
                    for (int n = 0; n < 64; ++n) {
                        double s = 0;
                        for (int j = 0; j < 64; ++j) s += double(wop[n * 128 + dir * 64 + j]) * wout[j * 256 + k];
                        wc[k * 64 + n] = f2h(float(s));
                    }
            }
            mamba_w_[blk][m] = mw;
            Buf xs = g.alloc(64 * 64 * 4);
            for (int n = 0; n < 64; ++n) for (int k = 0; k < 64; ++k) xs.as<float>()[n * 64 + k] = wop[n * 128 + k] + wop[n * 128 + 64 + k];
            wxs_[blk][m] = xs;
            Buf xt = g.alloc(64 * 64 * 4);
            for (int n = 0; n < 64; ++n) for (int k = 0; k < 64; ++k) xt.as<float>()[k * 64 + n] = xs.as<float>()[n * 64 + k];
            wxsT_[blk][m] = xt;
            Buf xth = g.alloc(64 * 64 * 2);
            for (int i2 = 0; i2 < 64 * 64; ++i2) xth.as<uint16_t>()[i2] = f2h(xt.as<float>()[i2]);
            wxsTh_[blk][m] = xth;
            bop_[blk][m] = f32buf(pre + ".output_proj.bias", 64);
            lnw_[blk][m] = f32buf(pre + ".norm.weight", 64);
            lnb_[blk][m] = f32buf(pre + ".norm.bias", 64);
        }
    auto decoder = [&](const std::string &pre, bool phase) {
        Decoder d;
        d.dense = dense(pre + ".dense_block");
        d.up1w = conv_pack(pre + ".up_conv1.0.conv.weight", 128, RU_C, 1, 3);
        d.up1b = f32buf(pre + ".up_conv1.0.conv.bias", 128);
        d.n1 = norm(pre + ".up_conv1");
        d.up2w = conv_pack(pre + ".up_conv2.0.conv.weight", 256, RU_C, 1, 3);
        d.up2b = f32buf(pre + ".up_conv2.0.conv.bias", 256);
        d.n2 = norm(pre + ".up_conv2");
        d.headw = g.alloc(2 * RU_C * 4);
        d.headb = g.alloc(2 * 4);
        if (phase) {
            std::memcpy(d.headw.ptr(), w.f32(pre + ".phase_conv_r.weight", RU_C), RU_C * 4);
            std::memcpy(d.headw.as<float>() + RU_C, w.f32(pre + ".phase_conv_i.weight", RU_C), RU_C * 4);
            d.headb.as<float>()[0] = w.f32(pre + ".phase_conv_r.bias", 1)[0];
            d.headb.as<float>()[1] = w.f32(pre + ".phase_conv_i.bias", 1)[0];
        } else {
            std::memcpy(d.headw.ptr(), w.f32(pre + ".final_conv.weight", RU_C), RU_C * 4);
            d.headb.as<float>()[0] = w.f32(pre + ".final_conv.bias", 1)[0];
        }
        return d;
    };
    mag_ = decoder("mask_decoder", false);
    pha_ = decoder("phase_decoder", true);

    feat = g.alloc(size_t(kH) * kW * 8);
    map_in_ = g.alloc(map_bytes(kH, kWp));
    for (auto &m : map_x_) m = g.alloc(map_bytes(kH, kWp));
    trunk = g.alloc(size_t(kT2) * kF2 * RU_C * 4);
    P_ = g.alloc(size_t(2) * kT2 * kF2 * RU_C * 4);
    dec_in_ = g.alloc(map_bytes(kT2, kWpm));
    for (auto &m : dec_x_) m = g.alloc(map_bytes(kT2, kWpm));
    up_ = g.alloc(size_t(kT2 + 2) * (2 * kF2) * RU_C * 2);
    full_ = g.alloc(size_t(4 * kT2) * (2 * kF2) * RU_C * 2);
    amp = g.alloc(size_t(kMaxFrames) * RU_F * 4);
    pha = g.alloc(size_t(kMaxFrames) * RU_F * 4);
    frames_buf_ = g.alloc(size_t(kMaxFrames) * RU_NFFT * 4);
    specx_ = g.alloc(size_t(kMaxFrames + 64) * 2 * RU_F * 4);
    audio_out = g.alloc(size_t(kChunk) * 4);
    part_ = g.alloc(size_t(cdiv(4 * kT2, kRowsPerGroup) + 8) * RU_C * 16);
    ss_ = g.alloc(RU_C * 8);
    zs_ = g.alloc(size_t(2) * std::max(kT2, kF2) * 32 * RU_DI * 2);
}

void ReUse::run_norm(const Buf &x, bool half_t, const RuStatsP &sp0, const Norm &n) {
    RuStatsP sp = sp0;
    sp.rows_per_group = kRowsPerGroup;
    sp.groups = cdiv(sp.H, kRowsPerGroup);
    g_.dispatch(half_t ? "ru_stats_h" : "ru_stats_f", {x, part_}, sp, MTL::Size(sp.groups, 1, 1), MTL::Size(256, 1, 1));
    g_.barrier();
    g_.dispatch("ru_stats_final", {part_, n.gamma, n.beta, ss_}, sp, MTL::Size(RU_C, 1, 1), MTL::Size(256, 1, 1));
    g_.barrier();
    g_.dispatch(half_t ? "ru_norm_apply_h" : "ru_norm_apply_f", {x, ss_, n.alpha}, sp, MTL::Size(1, cdiv(sp.H * sp.W, 4), 1), MTL::Size(64, 4, 1));
    g_.barrier();
}

void ReUse::run_dense(const Dense &d, const Buf &in, Buf *outs, uint32_t H, uint32_t W, uint32_t Wp) {
    for (uint32_t i = 0; i < 4; ++i) {
        Buf seg[5];
        uint32_t ns = 0;
        for (int k = int(i) - 1; k >= 0; --k) seg[ns++] = outs[k];   // newest first, then the block input
        seg[ns++] = in;
        for (uint32_t k = ns; k < 5; ++k) seg[k] = in;
        g_.dispatch("ru_conv3x3", {seg[0], seg[1], seg[2], seg[3], seg[4], d.w[i], d.b[i], outs[i]}, RuConvP{H, W, Wp, kHalo, 1u << i, i + 1},
                    MTL::Size(cdiv(H * Wp, 64), 1, 1), MTL::Size(128, 1, 1));
        g_.barrier();
        run_norm(outs[i], true, RuStatsP{H, W, Wp, 1, kHalo, 0, 0}, d.n[i]);
    }
}

double ReUse::forward(const float *in, uint32_t len, std::vector<float> &out, const std::function<void(const std::string &)> &tap) {
    if (len > kChunk || len <= RU_NFFT / 2) throw std::runtime_error("RE-USE chunk length out of range");
    frames = 1 + len / RU_HOP;
    const uint32_t H = frames + 2, W = kW;
    T2 = (H - 1) / 4 + 1;
    F2 = kF2;
    const uint32_t len_out = RU_HOP * (frames - 1);
    if (H != last_H_) {   // interior rows beyond a shorter map must read as zero halo
        for (Buf *b : {&map_in_, &map_x_[0], &map_x_[1], &map_x_[2], &map_x_[3], &dec_in_, &dec_x_[0], &dec_x_[1], &dec_x_[2], &dec_x_[3], &up_})
            std::memset(b->ptr(), 0, b->size);
        last_H_ = H;
    }
    std::memset(feat.ptr(), 0, feat.size);
    static thread_local Buf staging;
    if (!staging.b) staging = g_.alloc(size_t(kChunk) * 4);
    std::memcpy(staging.ptr(), in, size_t(len) * 4);
    double gpu_s = 0;
    auto stage = [&](const char *name) { if (!tap) { g_.barrier(); return; } gpu_s += g_.end_wait(); tap(name); g_.begin(); };
    g_.begin();
    // forward STFT stays a direct fp32 DFT: the GEMM version (matmul2d fp32 runs at reduced internal precision,
    // magnitude 67 dB vs 121 dB) flips more phase features and costs 4 dB end to end
    static const bool gemm_stft = getenv("RU_GEMM_STFT") != nullptr;
    static const bool direct_dft = getenv("RU_DIRECT_DFT") != nullptr;
    if (!gemm_stft) g_.dispatch("ru_stft", {staging, win_, tw_, feat}, RuStftP{len, frames, W}, MTL::Size(frames, 1, 1), MTL::Size(256, 1, 1));
    else {
        g_.dispatch("ru_frames", {staging, win_, frames_buf_}, RuStftP{len, frames, W}, MTL::Size(cdiv(RU_NFFT, 64), frames, 1), MTL::Size(64, 1, 1));
        g_.barrier();
        g_.dispatch("ru_gemm_f32", {frames_buf_, bfwd_, specx_}, GemmP{frames, 2 * RU_F, RU_NFFT, RU_NFFT, 2 * RU_F, 2 * RU_F, 0, 0, 0, 0},
                    MTL::Size(cdiv(2 * RU_F, 64), cdiv(frames, 64), 1), MTL::Size(128, 1, 1));
        g_.barrier();
        g_.dispatch("ru_magpha", {specx_, feat}, RuStftP{len, frames, W}, MTL::Size(cdiv(RU_F, 64), frames, 1), MTL::Size(64, 1, 1));
    }
    stage("stft");
    g_.dispatch("ru_conv1", {feat, c1w_, c1b_, map_in_}, RuMapP{H, W, kWp, kHalo}, MTL::Size(1, cdiv(H * W, 4), 1), MTL::Size(64, 4, 1));
    g_.barrier();
    run_norm(map_in_, true, RuStatsP{H, W, kWp, 1, kHalo, 0, 0}, c1n_);
    stage("enc.conv1");
    run_dense(enc_, map_in_, map_x_, H, W, kWp);
    stage("enc.dense");
    g_.dispatch("ru_conv_stride", {map_x_[3], c2w_, c2b_, trunk}, RuStrideP{H, W, kWp, kHalo, T2, F2}, MTL::Size(cdiv(F2, 64), T2, 1), MTL::Size(128, 1, 1));
    g_.barrier();
    run_norm(trunk, false, RuStatsP{T2, F2, F2, 0, 0, 0, 0}, c2n_);
    stage("enc");
    const uint32_t rows = T2 * F2;
    for (int blk = 0; blk < 30; ++blk) {
        for (int m = 0; m < 2; ++m) {
            static const u32 rflags = getenv("RU_SKIP") ? u32(atoi(getenv("RU_SKIP"))) : 0u;
            const RuMambaP mp = m == 0 ? RuMambaP{T2, F2, 1, F2, rflags} : RuMambaP{F2, 1, F2, T2, rflags};
            static const bool fused = getenv("RU_MAMBA_SPLIT") == nullptr;
            if (fused) {
                static const bool ws = getenv("RU_MAMBA_WS") != nullptr;
                static const char *pp = getenv("RU_MAMBA_PP");   // ping-pong variant name, e.g. ru_mamba7_o7
                if (pp) g_.dispatch(pp, {trunk, mamba_w_[blk][m], P_, wxsTh_[blk][m], bop_[blk][m], lnw_[blk][m], lnb_[blk][m]}, mp,
                                    MTL::Size(cdiv(mp.nseq, 2), 1, 1), MTL::Size(512, 1, 1));
                else g_.dispatch(ws ? "ru_mamba6" : "ru_mamba5", {trunk, mamba_w_[blk][m], P_, wxsTh_[blk][m], bop_[blk][m], lnw_[blk][m], lnb_[blk][m]}, mp,
                                 MTL::Size(mp.nseq, 1, 1), MTL::Size(ws ? 512 : 256, 1, 1));
                g_.barrier();
                if (blk == 0 && m == 0) stage("b0.time");
                continue;
            }
            static const bool v1 = getenv("RU_MAMBA_V1") != nullptr;
            if (v1) g_.dispatch("ru_mamba", {trunk, mamba_w_[blk][m], P_}, mp, MTL::Size(mp.nseq, 2, 1), MTL::Size(256, 1, 1));
            else g_.dispatch(getenv("RU_MAMBA_V2") ? "ru_mamba2" : (getenv("RU_HALF_SCAN") ? "ru_mamba4" : (getenv("RU_MAMBA_K") ? getenv("RU_MAMBA_K") : "ru_mamba3_r16")), {trunk, mamba_w_[blk][m], P_, zs_}, mp, MTL::Size(mp.nseq, 2, 1), MTL::Size(256, 1, 1));
            g_.barrier();
            if (v1) g_.dispatch("ru_ln_combine", {trunk, P_, wxs_[blk][m], bop_[blk][m], lnw_[blk][m], lnb_[blk][m]}, mp,
                                MTL::Size(cdiv(rows, 8), 1, 1), MTL::Size(256, 1, 1));
            else if (getenv("RU_LN2")) g_.dispatch("ru_ln_combine2", {trunk, P_, wxsT_[blk][m], bop_[blk][m], lnw_[blk][m], lnb_[blk][m]}, mp,
                                                MTL::Size(cdiv(rows, 8), 1, 1), MTL::Size(256, 1, 1));
            else g_.dispatch("ru_ln_mm", {trunk, P_, wxsTh_[blk][m], bop_[blk][m], lnw_[blk][m], lnb_[blk][m]}, mp,
                             MTL::Size(cdiv(rows, 64), 1, 1), MTL::Size(128, 1, 1));
            g_.barrier();
            if (blk == 0 && m == 0) stage("b0.time");
        }
        if (blk == 0 || blk == 1 || blk == 14 || blk == 29) stage((std::string("block") + std::to_string(blk)).c_str());
    }
    g_.dispatch("ru_to_padded", {trunk, dec_in_}, RuMapP{T2, F2, kWpm, kHalo}, MTL::Size(1, cdiv(rows, 4), 1), MTL::Size(64, 4, 1));
    g_.barrier();
    for (int dec = 0; dec < 2; ++dec) {
        const Decoder &D = dec == 0 ? mag_ : pha_;
        run_dense(D.dense, dec_in_, dec_x_, T2, F2, kWpm);
        if (dec == 0) stage("mag.dense");
        g_.dispatch("ru_upconv_f", {dec_x_[3], D.up1w, D.up1b, up_}, RuUpP{T2, F2, kWpm, kHalo, 2 * F2, 1}, MTL::Size(cdiv(F2, 64), T2, 1), MTL::Size(128, 1, 1));
        g_.barrier();
        run_norm(up_, true, RuStatsP{T2, 2 * F2, 2 * F2, 0, 1, 0, 0}, D.n1);
        if (dec == 0) stage("mag.up1");
        g_.dispatch("ru_upconv_t", {up_, D.up2w, D.up2b, full_}, RuUpP{T2, 2 * F2, 0, 0, 2 * F2, 0}, MTL::Size(cdiv(2 * F2, 64), T2, 2), MTL::Size(128, 1, 1));
        g_.barrier();
        RuStatsP sp{4 * T2, 2 * F2, 2 * F2, 0, 0, kRowsPerGroup, cdiv(4 * T2, kRowsPerGroup)};
        g_.dispatch("ru_stats_h", {full_, part_}, sp, MTL::Size(sp.groups, 1, 1), MTL::Size(256, 1, 1));
        g_.barrier();
        g_.dispatch("ru_stats_final", {part_, D.n2.gamma, D.n2.beta, ss_}, sp, MTL::Size(RU_C, 1, 1), MTL::Size(256, 1, 1));
        g_.barrier();
        g_.dispatch(dec == 0 ? "ru_head_mag" : "ru_head_pha", {full_, ss_, D.n2.alpha, D.headw, D.headb, dec == 0 ? amp : pha},
                    RuOutP{frames, RU_F, 2 * F2, len_out}, MTL::Size(cdiv(RU_F, 64), frames, 1), MTL::Size(64, 1, 1));
        g_.barrier();
    }
    stage("heads");
    if (direct_dft) g_.dispatch("ru_istft_frames", {amp, pha, win_, tw_, frames_buf_}, RuOutP{frames, RU_F, 0, len_out}, MTL::Size(frames, 1, 1), MTL::Size(256, 1, 1));
    else {
        g_.dispatch("ru_spec", {amp, pha, specx_}, RuOutP{frames, RU_F, 0, len_out}, MTL::Size(frames, 1, 1), MTL::Size(256, 1, 1));
        g_.barrier();
        g_.dispatch("ru_gemm_f32", {specx_, binv_, frames_buf_}, GemmP{frames, RU_NFFT, 2 * RU_F, 2 * RU_F, RU_NFFT, RU_NFFT, 0, 0, 0, 0},
                    MTL::Size(cdiv(RU_NFFT, 64), cdiv(frames, 64), 1), MTL::Size(128, 1, 1));
    }
    g_.barrier();
    g_.dispatch("ru_ola", {frames_buf_, win_, audio_out}, RuOutP{frames, RU_F, 0, len_out}, MTL::Size(cdiv(len_out, 256), 1, 1), MTL::Size(256, 1, 1));
    gpu_s += g_.end_wait();
    out.assign(len, 1e-8f);
    std::memcpy(out.data(), audio_out.ptr(), size_t(std::min(len, len_out)) * 4);
    return gpu_s;
}

double ReUse::enhance(const float *in, size_t n, std::vector<float> &out, double hop_portion) {
    const size_t chunk = kChunk, hl = size_t(hop_portion * chunk);
    const size_t last_start = n > chunk ? n - chunk : 0;
    const size_t num = (last_start + hl - 1) / hl + 1;
    std::vector<double> acc(n, 0.0), ws(n, 0.0), win(chunk);
    for (size_t i = 0; i < chunk; ++i) win[i] = std::max(0.5 - 0.5 * std::cos(2.0 * M_PI * double(i) / double(chunk)), 1e-7);
    std::vector<float> part, y;
    double gpu = 0;
    for (size_t i = 0; i < num; ++i) {
        const size_t st = std::min(i * hl, last_start), en = std::min(st + chunk, n), valid = en - st;
        part.assign(in + st, in + en);
        if (valid <= RU_NFFT / 2) part.resize(RU_NFFT / 2 + 1, 0.0f);
        const double gs = forward(part.data(), uint32_t(part.size()), y, debug_tap);
        gpu += gs;
        if (getenv("RU_CHUNK_TIMES")) fprintf(stderr, "chunk %zu: %.1f ms\n", i, gs * 1e3);
        for (size_t k = 0; k < valid; ++k) { acc[st + k] += y[k] * win[k]; ws[st + k] += win[k]; }
    }
    out.resize(n);
    for (size_t k = 0; k < n; ++k) out[k] = float(acc[k] / std::max(ws[k], 1e-7));
    return gpu;
}
