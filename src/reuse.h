// RE-USE-laughter (SEMamba time_d4) speech restoration on Metal 4, mono 44.1 kHz.
#pragma once
#include "gpu.h"
#include "reuse_params.h"
#include <functional>
#include <string>
#include <vector>

class ReUse {
public:
    static constexpr uint32_t kChunk = 441000;                  // 10 s, as the HF Space
    ReUse(Gpu &g, const std::string &weights_path);
    // one chunk (len <= kChunk) -> out (same length, padded with 1e-8 like pad_or_trim_to_match)
    double forward(const float *in, uint32_t len, std::vector<float> &out, const std::function<void(const std::string &)> &tap = nullptr);
    // whole signal with Hann-weighted overlap-add chunks; hop_portion 0.5 reproduces the Space
    double enhance(const float *in, size_t n, std::vector<float> &out, double hop_portion = 0.5);

    std::function<void(const std::string &)> debug_tap;   // passed to forward() by enhance()
    uint32_t frames = 0, T2 = 0, F2 = 0;                         // STFT frames; trunk time/freq sizes
    Buf feat, trunk, amp, pha, audio_out;
    Buf map_in_, map_x_[4], dec_in_, dec_x_[4], up_, full_, frames_buf_, P_, part_, ss_;   // readable at tap points

private:
    struct Norm { Buf gamma, beta, alpha; };
    struct Dense { Buf w[4], b[4]; Norm n[4]; };
    struct Decoder { Dense dense; Buf up1w, up1b, up2w, up2b, headw, headb; Norm n1, n2; };
    void run_norm(const Buf &x, bool half_t, const RuStatsP &sp, const Norm &n);
    void run_dense(const Dense &d, const Buf &in, Buf *outs, uint32_t H, uint32_t W, uint32_t Wp);
    Gpu &g_;
    Buf win_, tw_, bfwd_, binv_, specx_;
    Buf c1w_, c1b_, c2w_, c2b_;
    Norm c1n_, c2n_;
    Dense enc_;
    Buf mamba_w_[30][2];                                         // [block][time, freq]: fw block then bw block
    Buf wxs_[30][2], wxsT_[30][2], wxsTh_[30][2], bop_[30][2], lnw_[30][2], lnb_[30][2];
    Buf zs_;
    Decoder mag_, pha_;
    uint32_t last_H_ = 0;
};
