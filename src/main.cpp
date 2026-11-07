// reuse: NVIDIA RE-USE-laughter speech restoration, native C++20 + Metal 4.1 (Fornace).
//   reuse restore IN.wav OUT.wav [--hop 0.5] [--weights W] [--metallib M]   restored speech, mono 44.1 kHz float WAV
//   reuse taps TAPS.safetensors                                            stage-by-stage parity vs PyTorch fp32 taps
#include "gpu.h"
#include "reuse.h"
#include "safetensors.h"
#include "wav.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <string>
#include <unistd.h>
#include <vector>

static std::string home() { const char *h = getenv("HOME"); return h ? h : "."; }
static std::string exe_dir() {   // real directory of this executable (works through PATH symlinks)
    char buf[PATH_MAX], real[PATH_MAX];
    uint32_t n = sizeof(buf);
    if (_NSGetExecutablePath(buf, &n) != 0 || !realpath(buf, real)) return ".";
    std::string s = real;
    return s.substr(0, s.find_last_of('/'));
}
static std::string first_readable(std::initializer_list<std::string> c) {
    for (const auto &p : c) if (!p.empty() && access(p.c_str(), R_OK) == 0) return p;
    return *c.begin();
}

struct Args {
    std::string reuse_weights, metallib;
    double hop = 0.5;
    std::vector<std::string> pos;
};

static Args parse(int argc, char **argv) {
    Args a;
    const char *env = getenv("REUSE_WEIGHTS");
    a.reuse_weights = first_readable({env ? env : "", exe_dir() + "/../models/model.safetensors",
                                      home() + "/Models/reuse-laughter-current/models/model.safetensors",
                                      home() + "/works/reference/NVIDIA-NemotronLabs-RE-USE-laughter/model.safetensors"});
    a.metallib = exe_dir() + "/reuse.metallib";
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--weights" && i + 1 < argc) a.reuse_weights = argv[++i];
        else if (s == "--metallib" && i + 1 < argc) a.metallib = argv[++i];
        else if (s == "--hop" && i + 1 < argc) a.hop = std::stod(argv[++i]);
        else a.pos.push_back(s);
    }
    return a;
}

static void compare(const char *name, const float *ref, const float *got, size_t n) {
    double se = 0, sr = 0, maxabs = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - ref[i];
        if (!std::isfinite(got[i])) ++bad;
        se += d * d;
        sr += double(ref[i]) * ref[i];
        maxabs = std::max(maxabs, std::fabs(d));
    }
    printf("%-14s n=%-10zu snr %7.2f dB  max|d| %.3e  rel-l2 %.3e  nonfinite %zu\n", name, n, 10 * std::log10(sr / std::max(se, 1e-300)),
           maxabs, std::sqrt(se / std::max(sr, 1e-300)), bad);
}

// padded NHWC half map [(h + halo) * Wp + w + 1][64] vs reference NCHW float [64][H][W]
static void compare_map(const char *name, const float *ref, const Buf &b, uint32_t H, uint32_t W, uint32_t Wp, uint32_t halo, uint32_t col0) {
    std::vector<float> got(size_t(64) * H * W);
    const _Float16 *s = b.as<_Float16>();
    for (uint32_t c = 0; c < 64; ++c)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t w = 0; w < W; ++w) got[(size_t(c) * H + h) * W + w] = float(s[((size_t(h) + halo) * Wp + w + col0) * 64 + c]);
    compare(name, ref, got.data(), got.size());
}

static int cmd_taps(const Args &a) {
    Gpu g(a.metallib);
    ReUse ru(g, a.reuse_weights);
    SafeTensors taps(a.pos.at(1));
    const StTensor &in = taps.get("input");
    std::vector<float> out, tmp;
    auto tap = [&](const std::string &name) {
        const uint32_t T = ru.frames, H = T + 2, W = RU_F + 2, T2 = ru.T2, F2 = ru.F2;
        if (name == "stft") {
            tmp.resize(size_t(RU_F) * T);
            for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) tmp[size_t(f) * T + t] = ru.feat.as<float>()[(size_t(t) * W + f) * 2];
            compare("stft.mag", taps.f32("stft.mag"), tmp.data(), tmp.size());
            for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) tmp[size_t(f) * T + t] = ru.feat.as<float>()[(size_t(t) * W + f) * 2 + 1];
            compare("stft.pha", taps.f32("stft.pha"), tmp.data(), tmp.size());
            if (getenv("RU_TEACHER")) {   // feed the reference features downstream
                const float *rm = taps.f32("stft.mag"), *rp = taps.f32("stft.pha");
                for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) {
                    ru.feat.as<float>()[(size_t(t) * W + f) * 2] = rm[size_t(f) * T + t];
                    ru.feat.as<float>()[(size_t(t) * W + f) * 2 + 1] = rp[size_t(f) * T + t];
                }
            }
        } else if (name == "enc.conv1") compare_map("enc.conv1", taps.f32("enc.conv1"), ru.map_in_, H, W, W + 2, RU_HALO, 1);
        else if (name == "enc.dense") compare_map("enc.dense", taps.f32("enc.dense"), ru.map_x_[3], H, W, W + 2, RU_HALO, 1);
        else if (name == "enc" || name.rfind("block", 0) == 0 || name == "b0.time") {
            const uint32_t n = T2 * F2 * 64;
            tmp.resize(n);
            if (name == "b0.time") {   // expected = enc + time_mamba(enc); enc [64][T2][F2], b0.time [F2][T2][64]
                const float *e = taps.f32("enc"), *bt = taps.f32("b0.time");
                for (uint32_t t = 0; t < T2; ++t) for (uint32_t f = 0; f < F2; ++f) for (uint32_t c = 0; c < 64; ++c)
                    tmp[(size_t(t) * F2 + f) * 64 + c] = e[(size_t(c) * T2 + t) * F2 + f] + bt[(size_t(f) * T2 + t) * 64 + c];
            } else {
                const float *r = taps.f32(name);
                for (uint32_t t = 0; t < T2; ++t) for (uint32_t f = 0; f < F2; ++f) for (uint32_t c = 0; c < 64; ++c)
                    tmp[(size_t(t) * F2 + f) * 64 + c] = r[(size_t(c) * T2 + t) * F2 + f];
            }
            compare(name.c_str(), tmp.data(), ru.trunk.as<float>(), n);
        } else if (name == "mag.dense") compare_map("mag.dense", taps.f32("mag.dense"), ru.dec_x_[3], T2, F2, F2 + 2, RU_HALO, 1);
        else if (name == "mag.up1") compare_map("mag.up1", taps.f32("mag.up1"), ru.up_, T2, 2 * F2, 2 * F2, 1, 0);
        else if (name == "heads") {
            tmp.resize(size_t(RU_F) * T);
            for (int k = 0; k < 2; ++k) {
                const float *o = (k ? ru.pha : ru.amp).as<float>();
                for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) tmp[size_t(f) * T + t] = o[size_t(t) * RU_F + f];
                compare(k ? "pha_g" : "amp_g", taps.f32(k ? "pha_g" : "amp_g"), tmp.data(), tmp.size());
            }
        }
    };
    double s = ru.forward(taps.f32("input"), uint32_t(in.shape[0]), out, tap);
    compare("output", taps.f32("output"), out.data(), out.size());
    std::vector<float> o2;
    double plain = 0;
    for (int i = 0; i < 3; ++i) plain += ru.forward(taps.f32("input"), uint32_t(in.shape[0]), o2);
    printf("chunk gpu %.1f ms (with taps %.1f ms)\n", plain / 3 * 1e3, s * 1e3);
    return 0;
}

// RE-USE-laughter on a file: stereo is mixed to mono as 0.70710678 * (L + R); output mono float WAV
static int cmd_restore(const Args &a) {
    auto t0 = std::chrono::steady_clock::now();
    Gpu g(a.metallib);
    ReUse ru(g, a.reuse_weights);
    auto t1 = std::chrono::steady_clock::now();
    Wav w = read_wav(a.pos.at(1));
    if (w.rate != 44100) { fprintf(stderr, "expected 44100 Hz\n"); return 1; }
    const size_t L = w.frames();
    std::vector<float> mono(L), out;
    for (size_t i = 0; i < L; ++i) mono[i] = w.channels == 1 ? w.data[i] : 0.70710678f * (w.data[i * w.channels] + w.data[i * w.channels + 1]);
    if (getenv("REUSE_PROFILE")) { std::vector<float> tmp; ru.enhance(mono.data(), std::min(L, size_t(ReUse::kChunk)), tmp, a.hop); g.profile = true; }
    if (getenv("RU_NANCHECK")) ru.debug_tap = [&](const std::string &name) {
        auto bad = [](const Buf &b, size_t n, bool half_t) { size_t k = 0; for (size_t i = 0; i < n; ++i) { float v = half_t ? float(b.as<_Float16>()[i]) : b.as<float>()[i]; if (!std::isfinite(v)) ++k; } return k; };
        const size_t nt = size_t(ru.T2) * ru.F2 * 64;
        fprintf(stderr, "  %-10s feat %zu map_in %zu trunk %zu amp %zu pha %zu\n", name.c_str(), bad(ru.feat, ru.feat.size / 4, false),
                bad(ru.map_in_, ru.map_in_.size / 2, true), bad(ru.trunk, nt, false), bad(ru.amp, size_t(ru.frames) * RU_F, false), bad(ru.pha, size_t(ru.frames) * RU_F, false));
    };
    double gpu = ru.enhance(mono.data(), L, out, a.hop);
    if (g.profile) {
        double tot = 0; std::vector<std::pair<double, std::string>> v;
        for (auto &kv : g.prof) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; }
        std::sort(v.rbegin(), v.rend());
        for (auto &e : v) fprintf(stderr, "  %-18s %5d calls %8.2f ms %5.1f%%\n", e.second.c_str(), g.prof[e.second].first, e.first * 1e3, 100 * e.first / tot);
    }
    Wav o; o.rate = 44100; o.channels = 1; o.data = out;
    write_wav(a.pos.at(2), o);
    auto t2 = std::chrono::steady_clock::now();
    const double amin = L / 44100.0 / 60.0, load = std::chrono::duration<double>(t1 - t0).count(), tot = std::chrono::duration<double>(t2 - t0).count();
    fprintf(stderr, "reuse: %.1f s audio, hop %.2f, load %.2f s, gpu %.3f s, total %.2f s, %.2f s per audio minute (%.2f without load)\n",
            L / 44100.0, a.hop, load, gpu, tot, tot / amin, (tot - load) / amin);
    return 0;
}

int main(int argc, char **argv) {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    int rc = 2;
    try {
        Args a = parse(argc, argv);
        if (a.pos.size() == 3 && a.pos[0] == "restore") rc = cmd_restore(a);
        else if (a.pos.size() == 2 && a.pos[0] == "taps") rc = cmd_taps(a);
        else fprintf(stderr, "usage: reuse restore IN.wav OUT.wav [--hop 0.5] [--weights W] [--metallib M]\n"
                             "       reuse taps TAPS.safetensors\n");
    } catch (const std::exception &e) {
        fprintf(stderr, "reuse: %s\n", e.what());
        rc = 1;
    }
    pool->release();
    return rc;
}
