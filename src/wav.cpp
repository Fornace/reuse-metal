#include "wav.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>

Wav read_wav(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> buf;
    std::fseek(f, 0, SEEK_END);
    buf.resize(size_t(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); throw std::runtime_error("short read " + path); }
    std::fclose(f);
    if (buf.size() < 12 || std::memcmp(buf.data(), "RIFF", 4) || std::memcmp(buf.data() + 8, "WAVE", 4)) throw std::runtime_error("not a WAV: " + path);
    Wav w;
    uint16_t fmt = 0, bits = 0;
    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        uint32_t sz;
        std::memcpy(&sz, buf.data() + pos + 4, 4);
        const uint8_t *c = buf.data() + pos + 8;
        if (!std::memcmp(buf.data() + pos, "fmt ", 4)) {
            std::memcpy(&fmt, c, 2);
            uint16_t ch; std::memcpy(&ch, c + 2, 2); w.channels = ch;
            std::memcpy(&w.rate, c + 4, 4);
            std::memcpy(&bits, c + 14, 2);
            if (fmt == 0xFFFE && sz >= 26) std::memcpy(&fmt, c + 24, 2);   // WAVE_FORMAT_EXTENSIBLE subformat
        } else if (!std::memcmp(buf.data() + pos, "data", 4)) {
            const size_t bytes = std::min<size_t>(sz, buf.size() - pos - 8);
            const size_t n = bytes / (bits / 8);
            w.data.resize(n);
            for (size_t i = 0; i < n; ++i) {
                const uint8_t *s = c + i * (bits / 8);
                if (fmt == 3 && bits == 32) { float v; std::memcpy(&v, s, 4); w.data[i] = v; }
                else if (fmt == 1 && bits == 16) { int16_t v; std::memcpy(&v, s, 2); w.data[i] = v / 32768.0f; }
                else if (fmt == 1 && bits == 24) { int32_t v = (s[0] << 8) | (s[1] << 16) | (s[2] << 24); w.data[i] = float(v >> 8) / 8388608.0f; }
                else if (fmt == 1 && bits == 32) { int32_t v; std::memcpy(&v, s, 4); w.data[i] = float(v / 2147483648.0); }
                else throw std::runtime_error("unsupported WAV format in " + path);
            }
        }
        pos += 8 + sz + (sz & 1);
    }
    if (!w.channels || w.data.empty()) throw std::runtime_error("no audio in " + path);
    return w;
}

void write_wav(const std::string &path, const Wav &w) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint32_t bytes = uint32_t(w.data.size() * 4), riff = 36 + bytes, fmtsz = 16, rate = w.rate, br = w.rate * w.channels * 4;
    const uint16_t fmt = 3, ch = uint16_t(w.channels), ba = uint16_t(w.channels * 4), bits = 32;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&fmtsz, 4, 1, f); std::fwrite(&fmt, 2, 1, f); std::fwrite(&ch, 2, 1, f); std::fwrite(&rate, 4, 1, f);
    std::fwrite(&br, 4, 1, f); std::fwrite(&ba, 2, 1, f); std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&bytes, 4, 1, f);
    std::fwrite(w.data.data(), 4, w.data.size(), f);
    std::fclose(f);
}
