// RIFF WAV: read PCM 16/24/32 or float32 (any channel count), write float32. Samples interleaved in memory.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Wav {
    uint32_t rate = 0, channels = 0;
    std::vector<float> data;   // interleaved
    size_t frames() const { return channels ? data.size() / channels : 0; }
};

Wav read_wav(const std::string &path);
void write_wav(const std::string &path, const Wav &w);
