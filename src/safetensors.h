// Minimal read-only safetensors (mmap) for F32 / I32 / F16 tensors.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    const void *data = nullptr;
    size_t bytes = 0;
    int64_t numel() const { int64_t n = 1; for (auto s : shape) n *= s; return n; }
};

class SafeTensors {
public:
    explicit SafeTensors(const std::string &path);
    ~SafeTensors();
    const StTensor &get(const std::string &name) const;
    const float *f32(const std::string &name, int64_t numel = -1) const;
    const int32_t *i32(const std::string &name, int64_t numel = -1) const;
    bool has(const std::string &name) const { return t_.count(name) != 0; }
    const std::map<std::string, StTensor> &all() const { return t_; }

private:
    void *map_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, StTensor> t_;
};
