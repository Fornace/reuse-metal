#include "safetensors.h"
#include <cctype>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
// Just enough JSON for the safetensors header: objects, arrays, strings, integers.
struct Parser {
    const char *p, *end;
    void ws() { while (p < end && std::isspace((unsigned char)*p)) ++p; }
    void expect(char c) { ws(); if (p >= end || *p != c) throw std::runtime_error(std::string("safetensors header: expected ") + c); ++p; }
    std::string str() {
        expect('"');
        std::string s;
        while (p < end && *p != '"') { if (*p == '\\') ++p; s += *p++; }
        ++p;
        return s;
    }
    int64_t num() { ws(); char *e; int64_t v = std::strtoll(p, &e, 10); p = e; return v; }
    std::vector<int64_t> nums() {
        std::vector<int64_t> v;
        expect('[');
        ws();
        if (*p == ']') { ++p; return v; }
        for (;;) { v.push_back(num()); ws(); if (*p == ',') { ++p; continue; } expect(']'); return v; }
    }
    void skip() {   // skip any value
        ws();
        if (*p == '"') { str(); return; }
        if (*p == '{' || *p == '[') {
            char open = *p, close = open == '{' ? '}' : ']';
            int depth = 0;
            bool in = false;
            for (; p < end; ++p) {
                if (in) { if (*p == '\\') ++p; else if (*p == '"') in = false; continue; }
                if (*p == '"') in = true;
                else if (*p == open) ++depth;
                else if (*p == close && --depth == 0) { ++p; return; }
            }
            return;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
    }
};
}  // namespace

SafeTensors::SafeTensors(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    size_ = size_t(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    uint64_t hlen;
    std::memcpy(&hlen, map_, 8);
    const char *h = static_cast<const char *>(map_) + 8;
    const char *data = h + hlen;
    Parser ps{h, h + hlen};
    ps.expect('{');
    for (;;) {
        ps.ws();
        if (*ps.p == '}') break;
        std::string name = ps.str();
        ps.expect(':');
        if (name == "__metadata__") { ps.skip(); }
        else {
            StTensor t;
            std::vector<int64_t> offs;
            ps.expect('{');
            for (;;) {
                std::string key = ps.str();
                ps.expect(':');
                if (key == "dtype") t.dtype = ps.str();
                else if (key == "shape") t.shape = ps.nums();
                else if (key == "data_offsets") offs = ps.nums();
                else ps.skip();
                ps.ws();
                if (*ps.p == ',') { ++ps.p; continue; }
                ps.expect('}');
                break;
            }
            t.data = data + offs.at(0);
            t.bytes = size_t(offs.at(1) - offs.at(0));
            t_[name] = t;
        }
        ps.ws();
        if (*ps.p == ',') { ++ps.p; continue; }
        break;
    }
}

SafeTensors::~SafeTensors() { if (map_) munmap(map_, size_); }

const StTensor &SafeTensors::get(const std::string &name) const {
    auto it = t_.find(name);
    if (it == t_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}

const float *SafeTensors::f32(const std::string &name, int64_t numel) const {
    const StTensor &t = get(name);
    if (t.dtype != "F32") throw std::runtime_error(name + ": expected F32, got " + t.dtype);
    if (numel >= 0 && t.numel() != numel) throw std::runtime_error(name + ": unexpected size");
    return static_cast<const float *>(t.data);
}

const int32_t *SafeTensors::i32(const std::string &name, int64_t numel) const {
    const StTensor &t = get(name);
    if (t.dtype != "I32") throw std::runtime_error(name + ": expected I32, got " + t.dtype);
    if (numel >= 0 && t.numel() != numel) throw std::runtime_error(name + ": unexpected size");
    return static_cast<const int32_t *>(t.data);
}
