// Metal 4 host runtime: one MTL4 queue, one residency set, one argument table, a parameter ring.
// MTL4 does no hazard tracking: callers put barrier() between dependent dispatches.
#pragma once
#include <Metal/Metal.hpp>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

struct Buf {
    MTL::Buffer *b = nullptr;
    size_t off = 0, size = 0;
    uint64_t addr() const { return b->gpuAddress() + off; }
    void *ptr() const { return static_cast<char *>(b->contents()) + off; }
    template <class T> T *as() const { return static_cast<T *>(ptr()); }
    Buf at(size_t byte_off) const { return Buf{b, off + byte_off, size - byte_off}; }
};

class Gpu {
public:
    explicit Gpu(const std::string &metallib);
    ~Gpu();
    Buf alloc(size_t bytes);                       // shared storage, zeroed, added to the residency set
    MTL::ComputePipelineState *pso(const std::string &fn);
    void begin();
    void dispatch_raw(const std::string &fn, std::initializer_list<Buf> bufs, const void *params, size_t psize,
                      MTL::Size groups, MTL::Size threads);
    template <class P>
    void dispatch(const std::string &fn, std::initializer_list<Buf> bufs, const P &p, MTL::Size groups, MTL::Size threads) {
        dispatch_raw(fn, bufs, &p, sizeof(P), groups, threads);
    }
    void barrier();
    double end_wait();                             // commit, wait, return GPU-side seconds (event wall)
    MTL::Device *dev = nullptr;
    size_t allocated = 0;
    bool profile = false;                          // commit and time every dispatch on its own
    std::unordered_map<std::string, std::pair<int, double>> prof;

private:
    MTL4::CommandQueue *queue_ = nullptr;
    MTL4::CommandAllocator *allocator_ = nullptr;
    MTL4::CommandBuffer *cb_ = nullptr;
    MTL4::ComputeCommandEncoder *enc_ = nullptr;
    MTL4::ArgumentTable *table_ = nullptr;
    MTL::ResidencySet *residency_ = nullptr;
    MTL::Library *lib_ = nullptr;
    MTL::SharedEvent *event_ = nullptr;
    uint64_t event_value_ = 0;
    Buf ring_;
    size_t ring_used_ = 0;
    bool residency_dirty_ = false;
    std::vector<MTL::Buffer *> buffers_;
    std::unordered_map<std::string, MTL::ComputePipelineState *> psos_;
};
