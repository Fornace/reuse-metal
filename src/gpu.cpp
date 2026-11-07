#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "gpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static void check(NS::Error *err, const char *what) {
    if (err) throw std::runtime_error(std::string(what) + ": " + err->localizedDescription()->utf8String());
}

static constexpr size_t kRing = 8u << 20, kAlign = 256;

Gpu::Gpu(const std::string &metallib) {
    dev = MTL::CreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("no Metal device");
    NS::Error *err = nullptr;
    queue_ = dev->newMTL4CommandQueue();
    allocator_ = dev->newCommandAllocator();
    cb_ = dev->newCommandBuffer();
    auto *td = MTL4::ArgumentTableDescriptor::alloc()->init();
    td->setMaxBufferBindCount(31);
    table_ = dev->newArgumentTable(td, &err);
    check(err, "argument table");
    td->release();
    auto *rd = MTL::ResidencySetDescriptor::alloc()->init();
    rd->setInitialCapacity(256);
    residency_ = dev->newResidencySet(rd, &err);
    check(err, "residency set");
    rd->release();
    queue_->addResidencySet(residency_);
    event_ = dev->newSharedEvent();
    auto *path = NS::String::string(metallib.c_str(), NS::UTF8StringEncoding);
    lib_ = dev->newLibrary(NS::URL::fileURLWithPath(path), &err);
    check(err, "metallib");
    ring_ = alloc(kRing);
}

Gpu::~Gpu() {
    for (auto &kv : psos_) kv.second->release();
    for (auto *b : buffers_) b->release();
    if (lib_) lib_->release();
    if (event_) event_->release();
    if (residency_) residency_->release();
    if (table_) table_->release();
    if (cb_) cb_->release();
    if (allocator_) allocator_->release();
    if (queue_) queue_->release();
    if (dev) dev->release();
}

Buf Gpu::alloc(size_t bytes) {
    size_t n = (bytes + 16383) & ~size_t(16383);
    MTL::Buffer *b = dev->newBuffer(n, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked);
    if (!b) throw std::runtime_error("buffer allocation failed: " + std::to_string(n));
    std::memset(b->contents(), 0, n);
    buffers_.push_back(b);
    residency_->addAllocation(b);
    residency_dirty_ = true;
    allocated += n;
    return Buf{b, 0, n};
}

MTL::ComputePipelineState *Gpu::pso(const std::string &fn) {
    auto it = psos_.find(fn);
    if (it != psos_.end()) return it->second;
    auto *name = NS::String::string(fn.c_str(), NS::UTF8StringEncoding);
    MTL::Function *f = lib_->newFunction(name);
    if (!f) throw std::runtime_error("kernel not found: " + fn);
    NS::Error *err = nullptr;
    MTL::ComputePipelineState *p = dev->newComputePipelineState(f, &err);
    f->release();
    check(err, fn.c_str());
    psos_[fn] = p;
    return p;
}

void Gpu::begin() {
    if (residency_dirty_) { residency_->commit(); residency_dirty_ = false; }
    ring_used_ = 0;
    allocator_->reset();
    cb_->beginCommandBuffer(allocator_);
    enc_ = cb_->computeCommandEncoder();
    enc_->setArgumentTable(table_);
}

void Gpu::dispatch_raw(const std::string &fn, std::initializer_list<Buf> bufs, const void *params, size_t psize,
                       MTL::Size groups, MTL::Size threads) {
    enc_->setComputePipelineState(pso(fn));
    NS::UInteger i = 0;
    for (const Buf &b : bufs) table_->setAddress(b.addr(), i++);
    if (psize) {
        if (ring_used_ + psize > kRing) throw std::runtime_error("parameter ring full");
        std::memcpy(static_cast<char *>(ring_.ptr()) + ring_used_, params, psize);
        table_->setAddress(ring_.addr() + ring_used_, i);
        ring_used_ = (ring_used_ + psize + kAlign - 1) & ~(kAlign - 1);
    }
    enc_->dispatchThreadgroups(groups, threads);
    if (profile) {
        const double s = end_wait();
        auto &e = prof[fn];
        e.first += 1;
        e.second += s;
        begin();
    }
}

void Gpu::barrier() {
    enc_->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
}

double Gpu::end_wait() {
    enc_->endEncoding();
    cb_->endCommandBuffer();
    const MTL4::CommandBuffer *cbs[] = {cb_};
    auto t0 = std::chrono::steady_clock::now();
    queue_->commit(cbs, 1);
    queue_->signalEvent(event_, ++event_value_);
    if (!event_->waitUntilSignaledValue(event_value_, 600000)) throw std::runtime_error("GPU timeout");
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
