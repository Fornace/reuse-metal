#include "../host/gpu.h"
#include <cstdio>
int main(int argc, char **argv) {
    Gpu g(argv[1]);
    for (int i = 2; i < argc; ++i) {
        auto *p = g.pso(argv[i]);
        printf("%-18s maxThreads %4lu  width %lu  static tg mem %lu B\n", argv[i], (unsigned long)p->maxTotalThreadsPerThreadgroup(),
               (unsigned long)p->threadExecutionWidth(), (unsigned long)p->staticThreadgroupMemoryLength());
    }
    printf("device maxThreadgroupMemoryLength %lu\n", (unsigned long)g.dev->maxThreadgroupMemoryLength());
}
