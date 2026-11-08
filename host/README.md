# metal-audio-host

The host side shared by the native Metal 4.1 audio engines: one copy of the files that used to be repeated in each
engine repository.

| File | What it does |
|---|---|
| `gpu.h`, `gpu.cpp` | Metal 4 host runtime: one MTL4 queue, one residency set, one argument table, a parameter ring, pipeline cache, barriers, `end_wait()` timing |
| `safetensors.h`, `safetensors.cpp` | Read-only mmap safetensors for F32, I32 and F16 tensors |
| `wav.h`, `wav.cpp` | RIFF WAV: read PCM 16/24/32 or float32 at any channel count, write float32 |

C++20, metal-cpp (each engine keeps its own `third_party/metal-cpp`), macOS 27+ on Apple Silicon.

## Consumers

Each engine carries this repository as a squashed git subtree at `host/`, so a plain clone builds with `make` and the
pinned commit is recorded in the subtree merge (`git-subtree-split`).

| Engine | Uses |
|---|---|
| `Fornace/melband-metal` (kim vocal separation) | all six files |
| `Fornace/reuse-metal` (RE-USE-laughter speech restoration) | all six files |
| `Fornace/ears-metal` (Humaneness Ears voice analysis) | `safetensors`, `wav`; Ears keeps its own `gpu` with split `commit()` and `wait()` |

## Changing a file

Change it here, push, then in each engine:

```bash
git subtree pull --prefix=host matchbox::github/Fornace/metal-audio-host main --squash
make && <the engine's parity check from its AGENTS.md>
```

A change lands only when every consumer still produces byte-identical output on its parity set.
