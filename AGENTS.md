# reuse-metal

Native C++20 + Metal 4.1 NVIDIA RE-USE-laughter speech restoration (`reuse`). Read `README.md` first; engineering log,
measurements and rejected experiments: `HANDOFF.md` (shared history with melband-metal, where this code started).

- Build: `make` (Xcode 27, macOS 27+). Parity before any kernel change lands: `build/reuse taps TAPS` (output ~47 dB
  end to end, `RU_TEACHER=1` >= 61.8 dB vs the PyTorch fp32 reference, no non-finite values).
- Benchmarks under `fornace-gpu-lock run`, A/B interleaved; per-kernel profile with `REUSE_PROFILE=1 build/reuse restore`.
- Exact-only: a change that lowers parity never becomes the default (owner, 2026-11-07). One dispatch path: a rejected
  variant is deleted, not kept behind an environment variable; git history keeps it.
- `host/` is a squashed git subtree of `Fornace/metal-audio-host`: change those files there, then
  `git subtree pull --prefix=host matchbox::github/Fornace/metal-audio-host main --squash` and run the parity check.

## Homes

| What | Where |
|---|---|
| Code | `~/works/repos/reuse-metal`, `matchbox::github/Fornace/reuse-metal` |
| Shared host files | `host/`, subtree of `~/works/repos/metal-audio-host` (`matchbox::github/Fornace/metal-audio-host`) |
| Release (binary, metallib, weights, licences, release.json) | R2 `fornace-models/reuse-laughter-20261107/`, public `https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/reuse-laughter-20261107/` |
| Local install | `~/Models/reuse-laughter-current` via `~/works/repos/fornace-models/install.sh reuse-laughter` |
| Release staging copy | `~/works/artifacts/fornace-audio-releases/reuse-laughter-20261107` |
| Upstream | `nvidia/NVIDIA-NemotronLabs-RE-USE-laughter` @ 1b1521dd, OpenMDW-1.1; clone in `~/works/reference/NVIDIA-NemotronLabs-RE-USE-laughter` |
| Team skill | `fornace-speech` (`soffio://skills/team/fornace/fornace-speech`), covering the four family tools |
| Separation companion | `~/works/repos/melband-metal` |
