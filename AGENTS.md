# metal-audio-host

Shared host files for the native Metal audio engines. Read `README.md` first.

- No engine logic here: only code that is byte-identical across its consumers.
- Every change is pulled into each consumer with `git subtree pull --prefix=host ... --squash` and lands only after
  that consumer's parity check passes byte-identical.

## Homes

| What | Where |
|---|---|
| Code | `~/works/repos/metal-audio-host`, private `matchbox::github/Fornace/metal-audio-host` (main) |
| Consumers | `~/works/repos/{melband,reuse,ears}-metal`, subtree at `host/` |
| Vendored downstream | `~/works/repos/training-audio-pipeline-native/engines/` (copies synced from the engines by `tools/sync_engines.sh`) |
