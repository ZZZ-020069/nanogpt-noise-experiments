# LH-K-ACCEPT-v2 Implementation Plan

> Execution: inline in the current chat under the user's R0–R3 authorization. No push, no H100 operation, no RTX confirmation pool. The writing-plans execution helper skills are unavailable; implement and review directly.

**Goal:** implement the approved measurement protocol, demonstrate CPU and RTX pilot correctness, and preserve option A training-file hashes.

**Architecture:** leave the 15 protected training files unchanged; add acceptance/sampling/manifest helpers consumed by offline measure.py, add a read-only compare-runs command and pilot-only verification tooling. Training VERSION stays unchanged. Sampling uses local generators and explicit mode/pilot guards.

**Tech Stack:** existing Python/PyTorch, unittest, Bash, SSH to idle enine GPU 1.

- [x] Read the decision, compare the authoritative design and prior audit, inspect the clean 77e81c4 checkout, query enine GPUs without starting work.
- [x] Update main design first, export 20261209-accept-v2 snapshot, save before/after and protected-file hashes outside the repository.
- [x] R0: stream SHA-256 for six read-only input files; hash consumed window slices; save host/environment/GPU report without claiming H100 equality.
- [x] R1 acceptance.py: sample SE with ddof=1, null invalid estimates, gradient split diagnostics, scalar/tensor legality, fixed approval flags, directional responses and artifact manifests. Tests must assert known independent values (e.g. [1,3] has mean=2, sample_std=sqrt(2), se=1, rse=.5).
- [x] R1 sampling.py: fixed 128-window pools, old pilot check, explicitly authorized H100 confirmation; never generate new confirmation indices during fit/pilot. Synthetic tests use test seeds/lengths and forbid the real confirm generator in pilot calls.
- [x] R1 measure.py: split accumulators at half, exact half-block matrices, explicit fit/check gates, diagnostic-only pilot artifacts, complete manifests and strict loader/cached-output validation. Preserve frozen fit statistics on check.
- [x] R1 comparison.py: validate all six comparison conditions, replay B=8 candidate proposals and summaries, preserve original source identities, write only to a separate output directory. Add positive synthetic complete searches and tamper/missing-condition negative tests.
- [x] R1 CLI/scripts: fixed N/b10/b5, pilot flags, separate only-T/K flow and config/science/infra exit statuses; keep T available if K fails. Commands must not depend on real old G being copied into the new root.
- [x] Run `python -B -m unittest discover -s tests -v` with CUDA disabled locally. Resolve failures attributable to the protocol transition; preserve meaningful legacy tests where applicable.
- [ ] R2: package only the local reviewed working files, stage in a new enine temporary directory, verify hashes, recheck GPU 1 and run explicit pilot-only fit/check. Save JSON/log/hash/VRAM/timing and block evidence.
- [ ] R3: full 124M gradients at displacement 0/50/500, 32×16 accumulation, fixed published tolerances; 4 optimizer short/high LR, 200-sequence tail evaluation, noisy resume for T/K×Muon/AdamW/SGD, RNG isolation and operation/comparison checks. Do not adjust tolerance on failure.
- [ ] Independently review all results and protected hashes, verify GPU 1 is idle, export evidence manifest/archive and local manual. Any training-file change blocks option A and is reported explicitly. No `git push`.
