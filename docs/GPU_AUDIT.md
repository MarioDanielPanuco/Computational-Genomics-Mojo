# GPU Layer Audit

_Status: all launch-wrapped GPU kernels fixed and CPU-parity-validated. Last updated 2026-07-11._

## Why this exists

The GPU kernels (`genomics/gpu/`) compiled but had **no test coverage** and were never
benchmarked — `pixi run test` is CPU-only and the benchmark GPU branches only printed a stub.
This audit determines what actually **runs correctly on hardware** (NVIDIA RTX 5080, WSL2),
using each CPU reference implementation as the correctness oracle.

## Headline finding

**The GPU kernels compiled on import but had never been instantiated or run.** The benchmarks
only *imported* the launch wrappers (never called them), and there were no GPU tests, so every
real defect stayed latent. The first code to actually call a kernel — the k-mer parity harness —
surfaced a cascade of bugs. **Treat every GPU kernel as unverified until it has a passing
CPU-vs-GPU parity test.**

## Component status

| Component | Runs | CPU==GPU parity | Benchmarked | Notes |
|---|---|---|---|---|
| `kmer_gpu.mojo` (k-mer extract) | ✅ | ✅ | ✅ | fixed 5 bugs; ~80× kernel-only |
| `device.mojo` (buffer helpers) | ✅ | ✅ (uploads) | — | fixed `map_to_host`-on-host-buffer in all 5 helpers; 3 upload helpers validated via k-mer parity |
| `align_gpu.mojo` — banded SW | ✅ | ✅ gap-free | — | fixed 6 issues incl. a **missing block reduction** (real logic bug); indel alignments unverified (see Limitations) |
| `align_gpu.mojo` — WFA | ✅ | ✅ subs + indels | — | only the API pattern was broken (no logic bug); gap-affine costs correct — the more robust GPU aligner |
| `sliding_window_gpu.mojo` — GC content | ✅ | ✅ | — | fixed API pattern + k-mer-style output OOB; parity-validated |
| `sliding_window_gpu.mojo` — entropy | ✅ | ✅ | — | same fixes; per-thread histogram + log2 match CPU within tol |

## Recurring bug pattern (from the k-mer path)

Any kernel that has never been instantiated is likely to hit these:

1. **Output buffer sizing/indexing** — outputs sized by *word* count but indexed by *base
   position* → out-of-bounds device writes. (k-mer: sized `total_words`, needed
   `total_words * BASES_PER_WORD`.)
2. **Tuple return of `DeviceBuffer`s** — unsupported by current MAX. Use caller-allocated
   output buffers passed as `mut` params instead of returning them.
3. **Missing `comptime assert tensor.flat_rank == N`** — mandatory before subscripting any
   `TileTensor`; without it the compiler reports "lacking evidence to prove correctness".
4. **Missing `Idx` import** — `row_major(Idx(...))` needs `from layout import ... Idx ...`.
5. **Immutable buffer params** — the kernel writes them, so launch-wrapper `DeviceBuffer`
   params must be `mut` (else a `mut=False` vs `mut=True` tensor-type mismatch).

## Correct MAX buffer API (verified on this box)

- **Upload:** `hb = ctx.enqueue_create_host_buffer[dt](n)`; fill via `hb.unsafe_ptr()`
  (NOT `hb.map_to_host()` — host buffers have no such method); `db =
  ctx.enqueue_create_buffer[dt](n)`; `ctx.enqueue_copy(dst_buf=db, src_buf=hb)`.
- **Download:** `with db.map_to_host() as m:` reads a *device* buffer's contents into host scope.

## k-mer result

- Parity: identical to `extract_kmers[k]` across a 3-sequence batch including an N window.
- Throughput (5000 × 150 bp, one RTX 5080): CPU 0.23 Gbases/s → GPU **18.1 Gbases/s**,
  **~80× kernel-only**. Excludes host↔device transfer, which is memory-bound and likely
  dominates end-to-end; only a data-resident pipeline realizes the kernel number.

## Smith-Waterman result

Banded SW GPU scores now match `smith_waterman_banded` exactly across 64 substitution-only pairs
(150 bp, band=32). Bugs fixed: the usual pattern (Idx import, flat_rank asserts, `mut` params,
`^` return); `_decode_base` called `TileTensor.unsafe_ptr()` (rewritten to index the tensor); and
the real one — **`best_score` was thread-local but only thread 0 wrote it**, so the result was the
band-edge score (~0) instead of the max. Added a shared-memory block reduction.

**Limitation (flagged, not fixed):** the kernel computes a whole DP row per step with threads
striped across the band, but the left / horizontal-gap predecessor `H[curr_row, j-1]` is an
*intra-row* dependency the parallel loop doesn't respect (race → stale read). Gap-free
(substitution-only) alignments are unaffected because the diagonal path dominates; indel-heavy
alignments can be undercounted. A correct fix processes anti-diagonals (constant `qi+ri`) instead
of rows.

## Remaining work

- [x] Fix `device.mojo` helpers; validate the 3 upload helpers (k-mer parity still passes).
      Download helpers fixed by the same pattern — validated when a GC/entropy harness reads them.
- [x] Banded SW: fixed + parity-validated (gap-free); horizontal-gap race noted above.
- [x] WFA kernel: fixed (API pattern only) + parity-validated with **substitutions and indels** — fully correct.
- [x] GC content + entropy: fixed (API pattern + output-sizing OOB) + parity-validated.
- [x] Promoted parity harnesses to guarded `tests/test_gpu_parity.mojo` (runs on a GPU,
      compile-skips on CI); wired into `pixi run test`.
- [ ] Refresh README GPU status as each kernel is validated.

## Running the tests

Parity tests live in `tests/test_gpu_parity.mojo`, guarded by `has_accelerator()`:

```sh
# on a GPU box (expose the WSL driver so MAX sees the device):
LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run test-gpu
# on CPU-only (e.g. CI): compiles and skips
pixi run test-gpu
```
