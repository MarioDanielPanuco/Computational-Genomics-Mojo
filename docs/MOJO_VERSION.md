# Mojo / MAX version pin — and the 1.0 port

_Last updated 2026-12-10. Verify against the live changelog before acting on the
diffs below; nightly language changes are fast-moving._

## What this repo is pinned to

**Branch `update-mojo-2026-12` pins Mojo `1.3.0.dev2026121017` (2026-12-10 nightly).**
`pixi.lock` pins:

| Component | Version |
|---|---|
| MAX | `26.8.0.dev2026121017` |
| Mojo compiler | `1.3.0.dev2026121017` |

Confirm locally with:

```
LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run mojo --version
# Mojo 1.3.0.dev2026121017 (07012fe3)
```

Status on this pin (RTX 5080, WSL2, 2026-12-10): `pixi run test` — 83 CPU tests + 7 GPU
parity tests, 0 failed; `pixi run build` and all three `bench-*` tasks run.

Previous pins: Mojo `1.1.0.dev2026090705` (Sept 2026, `main` up to commit `5a8761c`) and
`0.26.3.0.dev2026040105` (April 2026; commit `53e1a14`).

## 1.1 → 1.3 source changes (2026-12-10) {#1.3-changes}

Everything the compiler forced, found by bumping the lock and fixing until green:

| Change | 1.1 | 1.3 | Where it hit |
|---|---|---|---|
| `UnsafePointer` removed (was a deprecation warning) | `UnsafePointer[T, MutAnyOrigin]` | `Pointer[T, MutAnyOrigin]` — same parameters, pure rename | `cpu/kmer_cpu`, `cpu/sliding_window`, `gpu/kmer_gpu`, tests, `bench_kmer` |
| `DeviceContext` is parametric (new `target` parameter) | `var ctx: DeviceContext` | `var ctx: DeviceContext[]` (binds the default target); `DeviceContext()` as an expression still infers | `gpu/device.mojo` |
| `@parameter` closures and the `capturing` effect removed | `def f(mut b: Bencher) capturing raises:` + `@parameter def run():`, passed as `b.iter[run]()` / `bench.bench_function[f](id, …)` | explicit capture list after the effects: `def f(mut b: Bencher) raises {imm x, imm y}:`, passed as runtime args: `b.iter(run)` / `bench.bench_function(f, id, …)` | all three `benchmarks/bench_*.mojo` |
| `read` convention keyword removed | `read x` | `imm x` | only capture lists here |
| `mojo package` deprecated; output must end `.mojoc` | `mojo package genomics -o genomics.mojopkg` | `mojo precompile genomics -o genomics.mojoc` | `pixi.toml` `build` task |

Deprecations cleared in the same pass (warnings, not errors, on 1.3): positional pointer
`p[i]` → `p[unsafe_offset=i]`; `AddressSpace.SHARED` → `AddressSpace.shared`.

**The DeadArgumentElimination crash is fixed upstream:** `docs/superpowers/mojo-dae-repro/dae_min.mojo`
compiles and prints `260` on 1.3. The `while`+runtime-stride+`len()` shape is no longer
dangerous; the `for … in range(start, len(m), every)` rewrite in `_mutate` stays (it is
fine code). The bug report draft no longer needs filing.

**GPU test time:** `pixi run test-gpu` takes **6.6 s wall** (`time`, whole process including
compile/JIT, one run) on 1.3. `TestSuite` prints `1490.770` for `test_kmer_gpu_parity` in
that same run, so its bracketed numbers are **milliseconds**, not seconds. The "1026 s /
budget ~18 min" k-mer figure recorded below for 1.1 was read off that same column and is
therefore probably 1.03 s — _unverified_, since it was not re-measured on the 1.1 pin.

Remaining warnings: doc-string style lints in `cpu/minimizer.mojo` and two tests, and one
unused variable in `tests/test_dna.mojo`. `mojo-*` skills: `mojo-syntax` still lists
`read` and `UnsafePointer` as current — both are gone on 1.3.

## 1.1 GPU status — historical (Sept 2026) {#1.0-gpu-status}

_Superseded by the 1.3 section above; kept for reading older commits._

As of 2026-09-07, on `1.1.0.dev2026090705`: **CPU suite green, `pixi run test-gpu` 7/7 PASS**.
History and what it took:

1. **The "DeadArgumentElimination surveyUse failed" crash was never a GPU bug.** From July
   to September it looked like MAX choked on the alignment kernels (it fired only when the
   file that launches them was compiled). A 12-round bisection on 2026-09-07 showed the
   kernels are irrelevant: the crash comes from a **CPU-side loop shape in the test
   harness helper `_mutate`** — a `while j < len(m):` loop with a runtime-argument stride
   (`j += every`) and any element access in the body. Minimal 7-line CPU-only reproducer:
   `docs/superpowers/mojo-dae-repro/dae_min.mojo` (crashes `mojo run` *and* `mojo build`
   on every 1.x nightly tried, 1.0.0b3 through 1.1.0.dev2026090705; fine on 0.26.3).
   Report draft: `docs/superpowers/mojo-dae-repro/MAX_DAE_BUG_REPORT.md` — **not yet filed
   upstream** (no matching issue on modular/modular as of 2026-09-07).
   **Workaround in tree:** `_mutate` in `tests/test_gpu_parity.mojo` rewritten with
   `for j in range(start, len(m), every)`. Avoid the `while`+runtime-stride+`len()` shape
   anywhere until the bug is fixed. `ALIGN_GPU_KERNELS_OK` in `genomics/gpu/align_gpu.mojo`
   is now `True` and stays only as an escape hatch.

2. **Two real 1.1 source changes** (beyond the 1.0 port fixes listed in git history):
   - `std.gpu.*` moved to **`max.gpu.*`** (`max.gpu.host`, `max.gpu.memory`, `max.gpu`);
     `layout` and `std.sys.has_accelerator` are unchanged.
   - **`Int` kernel arguments are rejected** (`Int and UInt do not conform to DevicePassable`).
     `biwfa_affine_kernel` now takes `max_cigar_per_pair_i32: Int32` and converts inside.
   - Also: a bare `[0, 0, 0, 0]` literal now infers as `Array[Int, 4]`, not `List[Int]` —
     `genomics/cpu/sliding_window.mojo` annotates `freq: List[Int]`.
   - New deprecation warnings (not errors): `UnsafePointer` → `Pointer`, positional pointer
     `__getitem__` → `unsafe_offset=`. Left as-is for now.

3. **k-mer kernel compile is still pathologically slow** on sm_120: `test_kmer_gpu_parity`
   took **1026 s** (wall, includes its JIT) in the 7/7 run; the other six tests took
   0.5–2 s each. Budget ~18 min for `pixi run test-gpu`. Whether an AOT `mojo build` of
   the GPU test binary still deadlocks at runtime (it did on 1.0.0b3) was **not re-checked**.

**Net:** on 1.1 all six GPU kernels are parity-validated, same as on the old 0.26.3 pin.

The whole codebase's idioms (root `CLAUDE.md` table) now target this 1.x pin.

## What "current" is (as of September 2026)

Mojo crossed into its **1.0 beta** line in July 2026 and the nightly channel now reports
**`1.1.0.dev2026090705`** (MAX `26.6.0.dev2026090705`), which is what `main` now pins.
The table below records what changed between the old 0.26.3 pin and 1.x; it is kept as a
map for reading older commits and the mid-2026 docs, not as a list of things to avoid.

## Breaking changes between the pin and current

Per Modular's changelog and release notes. **Confidence varies** — treat this as a
map of what to check when bumping, not a compiled-and-verified diff.

| Change | Old pin (0.26.3) | Now (1.x) | Did it affect this repo? |
|---|---|---|---|
| `fn` keyword | still accepted | **deprecated** (warns; `mojo format` drops it) | No — the repo already uses `def` throughout. Ahead of the curve. |
| Atomics module | `from std.os import Atomic`; `Consistency.MONOTONIC` | `from std.atomic import Atomic, Ordering, fence`; `Ordering.RELAXED` | No direct atomics use today; would matter for any future lock-free GPU/CPU code. |
| `thread_idx` etc. type | **`Int`** (the `UInt`→`Int` change landed 2026-03-29, before the pin) | `Int` | No — pin is already on the `Int` side. GPU kernels here index with `Int`. |
| `from pkg import ...` | also made `pkg` itself importable | **no longer** exposes `pkg` | Possible — audit imports if a bump breaks name resolution. |
| Escaping closures | `escaping` closures supported | removed → new `{...}` capture-list closures | Low — no escaping closures in the source today. |
| `owned` argument convention | supported | removed (use `var` / `deinit`) | No — repo uses `mut` / `out` / `^`. |
| `@doc_private` | supported | removed → `@doc_hidden` | No — not used. |
| `std.gpu.intrinsics` helpers | `store_release`/`store_relaxed`/`load_acquire`/`load_relaxed` present | removed | Low — not used by current kernels. |
| `Stringable` trait | present | superseded by `Writable` / `Writer` (`write_to`) | Low — check any `__str__`/format paths on a bump. |
| `mojo test` CLI | already absent | absent | No — the suite uses `TestSuite.discover_tests`. |
| Iterator protocol | — | `__next__` raises `StopIteration` (not `Optional`) | Low — no custom iterators exposed. |

**Net read:** the repo is written in a style that mostly survives the 1.0 transition
(it already uses `def`, `comptime`, `mut`/`out`, `std.*` imports, `TestSuite`). The
real risks on a bump are (1) `from pkg import` name-resolution changes and (2) any
`std.*` relocation a kernel silently depends on. Nothing points to a large rewrite —
but this table is unverified until a bump is actually compiled.

## Why it's pinned (and when to bump)

Pinning to one nightly keeps CPU↔GPU parity reproducible: the same compiler produces
the CPU oracle and the GPU kernel, so a parity failure means a *code* difference, not a
toolchain difference. Bumping mid-investigation would confound that.

**To bump safely:**

1. Update `pixi.lock` (`pixi update max`), record the new `mojo --version`.
2. `pixi run test` (CPU suite) — fix any name-resolution / `std.*` fallout first.
3. `LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run test-gpu` on the RTX 5080 — remember GPU
   kernels are only typechecked at launch, so a green `mojo build` proves nothing (see
   `docs/GPU_AUDIT.md`).
4. Update the root `CLAUDE.md` idiom table and this doc to the new version.

## The skills tension (read before invoking `mojo-syntax`)

The `mojo-syntax` / `mojo-gpu-fundamentals` / `mojo-python-interop` skills are the
official Modular skills (`github.com/modular/skills`). Their upstream now documents
**Mojo 1.0** idioms — `{...}` capture-list closures, `Writable`/`Writer`, `deinit take`
move constructors, `raises StopIteration` iterators. **Applying those verbatim here can
produce code that does not compile against the pinned nightly if it is newer than the
skills' snapshot — or, conversely, the skills may lag 1.1 (e.g. they still say `std.gpu`,
which is `max.gpu` here).**

Guidance for agents:
- Use the skills for the *shape* of modern Mojo, but **match the surrounding source**
  when an idiom looks newer than what's in the file you're editing.
- When a skill idiom and the repo disagree, the repo's pinned nightly wins until the
  pin is bumped.

## Sources

- Modular Mojo changelog: <https://docs.modular.com/mojo/changelog/> (redirects to
  <https://mojolang.org/releases/>).
- "Modular 26.3: Mojo 1.0 Beta, MAX Video Gen, and more":
  <https://www.modular.com/blog/modular-26-3-mojo-1-0-beta-max-video-gen-and-more>.
- MAX nightly release threads (Mojo `1.0.0b3.dev2026071505`):
  <https://forum.modular.com/t/max-nightly-26-5-0-dev2026071505-mojo-1-0-0b3-dev2026071505-released/3325>.
- Modular agent skills (upstream, now 1.0-targeted):
  <https://github.com/modular/skills>, <https://docs.modular.com/mojo/tools/skills/>.
- Local pin: `pixi.lock`, `pixi run mojo --version`.
