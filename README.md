# Computational Genomics in Mojo

A performance-oriented genomics library written in [Mojo](https://www.modular.com/mojo), built
around a compact 2-bit DNA representation with **matching CPU reference implementations and GPU
kernels** for the core primitives of genomic signal processing: k-mer analysis, minimizer
sketching, pairwise alignment, and sliding-window sequence statistics.

> **Status:** early / experimental (`v0.1.0`). The CPU paths are implemented and unit-tested
> against real genomes. The GPU kernels have now been **fixed and CPU-parity-validated** on an
> NVIDIA RTX 5080 (WSL2) — k-mer extraction, banded Smith-Waterman, gap-affine WFA, and
> sliding-window GC/entropy all match their CPU references (see
> [`docs/GPU_AUDIT.md`](docs/GPU_AUDIT.md)). They are not yet wired into CI (GitHub runners are
> CPU-only). Built on **MAX nightly** Mojo, whose syntax
> changes frequently — see [A note on Mojo syntax](#a-note-on-mojo-syntax).

## Why this exists

Genomic workloads are dominated by a handful of tight inner loops over billions of nucleotides.
This project explores how far a modern systems language with first-class SIMD and GPU support can
push those loops, while keeping a **readable CPU reference alongside every accelerated kernel** so
results can be validated. It is deliberately built to read three ways:

- **For a systems / GPU audience** — structure-of-arrays batching and bit-packed encodings
  designed for coalesced, one-block-per-sequence GPU execution; the accelerated primitives
  (k-mer extraction, banded Smith-Waterman, gap-affine WFA) are exactly the ones GPU
  bioinformatics tooling cares about.
- **For a Mojo / Modular audience** — a study in performance-per-line: compile-time k-mer
  parameters, branch-free bit tricks, and MLIR-backed benchmarking, all on current MAX nightly.
- **For a bioinformatics audience** — correctness first: every primitive is cross-checked, and
  the intent is to match reference tools (sourmash, skani, minimap2) on real genomes rather than
  synthetic data.

## Core ideas

### 2-bit packed DNA

DNA is stored two bits per base, 32 bases per `UInt64`, left-aligned (most-significant pair =
leftmost base):

```
A = 0b00   C = 0b01   G = 0b10   T = 0b11
```

- **Reverse complement** is a bitwise NOT followed by a 5-round 2-bit-granularity bit-reversal —
  no per-base branching.
- **Ambiguous bases (`N`, gaps, IUPAC codes)** are stored as `A` in the packed word and flagged
  in a **parallel `NMask` bitmask** (one bit per position). Callers check `NMask` to skip windows
  containing ambiguity, so the hot path never needs a fifth symbol.
- Packing yields a **3.75× memory reduction** over ASCII (measured: 1.4 MB → 0.4 MB for
  10k × 150 bp reads).

### Structure-of-arrays batches

`SequenceBatch` concatenates every sequence's packed words into shared `List` buffers with
per-sequence `offsets` and `lengths`. This SoA layout is what makes the GPU path viable: assign
one thread-block per sequence and it reads a contiguous, coalesced run of words. `SequenceView`
is a per-sequence slice (it copies its words) used by the CPU code paths.

### Compile-time k-mers

`Kmer[k]` carries `k` as a compile-time parameter (`1 ≤ k ≤ 32`) and stores the k-mer left-aligned
in a `UInt64`. It supports `roll(base)` for O(1) sliding, `canonical()` (= `min(kmer,
reverse_complement)`) for strand-agnostic indexing, and a MurmurHash3 finalizer for hashing.

### Minimizer sketching

`extract_minimizers[k](view, w)` computes the (w, k) minimizer sketch — for each window of `w`
consecutive k-mers, the one with the smallest canonical hash — in O(L) time via a monotonic
deque, exactly as in minimap2 / Kraken2. Consecutive windows that share a minimizer emit it once,
keeping the sketch compact. This is the indexing primitive underneath modern aligners and
classifiers, and the first stage of the sketching roadmap below.

## Layout

```
genomics/
├── core/                  # foundational types
│   ├── dna.mojo           # 2-bit encoding, NMask, complement / reverse-complement
│   ├── sequence.mojo      # SequenceBatch (SoA) + SequenceView
│   └── kmer.mojo          # Kmer[k]: roll, canonical, hash
├── cpu/                   # reference implementations (validate the GPU kernels)
│   ├── kmer_cpu.mojo      # extract_kmers[k], kmer_frequencies[k]
│   ├── minimizer.mojo     # (w,k) minimizer sketch (monotonic-deque sliding minimum)
│   ├── align_cpu.mojo     # banded SW / NW, gap-affine WFA, WFA+CIGAR, BiWFA
│   └── sliding_window.mojo# GC content, Shannon entropy, linguistic complexity
└── gpu/                   # NVIDIA (CUDA) / AMD (ROCm) kernels
    ├── device.mojo        # GenomicsDevice: DeviceContext wrapper + upload helpers
    ├── kmer_gpu.mojo      # kmer_extract_kernel[k] + launch wrapper
    ├── align_gpu.mojo     # banded SW + gap-affine WFA kernels + launch wrappers
    └── sliding_window_gpu.mojo # GC + entropy kernels + launch wrappers

benchmarks/               # harness.mojo + bench_{kmer,alignment,memory}.mojo, record.sh
tests/                    # unit tests + real-genome fixtures (PhiX174, SARS-CoV-2, E. coli)
```

## What's implemented

| Domain | CPU | Tested | GPU kernel | Notes |
|---|---|---|---|---|
| DNA encode / decode / revcomp | ✅ | ✅ | — | `NMask` tracks ambiguous bases |
| SequenceBatch (SoA) / SequenceView | ✅ | ✅ | — | shared buffers, per-seq offsets |
| K-mer extraction (canonical hashes) | ✅ | ✅ | ✅ | one block per sequence, threads stride positions |
| K-mer frequency table | ✅ | ✅ | — | flat open-addressing hash table (`2^table_bits`) |
| (w, k) minimizer sketch | ✅ | ✅ | — | O(L) monotonic-deque sliding minimum |
| Smith-Waterman (banded, local) | ✅ | ✅ | ✅ | 3-row ring buffer; affine gaps |
| Needleman-Wunsch (banded, global) | ✅ | ✅ | — | |
| Gap-affine WFA (global, cost model) | ✅ | ✅ | ✅ | furthest-reaching-point wavefronts, O(s²) |
| WFA with CIGAR traceback | ✅ | ✅ | — | full-history O(s²)-memory traceback |
| BiWFA (bidirectional, O(s) memory + traceback) | ✅ | ✅ | ✅ | meet-in-the-middle; GPU kernel emits cost + CIGAR, one block/pair ([spec](docs/BIWFA_GPU_SPEC.md)) |
| Sliding GC content | ✅ | ✅ | ✅ | prefix-sum over packed-word GC popcount |
| Sliding Shannon entropy | ✅ | ✅ | ✅ | sliding histogram (CPU) |
| Linguistic k-mer complexity | ✅ | ✅ | — | |

"Tested" = covered by a unit test in `tests/` that runs in `pixi run test`. GPU kernels are
**CPU-parity-validated** on a real accelerator by guarded tests in
[`tests/test_gpu_parity.mojo`](tests/test_gpu_parity.mojo) (`pixi run test-gpu`): they run on a GPU
box and compile-skip on CPU-only CI. The GPU BiWFA kernel adds cost, CIGAR-re-scoring, and
gap-straddle parity tests (see [`docs/GPU_AUDIT.md`](docs/GPU_AUDIT.md)).

### Known limitations

- **GPU kernels are validated but not yet in CI.** All launch-wrapped kernels are now
  CPU-parity-validated on an RTX 5080 (`docs/GPU_AUDIT.md`); the k-mer path shows ~80× kernel-only
  speedup over the single-thread CPU reference. They are correctness-first, not perf-tuned, and
  GitHub's CPU-only runners can't exercise them — the parity tests in `tests/test_gpu_parity.mojo`
  are guarded by `has_accelerator()`, so they run on a GPU box and compile-skip in CI
  (`pixi run test-gpu`).
- **Banded Smith-Waterman on GPU is correct for substitutions only.** Its row-parallel scheme has
  an intra-row horizontal-gap race, so indel-heavy alignments can be undercounted; a correct fix
  processes anti-diagonals. The WFA kernel handles indels correctly and is the robust GPU aligner.
- **GPU kernels are correctness-first, not optimized.** The GC kernel uses a single-thread prefix
  sum and the entropy kernel recomputes its histogram per thread — both are placeholders for tuned
  versions.
- **Apple M-series is not a GPU target.** Mojo's GPU path targets NVIDIA (CUDA) and AMD (ROCm).
- BiWFA replaces the old "CIGAR traceback stubbed" gap for global alignment; the plain
  `wfa_affine_cpu` still returns score/endpoints only (use `wfa_affine_cigar_cpu` or
  `biwfa_affine_cpu` for the aligned path).

## Getting started

The project uses [pixi](https://pixi.sh) with Modular's MAX nightly channel.

```sh
# Run the full test suite (dna, sequence, kmer, alignment, sliding window, real-data, minimizer)
pixi run test

# Run a single test file
pixi run mojo run tests/test_kmer.mojo      # or: pixi run test-kmer

# Benchmarks (CPU)
pixi run bench-kmer      # k-mer throughput
pixi run bench-align     # alignment throughput (incl. BiWFA vs O(s²) traceback)
pixi run bench-memory    # encoding overhead + packing density

# Record benchmarks to JSONL (benchmarks/results/YYYY-MM-DD_<host>.jsonl)
BENCH_HOST=my-machine ./benchmarks/record.sh

# Format sources (requires the dev environment)
pixi run --env dev fmt

# Build an installable package → genomics.mojopkg
pixi run build
```

### Running on a GPU (NVIDIA, WSL2)

MAX only compiles the GPU code paths when it can load the NVIDIA driver. Under WSL2 the driver
libraries live in `/usr/lib/wsl/lib`, which must be on the loader path:

```sh
# any distro: expose the WSL driver libs to MAX/pixi for this shell
LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run mojo run <file>.mojo
```

On **NixOS-WSL**, enable the driver properly in your host config instead:
`wsl.useWindowsDriver = true;` (then `nixos-rebuild switch`). With the libraries visible,
`has_accelerator()` returns `True` and the `comptime if has_accelerator()` branches compile in.

### A tiny example

```mojo
from genomics.core.sequence import SequenceBatch, get_view
from genomics.cpu.sliding_window import gc_content_sliding

var batch = SequenceBatch()
var seq = "ACGTACGTNNGGCC".as_bytes()
batch.add_sequence(seq, len(seq))

var view = get_view(batch, 0)
# gc_content_sliding[window] writes (view.length - window + 1) floats
# into a caller-supplied buffer.
```

See `tests/` for worked usage of every public function, and `tests/fasta_loader.mojo` for
Python-interop helpers that load FASTA fixtures.

## Benchmarking

`benchmarks/harness.mojo` provides LCG-seeded random-DNA generators and result printing on top of
Mojo's `Bench` framework. `record.sh` parses the markdown report from `dump_report()` and appends
one JSONL row per benchmark to `benchmarks/results/`; `analyze.py` summarizes those files. Field
definitions live in `benchmarks/results/schema.md`.

Indicative **single-thread CPU** numbers (Ryzen 9800X3D, linux-64, `2026-07-11`, MAX nightly).
Sequence throughput is in GB/s of input processed; alignment throughput is in **G DP-cells/s**
(the two are not directly comparable):

| Benchmark | Throughput |
|---|---|
| 2-bit encode (10k × 150 bp) | ~0.33 GB/s |
| k-mer extract (k=21, 10k × 150 bp reads) | ~0.20 GB/s |
| k-mer frequency table (k=21, 10k × 150 bp) | ~0.08 GB/s |
| Banded SW (band=32, 500 bp) | ~0.39 G cells/s |
| Banded NW (band=32, 300 bp) | ~0.58 G cells/s |
| Gap-affine WFA (max_error=200, 1000 bp) | ~0.60 G cells/s |

These are single-thread scalar-reference baselines for tracking regressions, not tuned results —
which is the point of keeping them next to the (future) GPU numbers.

**BiWFA trades speed for memory.** At the same inputs, BiWFA's furthest-reaching recomputation
runs slower than the full-history O(s²) CIGAR table (~4× slower in wall-time at 500 bp /
max_error=200), but its peak wavefront storage is far smaller and the gap widens with edit cost:
**~5× less memory at s=40, ~66× at s=500, ~133× at s=1000** (analytic model in
`bench_biwfa_memory_model`). That is exactly the tradeoff BiWFA exists to make.

## Testing against real genomes

`tests/fixtures/` holds real sequences — PhiX174 (NC_001422.1, 5386 bp), SARS-CoV-2
(NC_045512.2, 29903 bp), and an *E. coli* 16S region (V00613.1). `pixi run test-real-data`
exercises the library end-to-end on these via the FASTA loader. Re-download with
`bash tests/fixtures/download.sh`.

## Continuous integration

`.github/workflows/ci.yml` runs `pixi run test` on every push and pull request (Ubuntu,
**CPU-only** — GitHub's runners have no accelerator), and runs the benchmarks in a non-blocking
step. `benchmark.yml` handles benchmark recording. GPU coverage therefore has to come from local
runs on a real accelerator until a GPU CI runner is added.

## Direction

The primitives are converging on one spine: a **GPU-native genome sketching & comparison engine**.
The natural arc reuses everything here —

```
sequences ─► minimizers ─► FracMinHash sketch ─► all-vs-all ANI / containment ─► heatmap + dotplot
             (done)         (next)                (next)
```

— where each stage is a recognizable modern method (Mash / sourmash FracMinHash; skani-style
ANI) and the all-vs-all comparison is an embarrassingly parallel GPU matrix problem. Alignment
(BiWFA) provides the exact, memory-lean pairwise path alongside the sketching approximation. See
`docs/ROADMAP.md` for the full menu and phasing.

## A note on Mojo syntax

This project tracks **MAX nightly**, where the language has diverged substantially from older
tutorials and from most pretrained knowledge. Key differences used throughout the codebase:

| Old | Current |
|---|---|
| `fn` | `def` |
| `alias X = …` | `comptime X = …` |
| `let x` / `var x` | `var x` |
| `inout` | `mut` |
| `inout self` in `__init__` | `out self` |
| `@value` | `@fieldwise_init` + explicit traits |
| `from sys import …` | `from std.sys import …` |
| `constrained(…)` | `comptime assert …` |

`def` does **not** imply `raises`; numeric conversions are always explicit (`Float32(i)`,
`Int(u)`); `List` uses bracket literals (`[1, 2, 3]`); ownership transfer uses `^`. When in doubt,
match the surrounding source rather than pretrained Mojo.

## License

MIT © 2026 Mario Panuco. See [LICENSE](LICENSE).
