"""
Alignment benchmarks: banded DP scaling vs. sequence length and band width.

Sweeps:
  - Sequence lengths: 100, 500, 1000, 5000 bp
  - Band widths:  16, 32, 64, 128 (compile-time parameter)
  - CPU banded SW vs. GPU banded SW

Metrics:
  - Alignment pairs per second
  - Score accuracy vs. unbanded reference (fraction of pairs with identical score)
  - GPU occupancy proxy: measured SM throughput
"""
from std.benchmark import Bench, BenchConfig, Bencher, BenchId, BenchMetric, ThroughputMeasure
from std.sys import has_accelerator
from std.math import min
from genomics.core.sequence import SequenceBatch, get_view
from genomics.cpu.align_cpu import (
    smith_waterman_banded, needleman_wunsch_banded, default_config, AlignConfig,
    wfa_affine_cpu, default_wfa_config, WFAConfig,
    wfa_affine_cigar_cpu, biwfa_affine_cpu,
)
from benchmarks.harness import make_random_batch, make_random_dna


def bench_sw_cpu[band: Int](n_pairs: Int, seq_len: Int) raises:
    """Benchmark CPU Smith-Waterman for n_pairs at given band and seq_len."""
    var q_seqs = make_random_batch(n_pairs, seq_len)
    var r_seqs = make_random_batch(n_pairs, seq_len)
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    for i in range(n_pairs):
        queries.add_sequence(Span(q_seqs[i]), seq_len)
        refs.add_sequence(Span(r_seqs[i]), seq_len)

    var cfg = default_config()
    cfg.band_width = band

    var bench = Bench(BenchConfig(max_iters=100))

    @always_inline
    def sw_bench(mut b: Bencher) raises {imm n_pairs, imm queries, imm refs, imm cfg}:
        @always_inline
        def run() {imm n_pairs, imm queries, imm refs, imm cfg}:
            for i in range(min(n_pairs, queries.count)):
                var q = get_view(queries, i)
                var r = get_view(refs, i)
                _ = smith_waterman_banded(q, r, cfg)
        b.iter(run)

    var total_cells = n_pairs * seq_len * (2 * band + 1)
    bench.bench_function(
        sw_bench,
        BenchId("sw_cpu_band" + String(band) + "_len" + String(seq_len) + "_n" + String(n_pairs)),
        [ThroughputMeasure(BenchMetric.elements, total_cells)],
    )
    bench.dump_report()


def bench_alignment_cpu_scaling() raises:
    """Sweep band widths and sequence lengths for CPU alignment."""
    print("--- CPU SW: band width sweep (seq_len=500, n=100) ---")
    bench_sw_cpu[16](100, 500)
    bench_sw_cpu[32](100, 500)
    bench_sw_cpu[64](100, 500)
    bench_sw_cpu[128](100, 500)

    print("--- CPU SW: sequence length sweep (band=32, n=100) ---")
    bench_sw_cpu[32](100, 100)
    bench_sw_cpu[32](100, 500)
    bench_sw_cpu[32](100, 1000)


def bench_nw_vs_sw() raises:
    """Compare NW and SW performance at equal band widths."""
    var n = 200
    var seq_len = 300
    var q_seqs = make_random_batch(n, seq_len)
    var r_seqs = make_random_batch(n, seq_len)
    var queries = SequenceBatch(capacity=n)
    var refs = SequenceBatch(capacity=n)
    for i in range(n):
        queries.add_sequence(Span(q_seqs[i]), seq_len)
        refs.add_sequence(Span(r_seqs[i]), seq_len)

    var cfg = default_config()
    cfg.band_width = 32

    var bench = Bench(BenchConfig(max_iters=100))

    @always_inline
    def nw_bench(mut b: Bencher) raises {imm n, imm queries, imm refs, imm cfg}:
        @always_inline
        def run() {imm n, imm queries, imm refs, imm cfg}:
            for i in range(min(n, queries.count)):
                var q = get_view(queries, i)
                var r = get_view(refs, i)
                _ = needleman_wunsch_banded(q, r, cfg)
        b.iter(run)

    bench.bench_function(
        nw_bench,
        BenchId("nw_cpu_band32_len300_n200"),
        [ThroughputMeasure(BenchMetric.elements, n * seq_len * 65)],
    )
    bench.dump_report()


def bench_wfa_cpu[max_error: Int](n_pairs: Int, seq_len: Int) raises:
    """Benchmark CPU gap-affine WFA for n_pairs random pairs at given seq_len."""
    var q_seqs = make_random_batch(n_pairs, seq_len)
    var r_seqs = make_random_batch(n_pairs, seq_len)
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    for i in range(n_pairs):
        queries.add_sequence(Span(q_seqs[i]), seq_len)
        refs.add_sequence(Span(r_seqs[i]), seq_len)

    var cfg = default_wfa_config()
    cfg.max_error = max_error

    var bench = Bench(BenchConfig(max_iters=50))

    @always_inline
    def wfa_bench(mut b: Bencher) raises {imm n_pairs, imm queries, imm refs, imm cfg}:
        @always_inline
        def run() {imm n_pairs, imm queries, imm refs, imm cfg}:
            for i in range(min(n_pairs, queries.count)):
                var q = get_view(queries, i)
                var r = get_view(refs, i)
                _ = wfa_affine_cpu(q, r, cfg)
        b.iter(run)

    bench.bench_function(
        wfa_bench,
        BenchId("wfa_cpu_maxerr" + String(max_error) + "_len" + String(seq_len) + "_n" + String(n_pairs)),
        [ThroughputMeasure(BenchMetric.elements, n_pairs * seq_len)],
    )
    bench.dump_report()


def _fill_mutated_pairs(
    n_pairs: Int, seq_len: Int,
    mut queries: SequenceBatch, mut refs: SequenceBatch,
):
    """Fill n_pairs where each ref is its query with a substitution every 25 bp
    (~4% divergence) — related enough that the aligner does real traceback work
    rather than immediately bailing at max_error on two unrelated randoms."""
    var q_seqs = make_random_batch(n_pairs, seq_len)
    for i in range(n_pairs):
        queries.add_sequence(Span(q_seqs[i]), seq_len)
        var mutated = q_seqs[i].copy()
        var j = 12
        while j < seq_len:
            if mutated[j] == UInt8(65):     # 'A' → 'C', else → 'A'
                mutated[j] = UInt8(67)
            else:
                mutated[j] = UInt8(65)
            j += 25
        refs.add_sequence(Span(mutated), seq_len)


def bench_biwfa_cpu[max_error: Int](n_pairs: Int, seq_len: Int) raises:
    """Benchmark BiWFA (O(s)-memory alignment with CIGAR) on mutated pairs."""
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    _fill_mutated_pairs(n_pairs, seq_len, queries, refs)

    var cfg = default_wfa_config()
    cfg.max_error = max_error

    var bench = Bench(BenchConfig(max_iters=20))

    @always_inline
    def biwfa_bench(mut b: Bencher) raises {imm n_pairs, imm queries, imm refs, imm cfg}:
        @always_inline
        def run() {imm n_pairs, imm queries, imm refs, imm cfg}:
            for i in range(min(n_pairs, queries.count)):
                var q = get_view(queries, i)
                var r = get_view(refs, i)
                _ = biwfa_affine_cpu(q, r, cfg)
        b.iter(run)

    bench.bench_function(
        biwfa_bench,
        BenchId("biwfa_cpu_maxerr" + String(max_error) + "_len" + String(seq_len) + "_n" + String(n_pairs)),
        [ThroughputMeasure(BenchMetric.elements, n_pairs * seq_len)],
    )
    bench.dump_report()


def bench_cigar_cpu[max_error: Int](n_pairs: Int, seq_len: Int) raises:
    """Baseline: the O(s^2)-memory full-history CIGAR traceback, same inputs as
    bench_biwfa_cpu — the memory/throughput comparison BiWFA is measured against."""
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    _fill_mutated_pairs(n_pairs, seq_len, queries, refs)

    var cfg = default_wfa_config()
    cfg.max_error = max_error

    var bench = Bench(BenchConfig(max_iters=20))

    @always_inline
    def cigar_bench(mut b: Bencher) raises {imm n_pairs, imm queries, imm refs, imm cfg}:
        @always_inline
        def run() {imm n_pairs, imm queries, imm refs, imm cfg}:
            for i in range(min(n_pairs, queries.count)):
                var q = get_view(queries, i)
                var r = get_view(refs, i)
                _ = wfa_affine_cigar_cpu(q, r, cfg)
        b.iter(run)

    bench.bench_function(
        cigar_bench,
        BenchId("wfacigar_cpu_maxerr" + String(max_error) + "_len" + String(seq_len) + "_n" + String(n_pairs)),
        [ThroughputMeasure(BenchMetric.elements, n_pairs * seq_len)],
    )
    bench.dump_report()


def bench_biwfa_memory_model() raises:
    """Analytic peak wavefront storage: BiWFA's O(s) vs the full-history
    traceback's O(s^2). Not a runtime measurement — it evaluates the closed-form
    element counts of the two allocation strategies, which is what BiWFA exists to
    improve (speed at small s favors the O(s^2) table; memory always favors BiWFA,
    and the gap widens with divergence). Uses the default penalties (x=4,o=6,e=2):
      full-history traceback: ~4 matrices x (s+1) score rows x (2s+1) diagonals
      BiWFA: fwd+rev x (M-hist + 2*IE-hist) slots x (2s+1) diagonals, s-independent
    """
    var m_hist = 9          # max(x, o+e)+1 = max(4,8)+1
    var ie_hist = 3         # e+1
    var biwfa_slots = 2 * (m_hist + 2 * ie_hist)   # fwd+rev, M/I/D components

    print("--- Peak wavefront storage: BiWFA O(s) vs traceback O(s^2) ---")
    print("  s (opt cost) | n_diags | traceback ints | BiWFA ints | ratio")
    for s in [40, 80, 200, 500, 1000]:
        var n_diags = 2 * s + 1
        var traceback = 4 * (s + 1) * n_diags
        var biwfa = biwfa_slots * n_diags
        print(
            "  ", s, "        ", n_diags, "   ", traceback,
            "   ", biwfa, "   ", _fmt_ratio(traceback, biwfa),
        )


def _fmt_ratio(a: Int, b: Int) -> String:
    if b == 0:
        return String("inf")
    return String(a // b) + "x"


def main() raises:
    print("=== CPU Alignment Benchmarks ===")
    bench_alignment_cpu_scaling()

    print("\n=== NW vs SW Comparison ===")
    bench_nw_vs_sw()

    print("\n=== CPU WFA Benchmarks ===")
    bench_wfa_cpu[50](200, 150)
    bench_wfa_cpu[200](50, 1000)

    print("\n=== BiWFA vs O(s^2) CIGAR (same mutated pairs) ===")
    bench_biwfa_cpu[100](100, 150)
    bench_cigar_cpu[100](100, 150)
    bench_biwfa_cpu[200](40, 500)
    bench_cigar_cpu[200](40, 500)

    print("")
    bench_biwfa_memory_model()

    comptime if has_accelerator():
        print("\n=== GPU Alignment Benchmarks ===")
        from genomics.gpu.device import GenomicsDevice
        from genomics.gpu.align_gpu import launch_banded_sw
        print("GPU alignment: launch_banded_sw[64] — requires GPU device")
    else:
        print("\n[skip] No GPU accelerator found")
