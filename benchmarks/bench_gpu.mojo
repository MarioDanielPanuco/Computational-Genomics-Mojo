"""
CPU reference vs GPU kernel wall-time comparison, one row per kernel.

Definitions (all times are wall-clock from `perf_counter_ns`, reported as the
median over repetitions of one whole-batch pass):

  cpu      single-thread CPU reference, looping over every item of the batch
           (includes `get_view`'s per-sequence copy; output scratch preallocated).
           Median of CPU_REPS passes.
  kernel   GPU launch + `synchronize()` with all inputs already resident on the
           device (includes the launch wrapper's output fill/allocation; excludes
           JIT: one untimed warm-up launch precedes the timed ones).
           Median of GPU_REPS launches.
  e2e      host->device upload of every input buffer + launch + synchronize +
           `map_to_host` and an element-wise read of the full output on the host.
           Median of GPU_REPS passes.
  x kernel = cpu / kernel, x e2e = cpu / e2e (ratios of the medians above).
  mismatch = number of output elements where GPU != CPU on this exact input
           (exact for integers; |diff| > 1e-4 for Float32 window statistics).

Run: LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run bench-gpu
"""
from std.sys import has_accelerator
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from genomics.core.sequence import SequenceBatch, get_view
from genomics.core.dna import BASES_PER_WORD
from genomics.cpu.kmer_cpu import extract_kmers
from genomics.cpu.align_cpu import (
    smith_waterman_banded, default_config, wfa_affine_cpu, biwfa_affine_cpu,
    default_wfa_config,
)
from genomics.cpu.sliding_window import gc_content_sliding, sequence_entropy_sliding
from genomics.gpu.device import GenomicsDevice
from genomics.gpu.kmer_gpu import launch_kmer_extract
from genomics.gpu.align_gpu import launch_banded_sw, launch_wfa_affine
from genomics.gpu.biwfa_gpu import launch_biwfa_affine
from genomics.gpu.sliding_window_gpu import launch_gc_content, launch_entropy
from benchmarks.harness import make_random_batch

comptime K = 21
comptime WIN = 16
comptime BAND = 32
comptime MAXERR = 50
comptime WX = 4
comptime WO = 6
comptime WE = 2
comptime CPU_REPS = 5
comptime GPU_REPS = 15


def _median_ms(mut ns: List[Int]) -> Float64:
    for i in range(1, len(ns)):
        var v = ns[i]
        var j = i - 1
        while j >= 0 and ns[j] > v:
            ns[j + 1] = ns[j]
            j -= 1
        ns[j + 1] = v
    return Float64(ns[len(ns) // 2]) / 1.0e6


def _fx(x: Float64, decimals: Int) -> String:
    var scale = 1
    for _ in range(decimals):
        scale *= 10
    var m = Int(x * Float64(scale) + 0.5)
    var frac = String(m % scale)
    while frac.byte_length() < decimals:
        var padded = "0" + frac
        frac = padded
    return String(m // scale) + "." + frac


def _row(name: String, shape: String, cpu: Float64, gk: Float64, ge: Float64, mism: Int):
    print(
        "| " + name + " | " + shape + " | " + _fx(cpu, 3) + " | " + _fx(gk, 3) + " | "
        + _fx(ge, 3) + " | " + _fx(cpu / gk, 1) + " | " + _fx(cpu / ge, 1) + " | "
        + String(mism) + " |"
    )


def _upload_u64(mut device: GenomicsDevice, data: List[UInt64]) raises -> DeviceBuffer[DType.uint64]:
    var n = len(data)
    var hb = device.ctx.enqueue_create_host_buffer[DType.uint64](n)
    var p = hb.unsafe_ptr()
    for i in range(n):
        p[unsafe_offset=i] = data[i]
    var db = device.ctx.enqueue_create_buffer[DType.uint64](n)
    device.ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    return db^


def _fabs(x: Float32) -> Float32:
    return x if x >= 0 else -x


def _pairs(
    n: Int, seq_len: Int, with_del: Bool,
    mut queries: SequenceBatch, mut refs: SequenceBatch,
):
    """Ref = query with a substitution every 25 bp (6 per 150 bp); when with_del,
    odd-indexed pairs also drop ref bases 75 and 76 (one 2-base gap)."""
    var qs = make_random_batch(n, seq_len)
    for i in range(n):
        queries.add_sequence(Span(qs[i]), seq_len)
        var r = List[UInt8](capacity=seq_len)
        var do_del = with_del and i % 2 == 1
        for j in range(seq_len):
            if do_del and (j == 75 or j == 76):
                continue
            var b = qs[i][j]
            if j % 25 == 12:
                b = UInt8(67) if b == UInt8(65) else UInt8(65)
            r.append(b)
        refs.add_sequence(Span(r), len(r))


# ===----------------------------------------------------------------------=== #
# k-mer extraction
# ===----------------------------------------------------------------------=== #

def bench_kmer(n_seqs: Int, seq_len: Int) raises -> Int:
    var seqs = make_random_batch(n_seqs, seq_len)
    var batch = SequenceBatch(capacity=n_seqs)
    for i in range(n_seqs):
        batch.add_sequence(Span(seqs[i]), seq_len)
    var total_words = len(batch.packed)
    var nk = seq_len - K + 1
    var kb = List[UInt64](capacity=nk)
    var vb = List[Bool](capacity=nk)
    for _ in range(nk):
        kb.append(0)
        vb.append(False)
    var sink = 0

    var cpu_t = List[Int]()
    for _ in range(CPU_REPS):
        var t0 = perf_counter_ns()
        for i in range(n_seqs):
            var view = get_view(batch, i)
            sink += extract_kmers[K](
                view,
                rebind[Pointer[UInt64, MutAnyOrigin]](kb.unsafe_ptr()),
                rebind[Pointer[Bool, MutAnyOrigin]](vb.unsafe_ptr()),
                canonical=True,
            )
            sink += Int(kb[nk - 1] & 1)
        cpu_t.append(Int(perf_counter_ns() - t0))

    var nmask_data = List[UInt64](capacity=total_words)
    for i in range(total_words):
        nmask_data.append(batch.n_masks[i].data)
    var out_slots = total_words * BASES_PER_WORD

    var device = GenomicsDevice()
    var packed_buf = device.upload_batch_packed(batch)
    var nmask_buf = _upload_u64(device, nmask_data)
    var lengths_buf = device.upload_lengths(batch)
    var offsets_buf = device.upload_offsets(batch)
    var gk = device.ctx.enqueue_create_buffer[DType.uint64](out_slots)
    var gv = device.ctx.enqueue_create_buffer[DType.uint8](out_slots)
    launch_kmer_extract[K](
        device, packed_buf, nmask_buf, lengths_buf, offsets_buf, gk, gv, n_seqs, total_words
    )
    device.synchronize()

    var ker_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        launch_kmer_extract[K](
            device, packed_buf, nmask_buf, lengths_buf, offsets_buf, gk, gv, n_seqs, total_words
        )
        device.synchronize()
        ker_t.append(Int(perf_counter_ns() - t0))

    var e2e_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var p2 = device.upload_batch_packed(batch)
        var m2 = _upload_u64(device, nmask_data)
        var l2 = device.upload_lengths(batch)
        var o2 = device.upload_offsets(batch)
        var k2 = device.ctx.enqueue_create_buffer[DType.uint64](out_slots)
        var v2 = device.ctx.enqueue_create_buffer[DType.uint8](out_slots)
        launch_kmer_extract[K](device, p2, m2, l2, o2, k2, v2, n_seqs, total_words)
        device.synchronize()
        var acc: UInt64 = 0
        with k2.map_to_host() as kh:
            with v2.map_to_host() as vh:
                for j in range(out_slots):
                    acc += UInt64(kh[j]) + UInt64(vh[j])
        sink += Int(acc & 1)
        e2e_t.append(Int(perf_counter_ns() - t0))

    var mism = 0
    with gk.map_to_host() as gkh:
        with gv.map_to_host() as gvh:
            for i in range(n_seqs):
                var view = get_view(batch, i)
                _ = extract_kmers[K](
                    view,
                    rebind[Pointer[UInt64, MutAnyOrigin]](kb.unsafe_ptr()),
                    rebind[Pointer[Bool, MutAnyOrigin]](vb.unsafe_ptr()),
                    canonical=True,
                )
                var base = batch.offsets[i] * BASES_PER_WORD
                for pos in range(nk):
                    var g_valid = gvh[base + pos] == 1
                    if g_valid != vb[pos]:
                        mism += 1
                    elif vb[pos] and UInt64(gkh[base + pos]) != kb[pos]:
                        mism += 1

    _row(
        "k-mer extract + hash (k=21, canonical)",
        String(n_seqs) + " x " + String(seq_len) + " bp",
        _median_ms(cpu_t), _median_ms(ker_t), _median_ms(e2e_t), mism,
    )
    return sink


# ===----------------------------------------------------------------------=== #
# Sliding-window GC content / Shannon entropy
# ===----------------------------------------------------------------------=== #

def _launch_sl[entropy: Bool](
    mut device: GenomicsDevice,
    mut packed: DeviceBuffer[DType.uint64],
    mut lens: DeviceBuffer[DType.int32],
    mut offs: DeviceBuffer[DType.int32],
    n_seqs: Int, total_words: Int,
) raises -> DeviceBuffer[DType.float32]:
    comptime if entropy:
        return launch_entropy[WIN](device, packed, lens, offs, n_seqs, total_words)
    else:
        return launch_gc_content[WIN](device, packed, lens, offs, n_seqs, total_words)


def _sl_name[entropy: Bool]() -> String:
    comptime if entropy:
        return "Sliding Shannon entropy (w=16)"
    else:
        return "Sliding GC content (w=16)"


def bench_sliding[entropy: Bool](n_seqs: Int, seq_len: Int) raises -> Int:
    var seqs = make_random_batch(n_seqs, seq_len)
    var batch = SequenceBatch(capacity=n_seqs)
    for i in range(n_seqs):
        batch.add_sequence(Span(seqs[i]), seq_len)
    var total_words = len(batch.packed)
    var n_out = seq_len - WIN + 1
    var buf = List[Float32](capacity=n_out)
    for _ in range(n_out):
        buf.append(0.0)
    var sink = 0
    var out_slots = total_words * BASES_PER_WORD

    var cpu_t = List[Int]()
    for _ in range(CPU_REPS):
        var t0 = perf_counter_ns()
        for i in range(n_seqs):
            var view = get_view(batch, i)
            comptime if entropy:
                sequence_entropy_sliding[WIN](view, rebind[Pointer[Float32, MutAnyOrigin]](buf.unsafe_ptr()))
            else:
                gc_content_sliding[WIN](view, rebind[Pointer[Float32, MutAnyOrigin]](buf.unsafe_ptr()))
            sink += Int(buf[n_out - 1] > 0.5)
        cpu_t.append(Int(perf_counter_ns() - t0))

    var device = GenomicsDevice()
    var packed = device.upload_batch_packed(batch)
    var lens = device.upload_lengths(batch)
    var offs = device.upload_offsets(batch)
    var out = _launch_sl[entropy](device, packed, lens, offs, n_seqs, total_words)
    device.synchronize()

    var ker_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var o = _launch_sl[entropy](device, packed, lens, offs, n_seqs, total_words)
        device.synchronize()
        ker_t.append(Int(perf_counter_ns() - t0))

    var e2e_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var p2 = device.upload_batch_packed(batch)
        var l2 = device.upload_lengths(batch)
        var o2 = device.upload_offsets(batch)
        var r2 = _launch_sl[entropy](device, p2, l2, o2, n_seqs, total_words)
        device.synchronize()
        var acc: Float32 = 0.0
        with r2.map_to_host() as rh:
            for j in range(out_slots):
                acc += Float32(rh[j])
        sink += Int(acc > 1.0)
        e2e_t.append(Int(perf_counter_ns() - t0))

    var mism = 0
    with out.map_to_host() as gh:
        for i in range(n_seqs):
            var view = get_view(batch, i)
            comptime if entropy:
                sequence_entropy_sliding[WIN](view, rebind[Pointer[Float32, MutAnyOrigin]](buf.unsafe_ptr()))
            else:
                gc_content_sliding[WIN](view, rebind[Pointer[Float32, MutAnyOrigin]](buf.unsafe_ptr()))
            var base = batch.offsets[i] * BASES_PER_WORD
            for pos in range(n_out):
                if _fabs(Float32(gh[base + pos]) - buf[pos]) > Float32(1.0e-4):
                    mism += 1

    _row(
        _sl_name[entropy](), String(n_seqs) + " x " + String(seq_len) + " bp",
        _median_ms(cpu_t), _median_ms(ker_t), _median_ms(e2e_t), mism,
    )
    return sink


# ===----------------------------------------------------------------------=== #
# Alignment: banded SW (score), gap-affine WFA (cost), BiWFA (cost + CIGAR)
# ===----------------------------------------------------------------------=== #

def bench_sw(n_pairs: Int, seq_len: Int) raises -> Int:
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    _pairs(n_pairs, seq_len, False, queries, refs)  # substitutions only (GPU SW limit)
    var total_words = len(queries.packed)
    var cfg = default_config()
    cfg.band_width = BAND
    var cpu_scores = List[Int](capacity=n_pairs)
    for _ in range(n_pairs):
        cpu_scores.append(0)
    var sink = 0

    var cpu_t = List[Int]()
    for _ in range(CPU_REPS):
        var t0 = perf_counter_ns()
        for i in range(n_pairs):
            cpu_scores[i] = smith_waterman_banded(get_view(queries, i), get_view(refs, i), cfg).score
        cpu_t.append(Int(perf_counter_ns() - t0))

    var device = GenomicsDevice()
    var qp = device.upload_batch_packed(queries)
    var rp = device.upload_batch_packed(refs)
    var ql = device.upload_lengths(queries)
    var rl = device.upload_lengths(refs)
    var qo = device.upload_offsets(queries)
    var ro = device.upload_offsets(refs)
    var out = launch_banded_sw[BAND](device, qp, rp, ql, rl, qo, ro, n_pairs, total_words)
    device.synchronize()

    var ker_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var o = launch_banded_sw[BAND](device, qp, rp, ql, rl, qo, ro, n_pairs, total_words)
        device.synchronize()
        ker_t.append(Int(perf_counter_ns() - t0))

    var e2e_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var qp2 = device.upload_batch_packed(queries)
        var rp2 = device.upload_batch_packed(refs)
        var ql2 = device.upload_lengths(queries)
        var rl2 = device.upload_lengths(refs)
        var qo2 = device.upload_offsets(queries)
        var ro2 = device.upload_offsets(refs)
        var o = launch_banded_sw[BAND](device, qp2, rp2, ql2, rl2, qo2, ro2, n_pairs, total_words)
        device.synchronize()
        with o.map_to_host() as oh:
            for i in range(n_pairs):
                sink += Int(oh[i])
        e2e_t.append(Int(perf_counter_ns() - t0))

    var mism = 0
    with out.map_to_host() as gs:
        for i in range(n_pairs):
            if Int(gs[i]) != cpu_scores[i]:
                mism += 1
    _row(
        "Banded Smith-Waterman score (band=32, subs only)",
        String(n_pairs) + " pairs x " + String(seq_len) + " bp",
        _median_ms(cpu_t), _median_ms(ker_t), _median_ms(e2e_t), mism,
    )
    return sink


def bench_wfa(n_pairs: Int, seq_len: Int) raises -> Int:
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    _pairs(n_pairs, seq_len, True, queries, refs)
    var total_words = len(queries.packed)
    var cfg = default_wfa_config()
    cfg.x = WX
    cfg.o = WO
    cfg.e = WE
    cfg.max_error = MAXERR
    var cpu_costs = List[Int](capacity=n_pairs)
    for _ in range(n_pairs):
        cpu_costs.append(0)
    var sink = 0

    var cpu_t = List[Int]()
    for _ in range(CPU_REPS):
        var t0 = perf_counter_ns()
        for i in range(n_pairs):
            cpu_costs[i] = wfa_affine_cpu(get_view(queries, i), get_view(refs, i), cfg)
        cpu_t.append(Int(perf_counter_ns() - t0))

    var device = GenomicsDevice()
    var qp = device.upload_batch_packed(queries)
    var rp = device.upload_batch_packed(refs)
    var ql = device.upload_lengths(queries)
    var rl = device.upload_lengths(refs)
    var qo = device.upload_offsets(queries)
    var ro = device.upload_offsets(refs)
    var out = launch_wfa_affine[MAXERR, WX, WO, WE](device, qp, rp, ql, rl, qo, ro, n_pairs, total_words)
    device.synchronize()

    var ker_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var o = launch_wfa_affine[MAXERR, WX, WO, WE](device, qp, rp, ql, rl, qo, ro, n_pairs, total_words)
        device.synchronize()
        ker_t.append(Int(perf_counter_ns() - t0))

    var e2e_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var qp2 = device.upload_batch_packed(queries)
        var rp2 = device.upload_batch_packed(refs)
        var ql2 = device.upload_lengths(queries)
        var rl2 = device.upload_lengths(refs)
        var qo2 = device.upload_offsets(queries)
        var ro2 = device.upload_offsets(refs)
        var o = launch_wfa_affine[MAXERR, WX, WO, WE](device, qp2, rp2, ql2, rl2, qo2, ro2, n_pairs, total_words)
        device.synchronize()
        with o.map_to_host() as oh:
            for i in range(n_pairs):
                sink += Int(oh[i])
        e2e_t.append(Int(perf_counter_ns() - t0))

    var mism = 0
    with out.map_to_host() as gs:
        for i in range(n_pairs):
            if Int(gs[i]) != cpu_costs[i]:
                mism += 1
    _row(
        "Gap-affine WFA cost (x=4,o=6,e=2, subs + indels)",
        String(n_pairs) + " pairs x " + String(seq_len) + " bp",
        _median_ms(cpu_t), _median_ms(ker_t), _median_ms(e2e_t), mism,
    )
    return sink


def bench_biwfa(n_pairs: Int, seq_len: Int) raises -> Int:
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    _pairs(n_pairs, seq_len, True, queries, refs)
    var total_words = len(queries.packed)
    var cfg = default_wfa_config()
    cfg.x = WX
    cfg.o = WO
    cfg.e = WE
    cfg.max_error = MAXERR
    var cpu_costs = List[Int](capacity=n_pairs)
    for _ in range(n_pairs):
        cpu_costs.append(0)
    var sink = 0
    var max_cigar = 2 * seq_len + 16

    var cpu_t = List[Int]()
    for _ in range(CPU_REPS):
        var t0 = perf_counter_ns()
        for i in range(n_pairs):
            var res = biwfa_affine_cpu(get_view(queries, i), get_view(refs, i), cfg)
            cpu_costs[i] = res.score
            sink += res.cigar.byte_length()
        cpu_t.append(Int(perf_counter_ns() - t0))

    var device = GenomicsDevice()
    var qp = device.upload_batch_packed(queries)
    var rp = device.upload_batch_packed(refs)
    var ql = device.upload_lengths(queries)
    var rl = device.upload_lengths(refs)
    var qo = device.upload_offsets(queries)
    var ro = device.upload_offsets(refs)
    var out_cost = device.alloc_int32(n_pairs)
    var out_clen = device.alloc_int32(n_pairs)
    var out_cigar = device.alloc_uint8(n_pairs * max_cigar)
    launch_biwfa_affine[MAXERR, WX, WO, WE](
        device, qp, rp, ql, rl, qo, ro, out_cost, out_cigar, out_clen,
        n_pairs, total_words, max_cigar,
    )
    device.synchronize()

    var ker_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        launch_biwfa_affine[MAXERR, WX, WO, WE](
            device, qp, rp, ql, rl, qo, ro, out_cost, out_cigar, out_clen,
            n_pairs, total_words, max_cigar,
        )
        device.synchronize()
        ker_t.append(Int(perf_counter_ns() - t0))

    var e2e_t = List[Int]()
    for _ in range(GPU_REPS):
        var t0 = perf_counter_ns()
        var qp2 = device.upload_batch_packed(queries)
        var rp2 = device.upload_batch_packed(refs)
        var ql2 = device.upload_lengths(queries)
        var rl2 = device.upload_lengths(refs)
        var qo2 = device.upload_offsets(queries)
        var ro2 = device.upload_offsets(refs)
        var c2 = device.alloc_int32(n_pairs)
        var n2 = device.alloc_int32(n_pairs)
        var g2 = device.alloc_uint8(n_pairs * max_cigar)
        launch_biwfa_affine[MAXERR, WX, WO, WE](
            device, qp2, rp2, ql2, rl2, qo2, ro2, c2, g2, n2,
            n_pairs, total_words, max_cigar,
        )
        device.synchronize()
        with c2.map_to_host() as ch:
            with n2.map_to_host() as nh:
                with g2.map_to_host() as gh:
                    for i in range(n_pairs):
                        sink += Int(ch[i])
                        for j in range(Int(nh[i])):
                            sink += Int(gh[i * max_cigar + j])
        e2e_t.append(Int(perf_counter_ns() - t0))

    var mism = 0
    with out_cost.map_to_host() as gs:
        for i in range(n_pairs):
            if Int(gs[i]) != cpu_costs[i]:
                mism += 1
    _row(
        "BiWFA cost + CIGAR (x=4,o=6,e=2, subs + indels)",
        String(n_pairs) + " pairs x " + String(seq_len) + " bp",
        _median_ms(cpu_t), _median_ms(ker_t), _median_ms(e2e_t), mism,
    )
    return sink


def main() raises:
    comptime if has_accelerator():
        print("| Kernel | Batch | cpu (ms) | kernel (ms) | e2e (ms) | x kernel | x e2e | mismatch |")
        print("|---|---|---|---|---|---|---|---|")
        var sink = 0
        sink += bench_kmer(10000, 150)
        sink += bench_sliding[False](10000, 150)
        sink += bench_sliding[True](10000, 150)
        sink += bench_sw(4096, 150)
        sink += bench_wfa(4096, 150)
        sink += bench_biwfa(4096, 150)
        print("\nchecksum (ignore):", sink)
    else:
        print("[skip] No GPU accelerator found")
