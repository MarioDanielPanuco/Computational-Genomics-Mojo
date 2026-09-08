"""GPU kernel parity tests — each GPU kernel vs. its CPU reference.

Guarded by `has_accelerator()`, so these compile-and-skip on CPU-only machines
(e.g. CI). On a GPU box, expose the driver first:

    LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run mojo run tests/test_gpu_parity.mojo

See docs/GPU_AUDIT.md for the bugs these tests were written to catch.
"""
from std.sys import has_accelerator
from std.testing import assert_equal, TestSuite
from max.gpu.host import DeviceContext, DeviceBuffer
from genomics.core.sequence import SequenceBatch, get_view
from genomics.core.dna import BASES_PER_WORD
from genomics.cpu.kmer_cpu import extract_kmers
from genomics.cpu.align_cpu import (
    smith_waterman_banded, default_config, wfa_affine_cpu, default_wfa_config,
    WFAConfig,
)
from genomics.cpu.sliding_window import gc_content_sliding, sequence_entropy_sliding
from genomics.gpu.device import GenomicsDevice
from genomics.gpu.kmer_gpu import launch_kmer_extract
from genomics.gpu.align_gpu import launch_banded_sw, launch_wfa_affine, ALIGN_GPU_KERNELS_OK
from genomics.gpu.biwfa_gpu import launch_biwfa_affine
from genomics.gpu.sliding_window_gpu import launch_gc_content, launch_entropy

comptime K = 21
comptime BAND = 32
comptime MAXERR = 50
comptime WX = 4
comptime WO = 6
comptime WE = 2
comptime WIN = 16


# ===----------------------------------------------------------------------=== #
# Shared helpers
# ===----------------------------------------------------------------------=== #

def _make_seq(seed: UInt64, length: Int, n_at: Int) -> List[UInt8]:
    var bases = [UInt8(65), UInt8(67), UInt8(71), UInt8(84)]  # A C G T
    var seq = List[UInt8](capacity=length)
    var state = seed
    for i in range(length):
        state = state * 6364136223846793005 + 1442695040888963407
        if i == n_at:
            seq.append(UInt8(78))  # 'N'
        else:
            seq.append(bases[Int((state >> 62) & 3)])
    return seq^


def _mutate(seq: List[UInt8], every: Int) -> List[UInt8]:
    var m = seq.copy()
    # NOTE: a `while j < len(m): ...; j += every` loop here crashes the Mojo 1.x
    # compiler (DeadArgumentElimination surveyUse failed) — see
    # docs/superpowers/mojo-dae-repro/dae_min.mojo. The range() form is equivalent.
    for j in range(every // 2, len(m), every):
        m[j] = UInt8(67) if m[j] == UInt8(65) else UInt8(65)
    return m^


def _ref_with_del(seq: List[UInt8], sub_every: Int, del_at: Int, del_len: Int) -> List[UInt8]:
    var m = List[UInt8](capacity=seq.byte_length())
    for i in range(seq.byte_length()):
        if i >= del_at and i < del_at + del_len:
            continue
        var b = seq[i]
        if i % sub_every == sub_every // 2:
            b = UInt8(67) if b == UInt8(65) else UInt8(65)
        m.append(b)
    return m^


def _upload_u64(mut device: GenomicsDevice, data: List[UInt64]) raises -> DeviceBuffer[DType.uint64]:
    var n = len(data)
    var hb = device.ctx.enqueue_create_host_buffer[DType.uint64](n)
    var p = hb.unsafe_ptr()
    for i in range(n):
        p[i] = data[i]
    var db = device.ctx.enqueue_create_buffer[DType.uint64](n)
    device.ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    return db^


def _fabs(x: Float32) -> Float32:
    return x if x >= 0 else -x


def _str_bytes(s: String) -> List[UInt8]:
    var b = List[UInt8](capacity=s.byte_length())
    for cp in s.codepoints():
        b.append(UInt8(Int(cp)))
    return b^


def _cig_rescore(cig: List[UInt8], start: Int, n: Int, x: Int, o: Int, e: Int) -> Int:
    """Re-score an ASCII extended CIGAR (X=x, gap=o+len*e, =free)."""
    var cost = 0
    var cnt = 0
    for i in range(start, start + n):
        var ch = Int(cig[i])
        if ch >= 48 and ch <= 57:
            cnt = cnt * 10 + ch - 48
        elif ch == 88:                    # X
            cost += cnt * x
            cnt = 0
        elif ch == 73 or ch == 68:        # I or D
            cost += o + cnt * e
            cnt = 0
        else:                             # = (61)
            cnt = 0
    return cost


def _cig_consume(cig: List[UInt8], start: Int, n: Int, which: Int) -> Int:
    """Bases consumed: which=0 query (= X I), which=1 ref (= X D)."""
    var total = 0
    var cnt = 0
    for i in range(start, start + n):
        var ch = Int(cig[i])
        if ch >= 48 and ch <= 57:
            cnt = cnt * 10 + ch - 48
        else:
            if ch == 61 or ch == 88:      # = X
                total += cnt
            elif ch == 73 and which == 0:  # I → query only
                total += cnt
            elif ch == 68 and which == 1:  # D → ref only
                total += cnt
            cnt = 0
    return total


def _run_biwfa_cigar[gpu_ok: Bool = ALIGN_GPU_KERNELS_OK](
    mut queries: SequenceBatch, mut refs: SequenceBatch, cfg: WFAConfig
) raises:
    """Launch GPU BiWFA and assert every CIGAR re-scores to the CPU optimum and
    consumes exactly the query/ref lengths (cost compared by re-scoring, never by
    CIGAR string — optimal alignments can tie)."""
    var n_pairs = queries.count
    var cpu_costs = List[Int]()
    for i in range(n_pairs):
        cpu_costs.append(wfa_affine_cpu(get_view(queries, i), get_view(refs, i), cfg))

    var device = GenomicsDevice()
    var q_packed = device.upload_batch_packed(queries)
    var r_packed = device.upload_batch_packed(refs)
    var q_len = device.upload_lengths(queries)
    var r_len = device.upload_lengths(refs)
    var q_off = device.upload_offsets(queries)
    var r_off = device.upload_offsets(refs)
    var total_words = len(queries.packed)

    var max_cigar = 512
    var out_cost = device.alloc_int32(n_pairs)
    out_cost.enqueue_fill(0)
    var out_clen = device.alloc_int32(n_pairs)
    out_clen.enqueue_fill(0)
    var out_cigar = device.alloc_uint8(n_pairs * max_cigar)
    out_cigar.enqueue_fill(0)

    launch_biwfa_affine[MAXERR, WX, WO, WE](
        device, q_packed, r_packed, q_len, r_len, q_off, r_off,
        out_cost, out_cigar, out_clen, n_pairs, total_words, max_cigar,
    )
    device.synchronize()

    var costs = List[Int]()
    var clens = List[Int]()
    with out_cost.map_to_host() as gc:
        for i in range(n_pairs):
            costs.append(Int(gc[i]))
    with out_clen.map_to_host() as gl:
        for i in range(n_pairs):
            clens.append(Int(gl[i]))
    var cig = List[UInt8]()
    with out_cigar.map_to_host() as gh:
        for i in range(n_pairs * max_cigar):
            cig.append(UInt8(gh[i]))

    var cost_mism = 0
    var score_mism = 0
    var qlen_mism = 0
    var rlen_mism = 0
    for i in range(n_pairs):
        if costs[i] != cpu_costs[i]:
            cost_mism += 1
            continue
        var base = i * max_cigar
        var n = clens[i]
        if _cig_rescore(cig, base, n, cfg.x, cfg.o, cfg.e) != cpu_costs[i]:
            score_mism += 1
        if _cig_consume(cig, base, n, 0) != queries.lengths[i]:
            qlen_mism += 1
        if _cig_consume(cig, base, n, 1) != refs.lengths[i]:
            rlen_mism += 1
    assert_equal(cost_mism, 0)
    assert_equal(score_mism, 0)
    assert_equal(qlen_mism, 0)
    assert_equal(rlen_mism, 0)


# ===----------------------------------------------------------------------=== #
# Parity tests (skip when no accelerator)
# ===----------------------------------------------------------------------=== #

def test_kmer_gpu_parity() raises:
    comptime if has_accelerator():
        var lengths = [150, 200, 96]
        var n_positions = [50, -1, -1]  # N in the middle of seq 0
        var batch = SequenceBatch(capacity=len(lengths))
        for i in range(len(lengths)):
            var s = _make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, lengths[i], n_positions[i])
            batch.add_sequence(Span(s), lengths[i])
        var n_seqs = batch.count
        var total_words = len(batch.packed)

        var cpu_kmers = List[List[UInt64]]()
        var cpu_valid = List[List[Bool]]()
        for i in range(n_seqs):
            var view = get_view(batch, i)
            var nk = view.length - K + 1
            var kb = List[UInt64](capacity=nk)
            var vb = List[Bool](capacity=nk)
            for _ in range(nk):
                kb.append(0)
                vb.append(False)
            _ = extract_kmers[K](view, rebind[UnsafePointer[UInt64, MutAnyOrigin]](kb.unsafe_ptr()), rebind[UnsafePointer[Bool, MutAnyOrigin]](vb.unsafe_ptr()), canonical=True)
            cpu_kmers.append(kb^)
            cpu_valid.append(vb^)

        var device = GenomicsDevice()
        var packed_buf = device.upload_batch_packed(batch)
        var nmask_data = List[UInt64](capacity=total_words)
        for i in range(total_words):
            nmask_data.append(batch.n_masks[i].data)
        var nmask_buf = _upload_u64(device, nmask_data)
        var lengths_buf = device.upload_lengths(batch)
        var offsets_buf = device.upload_offsets(batch)
        var out_slots = total_words * BASES_PER_WORD
        var gk = device.ctx.enqueue_create_buffer[DType.uint64](out_slots)
        var gv = device.ctx.enqueue_create_buffer[DType.uint8](out_slots)
        launch_kmer_extract[K](
            device, packed_buf, nmask_buf, lengths_buf, offsets_buf, gk, gv, n_seqs, total_words
        )
        device.synchronize()

        var mism = 0
        with gk.map_to_host() as gkh:
            with gv.map_to_host() as gvh:
                for i in range(n_seqs):
                    var base = batch.offsets[i] * BASES_PER_WORD
                    var nk = batch.lengths[i] - K + 1
                    for pos in range(nk):
                        var g_valid = gvh[base + pos] == 1
                        if g_valid != cpu_valid[i][pos]:
                            mism += 1
                        elif cpu_valid[i][pos] and gkh[base + pos] != cpu_kmers[i][pos]:
                            mism += 1
        assert_equal(mism, 0)


def test_smith_waterman_gpu_parity() raises:
    comptime if has_accelerator() and ALIGN_GPU_KERNELS_OK:
        var n_pairs = 64
        var seq_len = 150
        var queries = SequenceBatch(capacity=n_pairs)
        var refs = SequenceBatch(capacity=n_pairs)
        for i in range(n_pairs):
            var q = _make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, seq_len, -1)
            var r = _mutate(q, 25)  # substitutions only (gap-free optimal)
            queries.add_sequence(Span(q), seq_len)
            refs.add_sequence(Span(r), seq_len)

        var cfg = default_config()
        cfg.match_score = 2
        cfg.mismatch = -3
        cfg.gap_open = -5
        cfg.gap_extend = -2
        cfg.band_width = BAND
        var cpu_scores = List[Int]()
        for i in range(n_pairs):
            cpu_scores.append(smith_waterman_banded(get_view(queries, i), get_view(refs, i), cfg).score)

        var device = GenomicsDevice()
        var q_packed = device.upload_batch_packed(queries)
        var r_packed = device.upload_batch_packed(refs)
        var q_len = device.upload_lengths(queries)
        var r_len = device.upload_lengths(refs)
        var q_off = device.upload_offsets(queries)
        var r_off = device.upload_offsets(refs)
        var total_words = len(queries.packed)
        var scores_buf = launch_banded_sw[BAND](
            device, q_packed, r_packed, q_len, r_len, q_off, r_off, n_pairs, total_words
        )
        device.synchronize()

        var mism = 0
        with scores_buf.map_to_host() as gs:
            for i in range(n_pairs):
                if Int(gs[i]) != cpu_scores[i]:
                    mism += 1
        assert_equal(mism, 0)


def test_wfa_gpu_parity() raises:
    comptime if has_accelerator() and ALIGN_GPU_KERNELS_OK:
        var n_pairs = 64
        var seq_len = 150
        var queries = SequenceBatch(capacity=n_pairs)
        var refs = SequenceBatch(capacity=n_pairs)
        for i in range(n_pairs):
            var q = _make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, seq_len, -1)
            # Alternate substitutions-only and subs + a 2-base deletion.
            var r = _mutate(q, 25) if i % 2 == 0 else _ref_with_del(q, 25, 75, 2)
            queries.add_sequence(Span(q), seq_len)
            refs.add_sequence(Span(r), len(r))

        var cfg = default_wfa_config()
        cfg.x = WX
        cfg.o = WO
        cfg.e = WE
        cfg.max_error = MAXERR
        var cpu_costs = List[Int]()
        for i in range(n_pairs):
            cpu_costs.append(wfa_affine_cpu(get_view(queries, i), get_view(refs, i), cfg))

        var device = GenomicsDevice()
        var q_packed = device.upload_batch_packed(queries)
        var r_packed = device.upload_batch_packed(refs)
        var q_len = device.upload_lengths(queries)
        var r_len = device.upload_lengths(refs)
        var q_off = device.upload_offsets(queries)
        var r_off = device.upload_offsets(refs)
        var total_words = len(queries.packed)
        var scores_buf = launch_wfa_affine[MAXERR, WX, WO, WE](
            device, q_packed, r_packed, q_len, r_len, q_off, r_off, n_pairs, total_words
        )
        device.synchronize()

        var mism = 0
        with scores_buf.map_to_host() as gs:
            for i in range(n_pairs):
                if Int(gs[i]) != cpu_costs[i]:
                    mism += 1
        assert_equal(mism, 0)


def test_sliding_window_gpu_parity() raises:
    comptime if has_accelerator():
        var lengths = [150, 200, 96]
        var batch = SequenceBatch(capacity=len(lengths))
        for i in range(len(lengths)):
            var s = _make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, lengths[i], -1)
            batch.add_sequence(Span(s), lengths[i])
        var n_seqs = batch.count
        var total_words = len(batch.packed)

        var cpu_gc = List[List[Float32]]()
        var cpu_en = List[List[Float32]]()
        for i in range(n_seqs):
            var view = get_view(batch, i)
            var n_out = view.length - WIN + 1
            var gbuf = List[Float32](capacity=n_out)
            var ebuf = List[Float32](capacity=n_out)
            for _ in range(n_out):
                gbuf.append(0.0)
                ebuf.append(0.0)
            gc_content_sliding[WIN](view, rebind[UnsafePointer[Float32, MutAnyOrigin]](gbuf.unsafe_ptr()))
            sequence_entropy_sliding[WIN](view, rebind[UnsafePointer[Float32, MutAnyOrigin]](ebuf.unsafe_ptr()))
            cpu_gc.append(gbuf^)
            cpu_en.append(ebuf^)

        var device = GenomicsDevice()
        var packed = device.upload_batch_packed(batch)
        var lens = device.upload_lengths(batch)
        var offs = device.upload_offsets(batch)
        var gc_buf = launch_gc_content[WIN](device, packed, lens, offs, n_seqs, total_words)
        var en_buf = launch_entropy[WIN](device, packed, lens, offs, n_seqs, total_words)
        device.synchronize()

        var mism = 0
        var tol = Float32(1.0e-4)
        with gc_buf.map_to_host() as gg:
            with en_buf.map_to_host() as ee:
                for i in range(n_seqs):
                    var base = batch.offsets[i] * BASES_PER_WORD
                    var n_out = batch.lengths[i] - WIN + 1
                    for pos in range(n_out):
                        if _fabs(Float32(gg[base + pos]) - cpu_gc[i][pos]) > tol:
                            mism += 1
                        if _fabs(Float32(ee[base + pos]) - cpu_en[i][pos]) > tol:
                            mism += 1
        assert_equal(mism, 0)


def test_biwfa_gpu_cost_parity() raises:
    """GPU BiWFA cost == wfa_affine_cpu across substitution- and indel-bearing pairs."""
    comptime if has_accelerator() and ALIGN_GPU_KERNELS_OK:
        var n_pairs = 64
        var seq_len = 150
        var queries = SequenceBatch(capacity=n_pairs)
        var refs = SequenceBatch(capacity=n_pairs)
        for i in range(n_pairs):
            var q = _make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, seq_len, -1)
            var r = _mutate(q, 25) if i % 2 == 0 else _ref_with_del(q, 25, 75, 2)
            queries.add_sequence(Span(q), seq_len)
            refs.add_sequence(Span(r), len(r))

        var cfg = default_wfa_config()
        cfg.x = WX
        cfg.o = WO
        cfg.e = WE
        cfg.max_error = MAXERR
        var cpu_costs = List[Int]()
        for i in range(n_pairs):
            cpu_costs.append(wfa_affine_cpu(get_view(queries, i), get_view(refs, i), cfg))

        var device = GenomicsDevice()
        var q_packed = device.upload_batch_packed(queries)
        var r_packed = device.upload_batch_packed(refs)
        var q_len = device.upload_lengths(queries)
        var r_len = device.upload_lengths(refs)
        var q_off = device.upload_offsets(queries)
        var r_off = device.upload_offsets(refs)
        var total_words = len(queries.packed)

        var max_cigar = 2 * seq_len + 16
        var out_cost = device.alloc_int32(n_pairs)
        out_cost.enqueue_fill(0)
        var out_clen = device.alloc_int32(n_pairs)
        out_clen.enqueue_fill(0)
        var out_cigar = device.alloc_uint8(n_pairs * max_cigar)
        out_cigar.enqueue_fill(0)

        launch_biwfa_affine[MAXERR, WX, WO, WE](
            device, q_packed, r_packed, q_len, r_len, q_off, r_off,
            out_cost, out_cigar, out_clen, n_pairs, total_words, max_cigar,
        )
        device.synchronize()

        var mism = 0
        with out_cost.map_to_host() as gc:
            for i in range(n_pairs):
                if Int(gc[i]) != cpu_costs[i]:
                    mism += 1
        assert_equal(mism, 0)


def test_biwfa_gpu_cigar_valid() raises:
    """GPU BiWFA CIGAR re-scores to the optimum + consumes exact lengths (subs + indels)."""
    comptime if has_accelerator() and ALIGN_GPU_KERNELS_OK:
        var n_pairs = 48
        var seq_len = 120
        var queries = SequenceBatch(capacity=n_pairs)
        var refs = SequenceBatch(capacity=n_pairs)
        for i in range(n_pairs):
            var q = _make_seq(UInt64(i + 7) * 0x9E3779B97F4A7C15, seq_len, -1)
            var r = _mutate(q, 30) if i % 2 == 0 else _ref_with_del(q, 40, 60, 2)
            queries.add_sequence(Span(q), seq_len)
            refs.add_sequence(Span(r), len(r))
        var cfg = default_wfa_config()
        cfg.x = WX
        cfg.o = WO
        cfg.e = WE
        cfg.max_error = MAXERR
        _run_biwfa_cigar(queries, refs, cfg)


def test_biwfa_gpu_cigar_gap_straddle() raises:
    """Interior gaps whose balanced midpoint lands mid-gap force the O(s²) base
    case (no M-M meet) — the #1 correctness risk, mirrors the CPU BiWFA test."""
    comptime if has_accelerator() and ALIGN_GPU_KERNELS_OK:
        var qs = [
            String("ACGTACGTACGTACGT"),
            String("ACGTACGTTTTTTTTTTACGTACGT"),
            String("ACGTACGTACGTACGTACGTACGT"),
            String("ACGTACGTACGTACGT"),
            String("GATTACAGATTACAGATTACA"),
        ]
        var rs = [
            String("ACGTACGTTTTTTTTTTACGTACGT"),
            String("ACGTACGTACGTACGT"),
            String("ACGTACGTTTACGTACGTAAAAACGTACGT"),
            String("ACGTTTTTTTTTACGT"),
            String("GATTACAGGGGGGATTACAGATTACA"),
        ]
        var queries = SequenceBatch(capacity=len(qs))
        var refs = SequenceBatch(capacity=len(rs))
        for i in range(len(qs)):
            var qb = _str_bytes(qs[i])
            var rb = _str_bytes(rs[i])
            queries.add_sequence(Span(qb), len(qb))
            refs.add_sequence(Span(rb), len(rb))
        var cfg = default_wfa_config()
        cfg.x = WX
        cfg.o = WO
        cfg.e = WE
        cfg.max_error = MAXERR
        _run_biwfa_cigar(queries, refs, cfg)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
