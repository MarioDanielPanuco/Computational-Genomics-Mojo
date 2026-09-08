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
from genomics.gpu.align_gpu import launch_banded_sw, launch_wfa_affine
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
    var j = every // 2
    while j < len(m):
        m[j] = UInt8(67) if m[j] == UInt8(65) else UInt8(65)
        j += every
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


def test_wfa_gpu_parity() raises:
    comptime if has_accelerator():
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
