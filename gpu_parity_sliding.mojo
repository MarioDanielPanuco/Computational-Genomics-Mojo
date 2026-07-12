"""Temporary CPU-vs-GPU parity for sliding-window GC content + Shannon entropy.

    LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run mojo run gpu_parity_sliding.mojo
"""
from genomics.core.sequence import SequenceBatch, get_view
from genomics.core.dna import BASES_PER_WORD
from genomics.cpu.sliding_window import gc_content_sliding, sequence_entropy_sliding
from genomics.gpu.device import GenomicsDevice
from genomics.gpu.sliding_window_gpu import launch_gc_content, launch_entropy

comptime W = 16


def make_seq(seed: UInt64, length: Int) -> List[UInt8]:
    var bases = [UInt8(65), UInt8(67), UInt8(71), UInt8(84)]  # A C G T
    var seq = List[UInt8](capacity=length)
    var state = seed
    for _ in range(length):
        state = state * 6364136223846793005 + 1442695040888963407
        seq.append(bases[Int((state >> 62) & 3)])
    return seq^


def fabs(x: Float32) -> Float32:
    return x if x >= 0 else -x


def main() raises:
    var lengths = [150, 200, 96]
    var batch = SequenceBatch(capacity=len(lengths))
    for i in range(len(lengths)):
        var s = make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, lengths[i])
        batch.add_sequence(Span(s), lengths[i])
    var n_seqs = batch.count
    var total_words = len(batch.packed)

    # CPU reference
    var cpu_gc = List[List[Float32]]()
    var cpu_en = List[List[Float32]]()
    for i in range(n_seqs):
        var view = get_view(batch, i)
        var n_out = view.length - W + 1
        var gbuf = List[Float32](capacity=n_out)
        var ebuf = List[Float32](capacity=n_out)
        for _ in range(n_out):
            gbuf.append(0.0)
            ebuf.append(0.0)
        gc_content_sliding[W](view, gbuf.unsafe_ptr())
        sequence_entropy_sliding[W](view, ebuf.unsafe_ptr())
        cpu_gc.append(gbuf^)
        cpu_en.append(ebuf^)

    # GPU (same uploaded buffers feed both kernels)
    var device = GenomicsDevice()
    var packed = device.upload_batch_packed(batch)
    var lens = device.upload_lengths(batch)
    var offs = device.upload_offsets(batch)
    var gc_buf = launch_gc_content[W](device, packed, lens, offs, n_seqs, total_words)
    var en_buf = launch_entropy[W](device, packed, lens, offs, n_seqs, total_words)
    device.synchronize()

    var gc_mism = 0
    var en_mism = 0
    var tol = Float32(1.0e-4)
    with gc_buf.map_to_host() as gg:
        with en_buf.map_to_host() as ee:
            for i in range(n_seqs):
                var base = batch.offsets[i] * BASES_PER_WORD
                var n_out = batch.lengths[i] - W + 1
                for pos in range(n_out):
                    var g_gpu = Float32(gg[base + pos])
                    var e_gpu = Float32(ee[base + pos])
                    if fabs(g_gpu - cpu_gc[i][pos]) > tol:
                        gc_mism += 1
                        if gc_mism <= 4:
                            print("  GC mismatch seq", i, "pos", pos, "cpu", cpu_gc[i][pos], "gpu", g_gpu)
                    if fabs(e_gpu - cpu_en[i][pos]) > tol:
                        en_mism += 1
                        if en_mism <= 4:
                            print("  entropy mismatch seq", i, "pos", pos, "cpu", cpu_en[i][pos], "gpu", e_gpu)

    print("GC:", gc_mism, "mismatches;  entropy:", en_mism, "mismatches")
    print("SLIDING PARITY PASS" if (gc_mism == 0 and en_mism == 0) else "SLIDING PARITY FAIL")
