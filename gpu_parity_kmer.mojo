"""Temporary CPU-vs-GPU parity harness for k-mer extraction.

    LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run mojo run gpu_parity_kmer.mojo
"""
from std.gpu.host import DeviceContext, DeviceBuffer
from std.time import perf_counter_ns
from genomics.core.sequence import SequenceBatch, get_view
from genomics.core.dna import BASES_PER_WORD
from genomics.cpu.kmer_cpu import extract_kmers
from genomics.gpu.device import GenomicsDevice
from genomics.gpu.kmer_gpu import launch_kmer_extract

comptime K = 21


def make_seq(seed: UInt64, length: Int, n_at: Int) -> List[UInt8]:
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


def upload_u64(mut device: GenomicsDevice, data: List[UInt64]) raises -> DeviceBuffer[DType.uint64]:
    var n = len(data)
    var hb = device.ctx.enqueue_create_host_buffer[DType.uint64](n)
    var p = hb.unsafe_ptr()
    for i in range(n):
        p[i] = data[i]
    var db = device.ctx.enqueue_create_buffer[DType.uint64](n)
    device.ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    return db^


def upload_i32(mut device: GenomicsDevice, data: List[Int]) raises -> DeviceBuffer[DType.int32]:
    var n = len(data)
    var hb = device.ctx.enqueue_create_host_buffer[DType.int32](n)
    var p = hb.unsafe_ptr()
    for i in range(n):
        p[i] = Int32(data[i])
    var db = device.ctx.enqueue_create_buffer[DType.int32](n)
    device.ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    return db^


def bench_throughput(mut device: GenomicsDevice) raises:
    var n_seqs = 5000
    var seq_len = 150
    var batch = SequenceBatch(capacity=n_seqs)
    for i in range(n_seqs):
        var s = make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, seq_len, -1)
        batch.add_sequence(Span(s), seq_len)
    var total_bases = batch.total_bases()
    var total_words = len(batch.packed)
    var out_slots = total_words * BASES_PER_WORD

    # CPU single-thread timing
    var kb = List[UInt64](capacity=seq_len)
    var vb = List[Bool](capacity=seq_len)
    for _ in range(seq_len):
        kb.append(0)
        vb.append(False)
    var reps = 3
    var t0 = perf_counter_ns()
    for _ in range(reps):
        for i in range(n_seqs):
            var view = get_view(batch, i)
            _ = extract_kmers[K](view, kb.unsafe_ptr(), vb.unsafe_ptr(), canonical=True)
    var cpu_ns = Float64(perf_counter_ns() - t0) / Float64(reps)

    # GPU upload + kernel-only timing
    var packed_buf = upload_u64(device, batch.packed)
    var nmask_data = List[UInt64](capacity=total_words)
    for i in range(total_words):
        nmask_data.append(batch.n_masks[i].data)
    var nmask_buf = upload_u64(device, nmask_data)
    var lengths_buf = upload_i32(device, batch.lengths)
    var offsets_buf = upload_i32(device, batch.offsets)
    var gk = device.ctx.enqueue_create_buffer[DType.uint64](out_slots)
    var gv = device.ctx.enqueue_create_buffer[DType.uint8](out_slots)

    launch_kmer_extract[K](device, packed_buf, nmask_buf, lengths_buf, offsets_buf, gk, gv, n_seqs, total_words)
    device.synchronize()
    var greps = 20
    var g0 = perf_counter_ns()
    for _ in range(greps):
        launch_kmer_extract[K](device, packed_buf, nmask_buf, lengths_buf, offsets_buf, gk, gv, n_seqs, total_words)
    device.synchronize()
    var gpu_ns = Float64(perf_counter_ns() - g0) / Float64(greps)

    print("throughput:", n_seqs, "x", seq_len, "bp =", total_bases, "bases")
    print("  CPU single-thread:", Float64(total_bases) / cpu_ns, "Gbases/s (", cpu_ns / 1.0e6, "ms)")
    print("  GPU kernel-only:  ", Float64(total_bases) / gpu_ns, "Gbases/s (", gpu_ns / 1.0e6, "ms)")
    print("  GPU/CPU speedup:", cpu_ns / gpu_ns, "x")


def main() raises:
    var lengths = [150, 200, 96]
    var n_positions = [50, -1, -1]  # N in the middle of seq 0
    var batch = SequenceBatch(capacity=len(lengths))
    for i in range(len(lengths)):
        var s = make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, lengths[i], n_positions[i])
        batch.add_sequence(Span(s), lengths[i])
    var n_seqs = batch.count
    var total_words = len(batch.packed)

    # --- CPU reference, per sequence ---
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
        _ = extract_kmers[K](view, kb.unsafe_ptr(), vb.unsafe_ptr(), canonical=True)
        cpu_kmers.append(kb^)
        cpu_valid.append(vb^)

    # --- GPU: uploads via device.mojo's (now-fixed) helpers to validate them;
    # nmask has no helper so it stays manual. ---
    var device = GenomicsDevice()
    var packed_buf = device.upload_batch_packed(batch)
    var nmask_data = List[UInt64](capacity=total_words)
    for i in range(total_words):
        nmask_data.append(batch.n_masks[i].data)
    var nmask_buf = upload_u64(device, nmask_data)
    var lengths_buf = device.upload_lengths(batch)
    var offsets_buf = device.upload_offsets(batch)

    var out_slots = total_words * BASES_PER_WORD
    var gk_buf = device.ctx.enqueue_create_buffer[DType.uint64](out_slots)
    var gv_buf = device.ctx.enqueue_create_buffer[DType.uint8](out_slots)
    launch_kmer_extract[K](
        device, packed_buf, nmask_buf, lengths_buf, offsets_buf,
        gk_buf, gv_buf, n_seqs, total_words
    )
    device.synchronize()

    # --- compare ---
    var mismatches = 0
    var total = 0
    with gk_buf.map_to_host() as gk:
        with gv_buf.map_to_host() as gv:
            for i in range(n_seqs):
                var base = batch.offsets[i] * BASES_PER_WORD
                var nk = batch.lengths[i] - K + 1
                for pos in range(nk):
                    total += 1
                    var g_valid = gv[base + pos] == 1
                    var c_valid = cpu_valid[i][pos]
                    if g_valid != c_valid:
                        mismatches += 1
                        if mismatches <= 5:
                            print("  valid mismatch seq", i, "pos", pos, "cpu", c_valid, "gpu", g_valid)
                    elif c_valid and gk[base + pos] != cpu_kmers[i][pos]:
                        mismatches += 1
                        if mismatches <= 5:
                            print("  hash mismatch seq", i, "pos", pos,
                                  "cpu", cpu_kmers[i][pos], "gpu", gk[base + pos])

    print("k-mer parity:", total, "positions compared,", mismatches, "mismatches")
    print("PARITY PASS" if mismatches == 0 else "PARITY FAIL")

    print("")
    bench_throughput(device)
