"""Temporary CPU-vs-GPU parity harness for gap-affine WFA.

    LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run mojo run gpu_parity_wfa.mojo
"""
from genomics.core.sequence import SequenceBatch, get_view
from genomics.cpu.align_cpu import wfa_affine_cpu, default_wfa_config
from genomics.gpu.device import GenomicsDevice
from genomics.gpu.align_gpu import launch_wfa_affine

comptime MAXERR = 50
comptime X = 4
comptime O = 6
comptime E = 2


def make_seq(seed: UInt64, length: Int) -> List[UInt8]:
    var bases = [UInt8(65), UInt8(67), UInt8(71), UInt8(84)]  # A C G T
    var seq = List[UInt8](capacity=length)
    var state = seed
    for _ in range(length):
        state = state * 6364136223846793005 + 1442695040888963407
        seq.append(bases[Int((state >> 62) & 3)])
    return seq^


def mutate(seq: List[UInt8], every: Int) -> List[UInt8]:
    var m = seq.copy()
    var j = every // 2
    while j < len(m):
        m[j] = UInt8(67) if m[j] == UInt8(65) else UInt8(65)  # flip A<->C
        j += every
    return m^


def make_ref_with_del(seq: List[UInt8], sub_every: Int, del_at: Int, del_len: Int) -> List[UInt8]:
    """Substitutions plus a deletion of del_len bases at del_at (shorter output)."""
    var m = List[UInt8](capacity=len(seq))
    for i in range(len(seq)):
        if i >= del_at and i < del_at + del_len:
            continue  # deleted
        var b = seq[i]
        if i % sub_every == sub_every // 2:
            b = UInt8(67) if b == UInt8(65) else UInt8(65)
        m.append(b)
    return m^


def main() raises:
    var n_pairs = 64
    var seq_len = 150
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    for i in range(n_pairs):
        var q = make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, seq_len)
        # Alternate substitution-only (gap-free) with subs + a 2-base deletion,
        # so the insertion/deletion wavefronts are exercised, not just the M path.
        var r = mutate(q, 25) if i % 2 == 0 else make_ref_with_del(q, 25, 75, 2)
        queries.add_sequence(Span(q), seq_len)
        refs.add_sequence(Span(r), len(r))

    # CPU reference — same penalty model as the GPU kernel params.
    var cfg = default_wfa_config()
    cfg.x = X
    cfg.o = O
    cfg.e = E
    cfg.max_error = MAXERR
    var cpu_costs = List[Int]()
    for i in range(n_pairs):
        cpu_costs.append(wfa_affine_cpu(get_view(queries, i), get_view(refs, i), cfg))

    # GPU
    var device = GenomicsDevice()
    var q_packed = device.upload_batch_packed(queries)
    var r_packed = device.upload_batch_packed(refs)
    var q_len = device.upload_lengths(queries)
    var r_len = device.upload_lengths(refs)
    var q_off = device.upload_offsets(queries)
    var r_off = device.upload_offsets(refs)
    var total_words = len(queries.packed)
    var scores_buf = launch_wfa_affine[MAXERR, X, O, E](
        device, q_packed, r_packed, q_len, r_len, q_off, r_off, n_pairs, total_words
    )
    device.synchronize()

    var mism = 0
    with scores_buf.map_to_host() as gs:
        for i in range(n_pairs):
            var g = Int(gs[i])
            if g != cpu_costs[i]:
                mism += 1
                if mism <= 8:
                    print("  cost mismatch pair", i, "cpu", cpu_costs[i], "gpu", g)
    print("WFA parity:", n_pairs, "pairs,", mism, "mismatches")
    print("WFA PARITY PASS" if mism == 0 else "WFA PARITY FAIL")
