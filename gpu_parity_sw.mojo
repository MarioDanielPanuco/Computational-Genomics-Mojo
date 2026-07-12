"""Temporary CPU-vs-GPU parity harness for banded Smith-Waterman.

    LD_LIBRARY_PATH=/usr/lib/wsl/lib pixi run mojo run gpu_parity_sw.mojo
"""
from genomics.core.sequence import SequenceBatch, get_view
from genomics.cpu.align_cpu import smith_waterman_banded, default_config
from genomics.gpu.device import GenomicsDevice
from genomics.gpu.align_gpu import launch_banded_sw

comptime BAND = 32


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


def main() raises:
    var n_pairs = 64
    var seq_len = 150
    var queries = SequenceBatch(capacity=n_pairs)
    var refs = SequenceBatch(capacity=n_pairs)
    for i in range(n_pairs):
        var q = make_seq(UInt64(i + 1) * 0x9E3779B97F4A7C15, seq_len)
        var r = mutate(q, 25)  # ~6 substitutions / 150 bp
        queries.add_sequence(Span(q), seq_len)
        refs.add_sequence(Span(r), seq_len)

    # CPU reference — match the GPU kernel's hardcoded scoring.
    var cfg = default_config()
    cfg.match_score = 2
    cfg.mismatch = -3
    cfg.gap_open = -5
    cfg.gap_extend = -2
    cfg.band_width = BAND
    var cpu_scores = List[Int]()
    for i in range(n_pairs):
        var qv = get_view(queries, i)
        var rv = get_view(refs, i)
        cpu_scores.append(smith_waterman_banded(qv, rv, cfg).score)

    # GPU (uploads via device.mojo helpers)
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
            var g = Int(gs[i])
            if g != cpu_scores[i]:
                mism += 1
                if mism <= 8:
                    print("  score mismatch pair", i, "cpu", cpu_scores[i], "gpu", g)
    print("SW parity:", n_pairs, "pairs,", mism, "mismatches")
    print("SW PARITY PASS" if mism == 0 else "SW PARITY FAIL")
