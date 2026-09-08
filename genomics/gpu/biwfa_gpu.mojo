"""
GPU BiWFA (bidirectional WFA): optimal gap-affine alignment with full CIGAR
traceback in O(s) wavefront memory — one thread-block per sequence pair.

Correctness oracle: `genomics/cpu/align_cpu.mojo` (`wfa_affine_cpu` for cost,
`biwfa_affine_cpu` for CIGAR). See `docs/BIWFA_GPU_SPEC.md` for the design and
`docs/GPU_AUDIT.md` for the API pattern this file follows.

Design (mirrors the CPU BiWFA, mapped to the GPU's cooperative-block model):

  * The hot **advance** phase (NEXT + EXTEND wavefront recurrences) is thread
    parallel — threads stride diagonals, exactly like `wfa_affine_kernel`.
  * The data-dependent **control** — meet detection, the divide-and-conquer work
    stack, and CIGAR emission — is thread-0-serial, kept off the hot loop to
    contain warp divergence (spec §5).
  * Wavefronts live in shared memory as circular buffers, so peak memory is
    O(s) per direction, not the O(s²) full history the forward-with-traceback
    kernel would need. Forward and reverse wavefront storage is unioned with the
    O(s²) base-case history in one shared arena (they never run at once).

Algorithm (per block):
  1. Forward WFA cost pass → optimal cost `s_top` (the only pass that needs it;
     children inherit exact sub-costs from a clean M-M split).
  2. Iterative divide & conquer over a shared work stack. Pop a window; if it is
     trivial (empty side / all match) or gap-free (`s_opt < o+e`) emit its ops
     directly; otherwise run a balanced forward+reverse meet, split at the M-M
     breakpoint, and push the two halves (right then left, so leaves resolve
     left-to-right and the RLE emitter merges runs across boundaries).
  3. Gap-straddling windows with no M-M meet fall back to an O(s²) full-history
     WFA-with-traceback, bounded by `BIWFA_BASE_MAX_COST`.

Limits (documented): a window whose no-meet fallback cost exceeds
`BIWFA_BASE_MAX_COST`, or an alignment longer than `BIWFA_MAX_OPS`, yields
`out_cost = -2` (distinct from `-1` = cost exceeds `max_error`). Correctness-first
(single-thread traceback, per-node re-clear); throughput tuning is deferred
(spec §10). This is intentionally NOT the row-parallel scheme that left the
banded SW kernel's horizontal gaps racy.
"""
from std.math import min, max, ceildiv
from max.gpu import block_idx, thread_idx, block_dim, barrier
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, TensorLayout, row_major, stack_allocation
from genomics.gpu.device import GenomicsDevice
from genomics.gpu.align_gpu import _decode_base


comptime BIWFA_BLOCK_SIZE: Int = 128
comptime BIWFA_NEG: Int = -(1 << 30)  # forward sentinel (rows are maximized)
comptime BIWFA_POS: Int = (1 << 30)   # reverse sentinel (rows are minimized)

# Tunables (spec §12). Base-case history and op scratch cap max per-block work;
# a window exceeding them yields out_cost = -2 rather than a wrong answer.
comptime BIWFA_BASE_MAX_COST: Int = 36   # O(s²) fallback ceiling (gap-straddle)
comptime BIWFA_MAX_OPS: Int = 4096       # per-op scratch = max alignment length
comptime BIWFA_STACK_CAP: Int = 160      # D&C work stack (depth O(log s))

# Control-block slot indices (shared, cross-thread scalars).
comptime CT_ACTION = 0
comptime CT_QOFF = 1
comptime CT_ROFF = 2
comptime CT_QLEN = 3
comptime CT_RLEN = 4
comptime CT_SOPT = 5
comptime CT_MODE = 6
comptime CT_SF = 7
comptime CT_SR = 8
comptime CT_FOUND = 9
comptime CT_SPLITROW = 10
comptime CT_SPLITCOL = 11
comptime CT_MEETSF = 12
comptime CT_MEETSR = 13
comptime CT_STACKSZ = 14
comptime CT_STOP = 15
comptime CT_SIDE = 16
comptime CT_N = 24

comptime ACT_DONE = 0
comptime ACT_MEET = 1
comptime ACT_BASE = 2
comptime ACT_NONE = 3


# ===----------------------------------------------------------------------=== #
# CIGAR emission helpers (thread-0 only; write the GLOBAL out_cigar tensor).
# op codes: 0 '=', 1 'X', 2 'I', 3 'D'. Runs merge across all segment types.
# ===----------------------------------------------------------------------=== #

@always_inline
def _flush_run[LTc: TensorLayout](
    out_cigar: TileTensor[DType.uint8, LTc, MutAnyOrigin],
    base: Int,
    cap: Int,
    mut cursor: Int,
    run_op: Int,
    run_len: Int,
    mut err: Int,
):
    """Write the pending run as ASCII `<count><op>` into out_cigar[base+cursor]."""
    comptime assert out_cigar.flat_rank == 1, "out_cigar must be 1-D"
    if run_op < 0 or run_len <= 0:
        return
    var ndig = 1
    var t = run_len
    while t >= 10:
        t //= 10
        ndig += 1
    if cursor + ndig + 1 > cap:
        err = 1
        return
    var p = 1
    for _ in range(ndig - 1):
        p *= 10
    while p > 0:
        var dgt = (run_len // p) % 10
        out_cigar[base + cursor] = rebind[out_cigar.ElementType](UInt8(48 + dgt))
        cursor += 1
        p //= 10
    var opc = 61  # '='
    if run_op == 1:
        opc = 88  # 'X'
    elif run_op == 2:
        opc = 73  # 'I'
    elif run_op == 3:
        opc = 68  # 'D'
    out_cigar[base + cursor] = rebind[out_cigar.ElementType](UInt8(opc))
    cursor += 1


@always_inline
def _emit_run[LTc: TensorLayout](
    out_cigar: TileTensor[DType.uint8, LTc, MutAnyOrigin],
    base: Int,
    cap: Int,
    mut cursor: Int,
    mut run_op: Int,
    mut run_len: Int,
    op: Int,
    k: Int,
    mut err: Int,
):
    """Append `k` copies of `op`, merging with the current run if it matches."""
    if k <= 0:
        return
    if op == run_op:
        run_len += k
    else:
        _flush_run(out_cigar, base, cap, cursor, run_op, run_len, err)
        run_op = op
        run_len = k


# ===----------------------------------------------------------------------=== #
# BiWFA kernel
# ===----------------------------------------------------------------------=== #

def biwfa_affine_kernel[
    max_error: Int,
    x: Int,
    o: Int,
    e: Int,
    LT: TensorLayout,
](
    queries:       TileTensor[DType.uint64, LT, MutAnyOrigin],
    refs:          TileTensor[DType.uint64, LT, MutAnyOrigin],
    q_lengths:     TileTensor[DType.int32,  LT, MutAnyOrigin],
    r_lengths:     TileTensor[DType.int32,  LT, MutAnyOrigin],
    q_offsets:     TileTensor[DType.int32,  LT, MutAnyOrigin],
    r_offsets:     TileTensor[DType.int32,  LT, MutAnyOrigin],
    out_cost:      TileTensor[DType.int32,  LT, MutAnyOrigin],
    out_cigar:     TileTensor[DType.uint8,  LT, MutAnyOrigin],
    out_cigar_len: TileTensor[DType.int32,  LT, MutAnyOrigin],
    max_cigar_per_pair_i32: Int32,  # Int is not DevicePassable on Mojo 1.1+
):
    """Optimal gap-affine cost + extended CIGAR — one block per pair."""
    var max_cigar_per_pair = Int(max_cigar_per_pair_i32)
    comptime assert max_error >= 1, "max_error must be >= 1"
    comptime assert e >= 1, "gap extend cost must be >= 1"
    comptime assert queries.flat_rank == 1, "queries must be 1-D"
    comptime assert refs.flat_rank == 1, "refs must be 1-D"
    comptime assert q_lengths.flat_rank == 1, "q_lengths must be 1-D"
    comptime assert r_lengths.flat_rank == 1, "r_lengths must be 1-D"
    comptime assert q_offsets.flat_rank == 1, "q_offsets must be 1-D"
    comptime assert r_offsets.flat_rank == 1, "r_offsets must be 1-D"
    comptime assert out_cost.flat_rank == 1, "out_cost must be 1-D"
    comptime assert out_cigar.flat_rank == 1, "out_cigar must be 1-D"
    comptime assert out_cigar_len.flat_rank == 1, "out_cigar_len must be 1-D"

    comptime MAX_DIAGS = 2 * max_error + 1
    comptime M_HIST = (x if x > o + e else o + e) + 1
    comptime IE_HIST = e + 1

    # Meet arena regions (circular buffers): forward M/I/D then reverse M/I/D.
    comptime FWD_M = 0
    comptime FWD_I = FWD_M + M_HIST * MAX_DIAGS
    comptime FWD_D = FWD_I + IE_HIST * MAX_DIAGS
    comptime REV_M = FWD_D + IE_HIST * MAX_DIAGS
    comptime REV_I = REV_M + M_HIST * MAX_DIAGS
    comptime REV_D = REV_I + IE_HIST * MAX_DIAGS
    comptime MEET_SIZE = REV_D + IE_HIST * MAX_DIAGS

    # Base-case full-history regions (non-circular), unioned over the meet arena.
    comptime BC_DIAGS = 2 * BIWFA_BASE_MAX_COST + 1
    comptime BC_OFF = BIWFA_BASE_MAX_COST
    comptime BC_ROWS = BIWFA_BASE_MAX_COST + 1
    comptime BASE_M = 0
    comptime BASE_I = BASE_M + BC_ROWS * BC_DIAGS
    comptime BASE_D = BASE_I + BC_ROWS * BC_DIAGS
    comptime BASE_SIZE = BASE_D + BC_ROWS * BC_DIAGS
    comptime ARENA = MEET_SIZE if MEET_SIZE > BASE_SIZE else BASE_SIZE

    var pair_idx = Int(block_idx.x)
    var q0len = Int(rebind[Scalar[DType.int32]](q_lengths[pair_idx]))
    var r0len = Int(rebind[Scalar[DType.int32]](r_lengths[pair_idx]))
    var q_base = Int(rebind[Scalar[DType.int32]](q_offsets[pair_idx]))
    var r_base = Int(rebind[Scalar[DType.int32]](r_offsets[pair_idx]))
    var tid = Int(thread_idx.x)
    var nthreads = Int(block_dim.x)
    var top_target_d = q0len - r0len
    var cig_base = pair_idx * max_cigar_per_pair

    if top_target_d < -max_error or top_target_d > max_error:
        if tid == 0:
            out_cost[pair_idx] = rebind[out_cost.ElementType](Int32(-1))
            out_cigar_len[pair_idx] = rebind[out_cigar_len.ElementType](Int32(0))
        return

    var arena = stack_allocation[DType.int32, address_space=AddressSpace.SHARED](
        row_major[ARENA]()
    )
    var op_scratch = stack_allocation[DType.uint8, address_space=AddressSpace.SHARED](
        row_major[BIWFA_MAX_OPS]()
    )
    var wstack = stack_allocation[DType.int32, address_space=AddressSpace.SHARED](
        row_major[BIWFA_STACK_CAP * 6]()
    )
    var ctrl = stack_allocation[DType.int32, address_space=AddressSpace.SHARED](
        row_major[CT_N]()
    )
    var red = stack_allocation[DType.int32, address_space=AddressSpace.SHARED](
        row_major[BIWFA_BLOCK_SIZE]()
    )

    # Thread-0 emission state (persists across the whole kernel).
    var run_op = -1
    var run_len = 0
    var cursor = 0
    var err = 0

    # ===------------------------------------------------------------------=== #
    # Phase 1: forward WFA cost pass → s_top (into ctrl[CT_STOP]).
    # ===------------------------------------------------------------------=== #
    var jc = tid
    while jc < REV_M:
        arena[jc] = rebind[arena.ElementType](Int32(BIWFA_NEG))
        jc += nthreads
    if tid == 0:
        ctrl[CT_STOP] = rebind[ctrl.ElementType](Int32(0))
        arena[FWD_M + max_error] = rebind[arena.ElementType](Int32(0))
    barrier()

    if tid == 0:
        var row = 0
        var col = 0
        while row < q0len and col < r0len:
            if _decode_base(queries, q_base, row) != _decode_base(refs, r_base, col):
                break
            row += 1
            col += 1
        arena[FWD_M + max_error] = rebind[arena.ElementType](Int32(row))
        if top_target_d == 0 and row >= q0len:
            ctrl[CT_STOP] = rebind[ctrl.ElementType](Int32(1))
    barrier()

    if Int(rebind[Scalar[DType.int32]](ctrl[CT_STOP])) == 0:
        for s in range(1, max_error + 1):
            var m_slot = s % M_HIST
            var ie_slot = s % IE_HIST
            var jj = tid
            while jj < MAX_DIAGS:
                arena[FWD_M + m_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_NEG))
                arena[FWD_I + ie_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_NEG))
                arena[FWD_D + ie_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_NEG))
                jj += nthreads
            barrier()

            var lo = max(max(-r0len, -s), -max_error)
            var hi = min(min(q0len, s), max_error)
            var d = lo + tid
            while d <= hi:
                var di = d + max_error
                var i_val = BIWFA_NEG
                if di > 0:
                    if s >= o + e:
                        var mv = Int(rebind[Scalar[DType.int32]](arena[FWD_M + ((s - o - e) % M_HIST) * MAX_DIAGS + di - 1]))
                        if mv != BIWFA_NEG:
                            i_val = max(i_val, mv + 1)
                    if s >= e:
                        var iv = Int(rebind[Scalar[DType.int32]](arena[FWD_I + ((s - e) % IE_HIST) * MAX_DIAGS + di - 1]))
                        if iv != BIWFA_NEG:
                            i_val = max(i_val, iv + 1)
                arena[FWD_I + ie_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(i_val))

                var d_val = BIWFA_NEG
                if di < MAX_DIAGS - 1:
                    if s >= o + e:
                        var mv = Int(rebind[Scalar[DType.int32]](arena[FWD_M + ((s - o - e) % M_HIST) * MAX_DIAGS + di + 1]))
                        if mv != BIWFA_NEG:
                            d_val = max(d_val, mv)
                    if s >= e:
                        var dv = Int(rebind[Scalar[DType.int32]](arena[FWD_D + ((s - e) % IE_HIST) * MAX_DIAGS + di + 1]))
                        if dv != BIWFA_NEG:
                            d_val = max(d_val, dv)
                arena[FWD_D + ie_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(d_val))

                var m_val = BIWFA_NEG
                if s >= x:
                    var mv = Int(rebind[Scalar[DType.int32]](arena[FWD_M + ((s - x) % M_HIST) * MAX_DIAGS + di]))
                    if mv != BIWFA_NEG:
                        m_val = max(m_val, mv + 1)
                if i_val != BIWFA_NEG:
                    m_val = max(m_val, i_val)
                if d_val != BIWFA_NEG:
                    m_val = max(m_val, d_val)
                arena[FWD_M + m_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(m_val))
                d += nthreads
            barrier()

            var de = lo + tid
            while de <= hi:
                var di = de + max_error
                var row = Int(rebind[Scalar[DType.int32]](arena[FWD_M + m_slot * MAX_DIAGS + di]))
                if row != BIWFA_NEG and row >= 0:
                    var col = row - de
                    while row < q0len and col >= 0 and col < r0len:
                        if _decode_base(queries, q_base, row) != _decode_base(refs, r_base, col):
                            break
                        row += 1
                        col += 1
                    arena[FWD_M + m_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(row))
                    if de == top_target_d and row >= q0len:
                        ctrl[CT_STOP] = rebind[ctrl.ElementType](Int32(s + 1))
                de += nthreads
            barrier()
            if Int(rebind[Scalar[DType.int32]](ctrl[CT_STOP])) != 0:
                break

    var stop_raw = Int(rebind[Scalar[DType.int32]](ctrl[CT_STOP]))
    var s_top = stop_raw - 1 if stop_raw > 0 else -1
    if s_top < 0:
        if tid == 0:
            out_cost[pair_idx] = rebind[out_cost.ElementType](Int32(-1))
            out_cigar_len[pair_idx] = rebind[out_cigar_len.ElementType](Int32(0))
        return

    # ===------------------------------------------------------------------=== #
    # Phase 2: iterative divide & conquer.
    # ===------------------------------------------------------------------=== #
    if tid == 0:
        wstack[0] = rebind[wstack.ElementType](Int32(0))          # qoff
        wstack[1] = rebind[wstack.ElementType](Int32(0))          # roff
        wstack[2] = rebind[wstack.ElementType](Int32(q0len))      # qlen
        wstack[3] = rebind[wstack.ElementType](Int32(r0len))      # rlen
        wstack[4] = rebind[wstack.ElementType](Int32(s_top))      # s_opt
        wstack[5] = rebind[wstack.ElementType](Int32(0))          # mode
        ctrl[CT_STACKSZ] = rebind[ctrl.ElementType](Int32(1))
    barrier()

    while True:
        # --- thread-0: pop + classify; trivial/diagonal emit inline ---
        if tid == 0:
            var sz = Int(rebind[Scalar[DType.int32]](ctrl[CT_STACKSZ]))
            if sz == 0:
                ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_DONE))
            else:
                var top = sz - 1
                var nqoff = Int(rebind[Scalar[DType.int32]](wstack[top * 6 + 0]))
                var nroff = Int(rebind[Scalar[DType.int32]](wstack[top * 6 + 1]))
                var nqlen = Int(rebind[Scalar[DType.int32]](wstack[top * 6 + 2]))
                var nrlen = Int(rebind[Scalar[DType.int32]](wstack[top * 6 + 3]))
                var nsopt = Int(rebind[Scalar[DType.int32]](wstack[top * 6 + 4]))
                var nmode = Int(rebind[Scalar[DType.int32]](wstack[top * 6 + 5]))
                ctrl[CT_STACKSZ] = rebind[ctrl.ElementType](Int32(top))
                ctrl[CT_QOFF] = rebind[ctrl.ElementType](Int32(nqoff))
                ctrl[CT_ROFF] = rebind[ctrl.ElementType](Int32(nroff))
                ctrl[CT_QLEN] = rebind[ctrl.ElementType](Int32(nqlen))
                ctrl[CT_RLEN] = rebind[ctrl.ElementType](Int32(nrlen))
                ctrl[CT_SOPT] = rebind[ctrl.ElementType](Int32(nsopt))
                ctrl[CT_MODE] = rebind[ctrl.ElementType](Int32(nmode))

                if nqlen == 0:
                    _emit_run(out_cigar, cig_base, max_cigar_per_pair, cursor, run_op, run_len, 3, nrlen, err)
                    ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_NONE))
                elif nrlen == 0:
                    _emit_run(out_cigar, cig_base, max_cigar_per_pair, cursor, run_op, run_len, 2, nqlen, err)
                    ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_NONE))
                elif nsopt == 0:
                    _emit_run(out_cigar, cig_base, max_cigar_per_pair, cursor, run_op, run_len, 0, nqlen, err)
                    ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_NONE))
                elif nsopt < o + e and nqlen == nrlen:
                    for i in range(nqlen):
                        var same = _decode_base(queries, q_base, nqoff + i) == _decode_base(refs, r_base, nroff + i)
                        _emit_run(out_cigar, cig_base, max_cigar_per_pair, cursor, run_op, run_len, 0 if same else 1, 1, err)
                    ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_NONE))
                elif nmode == 1 or nqlen <= 1 or nrlen <= 1:
                    if nsopt > BIWFA_BASE_MAX_COST:
                        err = 1
                        ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_NONE))
                    else:
                        ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_BASE))
                else:
                    ctrl[CT_ACTION] = rebind[ctrl.ElementType](Int32(ACT_MEET))
        barrier()

        var action = Int(rebind[Scalar[DType.int32]](ctrl[CT_ACTION]))
        if action == ACT_DONE:
            break

        var nqoff = Int(rebind[Scalar[DType.int32]](ctrl[CT_QOFF]))
        var nroff = Int(rebind[Scalar[DType.int32]](ctrl[CT_ROFF]))
        var nqlen = Int(rebind[Scalar[DType.int32]](ctrl[CT_QLEN]))
        var nrlen = Int(rebind[Scalar[DType.int32]](ctrl[CT_RLEN]))
        var nsopt = Int(rebind[Scalar[DType.int32]](ctrl[CT_SOPT]))

        if action == ACT_MEET:
            var kstar = nqlen - nrlen
            # clear meet arena (forward NEG, reverse POS)
            var jm = tid
            while jm < MEET_SIZE:
                arena[jm] = rebind[arena.ElementType](Int32(BIWFA_NEG if jm < REV_M else BIWFA_POS))
                jm += nthreads
            barrier()
            if tid == 0:
                var row = 0
                var col = 0
                while row < nqlen and col < nrlen:
                    if _decode_base(queries, q_base, nqoff + row) != _decode_base(refs, r_base, nroff + col):
                        break
                    row += 1
                    col += 1
                arena[FWD_M + max_error] = rebind[arena.ElementType](Int32(row))
                var rr = nqlen
                var cc = nrlen
                while rr > 0 and cc > 0:
                    if _decode_base(queries, q_base, nqoff + rr - 1) != _decode_base(refs, r_base, nroff + cc - 1):
                        break
                    rr -= 1
                    cc -= 1
                arena[REV_M + (kstar + max_error)] = rebind[arena.ElementType](Int32(rr))
                ctrl[CT_SF] = rebind[ctrl.ElementType](Int32(0))
                ctrl[CT_SR] = rebind[ctrl.ElementType](Int32(0))
                ctrl[CT_FOUND] = rebind[ctrl.ElementType](Int32(0))
            barrier()

            while True:
                var sf = Int(rebind[Scalar[DType.int32]](ctrl[CT_SF]))
                var sr = Int(rebind[Scalar[DType.int32]](ctrl[CT_SR]))
                # overlap check at (sf, sr) — each thread finds its min valid diag
                red[tid] = rebind[red.ElementType](Int32(MAX_DIAGS))
                var dd = tid
                while dd < MAX_DIAGS:
                    var mf = Int(rebind[Scalar[DType.int32]](arena[FWD_M + (sf % M_HIST) * MAX_DIAGS + dd]))
                    var mr = Int(rebind[Scalar[DType.int32]](arena[REV_M + (sr % M_HIST) * MAX_DIAGS + dd]))
                    if mf != BIWFA_NEG and mr != BIWFA_POS and mf >= mr:
                        var dv = dd - max_error
                        var col = mr - dv
                        if mr >= 0 and mr <= nqlen and col >= 0 and col <= nrlen:
                            if dd < Int(rebind[Scalar[DType.int32]](red[tid])):
                                red[tid] = rebind[red.ElementType](Int32(dd))
                    dd += nthreads
                barrier()
                if tid == 0:
                    var best = MAX_DIAGS
                    for t in range(nthreads):
                        var rv = Int(rebind[Scalar[DType.int32]](red[t]))
                        if rv < best:
                            best = rv
                    if best < MAX_DIAGS:
                        var mr = Int(rebind[Scalar[DType.int32]](arena[REV_M + (sr % M_HIST) * MAX_DIAGS + best]))
                        var dv = best - max_error
                        ctrl[CT_FOUND] = rebind[ctrl.ElementType](Int32(1))
                        ctrl[CT_SPLITROW] = rebind[ctrl.ElementType](Int32(mr))
                        ctrl[CT_SPLITCOL] = rebind[ctrl.ElementType](Int32(mr - dv))
                        ctrl[CT_MEETSF] = rebind[ctrl.ElementType](Int32(sf))
                        ctrl[CT_MEETSR] = rebind[ctrl.ElementType](Int32(sr))
                barrier()
                if Int(rebind[Scalar[DType.int32]](ctrl[CT_FOUND])) != 0:
                    break
                if sf + sr >= nsopt:
                    break
                if tid == 0:
                    if sf <= sr:
                        ctrl[CT_SF] = rebind[ctrl.ElementType](Int32(sf + 1))
                        ctrl[CT_SIDE] = rebind[ctrl.ElementType](Int32(0))
                    else:
                        ctrl[CT_SR] = rebind[ctrl.ElementType](Int32(sr + 1))
                        ctrl[CT_SIDE] = rebind[ctrl.ElementType](Int32(1))
                barrier()

                var side = Int(rebind[Scalar[DType.int32]](ctrl[CT_SIDE]))
                if side == 0:
                    var s = Int(rebind[Scalar[DType.int32]](ctrl[CT_SF]))
                    var m_slot = s % M_HIST
                    var ie_slot = s % IE_HIST
                    var jj = tid
                    while jj < MAX_DIAGS:
                        arena[FWD_M + m_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_NEG))
                        arena[FWD_I + ie_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_NEG))
                        arena[FWD_D + ie_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_NEG))
                        jj += nthreads
                    barrier()
                    var lo = max(max(-nrlen, -s), -max_error)
                    var hi = min(min(nqlen, s), max_error)
                    var d = lo + tid
                    while d <= hi:
                        var di = d + max_error
                        var i_val = BIWFA_NEG
                        if di > 0:
                            if s >= o + e:
                                var mv = Int(rebind[Scalar[DType.int32]](arena[FWD_M + ((s - o - e) % M_HIST) * MAX_DIAGS + di - 1]))
                                if mv != BIWFA_NEG:
                                    i_val = max(i_val, mv + 1)
                            if s >= e:
                                var iv = Int(rebind[Scalar[DType.int32]](arena[FWD_I + ((s - e) % IE_HIST) * MAX_DIAGS + di - 1]))
                                if iv != BIWFA_NEG:
                                    i_val = max(i_val, iv + 1)
                        arena[FWD_I + ie_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(i_val))
                        var d_val = BIWFA_NEG
                        if di < MAX_DIAGS - 1:
                            if s >= o + e:
                                var mv = Int(rebind[Scalar[DType.int32]](arena[FWD_M + ((s - o - e) % M_HIST) * MAX_DIAGS + di + 1]))
                                if mv != BIWFA_NEG:
                                    d_val = max(d_val, mv)
                            if s >= e:
                                var dv = Int(rebind[Scalar[DType.int32]](arena[FWD_D + ((s - e) % IE_HIST) * MAX_DIAGS + di + 1]))
                                if dv != BIWFA_NEG:
                                    d_val = max(d_val, dv)
                        arena[FWD_D + ie_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(d_val))
                        var m_val = BIWFA_NEG
                        if s >= x:
                            var mv = Int(rebind[Scalar[DType.int32]](arena[FWD_M + ((s - x) % M_HIST) * MAX_DIAGS + di]))
                            if mv != BIWFA_NEG:
                                m_val = max(m_val, mv + 1)
                        if i_val != BIWFA_NEG:
                            m_val = max(m_val, i_val)
                        if d_val != BIWFA_NEG:
                            m_val = max(m_val, d_val)
                        arena[FWD_M + m_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(m_val))
                        d += nthreads
                    barrier()
                    var de = lo + tid
                    while de <= hi:
                        var di = de + max_error
                        var row = Int(rebind[Scalar[DType.int32]](arena[FWD_M + m_slot * MAX_DIAGS + di]))
                        if row != BIWFA_NEG and row >= 0:
                            var col = row - de
                            while row < nqlen and col >= 0 and col < nrlen:
                                if _decode_base(queries, q_base, nqoff + row) != _decode_base(refs, r_base, nroff + col):
                                    break
                                row += 1
                                col += 1
                            arena[FWD_M + m_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(row))
                        de += nthreads
                    barrier()
                else:
                    var s = Int(rebind[Scalar[DType.int32]](ctrl[CT_SR]))
                    var m_slot = s % M_HIST
                    var ie_slot = s % IE_HIST
                    var jj = tid
                    while jj < MAX_DIAGS:
                        arena[REV_M + m_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_POS))
                        arena[REV_I + ie_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_POS))
                        arena[REV_D + ie_slot * MAX_DIAGS + jj] = rebind[arena.ElementType](Int32(BIWFA_POS))
                        jj += nthreads
                    barrier()
                    var lo = max(max(-nrlen, kstar - s), -max_error)
                    var hi = min(min(nqlen, kstar + s), max_error)
                    var d = lo + tid
                    while d <= hi:
                        var di = d + max_error
                        var i_val = BIWFA_POS
                        if di < MAX_DIAGS - 1:
                            if s >= o + e:
                                var mv = Int(rebind[Scalar[DType.int32]](arena[REV_M + ((s - o - e) % M_HIST) * MAX_DIAGS + di + 1]))
                                if mv != BIWFA_POS:
                                    i_val = min(i_val, mv - 1)
                            if s >= e:
                                var iv = Int(rebind[Scalar[DType.int32]](arena[REV_I + ((s - e) % IE_HIST) * MAX_DIAGS + di + 1]))
                                if iv != BIWFA_POS:
                                    i_val = min(i_val, iv - 1)
                        arena[REV_I + ie_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(i_val))
                        var d_val = BIWFA_POS
                        if di > 0:
                            if s >= o + e:
                                var mv = Int(rebind[Scalar[DType.int32]](arena[REV_M + ((s - o - e) % M_HIST) * MAX_DIAGS + di - 1]))
                                if mv != BIWFA_POS:
                                    d_val = min(d_val, mv)
                            if s >= e:
                                var dv = Int(rebind[Scalar[DType.int32]](arena[REV_D + ((s - e) % IE_HIST) * MAX_DIAGS + di - 1]))
                                if dv != BIWFA_POS:
                                    d_val = min(d_val, dv)
                        arena[REV_D + ie_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(d_val))
                        var m_val = BIWFA_POS
                        if s >= x:
                            var mv = Int(rebind[Scalar[DType.int32]](arena[REV_M + ((s - x) % M_HIST) * MAX_DIAGS + di]))
                            if mv != BIWFA_POS:
                                m_val = min(m_val, mv - 1)
                        if i_val != BIWFA_POS:
                            m_val = min(m_val, i_val)
                        if d_val != BIWFA_POS:
                            m_val = min(m_val, d_val)
                        arena[REV_M + m_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(m_val))
                        d += nthreads
                    barrier()
                    var de = lo + tid
                    while de <= hi:
                        var di = de + max_error
                        var row = Int(rebind[Scalar[DType.int32]](arena[REV_M + m_slot * MAX_DIAGS + di]))
                        if row != BIWFA_POS and row <= nqlen:
                            var col = row - de
                            while row > 0 and col > 0:
                                if _decode_base(queries, q_base, nqoff + row - 1) != _decode_base(refs, r_base, nroff + col - 1):
                                    break
                                row -= 1
                                col -= 1
                            arena[REV_M + m_slot * MAX_DIAGS + di] = rebind[arena.ElementType](Int32(row))
                        de += nthreads
                    barrier()

            # --- thread-0: split (or convert to forced base) ---
            if tid == 0:
                var found = Int(rebind[Scalar[DType.int32]](ctrl[CT_FOUND]))
                var srow = Int(rebind[Scalar[DType.int32]](ctrl[CT_SPLITROW]))
                var scol = Int(rebind[Scalar[DType.int32]](ctrl[CT_SPLITCOL]))
                var no_progress = (srow == 0 and scol == 0) or (srow == nqlen and scol == nrlen)
                var sz = Int(rebind[Scalar[DType.int32]](ctrl[CT_STACKSZ]))
                if found == 0 or no_progress:
                    if sz < BIWFA_STACK_CAP:
                        wstack[sz * 6 + 0] = rebind[wstack.ElementType](Int32(nqoff))
                        wstack[sz * 6 + 1] = rebind[wstack.ElementType](Int32(nroff))
                        wstack[sz * 6 + 2] = rebind[wstack.ElementType](Int32(nqlen))
                        wstack[sz * 6 + 3] = rebind[wstack.ElementType](Int32(nrlen))
                        wstack[sz * 6 + 4] = rebind[wstack.ElementType](Int32(nsopt))
                        wstack[sz * 6 + 5] = rebind[wstack.ElementType](Int32(1))
                        ctrl[CT_STACKSZ] = rebind[ctrl.ElementType](Int32(sz + 1))
                    else:
                        err = 1
                else:
                    var msf = Int(rebind[Scalar[DType.int32]](ctrl[CT_MEETSF]))
                    var msr = Int(rebind[Scalar[DType.int32]](ctrl[CT_MEETSR]))
                    if sz + 2 <= BIWFA_STACK_CAP:
                        # right child first, then left (left resolves first → in order)
                        wstack[sz * 6 + 0] = rebind[wstack.ElementType](Int32(nqoff + srow))
                        wstack[sz * 6 + 1] = rebind[wstack.ElementType](Int32(nroff + scol))
                        wstack[sz * 6 + 2] = rebind[wstack.ElementType](Int32(nqlen - srow))
                        wstack[sz * 6 + 3] = rebind[wstack.ElementType](Int32(nrlen - scol))
                        wstack[sz * 6 + 4] = rebind[wstack.ElementType](Int32(msr))
                        wstack[sz * 6 + 5] = rebind[wstack.ElementType](Int32(0))
                        wstack[(sz + 1) * 6 + 0] = rebind[wstack.ElementType](Int32(nqoff))
                        wstack[(sz + 1) * 6 + 1] = rebind[wstack.ElementType](Int32(nroff))
                        wstack[(sz + 1) * 6 + 2] = rebind[wstack.ElementType](Int32(srow))
                        wstack[(sz + 1) * 6 + 3] = rebind[wstack.ElementType](Int32(scol))
                        wstack[(sz + 1) * 6 + 4] = rebind[wstack.ElementType](Int32(msf))
                        wstack[(sz + 1) * 6 + 5] = rebind[wstack.ElementType](Int32(0))
                        ctrl[CT_STACKSZ] = rebind[ctrl.ElementType](Int32(sz + 2))
                    else:
                        err = 1
            barrier()

        elif action == ACT_BASE:
            var target_d = nqlen - nrlen
            var jb = tid
            while jb < BASE_SIZE:
                arena[jb] = rebind[arena.ElementType](Int32(BIWFA_NEG))
                jb += nthreads
            barrier()
            if tid == 0:
                var row = 0
                var col = 0
                while row < nqlen and col < nrlen:
                    if _decode_base(queries, q_base, nqoff + row) != _decode_base(refs, r_base, nroff + col):
                        break
                    row += 1
                    col += 1
                arena[BASE_M + BC_OFF] = rebind[arena.ElementType](Int32(row))
            barrier()
            for s in range(1, nsopt + 1):
                var lo = max(max(-nrlen, -s), -BC_OFF)
                var hi = min(min(nqlen, s), BC_OFF)
                var d = lo + tid
                while d <= hi:
                    var di = d + BC_OFF
                    var i_val = BIWFA_NEG
                    if di > 0:
                        if s >= o + e:
                            var mv = Int(rebind[Scalar[DType.int32]](arena[BASE_M + (s - o - e) * BC_DIAGS + di - 1]))
                            if mv != BIWFA_NEG:
                                i_val = max(i_val, mv + 1)
                        if s >= e:
                            var iv = Int(rebind[Scalar[DType.int32]](arena[BASE_I + (s - e) * BC_DIAGS + di - 1]))
                            if iv != BIWFA_NEG:
                                i_val = max(i_val, iv + 1)
                    arena[BASE_I + s * BC_DIAGS + di] = rebind[arena.ElementType](Int32(i_val))
                    var d_val = BIWFA_NEG
                    if di < BC_DIAGS - 1:
                        if s >= o + e:
                            var mv = Int(rebind[Scalar[DType.int32]](arena[BASE_M + (s - o - e) * BC_DIAGS + di + 1]))
                            if mv != BIWFA_NEG:
                                d_val = max(d_val, mv)
                        if s >= e:
                            var dv = Int(rebind[Scalar[DType.int32]](arena[BASE_D + (s - e) * BC_DIAGS + di + 1]))
                            if dv != BIWFA_NEG:
                                d_val = max(d_val, dv)
                    arena[BASE_D + s * BC_DIAGS + di] = rebind[arena.ElementType](Int32(d_val))
                    var m_val = BIWFA_NEG
                    if s >= x:
                        var mv = Int(rebind[Scalar[DType.int32]](arena[BASE_M + (s - x) * BC_DIAGS + di]))
                        if mv != BIWFA_NEG:
                            m_val = max(m_val, mv + 1)
                    if i_val != BIWFA_NEG:
                        m_val = max(m_val, i_val)
                    if d_val != BIWFA_NEG:
                        m_val = max(m_val, d_val)
                    arena[BASE_M + s * BC_DIAGS + di] = rebind[arena.ElementType](Int32(m_val))
                    d += nthreads
                barrier()
                var de = lo + tid
                while de <= hi:
                    var di = de + BC_OFF
                    var row = Int(rebind[Scalar[DType.int32]](arena[BASE_M + s * BC_DIAGS + di]))
                    if row != BIWFA_NEG and row >= 0:
                        var col = row - de
                        while row < nqlen and col >= 0 and col < nrlen:
                            if _decode_base(queries, q_base, nqoff + row) != _decode_base(refs, r_base, nroff + col):
                                break
                            row += 1
                            col += 1
                        arena[BASE_M + s * BC_DIAGS + di] = rebind[arena.ElementType](Int32(row))
                    de += nthreads
                barrier()

            if tid == 0:
                var cur_s = nsopt
                var cur_d = target_d
                var cur_mat = 0
                var cur_row = Int(rebind[Scalar[DType.int32]](arena[BASE_M + nsopt * BC_DIAGS + target_d + BC_OFF]))
                var wp = BIWFA_MAX_OPS - 1
                var ok = True
                while ok:
                    var di = cur_d + BC_OFF
                    if cur_mat == 0:
                        # M_pre = pre-extend row. The score-0 origin cell is the
                        # base case (0 bases consumed), not a recurrence result;
                        # every other M cell recomputes M_pre from its sources.
                        var pre_r = BIWFA_NEG
                        if cur_s == 0 and cur_d == 0:
                            pre_r = 0
                        else:
                            if cur_s >= x:
                                var mv = Int(rebind[Scalar[DType.int32]](arena[BASE_M + (cur_s - x) * BC_DIAGS + di]))
                                if mv != BIWFA_NEG:
                                    pre_r = max(pre_r, mv + 1)
                            var ih = Int(rebind[Scalar[DType.int32]](arena[BASE_I + cur_s * BC_DIAGS + di]))
                            if ih != BIWFA_NEG:
                                pre_r = max(pre_r, ih)
                            var dh = Int(rebind[Scalar[DType.int32]](arena[BASE_D + cur_s * BC_DIAGS + di]))
                            if dh != BIWFA_NEG:
                                pre_r = max(pre_r, dh)
                        var nmatch = cur_row - pre_r
                        for _ in range(nmatch):
                            if wp < 0:
                                err = 1
                                ok = False
                                break
                            op_scratch[wp] = rebind[op_scratch.ElementType](UInt8(0))
                            wp -= 1
                        if not ok:
                            break
                        cur_row = pre_r
                        if cur_s == 0 and cur_d == 0:
                            break
                        var did = False
                        if cur_s >= x:
                            var prev_m = Int(rebind[Scalar[DType.int32]](arena[BASE_M + (cur_s - x) * BC_DIAGS + di]))
                            if prev_m != BIWFA_NEG and prev_m + 1 == cur_row:
                                if wp < 0:
                                    err = 1
                                    ok = False
                                    break
                                op_scratch[wp] = rebind[op_scratch.ElementType](UInt8(1))
                                wp -= 1
                                cur_s -= x
                                cur_row = prev_m
                                did = True
                        if not did:
                            var ih2 = Int(rebind[Scalar[DType.int32]](arena[BASE_I + cur_s * BC_DIAGS + di]))
                            if ih2 != BIWFA_NEG and ih2 == cur_row:
                                cur_mat = 1
                                did = True
                        if not did:
                            var dh2 = Int(rebind[Scalar[DType.int32]](arena[BASE_D + cur_s * BC_DIAGS + di]))
                            if dh2 != BIWFA_NEG and dh2 == cur_row:
                                cur_mat = 2
                                did = True
                        if not did:
                            break
                    elif cur_mat == 1:
                        if wp < 0:
                            err = 1
                            break
                        op_scratch[wp] = rebind[op_scratch.ElementType](UInt8(2))
                        wp -= 1
                        var prev_d = cur_d - 1
                        var prev_di = prev_d + BC_OFF
                        var did = False
                        if cur_s >= o + e and prev_di >= 0:
                            var mv = Int(rebind[Scalar[DType.int32]](arena[BASE_M + (cur_s - o - e) * BC_DIAGS + prev_di]))
                            if mv != BIWFA_NEG and mv + 1 == cur_row:
                                cur_s -= o + e
                                cur_d = prev_d
                                cur_row = mv
                                cur_mat = 0
                                did = True
                        if not did and cur_s >= e and prev_di >= 0:
                            var iv = Int(rebind[Scalar[DType.int32]](arena[BASE_I + (cur_s - e) * BC_DIAGS + prev_di]))
                            if iv != BIWFA_NEG and iv + 1 == cur_row:
                                cur_s -= e
                                cur_d = prev_d
                                cur_row = iv
                                cur_mat = 1
                                did = True
                        if not did:
                            break
                    else:
                        if wp < 0:
                            err = 1
                            break
                        op_scratch[wp] = rebind[op_scratch.ElementType](UInt8(3))
                        wp -= 1
                        var prev_d = cur_d + 1
                        var prev_di = prev_d + BC_OFF
                        var did = False
                        if cur_s >= o + e and prev_di < BC_DIAGS:
                            var mv = Int(rebind[Scalar[DType.int32]](arena[BASE_M + (cur_s - o - e) * BC_DIAGS + prev_di]))
                            if mv != BIWFA_NEG and mv == cur_row:
                                cur_s -= o + e
                                cur_d = prev_d
                                cur_row = mv
                                cur_mat = 0
                                did = True
                        if not did and cur_s >= e and prev_di < BC_DIAGS:
                            var dv = Int(rebind[Scalar[DType.int32]](arena[BASE_D + (cur_s - e) * BC_DIAGS + prev_di]))
                            if dv != BIWFA_NEG and dv == cur_row:
                                cur_s -= e
                                cur_d = prev_d
                                cur_row = dv
                                cur_mat = 2
                                did = True
                        if not did:
                            break
                # replay forward-order ops
                for p in range(wp + 1, BIWFA_MAX_OPS):
                    var op = Int(rebind[Scalar[DType.uint8]](op_scratch[p]))
                    _emit_run(out_cigar, cig_base, max_cigar_per_pair, cursor, run_op, run_len, op, 1, err)
            barrier()
        # ACT_NONE: thread-0 already emitted; nothing cooperative.
        barrier()

    if tid == 0:
        _flush_run(out_cigar, cig_base, max_cigar_per_pair, cursor, run_op, run_len, err)
        if err != 0:
            out_cost[pair_idx] = rebind[out_cost.ElementType](Int32(-2))
            out_cigar_len[pair_idx] = rebind[out_cigar_len.ElementType](Int32(0))
        else:
            out_cost[pair_idx] = rebind[out_cost.ElementType](Int32(s_top))
            out_cigar_len[pair_idx] = rebind[out_cigar_len.ElementType](Int32(cursor))


# ===----------------------------------------------------------------------=== #
# Host-side launch wrapper
# ===----------------------------------------------------------------------=== #

def launch_biwfa_affine[
    max_error: Int,
    x: Int,
    o: Int,
    e: Int,
](
    device: GenomicsDevice,
    mut queries_buf: DeviceBuffer[DType.uint64],
    mut refs_buf: DeviceBuffer[DType.uint64],
    mut q_lengths_buf: DeviceBuffer[DType.int32],
    mut r_lengths_buf: DeviceBuffer[DType.int32],
    mut q_offsets_buf: DeviceBuffer[DType.int32],
    mut r_offsets_buf: DeviceBuffer[DType.int32],
    mut out_cost_buf: DeviceBuffer[DType.int32],
    mut out_cigar_buf: DeviceBuffer[DType.uint8],
    mut out_cigar_len_buf: DeviceBuffer[DType.int32],
    n_pairs: Int,
    total_words: Int,
    max_cigar_per_pair: Int,
) raises:
    """Launch BiWFA for n_pairs sequence pairs. Outputs are caller-allocated
    (no tuple return, per docs/GPU_AUDIT.md): `out_cost` (-1 if cost exceeds
    max_error, -2 if a sub-window exceeds the base-case/op budgets), `out_cigar`
    (RLE extended-CIGAR ASCII bytes, `max_cigar_per_pair` per pair), and
    `out_cigar_len` (bytes written)."""
    var flat_layout  = row_major(total_words)
    var pair_layout  = row_major(n_pairs)
    var cigar_layout = row_major(n_pairs * max_cigar_per_pair)

    comptime kernel = biwfa_affine_kernel[max_error, x, o, e, type_of(flat_layout)]
    device.ctx.enqueue_function[kernel](
        TileTensor(queries_buf, flat_layout),
        TileTensor(refs_buf, flat_layout),
        TileTensor(q_lengths_buf, pair_layout),
        TileTensor(r_lengths_buf, pair_layout),
        TileTensor(q_offsets_buf, pair_layout),
        TileTensor(r_offsets_buf, pair_layout),
        TileTensor(out_cost_buf, pair_layout),
        TileTensor(out_cigar_buf, cigar_layout),
        TileTensor(out_cigar_len_buf, pair_layout),
        Int32(max_cigar_per_pair),
        grid_dim=n_pairs,
        block_dim=BIWFA_BLOCK_SIZE,
    )
