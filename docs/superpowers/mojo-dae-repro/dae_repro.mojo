from std.math import ceildiv
from std.sys import has_accelerator
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from layout import TileTensor, TensorLayout, row_major

@always_inline
def _decode[LT: TensorLayout](t: TileTensor[DType.uint64, LT, MutAnyOrigin], off: Int, pos: Int) -> UInt8:
    comptime assert t.flat_rank == 1, "1d"
    var w = rebind[Scalar[DType.uint64]](t[off + pos // 32])
    return UInt8((w >> UInt64(62 - (pos % 32) * 2)) & 3)

def pair_kernel[LT: TensorLayout](
    q: TileTensor[DType.uint64, LT, MutAnyOrigin],
    r: TileTensor[DType.uint64, LT, MutAnyOrigin],
    o_sc: TileTensor[DType.int32, LT, MutAnyOrigin],
):
    comptime assert o_sc.flat_rank == 1, "1d"
    var pair = Int(block_idx.x)
    var acc: Int32 = 0
    for i in range(8):
        if _decode(q, 0, i) == _decode(r, 0, i):
            acc += 1
    if Int(thread_idx.x) == 0:
        o_sc[pair] = rebind[o_sc.ElementType](acc)

def main() raises:
    comptime if not has_accelerator():
        print("no gpu"); return
    var ctx = DeviceContext()
    var qb = ctx.enqueue_create_buffer[DType.uint64](4); qb.enqueue_fill(0)
    var rb = ctx.enqueue_create_buffer[DType.uint64](4); rb.enqueue_fill(0)
    var ob = ctx.enqueue_create_buffer[DType.int32](1); ob.enqueue_fill(0)
    var lay = row_major(4)
    var olay = row_major(1)
    var qt = TileTensor(qb, lay); var rt = TileTensor(rb, lay); var ot = TileTensor(ob, olay)
    comptime k = pair_kernel[type_of(lay)]
    ctx.enqueue_function[k](qt, rt, ot, grid_dim=1, block_dim=32)
    with ob.map_to_host() as h:
        var t = TileTensor(h, olay); print("o_sc=", t[0])
