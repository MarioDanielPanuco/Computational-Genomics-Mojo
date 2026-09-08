# [BUG] Compiler crash "DeadArgumentElimination surveyUse failed" on a while-loop with a runtime stride over `len(list)`

**Component:** Mojo compiler (CPU codegen; no GPU involved)
**Versions affected:** stable **`1.0.0` (ed45d567)** and every 1.x nightly tried — `1.0.0b3.dev2026070506`, `1.0.0b3.dev2026071505`,
`1.0.0b3.dev2026071705`, `1.1.0.dev2026090705` (MAX `26.5.0.dev*` → `26.6.0.dev2026090705`)
**Last working:** `0.26.3.0.dev2026040105` (April 2026 nightly) — identical source compiles and runs.
**Platform:** Linux x86_64 (WSL2, kernel 6.6.87.2), pixi env from `https://conda.modular.com/max-nightly/`.
**Trigger:** both `mojo run file.mojo` and `mojo build file.mojo` abort (SIGABRT, exit 134).
**Optimization level:** crashes at `-O2` and `-O3` (the default); compiles at `-O0`, `-O1`,
`--no-optimization`, and with `-g` at any level.

## Minimal reproducer (no imports)

```mojo
def _sum(m: List[Int], every: Int) -> Int:
    var j = 0
    var acc = 0
    while j < len(m):
        acc += m[0]
        j += every
    return acc

def main():
    var q = List[Int](capacity=20)
    for _ in range(20):
        q.append(65)
    print(_sum(q, 5))
```

Output:

```
DeadArgumentElimination surveyUse failed.
UNREACHABLE executed!
Please submit a bug report to https://github.com/modular/modular/issues and include the crash backtrace along with all the relevant source codes.
Stack dump:
0.	Program arguments: .../bin/mojo run dae_min.mojo
Stack dump without symbol names ...
 5  libc.so.6 gsignal + 30
 6  libc.so.6 abort + 38
 7  mojo      0x0000...
```

## What is and is not required (each verified by a single-change variant)

All three of these must be present together:

1. a `while` loop whose bound is `len(m)` of a `List` **parameter** — replacing the bound by an
   `Int` parameter `n` compiles fine;
2. a loop stride that is a **runtime argument** (`j += every`) — `j += 1`, or a compile-time
   constant stride, compiles fine;
3. any element access of that list inside the loop body — a read (`acc += m[0]`) or a write
   (`m[j] = 67`); with no element access the loop compiles fine.

Also verified irrelevant: element type (`UInt8` vs `Int`), parameter convention (`m: List[Int]`,
`mut m`, `var m`), whether the list is returned, whether the index depends on `j`. Writing the
same loop as `for j in range(0, len(m), every):` compiles and runs correctly, as does inlining the
loop into `main()` (no function boundary).

## How it was found

The crash surfaced while porting a GPU genomics library to Mojo 1.0 and initially looked like a
GPU-codegen bug: it fired only when compiling the test file that launched our alignment kernels.
Bisection showed the kernels are irrelevant — the test file's sequence-mutation helper had the
loop shape above, and the GPU-free reduction still crashes. The kernels compile and pass parity
once that helper is rewritten with `range()`.

## Additional probes (single-change variants of the reproducer)

| Variant | Result |
|---|---|
| bound `m.capacity()` instead of `len(m)` | crash — any `List` method call in the loop condition |
| `len(m)` hoisted into a local `n` before the loop | compiles |
| list held in a struct field (`h.m`) instead of a parameter | crash |
| `String` parameter with `m.byte_length()` bound | compiles |
| `Span[Int, _]` parameter | compiles |
| stride via a local derived from the argument (`var s = every * 2; j += s`) | compiles |
| stride read from a struct field (`c.every`) | compiles |
| multiplicative update (`j = j * every + 1`) | compiles |

So the stride must be the bare `Int` argument added directly to the induction variable, and
the bound must be a method call on a `List` evaluated inside the loop condition.

## Where it aborts

`Mojo/lib/Transforms/DeadArgumentElimination.cpp:322` —
`llvm_unreachable_internal("DeadArgumentElimination surveyUse failed.")`, reached when the
forward def-use worklist in `surveyUse` drains without meeting a `ReturnOp`, a call, an
impure op, or a terminator. Commit 868ead50 (2026-08-28, "Fix crash when dead argument
elimination sees an external callee") patched a different path in the same function (the
`getCalleeNode` null guard); this reproducer still crashes after it.

## Backtrace

The shipped `mojo` binary is stripped, so `LLVM_SYMBOLIZER_PATH` yields module offsets only
(`mojo+0x852463e` … `mojo+0x3e8ad65`). Crashpad writes a minidump per crash under
`<env>/share/max/crashdb/completed/<uuid>.dmp`; no MLIR reproducer is emitted.
