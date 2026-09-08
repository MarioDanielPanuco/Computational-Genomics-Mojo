# DAE crash — bisection DONE (2026-09-07). Remaining: file it upstream.

**Result:** the `DeadArgumentElimination surveyUse failed` crash is a **CPU-side Mojo
compiler bug**, not a GPU/MAX-codegen one. Minimal reproducer: `dae_min.mojo` in this
folder (7 lines, no imports; crashes `mojo run` and `mojo build` on 1.0.0b3 →
1.1.0.dev2026090705; fine on 0.26.3). Trigger = all three together:
`while j < len(list_param)` + runtime-argument stride `j += every` + any `list[...]`
access in the body. `for j in range(start, len(m), every)` is fine.

**Why it looked like a GPU bug:** the test file launching the alignment kernels was the
only file containing the `_mutate` helper with that loop shape. The `iso_*.mojo` files
here reproduce it for the same reason (they carry `_mutate`) — they are now historical.
`dae_repro.mojo` (the GPU toy) never crashed because it never had the loop.

**In-tree fix (branch `port-to-mojo-1.0`):** `_mutate` in `tests/test_gpu_parity.mojo`
rewritten with `range()`; `ALIGN_GPU_KERNELS_OK = True`; `pixi run test-gpu` 7/7 PASS.

## To do
1. Get the user's go-ahead (public), then file `MAX_DAE_BUG_REPORT.md` at
   https://github.com/modular/modular/issues with `dae_min.mojo` and the backtrace
   (`MOJO_ENABLE_STACK_TRACE_ON_ERROR=1 pixi run mojo run dae_min.mojo`; no
   `llvm-symbolizer` in the pixi env, so frames are unsymbolized). Searched 2026-09-07
   for "surveyUse" / "DeadArgumentElimination": no existing issue.
2. When a fixed nightly ships, `dae_min.mojo` should compile; the `range()` rewrite can
   stay regardless.
