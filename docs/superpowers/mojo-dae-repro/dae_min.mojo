# Minimal reproducer: "DeadArgumentElimination surveyUse failed" (UNREACHABLE executed).
# CPU-only, no imports. Crashes `mojo run` and `mojo build` on Mojo 1.0.0b3 (Jul 2026)
# through 1.1.0.dev2026090705 (Sep 2026). Compiles on 0.26.3 (Apr 2026).
#
# Needed together: (1) a `while` loop whose bound is len() of a List parameter,
# (2) a loop stride that is a runtime argument, (3) any element access of the list
# in the body. Removing any one — `j += 1`, a `for j in range(0, len(m), every)`
# loop, an Int bound instead of len(m), or no m[...] access — compiles fine.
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
