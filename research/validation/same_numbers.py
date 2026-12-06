"""The gate for moving a configuration onto the profile: two result files hold the same numbers.

    python research/validation/same_numbers.py A.json B.json [--only cr06 br24]

Walks both JSON trees, counts every number and prints the largest difference and where; strings and structure must
match. Exit status 1 if anything differs. ``--only``: compare these top-level entries (a per-athlete file against a
both-athlete one).
"""
import argparse
import json
import sys


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out["structure"].append("%s/%s only in %s" % (path, k, "A" if k in a else "B"))
            else:
                walk(a[k], b[k], "%s/%s" % (path, k), out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["structure"].append("%s: lengths %d and %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "%s[%d]" % (path, i), out)
    elif isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if a != b:
            out["structure"].append("%s: %r and %r" % (path, a, b))
    else:
        out["numbers"] += 1
        d = abs(a - b)
        if d == d and d > out["max"][0]:                          # NaN against NaN counts as equal
            out["max"] = (d, path, a, b)
        elif d != d and (a == a or b == b):
            out["structure"].append("%s: %r and %r" % (path, a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    A, B = json.load(open(args.a)), json.load(open(args.b))
    if args.only is not None:
        A, B = {k: A[k] for k in args.only}, {k: B[k] for k in args.only}
    out = dict(numbers=0, max=(0.0, "", None, None), structure=[])
    walk(A, B, "", out)
    print("%d numbers, maximum difference %g%s" % (out["numbers"], out["max"][0],
                                                   "" if not out["max"][0] else " at %s (%r, %r)" % out["max"][1:]))
    for line in out["structure"][:20]:
        print("  differs:", line)
    return 1 if (out["max"][0] or out["structure"]) else 0


if __name__ == "__main__":
    sys.exit(main())
