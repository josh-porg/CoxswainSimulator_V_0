"""Merge per-athlete result files (one process per athlete, run in parallel) into the one file a both-athlete run writes.

    python research/crew/merge_athletes.py OUT.json IN_cr06.json IN_br24.json [...]

Each input is a ``{athlete: result}`` JSON (muscle_capacity.py --athletes X --tag _X); the output holds every athlete.
An entry present in two inputs (the population's summary, the settings) must be identical in both.
"""
import json
import sys


def main(out, *paths):
    merged = {}
    for p in paths:
        for name, value in json.load(open(p)).items():
            if name in merged and merged[name] != value:      # shared entries (the population, settings) must agree
                raise SystemExit("%s differs between inputs (%s)" % (name, p))
            merged[name] = value
    json.dump(merged, open(out, "w"), indent=1)
    print("wrote", out, "with", sorted(merged))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
