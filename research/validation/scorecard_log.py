"""The research profile's scorecard as the log the validation ladder reads (criterion E1).

    python research/validation/scorecard_log.py "label" > data/local/validation/scorecard_research_<date>.log

`coxswain.validation.scorecard.run("research")` on the catalogue's 8+ and 4+ at rate 28, printed as its own table
under one header line (profile, label, seconds). Regenerate it whenever the research profile changes something the
rigid-oar scorecard can see (the hull, the blade, the crew's motion).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from coxswain.validation import scorecard                        # noqa: E402


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else ""
    t0 = time.time()
    scores = scorecard.run("research")
    print("research profile, %s [%.0f s]" % (label, time.time() - t0))
    print(scorecard.table(scores))


if __name__ == "__main__":
    main()
