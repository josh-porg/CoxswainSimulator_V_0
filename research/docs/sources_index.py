"""Build docs/SOURCES_INDEX.md: SOURCES.md's numbered sections grouped by topic, with the corrections between them.

SOURCES is the project's chronological lab notebook (append-only). This index is its table of contents by subject.
The topic lists below are curated by hand. The script checks that every section in SOURCES is assigned to at least one
topic, so a new section cannot be left out silently: it exits non-zero naming the unassigned sections.

    PYTHONPATH=. .venv/Scripts/python.exe research/docs/sources_index.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "docs", "SOURCES.md")
OUT = os.path.join(ROOT, "docs", "SOURCES_INDEX.md")


def r(a, b):
    return [str(i) for i in range(a, b + 1)]


#: topic -> (model-reference chapter or document, sections). A section may sit under more than one topic.
TOPICS = [
    ("Hull, water and resistance", "model ch. 1; DAMPING",
     ["1", "5", "6", "35", "37", "54", "62", "66", "69", "110", "142", "166", "168", "176", "288", "289", "291", "297", "298", "300", "301", "302", "303", "304", "305", "306", "307", "308"]),
    ("Oar and blade", "model ch. 2; BLADE_HYDRODYNAMICS_REVIEW",
     ["7", "13", "17", "48", "131", "161", "162", "163", "164", "165", "171", "172", "173"] + r(183, 193)
     + ["196"] + r(198, 201) + r(217, 224) + ["226", "227"] + r(229, 231) + r(235, 238) + r(244, 251)
     + r(258, 261) + r(279, 281)),
    ("Rower body, kinematics and the stroke", "model ch. 3; MULTI_CLOCK_BODY_PLAN",
     ["2", "3", "16", "21", "51", "52", "53", "157", "160", "167", "169a", "170", "174", "175", "177"] + r(178, 182)
     + r(202, 206) + r(208, 216) + ["225", "232", "242", "243", "265", "277", "278"] + r(282, 287) + ["290", "291"]),
    ("Muscles, passive tissues and control", "model ch. 4; NEUROMUSCULAR_CONTROL_REVIEW",
     ["207", "208", "215", "216", "223"] + r(253, 257) + ["261", "262", "264"] + r(266, 276) + ["282", "284"]
     + r(292, 299) + ["309"]),
    ("Boat-speed fluctuation (IVV): the long investigation", "model ch. 5 (D2); closed by the ladder",
     ["4"] + r(23, 32) + ["34"] + r(38, 47) + ["49", "50"] + r(54, 57) + ["156", "158", "159"]),
    ("Validation", "model ch. 5; VALIDATION_LADDER",
     ["228", "232", "233", "234"] + r(237, 241) + ["244", "248", "249", "252", "263", "269", "283", "286", "287",
                                                     "290", "291", "298"]),
    ("Crew balance, synchronisation and the coxswain", "coxswain_performance",
     ["12", "15", "18", "19", "22", "143", "194", "195", "197"]),
    ("Steering", "model ch. 1 §1.8", ["10", "36", "60", "61", "70", "125", "169"]),
    ("River, courses, bridges and wind", "model ch. 6; SCENERY",
     ["8", "9", "14", "20", "58", "59", "115", "116", "117", "120", "120a", "121", "135", "136", "300", "301", "302", "303", "304", "305", "306", "307", "308"]),
    ("Race day: pacing, rules, results and lakes", "RACEDAY",
     ["10b", "63", "65", "67", "68"] + r(71, 108) + ["118", "119"]),
    ("Scenery and the trainer", "SCENERY; TRAINER",
     ["109"] + r(111, 114) + r(122, 124) + r(126, 130) + r(132, 134) + r(137, 141)),
    ("Numerics, code and releases", "REPRODUCIBILITY; RELEASING; STRUCTURAL_ISSUES",
     ["11", "33", "64"] + r(152, 155)),
]

#: (superseded section, superseding section, how) as the sections themselves say
CORRECTIONS = [
    ("23", "24", "§23's diagnosis was wrong, measured against real data"),
    ("27", "28", "§27's IVV result withdrawn"),
    ("29", "30", "sequencing eliminated; the defect was interpolant overshoot"),
    ("30", "31", "§30's prediction wrong: the phasing is correct"),
    ("41", "42", "no double count"),
    ("46", "47", "the blade model is sound, the arm table is not"),
    ("49", "50", "a rejection reversed"),
    ("179", "182", "§179's withdrawal of rung 5 reversed"),
    ("217", "218", "oar bending made default and withdrawn the same day; then rebuilt (§219–224)"),
    ("241", "280", "C1's expected failure closed"),
    ("249", "290", "B2s redefined on the model under test"),
    ("253", "292", "the muscle check moved onto the ladder's own stroke"),
    ("293", "294", "the elbow's end range sourced"),
    ("291", "297", "the still-air audit answered from Day et al.'s tank"),
    ("298", "299", "H65 withdrawn: the knee agrees with [HKY02]"),
    ("300", "301", "the oar model built: the blade's centre of pressure from strips, not assumed; measured feather timing"),
    ("301", "304", "[BR24]'s oar numbers redone: the recovery from the blade's height, not a force threshold; the plate past stall from measurements"),
    ("303", "304", "the squaring comparison redone on the corrected recovery and on an eight"),
    ("301", "305", "Ortiz et al.'s table re-extracted from the vector figure: the low-AR plates do stall"),
    ("304", "305", "Mueller & Torres re-digitised by marker detection; their AR 1.5-2 set dropped; Winter as the third laboratory"),
    ("301", "306", "H67 not supported: a single's still air from its parts is 8-15 % of its water drag, not Filter's table's 32 %"),
    ("298", "306", "the sourced single-scull air area now exists; it does not rescue [CR06]"),
    ("293", "309", "the trunk's ~150-180 ms lag is at both joints once hip and L5/S1 are split; not a lumping artefact"),
    ("304", "308", "Kleshnev's squaring chart is his own construction on Filter's shares, which cap squaring throughout at 2.0 %; 2006/04 rests on Findlay's private figures"),
    ("301", "307", "Rowing Australia scales Filter's wind corrections to 50 % from its own trialling: a third line against H67"),
]


def sections():
    out = []
    for i, line in enumerate(open(SRC, encoding="utf-8"), 1):
        m = re.match(r"^## (\d+[a-z]?)\. (.*)$", line.rstrip())
        if m:
            title = m.group(2)
            date = re.search(r"\((20\d\d-\d\d-\d\d)[^)]*\)\s*$", title)
            out.append(dict(n=m.group(1), title=re.sub(r"\s*\(20\d\d-\d\d-\d\d[^)]*\)\s*$", "", title),
                            date=date.group(1) if date else "", line=i, heading=line[3:].rstrip()))
    return out


def slug(heading):
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def main():
    secs = sections()
    by = {s["n"]: s for s in secs}
    assigned = {n for _, _, ns in TOPICS for n in ns}
    missing = [s["n"] for s in secs if s["n"] not in assigned]
    unknown = sorted(assigned - set(by), key=lambda x: (int(re.match(r"\d+", x).group()), x))
    superseded = {a: (b, how) for a, b, how in CORRECTIONS}
    L = ["# SOURCES by topic",
         "",
         "*Generated by `research/docs/sources_index.py` from [SOURCES](SOURCES.md) (%d sections, §1–§%s). Do not "
         "edit by hand: add a new section to a topic in the script and rerun. The current model is described in "
         "[docs/model/](model/README.md); this index is the way into the record behind it.*" % (len(secs), secs[-1]["n"]),
         "",
         "A section marked *superseded* was corrected or replaced by a later one; it is kept as written (SOURCES is "
         "append-only). Sections 144–151 were never assigned; 120a and 169a are second sections that once shared a "
         "number.",
         "",
         "| topic | sections | read with |",
         "|---|---|---|"]
    for name, ref, ns in TOPICS:
        L.append("| [%s](#%s) | %d | %s |" % (name, slug(name), len(ns), ref))
    for name, ref, ns in TOPICS:
        L += ["", "## %s" % name, "", "*Read with: %s.*" % ref, "", "| § | date | title | note |", "|---|---|---|---|"]
        for n in sorted(ns, key=lambda x: (int(re.match(r"\d+", x).group()), x)):
            if n not in by:
                continue
            s = by[n]
            note = "superseded by §%s: %s" % superseded[n] if n in superseded else ""
            L.append("| [%s](SOURCES.md#%s) | %s | %s | %s |" % (n, slug(s["heading"]), s["date"],
                                                               s["title"].replace("|", "/"), note))
    L += ["", "## Corrections between sections", "", "| superseded | by | how |", "|---|---|---|"]
    for a, b, how in CORRECTIONS:
        L.append("| §%s | §%s | %s |" % (a, b, how))
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("-> %s (%d sections, %d topics)" % (os.path.relpath(OUT, ROOT), len(secs), len(TOPICS)))
    if unknown:
        print("assigned but not in SOURCES:", ", ".join(unknown))
    if missing:
        print("NOT ASSIGNED to any topic:", ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
