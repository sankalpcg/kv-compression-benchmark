# Checks against the manuscript

Three scripts that compare what the article prints against what this
repository produces. They are here so the method is inspectable; running them
needs the manuscript sources, which are not part of this repository. Point
them at a directory holding `kais-survey.tex`, `supplementary.tex`,
`references.bib` and `kais-survey.aux`:

    set KAIS_TEX_DIR=...\KAIS-submission
    python paper-checks/check_intervals.py

`KVBENCH_REPORTS` overrides where `check_intervals.py` looks for the generated
reports; it defaults to `reports/` beside this checkout.

| Script | What it compares |
| --- | --- |
| `check_intervals.py` | every tabled measurement: ten interval tables against their reports, the gap matrix and the four plain-number RULER tables regenerated and compared whole, three point tables against their reports. A clean run is 744 cells. |
| `check_counts.py` | every count stated in prose against the tables it summarises |
| `check_crossdoc.py` | every cross-document table and section number, against `kais-survey.aux` |

What none of them reads is running prose. On 2026-12-02 eleven stale numbers
were found there by hand, one of them in the abstract, on the same day four
tables were found still carrying pre-correction rows. A clean run means every
tabled cell agrees with the data, not that every number in the article does.
