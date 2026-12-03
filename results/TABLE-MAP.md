## What check_intervals.py does and does not verify

The three scripts live in `paper-checks/`, with the manuscript directory
given by `KAIS_TEX_DIR`.

It covers every table that reports a measurement, in three ways. Interval
tables are compared cell by cell against the report that produced them. The
gap matrix and the four plain-number RULER tables are regenerated from the
result sets and compared whole. Three further point tables are compared
against their reports. A clean run is 740 cells.

The four RULER tables were added on 2026-12-02, after all four were found
still carrying the PyramidKV and BUZZ rows from before the attention-mask
correction. They print a bare number per cell, so neither the interval pass
nor the point-table pass reached them, and nothing else did either. The
mistake was invisible by eye because every other row in each of them was
right.

They are checked by regenerating, which fixes the file list they come from:

    python analysis/make_ruler_table.py \
        results/ruler-llama-8b-4k-qhidden-part1/results.jsonl \
        results/ruler-llama-8b-4k-qhidden-part2/results.jsonl \
        results/ruler-llama-8b-4k-qvisible/results.jsonl \
        results/ruler-llama-8b-4k-qvisible-baseline-only/results.jsonl \
        results/ruler-qwen-3b-4k-qhidden/results.jsonl \
        results/ruler-qwen-3b-4k-qvisible/results.jsonl

The first two files alone produce Tables 10 and 11. The other four are what
make the generator also emit S4 and S7: `tab:rulercond` needs both
query-visibility conditions and `tab:rulermodel` needs a second model family.
Meta-Llama-3.2-3B is left out on purpose -- it was run here in both conditions,
but adding it gives `tab:rulermodel` a third model group, and that table is
about a change of architecture and tokeniser rather than of scale within one
family.

Cells are compared as text rather than as numbers, because a bold marker is a
claim: it says this is the best non-uncompressed score in the row. When BUZZ
rose from 50 to 60 on QA-2 it became a joint best and the marker had to move,
which a float comparison would have passed in silence. Both kinds of error are
mutation-tested.

Two reports are produced by their own scripts rather than by
`regen_reports.py`, and on 2026-12-03 both were found stale: they had
never been regenerated after the PyramidKV and BUZZ rows were replaced in
place. `analysis/failure_modes.py` feeds Table 19 and the needle-
substitution rates; `analysis/cost_constants.py` feeds Table 4 and the
within-cell ratio spread. Run both by hand after any result set changes.
A full `regen_reports.py` pass leaves them untouched and tells you nothing.

What is still unchecked is running prose. Eleven stale numbers were found
there by hand on the same day, one of them in the abstract. A clean checker
run means every tabled cell agrees with the data, not that every number in the
article does.

## A note on the released result files, added 2026-12-02

The PyramidKV and BUZZ rows at the 20 per cent budget were re-measured on a
corrected attention mask and written back INTO the sets they replace, in place,
rather than released as separate files. That keeps the other seven policies'
rows in those sets untouched and lets every table regenerate without rewiring,
and it was done only after checking per set that the policies which never reach
the mask resize still score identically: zero mismatches everywhere except the
Llama-3.2-3B sets, whose generations are not reproducible run to run. There 2 to
4 anchor cells in 260 differ at ten samples per task, and at fifty the anchors
score identically on 642 and 623 of 650 and return the identical string on 592
and 497, so a merge on that model has to report the anchor agreement rather
than assert it.

The consequence worth knowing: a path under `results/` does not on its own
identify a version of the data. A copy taken before `v1.2-maskfix` carries
the superseded rows under the same filenames. Commit `cb15f8d` is the state
the original measurements were made in and reproduces the superseded
figures, `d6478ba` is the mask correction, and `v1.2-maskfix` reproduces the
figures in the article. Every set's `index.json` entry records whether its
rows were produced under the corrected mask.

# Which result files produce which table

Every table in the article that reports a measurement, mapped to the result
sets it is computed from and the command that regenerates it. Tables that
summarise the literature rather than a measurement are listed at the end and
have no result files.

Paths are relative to the repository root. All of these run without a GPU.

`analysis/winner_stability.py` resamples the ten trials behind Table 10 and
reports how often the same eviction policy is reselected as sole winner, which
is the check behind the disjointness claim in Section 7.6.

`analysis/cost_constants.py` recomputes the prefill and decode constants of
Equation 3 at every cell that records a prefill time, which is what makes
Table 4 a range rather than the single case Section 6.4 used to quote. The
prefill is deduplicated per `(condition, task, trial)` group, because one
prefill is shared across the cells of that group and a median over rows would
weight a document by how many policies happened to run on it.

`analysis/failure_modes.py` classifies what a policy returns on RULER's eight
needle tasks when it gets the answer wrong, which is the measurement behind
Table 19 and the answer to RQ3. The haystacks are not stored in the result
rows, so it regenerates them from the dataset, config and sample count each run
used, and checks the regeneration against every recorded answer before
classifying anything.

`logs/provenance.tsv` records, for each of the 48 runs behind these sets, the
model, the accelerator and the library versions its log reported, which is what
the article's Code availability statement counts.

## Main article

| Table | Result sets | Command |
| --- | --- | --- |
| 4 `tab:costconstants` | every `ruler-*` set that records a prefill time, one per model and length; named in the script | `python analysis/cost_constants.py` |
| 8 `tab:benchdepth` | `needle-qwen-3b-8k-qlast` + `needle-qwen-3b-8k-qlast-buzz-rerun` | `python analysis/make_table.py results/needle-qwen-3b-8k-qlast/results.jsonl results/needle-qwen-3b-8k-qlast-buzz-rerun/results.jsonl` |
| 9 `tab:benchcond` | `needle-qwen-3b-8k-qfirst-reuse` | same script, that file |
| 10 `tab:ruler` | `ruler-llama-8b-4k-qhidden-part1`, `-part2` | `python analysis/make_ruler_table.py results/ruler-llama-8b-4k-qhidden-part*/results.jsonl` |
| 11 `tab:rulertask` | as Table 10 | same command |
| 12 `tab:rulerci-llama318b-4k` | `ruler-llama-8b-4k-qhidden-part1`, `-part2`, `ruler-llama-8b-4k-qvisible`, `ruler-llama-8b-4k-qvisible-baseline-only` | `python analysis/bootstrap_ci.py` over those four |
| 13 `tab:gapmatrix` | the nine cells in `analysis/regen_reports.py` | `python analysis/regen_reports.py` then `python analysis/make_gap_matrix.py` |
| 14 `tab:rulerci-llama318b-32k` | `ruler-llama-8b-32k-qhidden`, `ruler-llama-8b-32k-qvisible` | `bootstrap_ci.py` over both |
| 15 `tab:rulermem` | derived from Equation 1 and the retained fractions; no result file | n/a |
| 16 `tab:decoy` | `ruler-llama-3b-4k-qhidden`, `-qvisible`, `-qdecoy` | `python analysis/regen_reports.py decoy3b4k`, then read the two decoy blocks of `reports/ci_report_decoy3b4k.txt` |
| 17 `tab:bestofpool` | the nine gap-matrix cells, both conditions at the 20 per cent budget | `python analysis/best_of_pool.py` |
| 18 `tab:reusecost` | `ruler-llama-8b-4k-reuse` + `ruler-llama-8b-4k-reuse-qsecondhidden` | `python analysis/reuse_ci.py` |
| 19 `tab:failuremodes` | `ruler-llama-3b-4k-qhidden-b20-n50`; the 8B figures in the prose come from `ruler-llama-8b-8k-qhidden-b20`, `-16k-qhidden-b20`, `-32k-qhidden` and `ruler-llama-8b-8k-qvisible` | `python analysis/failure_modes.py` |
| 20 `tab:kvpress` | ours: `ruler-llama-8b-4k-qhidden-part1`, `-part2`, `-4k-qvisible`, `-4k-qvisible-baseline-only`; kvpress: `ruler-llama-8b-4k-kvpress`, `-kvpress-more`, `-kvpress-recheck`; the unpooled diagnostic quoted in the prose is `-kvpress-nopool` | `python analysis/kvpress_validation.py` |

The fifty-sample replication discussed in Section 7.6 comes from
`ruler-llama-3b-4k-qhidden-b20-n50` and `ruler-llama-3b-4k-qvisible-b20-n50`. Its accuracy figures are not tabled;
the qhidden half of it is the sample behind Table 19, at 400 rows per
policy over the eight needle tasks.

## Online Resource 1

| Table | Result sets |
| --- | --- |
| S4 `tab:rulermodel` | the six 4k sets listed above, both model families |
| S5 `tab:rulerci-llama318b-8k` | `ruler-llama-8b-8k-qhidden-b20`, `ruler-llama-8b-8k-qhidden-b10-50`, `ruler-llama-8b-8k-qvisible` |
| S6 `tab:rulerci-llama318b-16k` | `ruler-llama-8b-16k-qhidden-b20`, `-b10-50`, `ruler-llama-8b-16k-qvisible` |
| S7 `tab:rulercond` | the same six, both query-visibility conditions |
| S8 `tab:rulerci-qwen253b-4k` | `ruler-qwen-3b-4k-qhidden`, `-qvisible` |
| S9 `tab:rulerci-qwen253b-8k` | `ruler-qwen-3b-8k-qhidden`, `-qvisible` |
| S10 `tab:rulerci-qwen253b-16k` | `ruler-qwen-3b-16k-qhidden`, `-qvisible` |
| S11 `tab:rulerci-llama323b-4k` | `ruler-llama-3b-4k-qhidden`, `-qvisible` (ten samples per task) |
| S12 `tab:loogleci-llama318b-16k` | `loogle-shortdep_qa-16k-n105` |
| S13 `tab:bench`, S14 `tab:benchdepthloose` | as Tables 7 and 8 |


## Figures quoted in Section 7.6 but not tabled

The article compares KeyDiff against the best other eviction policy, and
quantisation against KeyDiff, at the 50 and 10 per cent budgets at 8,192 and
16,384 tokens. Tables S5 and S6 now carry the point estimates and intervals for
all three budgets, so only the paired *contrasts* between policies are untabled.
Those are in `reports/ci_report_8kbudget.txt` and
`reports/ci_report_16kbudget.txt`, regenerated by
`python analysis/regen_reports.py 8kbudget 16kbudget`, which feed the `-b10-50`
sets in alongside the 20 per cent ones. The 20 per cent column of each table
reproduces the single-budget `8k` and `16k` cells exactly, point estimates and
interval bounds alike, and the uncompressed row is identical in the `-b20` and
`-b10-50` sets to four decimal places, which is why it spans the three columns.

## Tables with no result files

Table 1 (corpus composition) is counted from `references.bib`. Tables 2, 3, 4, 5
and 18, and Online Resource 1's Tables S1 to S3, S15 and S16, describe the
surveyed literature. Table 6 lists the policy parameters and is written from
`kv_bench.py`. None of them is computed from a run.

## The KIVI group-size re-run

`ruler-llama-8b-{4k,8k,16k}-qhidden-kivigroup32` were run with `KIVI_GROUP=32`
but do NOT measure the grouped format: `_fake_quant` collapsed to one group
whenever the group size did not divide the axis, and the keys are grouped along
the sequence, so the fallback fired on 125, 119 and 129 of the 130 prompts. The
values group along `head_dim`, which 32 divides, so those rows compare
value-wise grouping against none. `*-kivigroup32-fixed` supersedes them. Every other committed KIVI row used the
ungrouped default, and every table labels those rows `KIVI (ungrouped)` for
that reason; the label is set in `analysis/bootstrap_ci.py`,
`make_ruler_table.py`, `make_table.py` and `make_gap_matrix.py`, so a
regenerated table carries it without hand-editing. The article quotes both where its two-bit figures are used.
Each set carries its own uncompressed row, which matches the corresponding
qhidden set exactly at all three lengths.

## The observation-window sweep

`ruler-llama-3b-4k-obswin{1,8,32,128}` hold SnapKV fixed and vary only
`OBS_WINDOW`, which isolates window width from the pooling and layer allocation
that vary with it across SnapKV, PyramidKV and TOVA. The article's ladder subsubsection
quotes the four gaps. No table reports them.

## Sets in this repository that no table uses

Listed so a reader is not left wondering why they are here.

- `loogle-shortdep_qa-16k-n50` — superseded by the 105-document run
- `loogle-longdep_qa-16k-n50` — the long-dependency split discussed in
  Section 7.6's limitations. The uncompressed model is near the floor on it
  (13.8 token F1, 21 of 50 documents at exactly zero), so it bounds the
  harness rather than the policies and no table reports it
- `ruler-llama-3b-8k-*`, `ruler-llama-3b-16k-*` — ran after the write-up
- `needle-qwen-3b-8k-*-rich` — a richer-distractor haystack, ran after the write-up
- `ruler-qwen-7b-4k-qhidden` — kept as a record of a failure, marked unusable in
  `index.json`: the model is bfloat16, the accelerator has no hardware
  bfloat16, and in float16 a large share of its generations are corrupt

## The prompt-level comparison

`ruler-llama-8b-4k-qhidden-promptlingua2` is LLMLingua-2 run over the same RULER
4,096-token documents as `ruler-llama-8b-4k-qhidden-part1` and `-part2`, with the
question withheld from the compressor, at a target keep-rate of 0.20 realised at
0.208. Section 7.6's prompt-level subsubsection quotes it against the nine cache
policies. No table reports it.

    python analysis/prompt_level_ci.py > reports/ci_report_promptlevel.txt

That script keys the prompt rows on `prompt_compress` rather than on `method`,
which every prompt-level row records as `full` because the cache itself is never
evicted or quantised; fed to `bootstrap_ci.py` those rows would average into the
uncompressed baseline instead. It verifies the pairing against the gold answers
before computing anything.

## Regenerating every report

    python analysis/regen_reports.py

rewrites every file in `reports/` from the committed rows: the paired
visibility cells through `bootstrap_ci.py`, and the six reports that have a
script of their own through `STANDALONE` in that file.

Those six used to be driven by nothing and were run by hand through a shell
redirect, so nothing rewrote them when the rows they read changed.
`ci_report_reuse.txt`, `ci_report_bestofpool.txt` and
`ci_report_promptlevel.txt` had all drifted from their own result sets after
the PyramidKV and BUZZ rows were re-measured on the corrected ragged mask, and
figures transcribed from them had reached the article: Table 18's BUZZ row,
Table 17's LooGLE row, where the re-measurement changes which policy leads the
visible arm, and two margins in the prompt-level subsubsection.

`KAIS_TEX_DIR=<manuscript dir> python paper-checks/check_intervals.py` compares
every table cell against these reports and now covers the signed-difference
columns and the best-of-pool leader names as well, which is what would have
caught all three.

`ruler-llama-8b-4k-qhidden-promptlonglingua` is the query-aware arm and is
**unusable**. Three attempts all failed on all 130 samples: scorer on one card
(`OutOfMemoryError`), scorer sharded over two T4s (no OOM; `ValueError` on 120
and `AssertionError` on 10), and the haystack cut into twenty passages
(identical). The cause is not memory, budget or passage count. Reproduced
outside the harness on CPU with a small model: `iterative_compress_prompt`
rebuilds the cache with `for k, v in past_key_values`, the legacy tuple layout,
which the `Cache` object of transformers 5 does not yield. It raises before
compressing anything, identically under transformers 5.14.1 and 5.20.2. The arm
needs an older transformers for the compressor than every other measurement
here used, or a patch to the published code; neither was done. `index.json`
marks it.

## The best-of-pool contrast

`analysis/best_of_pool.py` answers a different question from the gap matrix:
per configuration, the highest score *any* policy reaches with the question
visible against the highest *any* policy reaches with it hidden. It re-selects
the leader inside every bootstrap replicate, for the reason `winner_stability.py`
gives about the RULER winners: the maximum of nine noisy estimates is biased
upward, so fixing the leader from the point estimates and bootstrapping that one
policy understates the interval.

It reports two pools. Over all nine policies the difference separates from zero
in two of the nine cells, because ungrouped quantisation leads both arms in
seven of them. Over the eviction policies alone it separates in all nine. Table
16 of the article prints both.

## The reference-implementation check

Six result sets carry selections made by NVIDIA's kvpress 0.5.5 rather than by
this harness, on the same documents and through the same prompts, decode loop
and scorer. They answer whether a policy scores here where an independent
implementation scores it.

    python analysis/kvpress_validation.py > reports/ci_report_kvpress.txt

| Set | What it holds |
| --- | --- |
| `ruler-llama-8b-4k-kvpress` | the six policies both implement, at a fifth of the cache |
| `ruler-llama-8b-4k-kvpress-maskfixed` | SnapKV and PyramidKV re-run on the CORRECTED ragged mask. SnapKV returns 42.3/76.3, matching the first set to the decimal, which anchors the comparison; on that anchor kvpress PyramidKV reads 39.0 qhidden, not the 7.7 the broken mask produced. Supersedes the PyramidKV rows of the default-config arms (`kvpress`, `-recheck`) only; the `-matched` kernel-7 arms and the `-nopool` kernel-1 arm stay blinded and un-re-measured |
| `ruler-llama-8b-4k-kvpress-more` | ChunkKV, Knorm and ExpectedAttention, which this harness has no counterpart to |
| `ruler-llama-8b-4k-kvpress-recheck` | PyramidKV repeated with the ragged-cache accounting corrected; reproduces the first set row for row, generated text included, which shows determinism and not correctness |
| `ruler-llama-8b-4k-kvpress-nopool` | SnapKV and PyramidKV with kvpress's score pooling off (`kernel_size=1`); its PyramidKV arm is invalid, and for SnapKV it is weak evidence FOR the pooling width, not against it: kernel 1 moves further from this harness, and kernel 7 recovers 3.2 points |
| `ruler-llama-8b-4k-kvpress-matched` | the attribution ladder at `kernel_size=7`; its SnapKV arms close the disagreement to 0.1 points, its ragged PyramidKV arms are invalid |
| `ruler-llama-8b-4k-ragged-control` | this harness's own selection on the library kvpress pins; built before the mask was fixed, so it is a determinism check and not a clean control |

**Ragged PyramidKV rows in the four kvpress sets above are not measurements of
the policy.** The 24 documents per condition where beta=20 abandons the pyramid
keep a uniform budget, never reach the resize, and are sound. They ran under `ATTN_IMPL=sdpa`, where the mask this harness
substituted for a ragged cache meant attend-nowhere, so every layer shorter
than the longest attended to nothing. No other policy leaves a ragged cache
under kvpress, so no other row is touched. See
`reports/kvpress_fixC_findings.txt`.

The script refuses to run against a set `index.json` marks unusable, stops if
two sets disagree on a cell they share rather than letting one overwrite the
other, and emits a final block that `check_intervals.py` reads to verify every
number in Table 20 against the data.

## The multi-query reuse arm

`ruler-llama-8b-4k-reuse` measures the half of the review's claim the gap
matrix does not: what it costs to answer a second question from a cache
compressed for a first.

    python analysis/reuse_ci.py > reports/ci_report_reuse.txt

RULER's `niah_multikey_*` haystacks hide several key-value needles and ask
about one, so a second question over the same document exists and is
answerable from it. Four arms at the 20 per cent budget:

| Condition | Compressed knowing | Asked | Scored against |
| --- | --- | --- | --- |
| `qhidden` | nothing | the sample's own question | its own answer |
| `qsecondhidden` | nothing | the second question | the second answer |
| `qsecondvisible` | the second question | the second question | the second answer |
| `qreuse` | the FIRST question | the second question | the second answer |

The middle three all answer the same second question of the same document at
the same budget and match row for row on task, trial, `second_key`,
`second_depth` and target answer, so every difference among them is paired on
the trial index and holds the question fixed. Both quantities Section 7.6.9
claims are therefore paired: `qsecondvisible - qsecondhidden` is what
visibility buys and `qreuse - qsecondvisible` is what reuse costs.

`qhidden` answers the question the sample came with, which is a different
needle. It is the condition the rest of Section 7.6 uses and is reported as a
level, but nothing is subtracted from it.

`qsecondhidden` lives in its own set, `ruler-llama-8b-4k-reuse-qsecondhidden`,
rather than being merged into the reuse directory. Merging result sets in
place is what makes a set's provenance unrecoverable later: the base reuse set
and its `-maskfixed` sibling are now byte-identical on all 360 shared rows,
which says the merge happened but leaves the set's own ragged-mask caveat
reading as though it had not.
