r"""Our selection against NVIDIA's, on the same documents.

    python analysis/kvpress_validation.py > reports/ci_report_kvpress.txt

Why this exists. A referee asked whether the policies in this review were
validated against a reference implementation. Until now they were not: each was
read from its paper and written into one harness, so a disagreement between the
harness and the literature could not be told apart from a disagreement between
the policies themselves. kvpress is NVIDIA's library of the same eviction
methods, maintained by people who are not us, and six of the nine policies here
have a press in it.

What is held fixed and what is not. The press runs inside this harness, not
inside kvpress's own pipeline: the prompts, the decode loop, the scorer, the
dataset order and the budget are this review's, and only the choice of which
entries survive is NVIDIA's. A difference in score is therefore a difference in
selection, which is the thing being validated, and not a difference in
scaffolding. The run is Llama-3.1-8B at 4,096 tokens, 13 RULER tasks, 10 trials,
a fifth of the cache kept, both query conditions.

Three results are worth separating.

  Reproduction   does the reference implementation give the score this harness
                 gives? For the full-cache control it must, since neither
                 implementation evicts anything, and any drift there would
                 condemn the comparison before it starts.
  The gap        does the query-visibility gap survive the change of
                 implementation? This is the review's claim, and it is the one
                 that does not depend on the two agreeing.
  Extension      three presses have no counterpart in this harness. They are not
                 a validation of anything; they are three more policies, and
                 they are reported separately for that reason.

What this CANNOT validate, stated here because the limit is the finding.
Value-aware, BUZZ and KIVI have no press in kvpress. That is not the same as
having no implementation: BUZZ's and KIVI's authors both release code, outside
kvpress and so outside the arrangement held fixed here, and section 4 below
says so. For the value-aware criterion alone we found no released
implementation, so for that one policy this harness is the only one we are
aware of. Three
further presses are in kvpress but cannot be measured through this harness at
all; `KVPRESS_CANNOT` in kv_bench.py records which and why, and that dict is
read here rather than restated, so the two cannot drift apart.
"""
import collections
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)

B = 10000
SEED = 20261111
RATIO = 0.2

# Ours, split across three sets only because the sweep was pushed in three
# pieces; they share a model, a length, a dataset order and a trial count.
OURS = ["ruler-llama-8b-4k-qhidden-part1",
        "ruler-llama-8b-4k-qhidden-part2",
        "ruler-llama-8b-4k-qvisible",
        # The visible arm's uncompressed control was pushed on its own, so the
        # full-cache cell this comparison most needs lives in a fourth set.
        "ruler-llama-8b-4k-qvisible-baseline-only"]

# NVIDIA's selection, same prompts. The second set holds the three presses this
# harness has no counterpart for; the third repeats PyramidKV with the ragged
# accounting corrected and reproduces the first row for row.
THEIRS = ["ruler-llama-8b-4k-kvpress",
          "ruler-llama-8b-4k-kvpress-more",
          "ruler-llama-8b-4k-kvpress-recheck",
          # The re-run on the CORRECTED mask. Listed last so load() lets it
          # supersede the blinded PyramidKV rows of the three sets above,
          # cell by cell. Its SnapKV arm is the anchor: SnapKV keeps a uniform
          # cache, never reaches the resize, and comes back at 42.3/76.3,
          # matching the first set to the decimal.
          "ruler-llama-8b-4k-kvpress-maskfixed"]

# The same presses with kvpress's score pooling switched off. This is a THIRD
# implementation and not a correction to the second: kernel_size=1 changes which
# entries are selected, so folding it into THEIRS would overwrite the pooled
# SnapKV and PyramidKV cells with a different configuration's and quietly
# replace the measurement being validated.
THEIRS_NOPOOL = ["ruler-llama-8b-4k-kvpress-nopool"]

# The attribution run. Same presses again, with the three parameters that
# separate the two implementations removed CUMULATIVELY, not one at a time:
# each rung keeps what the rung before it set, so the last rung imposes the
# kernel width, the head-averaged ranking and the pinned sinks together and
# does not separate the three. Every arm in it uses
# kvpress's kernel at width 7, this harness's width, so the smoothing
# difference is gone from all of them; the arms named "matched" additionally
# rank the way select_indices() ranks, and the "beta" arms use this harness's
# layer ramp. Kept apart from THEIRS for the same reason the unpooled set is:
# its snapkv and pyramidkv rows are a DIFFERENT configuration of the same
# press, and folding them in would overwrite the measurement under test.
THEIRS_MATCHED = ["ruler-llama-8b-4k-kvpress-matched",
                  # Same, for the matched-kernel arms.
                  "ruler-llama-8b-4k-kvpress-matched-maskfixed"]

# This harness's own selection, run on the library kvpress pins. Not another
# implementation: the same select_indices() as OURS, on the same documents,
# with transformers held at kvpress's version and the per-layer cache lengths
# recorded. It is the control that separates a disagreement about the policy
# from a disagreement about the library, and section 1e reads it.
CONTROL = ["ruler-llama-8b-4k-ragged-control"]

# Each rung removes one more difference between the two implementations. The
# order is fixed here, before the rows exist, and reports/kvpress_fixC_
# predictions.txt says what each outcome was taken to mean.
LADDER = {
    "snapkv": [
        ("kvpress", "snapkv", "kvpress as published, width 5"),
        ("kvpress-k1", "snapkv", "width 1"),
        ("kvpress-k7", "snapkv", "width 7, matching this harness"),
        ("kvpress-k7", "snapkvmatched",
         "width 7, ranked over head-averaged scores, sinks protected"),
    ],
    "pyramidkv": [
        ("kvpress", "pyramidkv", "kvpress as published, width 5, beta 20"),
        ("kvpress-k1", "pyramidkv", "width 1, beta 20"),
        ("kvpress-k7", "pyramidkv", "width 7, beta 20"),
        ("kvpress-k7", "pyramidkvbeta", "width 7, beta 10/3 as here"),
        ("kvpress-k7", "pyramidkvmatched",
         "width 7, beta 10/3, ranked over head-averaged scores, sinks"),
    ],
}

NICE = {"full": "Full cache", "streamingllm": "StreamingLLM", "h2o": "H2O",
        "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "tova": "TOVA",
        "keydiff": "KeyDiff", "valueaware": "Value-aware", "buzz": "BUZZ",
        "kivi": "KIVI (ungrouped)", "chunkkv": "ChunkKV", "knorm": "Knorm",
        "expected": "ExpectedAttention",
        "snapkvmatched": "SnapKV (matched)",
        "pyramidkvbeta": "PyramidKV (beta 10/3)",
        "pyramidkvmatched": "PyramidKV (matched)"}

# The order the article's tables use, so a reader can lay the two side by side.
SHARED = ["full", "streamingllm", "snapkv", "pyramidkv", "tova", "keydiff"]
OURS_ONLY = ["h2o", "valueaware", "buzz", "kivi"]
THEIRS_ONLY = ["chunkkv", "expected", "knorm"]

# Taxonomy level per policy, and where each value comes from. The provenance
# matters more than the values do: a classification chosen to fit the number it
# is about to explain is worth nothing, so the two sources are kept apart and
# labelled.
#
# PUBLISHED. Copied from the Query column of Table~\ref{tab:unifiedkv}, which was
# written and typeset before any of these runs existed:
#   agnostic     StreamingLLM, KeyDiff, and TokenSkipping -- the key-vector L2
#                norm rule, which is the rule kvpress's KnormPress implements.
#                The press itself follows Devoto et al., arXiv 2406.11430
#                (EMNLP 2024), which is the paper that introduced the rule and
#                which this review does not currently cite.
#   influenced   H2O, SnapKV, TOVA, BUZZ, Value-aware, ChunkKV.
#   PyramidKV is not in that table, but Section 7.5 states in print that SnapKV
#   and PyramidKV are query-influenced in this arrangement.
#
# ASSIGNED HERE, AFTER THE RUNS, and flagged as such wherever it is reported:
#   ExpectedAttention  not surveyed. It fits a Gaussian to the query states
#                      already seen and scores by the attention a future query is
#                      expected to pay; those observed queries come out of the
#                      prompt, which is the table's own definition of influenced.
#   KIVI               quantises every entry and evicts none, so there is no
#                      keep-or-drop rule for a three-level taxonomy of
#                      keep-or-drop rules to classify. It is given its own label
#                      and held out of the comparison rather than being called
#                      agnostic, which would smuggle in a fourth category.
AFTER_THE_FACT = {"expected", "kivi"}
LEVEL = {"streamingllm": 1, "keydiff": 1, "knorm": 1,
         "h2o": 2, "snapkv": 2, "tova": 2, "buzz": 2, "valueaware": 2,
         "chunkkv": 2, "pyramidkv": 2, "expected": 2,
         "kivi": 0}
LEVEL_NAME = {0: "no keep-or-drop rule", 1: "query-agnostic",
              2: "query-influenced"}


# ---------------------------------------------------------------------------
# Row status after the ragged-mask bug of 2026-11-29.
#
# install_ragged_mask_patch() used to rebuild the shared causal mask as zeros of
# the incoming dtype. Zero means "attend" to the additive float mask eager
# supplies and "do not attend" to the boolean mask sdpa supplies. Two policies
# here leave a ragged cache and so reach that code at all: PyramidKV, and BUZZ.
#
#   BLINDED       sdpa and ragged. Every narrowed layer attended to nothing.
#                 Only the kvpress sets run sdpa, and none of them runs BUZZ,
#                 so this is exactly the ragged PyramidKV rows on kvpress sets.
#                 These are not measurements of the policy and this script
#                 refuses to report them as such.
#   EAGER_LEAK    eager and ragged. The cached positions stayed attendable, but
#                 the causal block over the question suffix was erased, so an
#                 early question token could see later ones. This harness's own
#                 PyramidKV and BUZZ rows. Unquantified, NOT retracted.
#   CLEAN         everything else. A uniform cache never reaches the patch.
#
# The qualifier "ragged" matters. At beta = 20 kvpress abandons the pyramid on
# the shorter documents and keeps a uniform budget; those rows never reached the
# patch and are sound.
SDPA_SETS = {"ruler-llama-8b-4k-kvpress",
             "ruler-llama-8b-4k-kvpress-more",
             "ruler-llama-8b-4k-kvpress-recheck",
             "ruler-llama-8b-4k-kvpress-nopool",
             "ruler-llama-8b-4k-kvpress-matched"}
RAGGED_POLICIES = ("pyramidkv", "buzz")

# Re-runs on the corrected patch. They are sdpa like the sets above, but the
# patch they ran under narrows the mask and re-imposes the causal block, so a
# ragged cache is no longer a blinded one. Checked before SDPA_SETS.
CORRECTED_SETS = {"ruler-llama-8b-4k-kvpress-maskfixed",
                  "ruler-llama-8b-4k-kvpress-matched-maskfixed",
                  # This harness's own sets. Their ragged rows were replaced in
                  # place by the corrected re-run; this script reads RATIO=0.2
                  # only, and the re-run covers every ragged cell at that
                  # budget, so every ragged row this script sees from them is a
                  # corrected one. The 50 and 10 per cent cells of these sets
                  # are NOT all corrected and are named in the article.
                  "ruler-llama-8b-4k-qhidden-part1",
                  "ruler-llama-8b-4k-qhidden-part2",
                  "ruler-llama-8b-4k-qvisible"}


def is_ragged(r):
    """Did this row leave layers of differing length?

    Prefer the recorded span. Where it is absent, a fractional mean kept is
    proof on its own: the mean of equal integers is an integer.
    """
    lo, hi = r.get("kept_min", -1), r.get("kept_max", -1)
    if lo not in (None, -1) and hi not in (None, -1):
        return lo != hi
    # No span recorded. A fractional mean proves raggedness, because the mean of
    # equal integers is an integer. An integer proves NOTHING here: the earliest
    # sets reported kept as the longest layer's length rather than the mean over
    # layers, so a ragged cache shows up as a round number. The original kvpress
    # set reports 1423 where the same run re-accounted reports 729.62. Returning
    # False on that would quietly certify Table 20's own rows as sound.
    k = r.get("kept")
    if k is not None and float(k) != int(float(k)):
        return True
    return None


def row_status(r):
    if not str(r.get("method", "")).startswith(RAGGED_POLICIES):
        return "CLEAN"
    if r.get("_set") in CORRECTED_SETS:
        return "CLEAN"
    ragged = is_ragged(r)
    # Unknown raggedness is treated as affected. Being wrong in that direction
    # costs a row that was probably fine; the other direction costs a claim.
    if r.get("_set") in SDPA_SETS:
        return "CLEAN" if ragged is False else "BLINDED"
    return "CLEAN" if ragged is False else "EAGER_LEAK"


def refuse_unusable(stems):
    idx = json.loads(io.open(os.path.join(RESULTS, "index.json"),
                             encoding="utf-8").read())
    bad = [t for t in stems if idx.get(t, {}).get("usable") is False]
    if bad:
        raise SystemExit("refusing to report sets marked unusable in "
                         "index.json: %s" % ", ".join(bad))


def load(stems):
    rows = []
    for s in stems:
        p = os.path.join(RESULTS, s, "results.jsonl")
        if not os.path.exists(p):
            raise SystemExit("missing result set: %s" % s)
        for l in io.open(p, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            r["_set"] = s
            r["_status"] = row_status(r)
            rows.append(r)
    # A set listed later supersedes an earlier one on the same cell. This is
    # how the corrected re-runs replace the blinded rows without discarding
    # the arms they do not cover.
    best = {}
    for r in rows:
        best[(r.get("task"), r.get("trial"), r.get("condition"),
              r.get("method"), r.get("ratio"))] = r
    return list(best.values())


def main(argv):
    out = sys.stdout
    refuse_unusable(OURS + THEIRS + THEIRS_NOPOOL + THEIRS_MATCHED + CONTROL)

    ours, theirs = load(OURS), load(THEIRS)
    nopool = load(THEIRS_NOPOOL)
    matched = load(THEIRS_MATCHED)

    # Say the status of the rows before reporting a single number from them.
    # A reader who stops after the first screen should already know which rows
    # in this report are measurements and which are not.
    counts = collections.Counter(
        r["_status"] for r in ours + theirs + nopool + matched)
    out.write("ROW STATUS AFTER THE RAGGED-MASK BUG (2026-11-29)\n")
    out.write("=" * 70 + "\n")
    out.write("  BLINDED     %5d rows  sdpa + ragged cache: every narrowed "
              "layer attended\n              to nothing. NOT a measurement of "
              "the policy.\n" % counts["BLINDED"])
    out.write("  EAGER_LEAK  %5d rows  eager + ragged cache: cached positions "
              "fine, causal\n              block over the question suffix "
              "erased. Unquantified.\n" % counts["EAGER_LEAK"])
    out.write("  CLEAN       %5d rows  uniform cache, so the patch never "
              "fired.\n" % counts["CLEAN"])
    blinded_by = collections.Counter(
        (r["_set"], r["method"]) for r in ours + theirs + nopool + matched
        if r["_status"] == "BLINDED")
    for (s, m), n in sorted(blinded_by.items()):
        out.write("              blinded: %-38s %-18s %4d\n" % (s, m, n))
    out.write("\nEvery PyramidKV figure drawn from a kvpress set below is "
              "marked (blinded) and is\nexcluded from every count. It is "
              "printed so the record is complete, not because\nit measures the "
              "policy.\n\n")

    # Which (implementation, policy) cells rest on blinded rows. Counting these
    # anywhere would be counting the mask rather than the policy, so the tallies
    # below drop them and say so instead of quietly including them.
    blinded_cells, eager_cells = set(), set()
    for _impl, _rows in (("ours", ours), ("kvpress", theirs),
                         ("kvpress-k1", nopool), ("kvpress-k7", matched)):
        for _r in _rows:
            if _r["_status"] == "BLINDED":
                blinded_cells.add((_impl, _r["method"]))
            elif _r["_status"] == "EAGER_LEAK":
                eager_cells.add((_impl, _r["method"]))

    # One grid per (implementation, condition, method): tasks x trials. Built
    # over the task and trial labels the runs share, so a cell is only compared
    # where every arm ran the same document.
    tasks = sorted({r["task"] for r in ours} & {r["task"] for r in theirs}
                   & {r["task"] for r in nopool}
                   & {r["task"] for r in matched})
    trials = sorted({r["trial"] for r in ours} & {r["trial"] for r in theirs}
                    & {r["trial"] for r in nopool}
                    & {r["trial"] for r in matched})
    tix = {t: i for i, t in enumerate(tasks)}
    nix = {n: i for i, n in enumerate(trials)}
    nT, nN = len(tasks), len(trials)

    grid = collections.defaultdict(lambda: np.full((nT, nN), np.nan, np.float32))
    for impl, rows in (("ours", ours), ("kvpress", theirs),
                       ("kvpress-k1", nopool), ("kvpress-k7", matched)):
        for r in rows:
            if r["task"] not in tix or r["trial"] not in nix:
                continue
            if r["method"] != "full" and abs(r["ratio"] - RATIO) > 1e-9:
                continue
            g = grid[(impl, r["condition"], r["method"])]
            i, j = tix[r["task"]], nix[r["trial"]]
            # Each implementation here is assembled from several result sets, and
            # two of them repeat the full-cache control. A repeat is allowed and
            # agreeing is the point of it; a DISAGREEMENT would mean one grid
            # position silently took whichever set was read last, so it stops the
            # script instead.
            if not np.isnan(g[i, j]) and abs(g[i, j] - r["score"]) > 1e-9:
                raise SystemExit(
                    "two result sets disagree on %s/%s/%s task=%s trial=%d: "
                    "%.6f against %.6f" % (impl, r["condition"], r["method"],
                                           r["task"], r["trial"],
                                           g[i, j], r["score"]))
            g[i, j] = r["score"]

    cells = [c for c, a in sorted(grid.items()) if not np.isnan(a).any()]
    dropped = [c for c, a in sorted(grid.items()) if np.isnan(a).any()]
    arr = np.asarray([grid[c] for c in cells], dtype=np.float32)
    cidx = {c: i for i, c in enumerate(cells)}

    # Same bootstrap as every other interval in the article: the task is the
    # cluster, the trial is the unit, and one draw of trial indices is shared by
    # every cell in a replicate. Sharing it is what makes a difference between
    # two implementations a paired difference on the same documents.
    rng = np.random.default_rng(SEED)
    point = 100.0 * arr.mean(axis=2).mean(axis=1)
    boot = np.empty((B, len(cells)), dtype=np.float32)
    for s in range(0, B, 200):
        k = min(200, B - s)
        draws = rng.integers(0, nN, size=(k, nT, nN))
        g = np.take_along_axis(arr[None, :, :, :], draws[:, None, :, :], axis=3)
        boot[s:s + k] = 100.0 * g.mean(axis=3).mean(axis=2)

    def val(impl, cond, m):
        c = (impl, cond, m)
        return point[cidx[c]] if c in cidx else None

    def diff(a, b):
        """Paired difference a - b with its interval and two-sided p."""
        if a not in cidx or b not in cidx:
            return None
        d = boot[:, cidx[a]] - boot[:, cidx[b]]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean()))
        return (point[cidx[a]] - point[cidx[b]], float(lo), float(hi),
                max(p, 1.0 / B))

    out.write("# Our selection against NVIDIA's kvpress, same prompts and "
              "same scorer\n")
    out.write("# Llama-3.1-8B, 4,096 tokens, %d RULER tasks, %d trials, a "
              "fifth of the cache kept\n" % (nT, nN))
    out.write("# %d replicates, seed %d, cluster = task, unit = trial, one "
              "draw shared by every cell\n" % (B, SEED))
    if dropped:
        out.write("# incomplete cells excluded: %s\n"
                  % ", ".join("/".join(c) for c in dropped))
    out.write("\n")

    # 1. reproduction
    out.write("=" * 78 + "\n")
    out.write("1. DOES THE REFERENCE IMPLEMENTATION GIVE THE SAME SCORE?\n")
    out.write("=" * 78 + "\n")
    out.write("# kvpress minus ours, per condition. The full-cache row is the "
              "control: neither\n# implementation evicts, so a difference "
              "there would be a difference in scaffolding\n# and would "
              "invalidate every row under it.\n\n")
    out.write("%-18s %22s %22s\n" % ("", "question hidden", "question visible"))
    out.write("%-18s %7s %7s %7s %7s %7s %7s\n"
              % ("policy", "ours", "theirs", "diff", "ours", "theirs", "diff"))
    for m in SHARED:
        out.write("%-18s" % (NICE[m] + (" (blinded)"
                                        if ("kvpress", m) in blinded_cells
                                        else "")))
        for cond in ("qhidden", "qvisible"):
            o, t = val("ours", cond, m), val("kvpress", cond, m)
            d = diff(("kvpress", cond, m), ("ours", cond, m))
            out.write(" %7s %7s %7s"
                      % ("%.1f" % o if o is not None else "--",
                         "%.1f" % t if t is not None else "--",
                         "%+.1f" % d[0] if d else "--"))
        out.write("\n")

    out.write("\n# The same differences with intervals, in BOTH conditions: a "
              "policy can agree\n# where the question is visible and disagree "
              "where it is hidden, and that pattern\n# is itself evidence about "
              "where the two implementations part company.\n")
    agree = collections.defaultdict(list)
    for cond in ("qhidden", "qvisible"):
        out.write("\n  question %s\n" % ("hidden" if cond == "qhidden"
                                         else "visible"))
        for m in SHARED:
            d = diff(("kvpress", cond, m), ("ours", cond, m))
            if not d:
                continue
            sep = (d[1] > 0 or d[2] < 0)
            blind = ("kvpress", m) in blinded_cells
            if not blind:
                agree[m].append(not sep)
            out.write("  %-18s %+6.1f [%+6.1f, %+6.1f]  p=%.4f  %s\n"
                      % (NICE[m], d[0], d[1], d[2], d[3],
                         "BLINDED, not classified" if blind
                         else "differs" if sep else "agrees"))

    # A policy whose kvpress rows are blinded is neither reproduced nor
    # diverging: nothing about the policy was measured, so it is named apart
    # rather than counted on either side.
    classifiable = [m for m in SHARED if m != "full" and agree[m]]
    unmeasured = [m for m in SHARED if m != "full" and not agree[m]]
    both = [m for m in classifiable if all(agree[m])]
    neither = [m for m in classifiable if not any(agree[m])]
    mixed = [m for m in classifiable
             if m not in both and m not in neither]
    out.write("\nreproduced in both conditions: %s\n"
              % (", ".join(NICE[m] for m in both) or "none"))
    out.write("diverges in both conditions:   %s\n"
              % (", ".join(NICE[m] for m in neither) or "none"))
    out.write("diverges in one only:          %s\n"
              % (", ".join(NICE[m] for m in mixed) or "none"))
    out.write("NOT MEASURED (blinded rows):   %s\n"
              % (", ".join(NICE[m] for m in unmeasured) or "none"))

    # 1b. the pooling test
    out.write("\n" + "=" * 78 + "\n")
    out.write("1b. IS THE POOLING STEP WHAT THE TWO DISAGREE ABOUT?\n")
    out.write("=" * 78 + "\n")
    out.write("# Both implementations smooth attention scores before ranking "
              "them, and both do it\n# the same way: F.avg_pool1d over a "
              "sliding kernel. They differ in ONE number --\n# kvpress uses a "
              "width of 5, this harness 7, which the article's "
              "policy-parameter\n# table records, and 5 is also the default in "
              "the authors' own code, so 7 is a\n# departure rather than a "
              "convention kvpress happens not to share. The run below\n# sets "
              "kvpress's kernel to ONE, removing its smoothing altogether, "
              "which makes it\n# NARROWER than this harness rather than equal "
              "to it. It is a third point on the\n# width axis and not the "
              "matched comparison; the matched one is kernel_size=7,\n# which "
              "section 1d reports.\n\n")
    out.write("%-12s %-10s %8s %8s %8s %10s %10s\n"
              % ("policy", "condition", "ours", "kvpress", "k=1",
                 "pooled gap", "k=1 gap"))
    verdict = []
    for m in ("snapkv", "pyramidkv"):
        for cond in ("qhidden", "qvisible"):
            o = val("ours", cond, m)
            t = val("kvpress", cond, m)
            k = val("kvpress-k1", cond, m)
            if None in (o, t, k):
                continue
            # Distance from this harness, pooled and unpooled. Closing means the
            # unpooled run sits nearer to ours than the pooled one did.
            d_pool, d_k1 = abs(t - o), abs(k - o)
            # A blinded cell cannot move closer or further in any meaningful
            # sense: neither of its two distances is a measurement. Counting it
            # here made the tally read "0 of 4" when only 2 cells were real.
            if ("kvpress", m) in blinded_cells:
                out.write("%-12s %-10s %8.1f %8s %8s %10s %10s\n"
                          % (NICE[m], cond[1:], o, "BLINDED", "BLINDED",
                             "--", "--"))
                continue
            verdict.append((m, cond, d_pool, d_k1))
            out.write("%-12s %-10s %8.1f %8.1f %8.1f %10.1f %10.1f\n"
                      % (NICE[m], cond[1:], o, t, k, t - o, k - o))
    out.write("\n# Distance from this harness, pooled against unpooled:\n")
    for m, cond, d_pool, d_k1 in verdict:
        out.write("%-12s %-9s %5.1f pooled -> %5.1f unpooled   %s\n"
                  % (NICE[m], cond[1:], d_pool, d_k1,
                     "CLOSER" if d_k1 < d_pool - 0.5 else
                     "FURTHER" if d_k1 > d_pool + 0.5 else "unchanged"))
    closer = sum(1 for _m, _c, a, b in verdict if b < a - 0.5)
    out.write("\n%d of %d cells move closer when kvpress's pooling is removed "
              "altogether.\n" % (closer, len(verdict)))
    out.write("Removing it takes kvpress's kernel from 5 to 1, which is "
              "FURTHER from this harness's\n7, and SnapKV moves further from "
              "this harness in step. That is what a monotone\neffect of kernel "
              "width would look like, so this run does not rule the smoothing "
              "out\nand is if anything weak evidence for it. The run that "
              "settles it is kvpress at\nkernel_size=7, where the smoothing "
              "becomes identical rather than merely closer,\nand section 1d "
              "reports it alongside the other two differences.\n")

    # 1c. the layer ramp, and the budget kvpress's PyramidKV actually ran at
    #
    # This section needs no new run. Every row already records the shortest and
    # the longest layer of the cache it was scored on, and for PyramidKV those
    # two numbers say which branch of kvpress's budget rule fired.
    out.write("\n" + "=" * 78 + "\n")
    out.write("1c. WHAT BUDGET DID kvpress's PyramidKV ACTUALLY RUN AT?\n")
    out.write("=" * 78 + "\n")
    out.write(
        "# PyramidKV is a family of ramps parameterised by one number. The\n"
        "# authors' code (Zefan-Cai/KVCache-Factory, pyramidkv_utils.py) sets\n"
        "# beta = 20, which gives the last layer B/beta entries and the first\n"
        "# 2B - B/beta, where B is the uniform budget. This harness ramps from\n"
        "# 1.7B down to 0.3B, which is the same family at beta = 1/0.3 = 10/3.\n"
        "# The two agree layer for layer, so the departure is one number.\n"
        "#\n"
        "# The rule also has a floor: it needs B/beta >= the observation window\n"
        "# or it abandons the pyramid and keeps a uniform SnapKV budget. At\n"
        "# beta = 20 and a window of 32 that floor is a prompt of about 3,200\n"
        "# tokens, which some RULER tasks are shorter than. Where the shortest\n"
        "# and longest layer are equal, the pyramid did not run at all.\n\n")
    # Only the sets that record the shortest and longest layer can answer this.
    # The first kvpress pass predates that field; its PyramidKV rows are the
    # ones the recheck set reproduces exactly, so nothing is lost by reading the
    # recheck instead, and the count of skipped rows is printed rather than
    # assumed.
    ramp = collections.defaultdict(list)
    skipped = 0
    for r in theirs:
        if not r["method"].startswith("pyramidkv"):
            continue
        if abs(r["ratio"] - RATIO) > 1e-9:
            continue
        if "kept_min" not in r:
            skipped += 1
            continue
        ramp[(r["method"], r["condition"])].append(r)
    if skipped:
        out.write("# %d PyramidKV rows predate the per-layer length field and "
                  "are read from the\n# recheck set instead, which reproduces "
                  "them score for score.\n\n" % skipped)
    out.write("%-16s %-10s %6s %7s %9s %9s %8s\n"
              % ("arm", "condition", "rows", "uniform", "seq_len<", "seq_len>=",
                 "score"))
    for key in sorted(ramp):
        v = ramp[key]
        flat = [x for x in v if x["kept_min"] == x["kept_max"]]
        ramped = [x for x in v if x["kept_min"] != x["kept_max"]]
        out.write("%-16s %-10s %6d %7d %9s %9s %8.1f\n"
                  % (key[0], key[1][1:], len(v), len(flat),
                     max((x["seq_len"] for x in flat), default="--"),
                     min((x["seq_len"] for x in ramped), default="--"),
                     100.0 * sum(x["score"] for x in v) / len(v)))
    out.write("\n# The reported figure is therefore a blend of two budgets. "
              "Split by which one\n# ran:\n")
    for key in sorted(ramp):
        v = ramp[key]
        for label, sub in (("uniform (floor hit)",
                            [x for x in v if x["kept_min"] == x["kept_max"]]),
                           ("pyramid at beta=20",
                            [x for x in v if x["kept_min"] != x["kept_max"]])):
            if not sub:
                continue
            out.write("  %-16s %-10s %-20s n=%3d  score %5.1f\n"
                      % (key[0], key[1][1:], label, len(sub),
                         100.0 * sum(x["score"] for x in sub) / len(sub)))
    out.write("\n# The split itself is sound and the reading of it has changed. "
              "The rows where\n# the published ramp really ran are the ones that "
              "collapse, and the ones where\n# it did not run are the ones that "
              "behave. What the split tracks is not how\n# steep the ramp is but "
              "whether there is a ramp at all -- and the reason is\n# now known. "
              "A ramp means a cache of differing length per layer, a uniform\n"
              "# budget means a cache of one length, and only the first reaches "
              "the mask this\n# harness substituted for a ragged cache. Under "
              "sdpa that mask meant\n# attend-nowhere. So the dividing line is "
              "this harness's mask and not kvpress's\n# ramp, and the 24 uniform "
              "documents behave because they never reached it.\n")

    # 1d. the attribution ladder
    out.write("\n" + "=" * 78 + "\n")
    out.write("1d. WHAT IS EACH DIFFERENCE WORTH?\n")
    out.write("=" * 78 + "\n")
    out.write(
        "# Three things separate kvpress's selection from select_indices(), "
        "and all three\n# are parameters rather than disagreements about the "
        "method: the pooling width\n# (5 against 7), PyramidKV's layer ramp "
        "(beta 20 against 10/3), and the ranking\n# granularity (per "
        "key-value head against one ranking per layer over scores\n# averaged "
        "across heads, plus four protected sinks). Each rung below removes "
        "one\n# more of them. The last rung leaves the policy's own score as "
        "the only thing\n# that differs, so a disagreement surviving it is a "
        "disagreement about the score.\n#\n"
        "# 'agrees' means the paired interval on the difference from this "
        "harness contains\n# zero. reports/kvpress_fixC_predictions.txt fixed "
        "that reading before the rows\n# existed.\n")
    for m in ("snapkv", "pyramidkv"):
        for cond in ("qhidden", "qvisible"):
            o = val("ours", cond, m)
            if o is None:
                continue
            out.write("\n  %s, question %s -- this harness scores %.1f\n"
                      % (NICE[m], cond[1:], o))
            out.write("  %-58s %7s %9s %21s %s\n"
                      % ("configuration", "score", "vs ours", "95% interval",
                         ""))
            for impl, arm, label in LADDER[m]:
                v = val(impl, cond, arm)
                d = diff((impl, cond, arm), ("ours", cond, m))
                if v is None or d is None:
                    out.write("  %-58s %7s\n" % (label, "--"))
                    continue
                sep = (d[1] > 0 or d[2] < 0)
                out.write("  %-58s %7.1f %9.1f   [%+6.1f, %+6.1f]  %s\n"
                          % (label, v, d[0], d[1], d[2],
                             "differs" if sep else "AGREES"))

    # Agreement on the macro score is necessary and not sufficient: two
    # implementations can average alike over 13 tasks and 10 trials and agree
    # on no single document. The fully matched arm is therefore also compared
    # document by document.
    out.write("\n# Agreement document by document, not only on the average. "
              "Each cell is one\n# task and one trial, scored 0 or 1 on the "
              "needle tasks and a partial score on\n# the rest, so 'same' "
              "means the two implementations scored that document alike.\n")
    for m, arm in (("snapkv", "snapkvmatched"),
                   ("pyramidkv", "pyramidkvmatched")):
        for cond in ("qhidden", "qvisible"):
            a, b = ("ours", cond, m), ("kvpress-k7", cond, arm)
            if a not in cidx or b not in cidx:
                continue
            x, y = arr[cidx[a]], arr[cidx[b]]
            same = int((np.abs(x - y) < 1e-9).sum())
            out.write("  %-22s %-8s %3d of %3d cells identical (%.0f%%), "
                      "mean |difference| %.3f\n"
                      % (NICE[m] + " matched", cond[1:], same, x.size,
                         100.0 * same / x.size, float(np.abs(x - y).mean())))
    out.write("# Byte-identical generation is not expected even where the "
              "selection matches:\n# kvpress recomputes the window attention "
              "from pre-RoPE query states, and a tie\n# in bfloat16 can fall "
              "either way.\n")

    # 1e. the control that separates the policy from the implementation
    out.write("\n" + "=" * 78 + "\n")
    out.write("1e. IS THE PYRAMIDKV DISAGREEMENT ABOUT THE POLICY OR ABOUT "
              "THE CACHE?\n")
    out.write("=" * 78 + "\n")
    out.write(
        "# READ THIS SECTION AS A RECORD OF HOW THE CAUSE WAS FOUND, NOT AS A\n"
        "# CONTROL. It was built to test a hypothesis that turned out to be\n"
        "# wrong: that kvpress's pinned transformers 5.2.0 explained PyramidKV's\n"
        "# collapse, a ragged cache being what PyramidKV alone was then thought\n"
        "# to produce. The reasoning was sound and the conclusion was not, and\n"
        "# the flaw is instructive. This control was built WITHOUT setting\n"
        "# ATTN_IMPL, so it ran under eager while every kvpress arm ran under\n"
        "# sdpa, and the attention implementation was the one variable that\n"
        "# mattered. It therefore shows that the LIBRARY is not the cause, which\n"
        "# is true and useful, and it cannot show that the policy is, which is\n"
        "# what it was read as saying. Its own PyramidKV rows carry the eager\n"
        "# form of the same mask fault. The reproduction below is a statement\n"
        "# about determinism across hardware and libraries and not about\n"
        "# correctness.\n")
    ctrl = load(CONTROL)

    def ckey(r):
        # The ratio belongs in the key. OURS spans the whole budget sweep, so
        # without it a 0.1 row silently overwrites the 0.2 row being compared
        # and the reproduction reads as 65 per cent when it is total.
        return (r["condition"], r["method"], round(r["ratio"], 4),
                r["task"], r["trial"])

    pub = {ckey(r): r for r in ours
           if r["method"] in ("full", "snapkv", "pyramidkv")}
    agg = collections.defaultdict(lambda: [0, 0, 0])
    for r in ctrl:
        k = ckey(r)
        if k not in pub:
            continue
        g = agg[(r["method"], r["condition"])]
        g[0] += 1
        g[1] += abs(pub[k]["score"] - r["score"]) < 1e-9
        g[2] += pub[k].get("output") == r.get("output")
    out.write("\n# Does it reproduce the rows this article already reports?\n")
    out.write("  %-11s %-9s %5s %15s %15s\n"
              % ("method", "condition", "rows", "same score", "same text"))
    for k in sorted(agg):
        n, s, t = agg[k]
        out.write("  %-11s %-9s %5d %9d (%3.0f%%) %9d (%3.0f%%)\n"
                  % (NICE.get(k[0], k[0]), k[1][1:], n, s, 100.0 * s / n,
                     t, 100.0 * t / n))
    out.write("# Same text, not merely the same score, and on different "
              "hardware. The library\n# is not what separates the two "
              "implementations.\n")

    out.write("\n# Is this harness's own PyramidKV cache ragged? Until this run "
              "its per-layer\n# lengths were never recorded, so its raggedness "
              "was read off the budget line\n# rather than observed.\n")
    spans = collections.defaultdict(list)
    for r in ctrl:
        if r.get("kept_min", -1) > 0:
            spans[r["method"]].append((r["kept_min"], r["kept_max"]))
    for m in ("snapkv", "pyramidkv"):
        v = spans.get(m)
        if not v:
            continue
        rag = sum(1 for a, b in v if a != b)
        out.write("  %-11s %3d rows, %3d ragged, shortest layer %d-%d, "
                  "longest %d-%d\n"
                  % (NICE.get(m, m), len(v), rag, min(a for a, _ in v),
                     max(a for a, _ in v), min(b for _, b in v),
                     max(b for _, b in v)))
    tv = [(r["kept_min"], r["kept_max"]) for r in matched
          if r["method"] == "pyramidkvbeta" and r.get("kept_min", -1) > 0]
    if tv:
        out.write("  %-11s %3d rows, %3d ragged, shortest layer %d-%d, "
                  "longest %d-%d\n"
                  % ("kvpress b10/3", len(tv),
                     sum(1 for a, b in tv if a != b), min(a for a, _ in tv),
                     max(a for a, _ in tv), min(b for _, b in tv),
                     max(b for _, b in tv)))
    out.write("# The two ragged caches are the same cache, to within the "
              "rounding of one entry.\n")

    out.write(
        "\n# The ladder above was built to find which POLICY parameter explained\n"
        "# the disagreement, and the answer is that none of them does, because\n"
        "# the disagreement was not about the policy. Every rung of it ran under\n"
        "# sdpa on a ragged cache, so every RAGGED rung is blinded; the 24\n"
        "# documents per condition where beta = 20 abandons the pyramid keep a\n"
        "# uniform budget and are sound, and they are what keeps these rungs\n"
        "# above zero rather than at it. The rungs are kept as the record of a\n"
        "# diagnostic built on a wrong premise. The pooling width, the ramp and\n"
        "# the ranking were each matched in turn and the aggregate stayed in the\n"
        "# 2 to 8 band hidden and 12 to 21 visible throughout, which is what a\n"
        "# blinded mask diluted by 24 clean documents predicts and no policy\n"
        "# parameter does. Its one real finding is\n"
        "# the SnapKV ladder, which is uniform at every rung and therefore sound:\n"
        "# width 5 to 7 is worth 3.2 points and the head-averaged ranking with\n"
        "# pinned sinks is worth the remaining 11.8. raggedfix2 rebuilds the\n"
        "# PyramidKV rungs on a corrected mask; it is queued, not yet run.\n")

    # 2. the gap
    out.write("\n" + "=" * 78 + "\n")
    out.write("2. DOES THE QUERY-VISIBILITY GAP SURVIVE THE CHANGE OF "
              "IMPLEMENTATION?\n")
    out.write("=" * 78 + "\n")
    out.write("# visible minus hidden, within each implementation. The claim "
              "under test is the\n# sign and the ordering, not the size: two "
              "implementations of one policy may\n# disagree on a score and "
              "still agree on what visibility does to it.\n\n")
    out.write("%-18s %-17s %24s %24s %24s\n"
              % ("policy", "taxonomy level", "gap, ours", "gap, kvpress",
                 "gap, kvpress k=1"))
    for m in SHARED + OURS_ONLY + THEIRS_ONLY:
        if m == "full":
            continue
        row = "%-18s %-17s" % (NICE[m], LEVEL_NAME[LEVEL[m]])
        for impl in ("ours", "kvpress", "kvpress-k1"):
            d = diff((impl, "qvisible", m), (impl, "qhidden", m))
            if d and (impl, m) in blinded_cells:
                row += "  %24s" % "BLINDED"
            elif d:
                row += "  %+6.1f [%+6.1f, %+6.1f]" % (d[0], d[1], d[2])
            else:
                row += "  %24s" % "not implemented"
        out.write(row + "\n")
    d = diff(("kvpress", "qvisible", "full"), ("kvpress", "qhidden", "full"))
    out.write("%-18s %-17s  %+6.1f [%+6.1f, %+6.1f]   (control: reordering "
              "only)\n" % (NICE["full"], "none", d[0], d[1], d[2]))

    out.write("\n# Sign agreement across implementations, for the policies "
              "both have:\n")
    flips = compared = 0
    for m in SHARED:
        if m == "full":
            continue
        a = diff(("ours", "qvisible", m), ("ours", "qhidden", m))
        b = diff(("kvpress", "qvisible", m), ("kvpress", "qhidden", m))
        if not (a and b):
            continue
        if ("kvpress", m) in blinded_cells:
            out.write("%-18s ours %+6.1f, kvpress BLINDED  not compared\n"
                      % (NICE[m], a[0]))
            continue
        same = (a[0] >= 0) == (b[0] >= 0)
        flips += not same
        compared += 1
        out.write("%-18s ours %+6.1f, kvpress %+6.1f  %s\n"
                  % (NICE[m], a[0], b[0], "same sign" if same else "SIGN FLIP"))
    out.write("sign flips: %d of %d compared\n" % (flips, compared))

    # 3. extension
    out.write("\n" + "=" * 78 + "\n")
    out.write("3. THREE POLICIES ONLY kvpress HAS\n")
    out.write("=" * 78 + "\n")
    out.write("# Not a validation of anything: this harness has no counterpart "
              "to compare against.\n# They are three more policies on the same "
              "documents, and what they are for is the\n# taxonomy: a "
              "query-agnostic rule should not care whether the question is "
              "visible,\n# and a query-influenced one should.\n\n")
    out.write("%-18s %-17s %8s %8s %24s\n"
              % ("policy", "taxonomy level", "hidden", "visible", "gap"))
    for m in THEIRS_ONLY:
        o = val("kvpress", "qhidden", m)
        v = val("kvpress", "qvisible", m)
        d = diff(("kvpress", "qvisible", m), ("kvpress", "qhidden", m))
        out.write("%-18s %-17s %8.1f %8.1f   %+6.1f [%+6.1f, %+6.1f] p=%.4f\n"
                  % (NICE[m], LEVEL_NAME[LEVEL[m]], o, v, d[0], d[1], d[2],
                     d[3]))

    out.write("\n# Every measured gap here, sorted, with its taxonomy level "
              "beside it. Every level\n# except the two marked + is the one "
              "Table 6 of the article already published,\n# so it cannot have "
              "been chosen to fit the number beside it. The two marked + were\n"
              "# assigned after these runs, from the rule each applies and not "
              "from its result.\n")
    sortable, withdrawn = [], []
    for m in SHARED + OURS_ONLY + THEIRS_ONLY:
        if m == "full":
            continue
        # The unpooled arm is deliberately absent. It is the same two policies
        # in a second configuration, run to diagnose a disagreement, and
        # counting it here would add two non-independent measurements to the
        # query-influenced side of a tally whose whole point is the comparison
        # between the two sides.
        for impl in ("ours", "kvpress"):
            d = diff((impl, "qvisible", m), (impl, "qhidden", m))
            if not d:
                continue
            if (impl, m) in blinded_cells:
                withdrawn.append((d[0], m, impl, d))
                continue
            sortable.append((d[0], m, impl, d))
    for g, m, impl, d in sorted(withdrawn):
        out.write("  WITHDRAWN %+6.1f [%+6.1f, %+6.1f]  %-18s %-10s "
                  "(blinded: not a measurement, excluded from every count "
                  "below)\n" % (d[0], d[1], d[2], NICE[m], impl))
    for g, m, impl, d in sorted(sortable):
        star = "*" if (d[1] > 0 or d[2] < 0) else " "
        out.write("%s %+6.1f [%+6.1f, %+6.1f]  %-18s %-10s level %d%s (%s)%s\n"
                  % (star, d[0], d[1], d[2], NICE[m], impl, LEVEL[m],
                     "+" if m in AFTER_THE_FACT else " ",
                     LEVEL_NAME[LEVEL[m]],
                     "  UNQUANTIFIED (eager leak)"
                     if (impl, m) in eager_cells else ""))
    out.write("# * marks an interval that excludes zero. + marks a level "
              "assigned after the runs.\n"
              "# A cell marked UNQUANTIFIED is a ragged policy under eager: the\n"
              "# cached positions were attendable but the causal block over the\n"
              "# question was lost, so the figure is provisional. It is counted\n"
              "# below, because it is the article's own measurement and is not\n"
              "# withdrawn, but the counts that depend on it are flagged.\n")

    lv = {k: [g for g, m, _i, _d in sortable if LEVEL[m] == k] for k in (0, 1, 2)}
    out.write("\n")
    for k in (0, 1, 2):
        if lv[k]:
            out.write("level %d (%-20s) %2d measurements, gap %+.1f to %+.1f\n"
                      % (k, LEVEL_NAME[k], len(lv[k]), min(lv[k]), max(lv[k])))

    # The claim the levels support is one-sided, and saying so is the point.
    # Being query-agnostic bounds the gap; being query-influenced does not
    # produce one. Reporting the two ranges as separated would be false here,
    # and the exceptions are named rather than counted.
    top1 = max(lv[1])
    inside = [(g, m, i) for g, m, i, _d in sortable
              if LEVEL[m] == 2 and g <= top1]
    above = [(g, m, i) for g, m, i, _d in sortable
             if LEVEL[m] == 2 and g > top1]
    out.write("\n# KIVI is held out of what follows: it evicts nothing, so it "
              "has no rule to class.\n")
    out.write("no query-agnostic policy exceeds %+.1f points.\n" % top1)
    out.write("%d of %d query-influenced measurements exceed that, %d of them "
              "by more than 12 points.\n"
              % (len(above), len(lv[2]), sum(1 for g, _m, _i in above if g > 12)))
    out.write("the %d that do not: %s\n"
              % (len(inside), ", ".join("%s (%s, %+.1f)" % (NICE[m], i, g)
                                        for g, m, i in inside)))
    pub_above = [x for x in above if x[1] not in AFTER_THE_FACT]
    out.write("dropping the %d levels assigned after the runs leaves %d of %d "
              "above the bound, so the\nstatement does not rest on a "
              "classification made with the answer in view.\n"
              % (len(AFTER_THE_FACT), len(pub_above),
                 len([g for g, m, _i, _d in sortable
                      if LEVEL[m] == 2 and m not in AFTER_THE_FACT])))
    out.write("so the level bounds the gap from above when it is 1, and does "
              "not predict it when it is 2:\nreading attention a query produced "
              "is necessary for a large gap here and not sufficient.\n")
    unq = [(g, m, i) for g, m, i, _d in sortable if (i, m) in eager_cells]
    if unq:
        out.write("\n# Of the measurements counted above, %d are unquantified "
                  "(ragged policy, eager leak):\n#   %s\n# The bound itself is "
                  "set by a policy with no such caveat, so it does not move with "
                  "them.\n"
                  % (len(unq), ", ".join("%s (%s, %+.1f)" % (NICE[m], i, g)
                                         for g, m, i in unq)))

    # 4. what cannot be closed
    out.write("\n" + "=" * 78 + "\n")
    out.write("4. WHAT THIS CANNOT CLOSE\n")
    out.write("=" * 78 + "\n")
    import kv_bench as kb
    out.write("# Presses that exist in kvpress but cannot be measured through "
              "this harness. The\n# reasons are read from KVPRESS_CANNOT in "
              "kv_bench.py, not restated here.\n")
    for name, why in sorted(getattr(kb, "KVPRESS_CANNOT", {}).items()):
        out.write("  %-14s %s\n" % (name, why))
    out.write("\n# Policies with no press in kvpress. An earlier version of "
              "this script said no\n# reference implementation of them existed "
              "anywhere. That was wrong for two of the\n# three and is "
              "corrected here: absence from kvpress is not absence from the "
              "world,\n# and the three cases are not alike.\n")
    out.write("  %-14s has a press (ObservedAttentionPress); simply not run "
              "here\n" % NICE["h2o"])
    out.write("  %-14s the authors release an implementation "
              "(github.com/jy-yuan/KIVI), of the\n                 grouped "
              "form; the ungrouped variant measured here is this review's "
              "own\n                 simplification, so a like-for-like check "
              "means running their code on\n                 the grouped "
              "setting, which the harness also has rows for\n" % NICE["kivi"])
    out.write("  %-14s the authors release an implementation "
              "(github.com/danielfang001/buzz-llm);\n                 not run "
              "here, and outside kvpress so not reachable by this script\n"
              % NICE["buzz"])
    out.write("  %-14s no released implementation found\n" % NICE["valueaware"])
    # Deliberately three counts and not one. "Validated" is a word a referee will
    # read against the 45-point PyramidKV row, so comparing, reproducing and
    # diverging are reported as the different outcomes they are.
    n_cmp = len(SHARED) - 1
    out.write("\n%d of 9 policies could be compared against a reference "
              "implementation at all.\n" % n_cmp)
    out.write("  %d reproduce within the interval, in both conditions: %s\n"
              % (len(both), ", ".join(NICE[m] for m in both) or "none"))
    out.write("  %d diverge, with the cause attributed: %s\n"
              % (len(neither) + len(mixed),
                 ", ".join(NICE[m] for m in neither + mixed) or "none"))
    out.write("  %d could not be measured at all, its kvpress rows being "
              "blinded: %s\n"
              % (len(unmeasured), ", ".join(NICE[m] for m in unmeasured)
                 or "none"))
    out.write("  1 more is reachable inside kvpress: H2O against "
              "ObservedAttentionPress.\n")
    out.write("  2 more are reachable outside it: KIVI and BUZZ both have "
              "author-released code,\n    which would have to be run on its own "
              "terms rather than through a press.\n")
    out.write("  1 has no implementation we could find: the value-aware "
              "criterion.\n")
    out.write("A divergence is a finding and not a failure, but it is not a "
              "reproduction, and\nnothing here should be written up as one "
              "until it is explained.\n")

    # 5. the block check_intervals.py reads
    #
    # Everything above is laid out for a person. This block is laid out for
    # check_intervals.py, which pairs each row of the article's table against a
    # row here and compares the numbers one at a time. It is written from the
    # same arrays the sections above print, so a table cell that drifts from the
    # data cannot pass by agreeing with prose that drifted with it. Signs are
    # omitted on purpose: the checker's number pattern does not accept a leading
    # plus, and a column it silently skipped would be a column nothing checks.
    out.write("\n" + "=" * 78 + "\n")
    out.write("5. MACHINE-CHECKED BLOCK FOR tab:kvpress\n")
    out.write("=" * 78 + "\n")
    out.write("# policy, then: hidden ours, hidden kvpress, visible ours, "
              "visible kvpress,\n# gap ours, gap kvpress. A policy only one "
              "side implements gives three numbers,\n# its two scores and its "
              "gap, matching the dashes in the article's row.\n")
    for m in ["full"] + [x for x in SHARED if x != "full"] + THEIRS_ONLY:
        cells = []
        for cond in ("qhidden", "qvisible"):
            for impl in ("ours", "kvpress"):
                v = val(impl, cond, m)
                if v is not None:
                    cells.append(v)
        for impl in ("ours", "kvpress"):
            d = diff((impl, "qvisible", m), (impl, "qhidden", m))
            if d:
                cells.append(d[0])
        out.write("%-14s %s\n" % (m, " ".join("%.1f" % c for c in cells)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
