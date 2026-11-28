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
Value-aware, BUZZ and KIVI have no reference implementation in kvpress or
anywhere else we could find, so for those three the harness is the only
implementation that exists and no amount of running closes the question. Three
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
          "ruler-llama-8b-4k-kvpress-recheck"]

# The same presses with kvpress's score pooling switched off. This is a THIRD
# implementation and not a correction to the second: kernel_size=1 changes which
# entries are selected, so folding it into THEIRS would overwrite the pooled
# SnapKV and PyramidKV cells with a different configuration's and quietly
# replace the measurement being validated.
THEIRS_NOPOOL = ["ruler-llama-8b-4k-kvpress-nopool"]

NICE = {"full": "Full cache", "streamingllm": "StreamingLLM", "h2o": "H2O",
        "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "tova": "TOVA",
        "keydiff": "KeyDiff", "valueaware": "Value-aware", "buzz": "BUZZ",
        "kivi": "KIVI (ungrouped)", "chunkkv": "ChunkKV", "knorm": "Knorm",
        "expected": "ExpectedAttention"}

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
#   PyramidKV is not in that table, but Section 7.4 states in print that SnapKV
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
        rows += [json.loads(l) for l in io.open(p, encoding="utf-8")
                 if l.strip()]
    return rows


def main(argv):
    out = sys.stdout
    refuse_unusable(OURS + THEIRS)

    ours, theirs = load(OURS), load(THEIRS)
    nopool = load(THEIRS_NOPOOL)

    # One grid per (implementation, condition, method): tasks x trials. Built
    # over the task and trial labels the two runs share, so a cell is only
    # compared where both ran the same document.
    tasks = sorted({r["task"] for r in ours} & {r["task"] for r in theirs}
                   & {r["task"] for r in nopool})
    trials = sorted({r["trial"] for r in ours} & {r["trial"] for r in theirs}
                    & {r["trial"] for r in nopool})
    tix = {t: i for i, t in enumerate(tasks)}
    nix = {n: i for i, n in enumerate(trials)}
    nT, nN = len(tasks), len(trials)

    grid = collections.defaultdict(lambda: np.full((nT, nN), np.nan, np.float32))
    for impl, rows in (("ours", ours), ("kvpress", theirs),
                       ("kvpress-k1", nopool)):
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
        out.write("%-18s" % NICE[m])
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
            agree[m].append(not sep)
            out.write("  %-18s %+6.1f [%+6.1f, %+6.1f]  p=%.4f  %s\n"
                      % (NICE[m], d[0], d[1], d[2], d[3],
                         "differs" if sep else "agrees"))

    both = [m for m in SHARED if m != "full" and all(agree[m])]
    neither = [m for m in SHARED if m != "full" and not any(agree[m])]
    mixed = [m for m in SHARED if m != "full"
             and m not in both and m not in neither]
    out.write("\nreproduced in both conditions: %s\n"
              % (", ".join(NICE[m] for m in both) or "none"))
    out.write("diverges in both conditions:   %s\n"
              % (", ".join(NICE[m] for m in neither) or "none"))
    out.write("diverges in one only:          %s\n"
              % (", ".join(NICE[m] for m in mixed) or "none"))

    # 1b. the pooling test
    out.write("\n" + "=" * 78 + "\n")
    out.write("1b. IS THE POOLING STEP WHAT THE TWO DISAGREE ABOUT?\n")
    out.write("=" * 78 + "\n")
    out.write("# Both implementations smooth attention scores before ranking "
              "them, and both do it\n# the same way: F.avg_pool1d over a "
              "sliding kernel. They differ in ONE number --\n# kvpress uses a "
              "width of 5, this harness 7, which the article's "
              "policy-parameter\n# table records. The run below sets kvpress's "
              "kernel to ONE, removing its smoothing\n# altogether, which makes "
              "it NARROWER than this harness rather than equal to it.\n# It is "
              "a third point on the width axis and not the matched comparison; "
              "the matched\n# one is kernel_size=7, which makes the smoothing "
              "identical and has not been run.\n\n")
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
              "out\nand is if anything weak evidence for it. The run that would "
              "settle it is kvpress at\nkernel_size=7: since both sides already "
              "average, matching the width makes the\nsmoothing identical "
              "rather than merely closer. It has not been run.\n")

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
            row += ("  %+6.1f [%+6.1f, %+6.1f]" % (d[0], d[1], d[2])) if d \
                else "  %24s" % "not implemented"
        out.write(row + "\n")
    d = diff(("kvpress", "qvisible", "full"), ("kvpress", "qhidden", "full"))
    out.write("%-18s %-17s  %+6.1f [%+6.1f, %+6.1f]   (control: reordering "
              "only)\n" % (NICE["full"], "none", d[0], d[1], d[2]))

    out.write("\n# Sign agreement across implementations, for the policies "
              "both have:\n")
    flips = 0
    for m in SHARED:
        if m == "full":
            continue
        a = diff(("ours", "qvisible", m), ("ours", "qhidden", m))
        b = diff(("kvpress", "qvisible", m), ("kvpress", "qhidden", m))
        if not (a and b):
            continue
        same = (a[0] >= 0) == (b[0] >= 0)
        flips += not same
        out.write("%-18s ours %+6.1f, kvpress %+6.1f  %s\n"
                  % (NICE[m], a[0], b[0], "same sign" if same else "SIGN FLIP"))
    out.write("sign flips: %d of %d\n" % (flips, len(SHARED) - 1))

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
              "Table 5 of the article already published,\n# so it cannot have "
              "been chosen to fit the number beside it. The two marked + were\n"
              "# assigned after these runs, from the rule each applies and not "
              "from its result.\n")
    sortable = []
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
            if d:
                sortable.append((d[0], m, impl, d))
    for g, m, impl, d in sorted(sortable):
        star = "*" if (d[1] > 0 or d[2] < 0) else " "
        out.write("%s %+6.1f [%+6.1f, %+6.1f]  %-18s %-10s level %d%s (%s)\n"
                  % (star, d[0], d[1], d[2], NICE[m], impl, LEVEL[m],
                     "+" if m in AFTER_THE_FACT else " ",
                     LEVEL_NAME[LEVEL[m]]))
    out.write("# * marks an interval that excludes zero. + marks a level "
              "assigned after the runs.\n")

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
    out.write("  %d diverge and are not yet explained: %s\n"
              % (len(neither) + len(mixed),
                 ", ".join(NICE[m] for m in neither + mixed) or "none"))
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
