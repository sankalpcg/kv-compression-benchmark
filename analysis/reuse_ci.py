r"""What it costs to answer a second question from a cache compressed for a first.

    python analysis/reuse_ci.py > reports/ci_report_reuse.txt

Section 7.6's gap matrix measures one half of the review's claim: what the
policy gains when the question is visible while it compresses. This measures
the other half at the same scale. RULER's multi-key haystacks hide several
key-value needles and ask about one, so a second question over the same
document exists and is answerable from it.

Three arms, all at the same budget on the same documents:

  qsecondvisible  compress knowing the question that will be asked
  qreuse          compress knowing the FIRST question, then ask the second
  qhidden         compress knowing no question, and answer the one asked

`qreuse` and `qsecondvisible` target the same needle, so the difference
between them is the cost of reuse with depth, task and document held fixed,
and the bootstrap pairs them on the trial index. `qhidden` answers a different
question (the one the sample came with), so it is a reference level rather
than a paired comparator, and it is reported without a contrast against the
other two.
"""
import collections
import io
import json
import os
import sys

import numpy as np
try:
    from ragged_note import banner as _ragged_banner
except ImportError:
    from analysis.ragged_note import banner as _ragged_banner

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")

B = 10000
SEED = 20261111
RATIO = 0.2
SET = "ruler-llama-8b-4k-reuse"

NICE = {"full": "Full cache (no compression)", "streamingllm": "StreamingLLM",
        "h2o": "H2O", "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "tova": "TOVA",
        "keydiff": "KeyDiff", "valueaware": "Value-aware", "buzz": "BUZZ",
        "kivi": "KIVI (ungrouped)"}
ORDER = ["streamingllm", "h2o", "snapkv", "pyramidkv", "tova", "keydiff",
         "valueaware", "buzz", "kivi"]


def main(argv):
    path = os.path.join(RESULTS, SET, "results.jsonl")
    rows = [json.loads(l) for l in io.open(path, encoding="utf-8") if l.strip()]
    tasks = sorted({r["task"] for r in rows})
    trials = sorted({r["trial"] for r in rows})
    tix = {t: i for i, t in enumerate(tasks)}
    nix = {n: i for i, n in enumerate(trials)}

    cells = collections.defaultdict(
        lambda: np.full((len(tasks), len(trials)), np.nan))
    for r in rows:
        ratio = 1.0 if r["method"] == "full" else r["ratio"]
        if ratio != RATIO and r["method"] != "full":
            continue
        cells[(r["condition"], r["method"])][tix[r["task"]], nix[r["trial"]]] = r["score"]

    keys = [k for k in sorted(cells) if not np.isnan(cells[k]).any()]
    arr = np.asarray([cells[k] for k in keys], dtype=np.float32)
    cidx = {k: i for i, k in enumerate(keys)}

    rng = np.random.default_rng(SEED)
    point = 100.0 * arr.mean(axis=2).mean(axis=1)
    boot = np.empty((B, len(keys)), dtype=np.float32)
    for s in range(0, B, 200):
        k = min(200, B - s)
        draws = rng.integers(0, len(trials), size=(k, len(tasks), len(trials)))
        g = np.take_along_axis(arr[None, :, :, :], draws[:, None, :, :], axis=3)
        boot[s:s + k] = 100.0 * g.mean(axis=3).mean(axis=2)

    def ci(key):
        i = cidx[key]
        lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
        return point[i], float(lo), float(hi)

    def contrast(a, b):
        d = boot[:, cidx[a]] - boot[:, cidx[b]]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean())))
        return (point[cidx[a]] - point[cidx[b]], float(lo), float(hi),
                max(p, 1.0 / B), bool(lo > 0 or hi < 0))

    out = sys.stdout
    _ragged_banner(out, arm="eager")
    out.write("# Reuse cost: answering a second question from a cache compressed "
              "for a first\n")
    out.write("# RULER multi-key tasks (%s), %d trials each, %.0f per cent budget\n"
              % (", ".join(tasks), len(trials), 100 * RATIO))
    out.write("# bootstrap: %d replicates, seed %d, cluster = task, unit = trial\n\n"
              % (B, SEED))

    out.write("## Macro accuracy with 95 per cent intervals\n")
    out.write("%-28s %-22s %-22s %-22s\n"
              % ("Method", "question hidden", "second question visible",
                 "second question, reused"))
    for m in ["full"] + ORDER:
        cols = []
        for cond in ("qhidden", "qsecondvisible", "qreuse"):
            key = (cond, m)
            cols.append("%5.1f (%4.1f--%5.1f)" % ci(key) if key in cidx else "   (absent)")
        out.write("%-28s %-22s %-22s %-22s\n" % (NICE.get(m, m), cols[0], cols[1], cols[2]))

    out.write("\n## The cost of reuse: qreuse minus qsecondvisible\n")
    out.write("# Same document, same target needle, same budget. Negative means "
              "reusing a cache\n# compressed for another question costs accuracy.\n")
    for m in ["full"] + ORDER:
        a, b = ("qreuse", m), ("qsecondvisible", m)
        if a not in cidx or b not in cidx:
            continue
        d, lo, hi, p, sep = contrast(a, b)
        out.write("%-28s %+6.1f [%+6.1f, %+6.1f] p=%.4f %s\n"
                  % (NICE.get(m, m), d, lo, hi, p,
                     "SEPARATES" if sep else "not separated"))

    out.write("\n## What visibility bought, against what reuse gives back\n")
    out.write("# 'gain' is qsecondvisible minus qhidden and is NOT paired: the two\n"
              "# arms answer different questions of the same document, so it is a\n"
              "# difference of levels. The reuse column above is the paired one.\n")
    for m in ORDER:
        a, b = ("qsecondvisible", m), ("qhidden", m)
        if a not in cidx or b not in cidx:
            continue
        gain = point[cidx[a]] - point[cidx[b]]
        lost = point[cidx[("qreuse", m)]] - point[cidx[a]]
        out.write("%-28s gain %+6.1f   reuse %+6.1f   net over query-agnostic %+6.1f\n"
                  % (NICE.get(m, m), gain, lost, gain + lost))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
