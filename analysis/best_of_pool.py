r"""Per cell of the gap matrix, the best score any policy reaches with the
question visible to the compressor against the best any policy reaches with it
hidden.

    python analysis/best_of_pool.py > reports/ci_report_bestofpool.txt

The gap matrix reports one policy at a time. That answers "what does visibility
do to this signal" and not "what is the best a system could do either way",
which is the question a practitioner choosing a policy actually faces, and the
two have different answers whenever the best policy differs between conditions.

The winner is re-selected inside every bootstrap replicate rather than fixed
from the point estimates. Taking the maximum of point estimates and then
bootstrapping that one policy understates the interval, because it conditions
on a selection the data also had to make; `winner_stability.py` makes the same
argument about the per-cell winners of the RULER table. The maximum of noisy
estimates is biased upward, so both arms are biased in the same direction and
the difference between them is the quantity worth reading.

Two pools are reported. "All nine" is the practical answer. "Eviction only"
drops quantisation, which retains every entry and so is near the uncompressed
ceiling at this budget on several cells; when it wins both arms the all-nine
difference collapses toward zero for a reason that has nothing to do with query
visibility, and the eviction pool is what shows that.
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

EVICTION = ["streamingllm", "h2o", "snapkv", "pyramidkv", "tova", "keydiff",
            "valueaware", "buzz"]
ALL_NINE = EVICTION + ["kivi"]
NICE = {"streamingllm": "StreamingLLM", "h2o": "H2O", "snapkv": "SnapKV",
        "pyramidkv": "PyramidKV", "tova": "TOVA", "keydiff": "KeyDiff",
        "valueaware": "Value-aware", "buzz": "BUZZ", "kivi": "KIVI (ungrouped)"}

# One entry per column of the gap matrix, in the order that table prints them.
CELLS = [
    ("Llama-3.1-8B 4K", ["ruler-llama-8b-4k-qhidden-part1",
                         "ruler-llama-8b-4k-qhidden-part2",
                         "ruler-llama-8b-4k-qvisible",
                         "ruler-llama-8b-4k-qvisible-baseline-only"]),
    ("Llama-3.1-8B 8K", ["ruler-llama-8b-8k-qhidden-b20",
                         "ruler-llama-8b-8k-qvisible"]),
    ("Llama-3.1-8B 16K", ["ruler-llama-8b-16k-qhidden-b20",
                          "ruler-llama-8b-16k-qvisible"]),
    ("Llama-3.1-8B 32K", ["ruler-llama-8b-32k-qhidden",
                          "ruler-llama-8b-32k-qvisible"]),
    ("Qwen2.5-3B 4K", ["ruler-qwen-3b-4k-qhidden", "ruler-qwen-3b-4k-qvisible"]),
    ("Qwen2.5-3B 8K", ["ruler-qwen-3b-8k-qhidden", "ruler-qwen-3b-8k-qvisible"]),
    ("Qwen2.5-3B 16K", ["ruler-qwen-3b-16k-qhidden", "ruler-qwen-3b-16k-qvisible"]),
    ("Llama-3.2-3B 4K", ["ruler-llama-3b-4k-qhidden", "ruler-llama-3b-4k-qvisible"]),
    ("LooGLE 16K", ["loogle-shortdep_qa-16k-n105"]),
]


def load(dirs):
    """(condition, method) -> [task, trial] score array, at RATIO."""
    merged = {}
    for d in dirs:
        p = os.path.join(RESULTS, d, "results.jsonl")
        for line in io.open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            merged[(r["condition"], r["task"], r["method"], r["ratio"],
                    r["trial"])] = r
    rows = list(merged.values())
    tasks = sorted({r["task"] for r in rows})
    trials = sorted({r["trial"] for r in rows})
    tix = {t: i for i, t in enumerate(tasks)}
    nix = {n: i for i, n in enumerate(trials)}
    out = collections.defaultdict(
        lambda: np.full((len(tasks), len(trials)), np.nan))
    for r in rows:
        if r["method"] == "full" or r["ratio"] != RATIO:
            continue
        out[(r["condition"], r["method"])][tix[r["task"]], nix[r["trial"]]] = r["score"]
    return out, len(tasks), len(trials)


def main(argv):
    out = sys.stdout
    _ragged_banner(out, arm="eager")
    out.write("# Best with the question visible against best with it hidden\n")
    out.write("# budget %.0f per cent, winner re-selected inside every replicate\n" % (100 * RATIO))
    out.write("# bootstrap: %d replicates, seed %d, cluster = task, unit = trial\n"
              % (B, SEED))
    out.write("# A positive difference means a system free to choose any policy\n"
              "# does better when the compressor can see the question.\n\n")

    for pool_name, pool in [("all nine policies", ALL_NINE),
                            ("eviction policies only", EVICTION)]:
        out.write("## Pool: %s\n" % pool_name)
        out.write("%-18s %-28s %-28s %s\n"
                  % ("Cell", "best visible", "best hidden", "difference [95% CI]"))
        for label, dirs in CELLS:
            cells, n_tasks, n_trials = load(dirs)
            usable = [m for m in pool
                      if ("qvisible", m) in cells and ("qhidden", m) in cells
                      and not np.isnan(cells[("qvisible", m)]).any()
                      and not np.isnan(cells[("qhidden", m)]).any()]
            if not usable:
                out.write("%-18s (no complete policy)\n" % label)
                continue

            vis = np.asarray([cells[("qvisible", m)] for m in usable], dtype=np.float32)
            hid = np.asarray([cells[("qhidden", m)] for m in usable], dtype=np.float32)

            pv = 100.0 * vis.mean(axis=2).mean(axis=1)
            ph = 100.0 * hid.mean(axis=2).mean(axis=1)
            iv, ih = int(np.argmax(pv)), int(np.argmax(ph))

            # One draw of trial indices per replicate, shared by both arms and
            # every policy, so the difference is paired on the documents.
            rng = np.random.default_rng(SEED)
            diffs = np.empty(B, dtype=np.float32)
            bv = np.empty(B, dtype=np.float32)
            bh = np.empty(B, dtype=np.float32)
            for s in range(0, B, 200):
                k = min(200, B - s)
                draws = rng.integers(0, n_trials, size=(k, n_tasks, n_trials))
                gv = np.take_along_axis(vis[None, :, :, :], draws[:, None, :, :], axis=3)
                gh = np.take_along_axis(hid[None, :, :, :], draws[:, None, :, :], axis=3)
                mv = 100.0 * gv.mean(axis=3).mean(axis=2)      # (k, policies)
                mh = 100.0 * gh.mean(axis=3).mean(axis=2)
                bv[s:s + k] = mv.max(axis=1)
                bh[s:s + k] = mh.max(axis=1)
                diffs[s:s + k] = mv.max(axis=1) - mh.max(axis=1)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            p = min(1.0, 2.0 * min(float((diffs <= 0).mean()),
                                   float((diffs >= 0).mean())))
            p = max(p, 1.0 / B)
            out.write("%-18s %-28s %-28s %+5.1f [%+5.1f, %+5.1f] p=%.4f %s\n"
                      % (label,
                         "%s %.1f" % (NICE[usable[iv]], pv[iv]),
                         "%s %.1f" % (NICE[usable[ih]], ph[ih]),
                         pv[iv] - ph[ih], lo, hi, p,
                         "SEPARATES" if (lo > 0 or hi < 0) else "not separated"))
        out.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
