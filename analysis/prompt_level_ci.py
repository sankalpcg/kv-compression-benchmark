r"""Compare prompt-level compression against the cache-level policies at a
matched budget, on the same documents, with the paired cluster bootstrap used
everywhere else in this repository.

    python analysis/prompt_level_ci.py > reports/ci_report_promptlevel.txt

Why this is a separate script rather than a cell of regen_reports.py. A
prompt-level run compresses the context *before* the cache is built, so the
cache itself is never evicted or quantised and every row is written with
`method="full"` and `ratio=1.0`. Fed to bootstrap_ci.py those rows would key to
the same cell as the uncompressed baseline and silently average into it. Here
the prompt rows are keyed on the compressor named in `prompt_compress`, at the
nominal budget the run targeted, and the realised keep-rate is reported
alongside so the comparison can be read at the budget actually achieved rather
than the one requested.

The comparison is paired: the prompt run and the two qhidden parts draw the same
RULER documents at the same configuration, which `--check-pairing` verifies by
comparing the gold answer of every (task, trial) before anything is computed.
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
NOMINAL = 0.2          # the budget both arms were run at
CACHE_SETS = ["ruler-llama-8b-4k-qhidden-part1", "ruler-llama-8b-4k-qhidden-part2"]
PROMPT_SET = "ruler-llama-8b-4k-qhidden-promptlingua2"

NICE = {"full": "Full cache (no compression)", "streamingllm": "StreamingLLM",
        "h2o": "H2O", "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "tova": "TOVA",
        "keydiff": "KeyDiff", "valueaware": "Value-aware", "buzz": "BUZZ",
        "kivi": "KIVI (ungrouped)", "llmlingua2": "LLMLingua-2 (prompt-level)",
        "longllmlingua": "LongLLMLingua (prompt-level)"}
ORDER = ["streamingllm", "h2o", "snapkv", "pyramidkv", "tova", "keydiff",
         "valueaware", "buzz", "kivi"]


def load(name):
    p = os.path.join(RESULTS, name, "results.jsonl")
    return [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]


def key_of(r):
    """Cell identity. A prompt-level row names its compressor, not 'full'."""
    pc = r.get("prompt_compress", "none")
    if pc and pc != "none":
        return (pc, NOMINAL)
    return (r["method"], 1.0 if r["method"] == "full" else r["ratio"])


def main(argv):
    cache_rows = [r for s in CACHE_SETS for r in load(s)]
    prompt_rows = load(PROMPT_SET)

    kept = [r["prompt_rate"] for r in prompt_rows]
    realised = sum(kept) / len(kept)
    if realised >= 0.999:
        sys.exit("every prompt row has a keep-rate of 1.0: the compressor fell back "
                 "to the uncompressed context on every sample, so there is nothing "
                 "to compare. See the note in results/index.json.")

    # pairing check, before any arithmetic
    gold = {}
    for r in cache_rows:
        gold.setdefault((r["task"], r["trial"]), r.get("answer"))
    bad = [k for k in ((r["task"], r["trial"]) for r in prompt_rows)
           if k in gold and gold[k] != next(x.get("answer") for x in prompt_rows
                                            if (x["task"], x["trial"]) == k)]
    if bad:
        sys.exit("the prompt run and the cache runs disagree on the gold answer for "
                 "%d (task, trial) pairs, so they are not the same documents and the "
                 "bootstrap cannot be paired: %s" % (len(bad), sorted(set(bad))[:5]))

    rows = cache_rows + prompt_rows
    tasks = sorted({r["task"] for r in rows})
    trials = sorted({r["trial"] for r in rows})
    tix = {t: i for i, t in enumerate(tasks)}
    nix = {n: i for i, n in enumerate(trials)}

    by_cell = collections.defaultdict(
        lambda: np.full((len(tasks), len(trials)), np.nan))
    for r in rows:
        by_cell[key_of(r)][tix[r["task"]], nix[r["trial"]]] = r["score"]

    cells, arr = [], []
    for c, a in sorted(by_cell.items()):
        if np.isnan(a).any():
            continue
        cells.append(c)
        arr.append(a)
    arr = np.asarray(arr, dtype=np.float32)
    cidx = {c: i for i, c in enumerate(cells)}

    rng = np.random.default_rng(SEED)
    point = 100.0 * arr.mean(axis=2).mean(axis=1)
    boot = np.empty((B, len(cells)), dtype=np.float32)
    for s in range(0, B, 200):
        k = min(200, B - s)
        draws = rng.integers(0, len(trials), size=(k, len(tasks), len(trials)))
        g = np.take_along_axis(arr[None, :, :, :], draws[:, None, :, :], axis=3)
        boot[s:s + k] = 100.0 * g.mean(axis=3).mean(axis=2)

    def ci(c):
        i = cidx[c]
        lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
        return point[i], float(lo), float(hi)

    def contrast(a, b):
        d = boot[:, cidx[a]] - boot[:, cidx[b]]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean()))
        return (point[cidx[a]] - point[cidx[b]], float(lo), float(hi),
                max(p, 1.0 / B), bool(lo > 0 or hi < 0))

    out = sys.stdout
    _ragged_banner(out, arm="eager")
    out.write("# Prompt-level against cache-level at a matched budget\n")
    out.write("# RULER, 4,096 tokens, Meta-Llama-3.1-8B-Instruct, question hidden\n")
    out.write("# from the compressor in both arms. %d tasks, %d trials.\n"
              % (len(tasks), len(trials)))
    out.write("# bootstrap: %d replicates, seed %d, cluster = task, unit = trial\n"
              % (B, SEED))
    out.write("# LLMLingua-2 nominal keep-rate %.2f, realised %.4f (mean over %d samples,\n"
              "# min %.4f, max %.4f). The cache rows retain %.2f of prefill entries.\n\n"
              % (NOMINAL, realised, len(kept), min(kept), max(kept), NOMINAL))

    prompt_cell = ("llmlingua2", NOMINAL)
    out.write("## Macro accuracy with 95 per cent intervals\n")
    for name, cell in ([("full", ("full", 1.0))]
                       + [(m, (m, NOMINAL)) for m in ORDER]
                       + [("llmlingua2", prompt_cell)]):
        if cell not in cidx:
            out.write("%-30s (absent)\n" % NICE.get(name, name))
            continue
        pt, lo, hi = ci(cell)
        out.write("%-30s %5.1f (%4.1f--%4.1f)\n" % (NICE.get(name, name), pt, lo, hi))

    out.write("\n## LLMLingua-2 against each cache policy at the same budget\n")
    out.write("# positive means the prompt-level method scores higher\n")
    for m in ORDER:
        if (m, NOMINAL) not in cidx:
            continue
        d, lo, hi, p, sep = contrast(prompt_cell, (m, NOMINAL))
        out.write("LLMLingua-2 - %-18s %+6.1f [%+6.1f, %+6.1f] p=%.4f %s\n"
                  % (NICE[m], d, lo, hi, p, "SEPARATES" if sep else "not separated"))
    d, lo, hi, p, sep = contrast(prompt_cell, ("full", 1.0))
    out.write("LLMLingua-2 - %-18s %+6.1f [%+6.1f, %+6.1f] p=%.4f %s\n"
              % ("Full cache", d, lo, hi, p, "SEPARATES" if sep else "not separated"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
