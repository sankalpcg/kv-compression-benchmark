"""Regenerate reports/ci_report_*.txt from the committed results.

    python analysis/regen_reports.py           # every report
    python analysis/regen_reports.py 8k qwen8k # named ones only

Each cell is one model at one context length, with both visibility conditions
passed to bootstrap_ci.py in a single invocation so the paired bootstrap can
share one draw of trial indices across them. make_gap_matrix.py reads what this
writes, which is what keeps the matrix from drifting away from the intervals.

STANDALONE names the reports written by a script of their own rather than by
bootstrap_ci.py. They are driven from here so that one command rewrites every
report in reports/ from the committed results. Leaving them out is what let
ci_report_reuse.txt go stale against its own result set while the article's
reuse table was transcribed from it.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORTS = os.path.join(ROOT, "reports")

# stem -> the result directories that make up the cell
CELLS = {
    "4k": ["ruler-llama-8b-4k-qhidden-part1", "ruler-llama-8b-4k-qhidden-part2",
           "ruler-llama-8b-4k-qvisible", "ruler-llama-8b-4k-qvisible-baseline-only"],
    "8k": ["ruler-llama-8b-8k-qhidden-b20", "ruler-llama-8b-8k-qvisible"],
    "16k": ["ruler-llama-8b-16k-qhidden-b20", "ruler-llama-8b-16k-qvisible"],
    # The 20 per cent cells above are the ones the gap matrix reads, and they
    # carry one budget. Section 7.6.1 of the article also quotes the 50 and 10
    # per cent budgets at these two lengths, which live in the -b10-50 sets, so
    # these cells exist to put those contrasts in a released report as well.
    # bootstrap_ci.py keys rows on the full cell identity, so the uncompressed
    # rows that appear in both files collapse rather than double.
    "8kbudget": ["ruler-llama-8b-8k-qhidden-b20", "ruler-llama-8b-8k-qhidden-b10-50",
                 "ruler-llama-8b-8k-qvisible"],
    "16kbudget": ["ruler-llama-8b-16k-qhidden-b20", "ruler-llama-8b-16k-qhidden-b10-50",
                  "ruler-llama-8b-16k-qvisible"],
    "32k": ["ruler-llama-8b-32k-qhidden", "ruler-llama-8b-32k-qvisible"],
    "qwen4k": ["ruler-qwen-3b-4k-qhidden", "ruler-qwen-3b-4k-qvisible"],
    "qwen8k": ["ruler-qwen-3b-8k-qhidden", "ruler-qwen-3b-8k-qvisible"],
    "qwen16k": ["ruler-qwen-3b-16k-qhidden", "ruler-qwen-3b-16k-qvisible"],
    "llama3b4k": ["ruler-llama-3b-4k-qhidden", "ruler-llama-3b-4k-qvisible"],
    "llama3b8k": ["ruler-llama-3b-8k-qhidden", "ruler-llama-3b-8k-qvisible"],
    "llama3b16k": ["ruler-llama-3b-16k-qhidden", "ruler-llama-3b-16k-qvisible"],
    "llama3b4kn50": ["ruler-llama-3b-4k-qhidden-b20-n50",
                     "ruler-llama-3b-4k-qvisible-b20-n50"],
    # All three visibility arms in one invocation, so the bootstrap pairs them
    # on the same trial indices and the decoy contrasts are paired differences
    # rather than two independent draws.
    "decoy3b4k": ["ruler-llama-3b-4k-qhidden", "ruler-llama-3b-4k-qvisible",
                  "ruler-llama-3b-4k-qdecoy"],
    "loogle16k": ["loogle-shortdep_qa-16k-n105"],
    "loogle16kn105": ["loogle-shortdep_qa-16k-n105"],
}


# stem -> the script whose stdout is reports/ci_report_<stem>.txt
STANDALONE = {
    "bestofpool": "best_of_pool.py",
    "cost": "cost_constants.py",
    "failuremodes": "failure_modes.py",
    "kvpress": "kvpress_validation.py",
    "promptlevel": "prompt_level_ci.py",
    "reuse": "reuse_ci.py",
}


def run_standalone(stem):
    """Write reports/ci_report_<stem>.txt from its script's stdout."""
    proc = subprocess.run([sys.executable, os.path.join(HERE, STANDALONE[stem])],
                          capture_output=True, text=True)
    if proc.returncode:
        print("%-16s FAILED\n%s" % (stem, proc.stderr[-400:]))
        return False
    out = os.path.join(REPORTS, "ci_report_%s.txt" % stem)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(proc.stdout)
    print("%-16s %s" % (stem, os.path.relpath(out, ROOT)))
    return True


def main(argv):
    wanted = argv or sorted(set(CELLS) | set(STANDALONE))
    unknown = [w for w in wanted if w not in CELLS and w not in STANDALONE]
    if unknown:
        sys.stderr.write("unknown cell(s): %s\n" % ", ".join(unknown))
        return 2
    os.makedirs(REPORTS, exist_ok=True)
    failed = []
    for stem in wanted:
        if stem in STANDALONE:
            if not run_standalone(stem):
                failed.append(stem)
            continue
        paths = [os.path.join(ROOT, "results", d, "results.jsonl") for d in CELLS[stem]]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            print("%-16s skipped, missing %d input(s)" % (stem, len(missing)))
            continue
        # The contrasts go to stderr and the LaTeX table to stdout; the report
        # keeps both, and make_gap_matrix.py reads the contrast block.
        proc = subprocess.run([sys.executable, os.path.join(HERE, "bootstrap_ci.py")] + paths,
                              capture_output=True, text=True)
        if proc.returncode:
            failed.append(stem)
            print("%-16s FAILED\n%s" % (stem, proc.stderr[-400:]))
            continue
        out = os.path.join(REPORTS, "ci_report_%s.txt" % stem)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(proc.stderr)
            fh.write("\n")
            fh.write(proc.stdout)
        print("%-16s %s" % (stem, os.path.relpath(out, ROOT)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
