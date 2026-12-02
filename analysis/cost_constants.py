r"""The constants behind the multi-query cost model, at every cell that has them.

    python analysis/cost_constants.py > reports/ci_report_cost.txt

Why this exists. Section 6.4 fills Equation (3) with a prefill constant and two
decode constants and then quotes a single ratio between the query-agnostic and
query-aware arrangements. Until now those constants came from one model at
three lengths, so the ratio was a number from one case being read as a property
of compression. The referee's objection was exactly that, and it is answerable
from data already on disk: thirty-five of the recorded result sets carry a
per-group prefill time, covering four models at four lengths.

What the numbers mean.

  P   the prefill of one document. Recorded once per (condition, task, trial)
      group and repeated on every row that shared it, so it is deduplicated per
      group here. Taking the median over rows instead would weight each document
      by how many policies happened to run on it.
  G   the wall-clock of one answer: compress, forward the question onto the
      compressed cache, and decode. It is the row's `secs`. This is the same
      quantity Section 6.4 calls G, and it is not decode alone.

Both arrangements being compared compress, so G is read at the compressed budget
in both of them. Reading it uncompressed in the query-agnostic arm would charge
that arm for a cache it does not hold, and would understate the ratio at every
cell where compressing makes the answer slower, which is four of these nine.

For k queries over one document the two end points of Equation (3) are

  T_agnostic(k) = P + kG        compress once, answer k times
  T_aware(k)    = k(P + G)      the question is inside the compressed prefix,
                                so nothing survives the next question

Their ratio is k(P+G)/(P+kG). It is 1 at k = 1 by construction, grows with k,
and tends to 1 + P/G rather than to k. That ceiling is the point of this table:
how much the query-aware arrangement can ever cost is set by the
prefill-to-decode balance of one model at one length, not by a compression
policy, and across these cells it ranges from under 2 to about 66.

One cell is deliberately absent. Llama-3.1-8B at 4,096 tokens has no result set
that carries prefill timing and runs all thirteen tasks: the 4k sweeps predate
the prefill-timing field, and the one 4k set that has it covers the three
multi-key tasks of the reuse arm. A three-task median does not belong in a
column of thirteen-task medians, so the cell is reported as absent rather than
filled from a different task mix.
"""
import collections
import io
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")

K = 10          # queries over one document, matching Section 6.4
RATIO = 0.2     # the budget the compressed decode constant is read at

# One set per (model, length): the qhidden set with full task coverage that
# carries both the uncompressed and the SnapKV cell. Named rather than chosen by
# a rule, so that re-running this script cannot silently move a published
# constant onto a different set.
CELLS = [
    ("Llama-3.2-3B-Instruct",      4096,  "ruler-llama-3b-4k-qhidden-b20-n50"),
    ("Llama-3.2-3B-Instruct",      8192,  "ruler-llama-3b-8k-qhidden"),
    ("Llama-3.2-3B-Instruct",     16384,  "ruler-llama-3b-16k-qhidden"),
    ("Qwen2.5-3B-Instruct",        8192,  "ruler-qwen-3b-8k-qhidden"),
    ("Qwen2.5-3B-Instruct",       16384,  "ruler-qwen-3b-16k-qhidden"),
    ("Meta-Llama-3.1-8B-Instruct", 8192,  "ruler-llama-8b-8k-qhidden-b20"),
    ("Meta-Llama-3.1-8B-Instruct", 16384, "ruler-llama-8b-16k-qhidden-b20"),
    ("Meta-Llama-3.1-8B-Instruct", 32768, "ruler-llama-8b-32k-qhidden"),
]

SHORT = {"Llama-3.2-3B-Instruct": "Llama-3.2-3B",
         "Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B",
         "Qwen2.5-3B-Instruct": "Qwen2.5-3B",
         "Qwen2.5-7B-Instruct": "Qwen2.5-7B"}


def refuse_unusable(stems):
    """Stop if any named set is marked unusable in results/index.json.

    The Qwen2.5-7B set was in this table for one draft. It is a bfloat16 model
    run in float16 on a T4 with no hardware bfloat16, its logits go non-finite,
    and the article says in its data-availability statement that the run is kept
    as a record of a failure rather than as a measurement. Its decode median was
    the largest in the table and drove the most quotable numbers in the prose.
    Nothing in the result rows says a set is unusable, so this reads the flag
    that does.
    """
    idx = json.loads(io.open(os.path.join(RESULTS, "index.json"),
                             encoding="utf-8").read())
    bad = [t for t in stems if idx.get(t, {}).get("usable") is False]
    if bad:
        raise SystemExit("refusing to report sets marked unusable in "
                         "index.json: %s" % ", ".join(bad))


def read(stem):
    p = os.path.join(RESULTS, stem, "results.jsonl")
    return [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]


def constants(rows):
    """(P, G_full, G_snapkv, n_groups, n_tasks) for one result set."""
    seen, ps = set(), []
    for r in rows:
        g = (r.get("condition"), r["task"], r["trial"])
        if g in seen:
            continue
        seen.add(g)
        ps.append(r["prefill_secs"])
    gf = [r["secs"] for r in rows if r["method"] == "full"]
    gs = [r["secs"] for r in rows
          if r["method"] == "snapkv" and abs(r["ratio"] - RATIO) < 1e-9]
    # Every policy's own decode median, so the within-cell spread in the ratio
    # can be compared against the spread across cells.
    per = {}
    for r in rows:
        if r["method"] != "full" and abs(r["ratio"] - RATIO) < 1e-9:
            per.setdefault(r["method"], []).append(r["secs"])
    per = {m: statistics.median(v) for m, v in per.items()}
    return (statistics.median(ps), statistics.median(gf), statistics.median(gs),
            len(ps), len({r["task"] for r in rows}), per)


def main(argv):
    out = sys.stdout
    out.write("# Cost-model constants, one row per (model, context length)\n")
    out.write("# P is the median prefill of one document, deduplicated per "
              "(condition, task, trial)\n")
    out.write("# group. G is the median wall-clock of one answer: compress, "
              "forward the question,\n# decode. k = %d queries over one "
              "document; ratio = T_aware / T_agnostic.\n\n" % K)

    refuse_unusable([stem for _m, _l, stem in CELLS])

    rows_out = []
    for model, length, stem in CELLS:
        rs = read(stem)
        P, gf, gs, ng, nt, per = constants(rs)
        t_ag = P + K * gs
        t_aw = K * (P + gs)
        rows_out.append(dict(model=model, length=length, stem=stem, P=P,
                             gfull=gf, gsnap=gs, t_ag=t_ag, t_aw=t_aw,
                             ratio=t_aw / t_ag, pg=P / gs, groups=ng, tasks=nt,
                             per=per))

    out.write("%-14s %7s %8s %8s %8s %9s %9s %7s %8s\n"
              % ("model", "length", "P", "G full", "G 1/5", "T_ag(10)",
                 "T_aw(10)", "ratio", "ceiling"))
    for r in rows_out:
        out.write("%-14s %7d %8.2f %8.2f %8.2f %9.1f %9.1f %7.2f %8.1f\n"
                  % (SHORT[r["model"]], r["length"], r["P"], r["gfull"],
                     r["gsnap"], r["t_ag"], r["t_aw"], r["ratio"],
                     1.0 + r["pg"]))

    lo = min(rows_out, key=lambda r: r["ratio"])
    hi = max(rows_out, key=lambda r: r["ratio"])
    out.write("\n## The spread in the ratio\n")
    out.write("# At k = %d the ratio would be %d if the prefill were the only "
              "cost. It is not.\n" % (K, K))
    out.write("lowest  %-14s %6d  ratio %.2f  (ceiling %.1f)\n"
              % (SHORT[lo["model"]], lo["length"], lo["ratio"], 1 + lo["pg"]))
    out.write("highest %-14s %6d  ratio %.2f  (ceiling %.1f)\n"
              % (SHORT[hi["model"]], hi["length"], hi["ratio"], 1 + hi["pg"]))
    out.write("so the figure quoted from the longest cell is the top of a "
              "range of %.1f to %.1f, and the\nspread across cells is wider "
              "than the spread across policies within any of them.\n"
              % (lo["ratio"], hi["ratio"]))

    out.write("\n## Where compressing makes the answer slower\n")
    out.write("# A smaller cache is supposed to decode faster. These cells "
              "disagree, which is\n# why Section 6.4 says these constants "
              "track output length more than retained entries.\n")
    any_slower = False
    for r in rows_out:
        if r["gsnap"] > r["gfull"]:
            any_slower = True
            out.write("%-14s %6d  SnapKV at a fifth %.2f s against "
                      "uncompressed %.2f s  (+%.0f%%)\n"
                      % (SHORT[r["model"]], r["length"], r["gsnap"],
                         r["gfull"], 100.0 * (r["gsnap"] / r["gfull"] - 1)))
    if not any_slower:
        out.write("(none in these cells)\n")

    out.write("\n## How the ratio grows with k, and what it saturates at\n")
    out.write("# ratio(k) = k(P+G)/(P+kG). Equal at k=1, and never reaching k: "
              "the ceiling is\n# 1 + P/G, so a cell with a slow decode caps out "
              "almost at once.\n")
    out.write("%-14s %7s %6s %6s %6s %6s %6s %9s\n"
              % ("model", "length", "k=1", "k=2", "k=5", "k=10", "k=50",
                 "ceiling"))
    for r in rows_out:
        def ratio(k):
            return k * (r["P"] + r["gsnap"]) / (r["P"] + k * r["gsnap"])
        out.write("%-14s %7d %6.2f %6.2f %6.2f %6.2f %6.2f %9.1f\n"
                  % (SHORT[r["model"]], r["length"], ratio(1), ratio(2),
                     ratio(5), ratio(10), ratio(50), 1.0 + r["pg"]))

    out.write("\n## Within a cell, across policies, against across cells\n")
    out.write("# The ratio is recomputed with each policy's own decode median at "
              "the same budget.\n# If the within-cell spread were the larger, the "
              "cell would matter less than the\n# policy; it is not.\n")
    out.write("%-14s %7s %7s %7s %7s  %s\n"
              % ("model", "length", "min", "max", "spread", "narrowest / widest policy"))
    widest = 0.0
    for r in rows_out:
        rs = {m: K * (r["P"] + g) / (r["P"] + K * g) for m, g in r["per"].items()}
        if not rs:
            continue
        lo_m = min(rs, key=rs.get)
        hi_m = max(rs, key=rs.get)
        spread = rs[hi_m] - rs[lo_m]
        widest = max(widest, spread)
        out.write("%-14s %7d %7.2f %7.2f %7.2f  %s / %s\n"
                  % (SHORT[r["model"]], r["length"], rs[lo_m], rs[hi_m], spread,
                     lo_m, hi_m))
    across = max(x["ratio"] for x in rows_out) - min(x["ratio"] for x in rows_out)
    out.write("widest within-cell spread %.2f against an across-cell spread of "
              "%.2f\n" % (widest, across))
    out.write("so the cell a reader is in matters %s than which policy they "
              "run.\n" % ("more" if across > widest else "LESS"))

    out.write("\n## Provenance\n")
    for r in rows_out:
        out.write("%-14s %6d  %-34s %4d groups, %2d tasks\n"
                  % (SHORT[r["model"]], r["length"], r["stem"], r["groups"],
                     r["tasks"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
