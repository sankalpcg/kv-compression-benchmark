r"""Check every confidence interval printed in the two documents against the
report that generated it.

    python check_intervals.py          # exit 1 if any cell disagrees
    python check_intervals.py --show   # report only, always exit 0

Why this exists. Ten tables across the article and Online Resource 1 print a
point estimate and a 95 per cent interval per cell, 200-odd cells in all, and
every one of them was transcribed from a generated report by hand. A table is
re-generated whenever a result set changes, a row is relabelled, or a budget
column is added, and nothing until now compared what was pasted against what
was produced. One stale cell is indistinguishable from a correct one by eye.

A cell is identified by (table, row label, column index), so a pair of values
swapped between two columns of the same row fails, which a multiset comparison
would not catch.

Row labels are matched after stripping any \cite, markup and discretionary
hyphens, because the documents hyphenate long names that the reports do not.

Three kinds of table are covered, and the third was added late. Interval
tables are compared against their report; the gap matrix and the four RULER
tables that print a bare number are regenerated and compared whole; three
further point tables are compared against their report. Running prose is still
outside all of it -- eleven stale numbers were found there by hand on the same
day the RULER tables were, one of them in the abstract -- so a clean run here
means every tabled cell agrees, not that every number in the article does.
"""
import argparse
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# The manuscript sources are not part of the released repository, so a copy of
# this script that ships with the code needs to be told where they are.
DOCS = os.environ.get("KAIS_TEX_DIR", HERE)
MAIN = os.path.join(DOCS, "kais-survey.tex")
SUPP = os.path.join(DOCS, "supplementary.tex")
REPORTS = os.environ.get(
    "KVBENCH_REPORTS", r"C:\Drive\Projects\kv-compression-benchmark\reports")

# table label -> (document, report stem, report columns carried)
#
# The fourth element names which of the report's interval columns the table
# shows, in the table's own column order; None means it shows them all in the
# report's order. tab:reusecost needs it: the report carries four arms and the
# table shows the three that answer the same second question, dropping the arm
# that answers the question each sample came with.
TABLES = [
    ("tab:rulerci-llama318b-4k", MAIN, "4k", None),
    ("tab:rulerci-llama318b-32k", MAIN, "32k", None),
    ("tab:reusecost", MAIN, "reuse", [1, 2, 3]),
    ("tab:rulerci-llama318b-8k", SUPP, "8kbudget", None),
    ("tab:rulerci-llama318b-16k", SUPP, "16kbudget", None),
    ("tab:rulerci-qwen253b-4k", SUPP, "qwen4k", None),
    ("tab:rulerci-qwen253b-8k", SUPP, "qwen8k", None),
    ("tab:rulerci-qwen253b-16k", SUPP, "qwen16k", None),
    ("tab:rulerci-llama323b-4k", SUPP, "llama3b4k", None),
    ("tab:loogleci-llama318b-16k", SUPP, "loogle16kn105", None),
]

CELL = re.compile(r"([\d.]+)\s*\(\s*([\d.]+)\s*--\s*([\d.]+)\s*\)")
NEWSECTION = "\n##"


def norm(label):
    """A row label reduced to something both sides agree on."""
    s = re.sub(r"\\cite\{[^}]*\}", "", label)
    # Footnote markers on a row label are presentation, not identity. A table
    # that flags a row as withdrawn or provisional must still match the report.
    s = re.sub(r"\$\^\{[^}]*\}\$", "", s)
    s = s.replace("\\-", "").replace("\\%", "%")
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = re.sub(r"[{}$\\^]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def rows_with_cells(text):
    """row label -> [(point, lo, hi), ...] in column order, for one block."""
    out = {}
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("%") or line.startswith("#"):
            continue
        cells = CELL.findall(line)
        if not cells:
            continue
        # The label is whatever precedes the first interval, minus table markup.
        head = line[:CELL.search(line).start()]
        head = head.split("&")[0] if "&" in head else head
        label = norm(head)
        if not label:
            continue
        out.setdefault(label, []).extend(
            tuple(float(x) for x in c) for c in cells)
    return out


def block_in(src, label):
    """The \\begin{table}...\\end{table} that carries this \\label."""
    i = src.index("\\label{%s}" % label)
    a = src.rindex("\\begin{", 0, i)
    end = "\\end{longtable}" if "longtable" in src[a:a + 300] else "\\end{table}"
    return src[a:src.index(end, i)]


def table_block(path, label):
    return block_in(io.open(path, encoding="utf-8").read(), label)



# Tables whose cells are signed differences with a dagger for "interval excludes
# zero" rather than a point and an interval. The gap matrix is emitted whole by
# make_gap_matrix.py; the best-of-pool and reuse contrasts are lines of their
# own reports.
DELTA = re.compile(r"\$([+-][\d.]+)(\^\{\\dagger\})?\$")


def delta_rows(text):
    """row label -> [(value, separated), ...] for a signed-difference table."""
    out = {}
    for line in text.split("\n"):
        line = line.strip()
        if "&" not in line or "\\\\" not in line:
            continue
        cells = DELTA.findall(line)
        if not cells:
            continue
        label = norm(line.split("&")[0])
        if label:
            out[label] = [(float(v), bool(d)) for v, d in cells]
    return out


CONTRAST = re.compile(
    r"^(?P<label>\S.*?)\s{2,}(?P<val>[+-][\d.]+)\s*\[")


def contrast_block(text, head):
    """row label -> (value, separated) for one '## ...' block of a report."""
    i = text.index(head)
    j = text.find(NEWSECTION, i + len(head))
    out = {}
    for line in text[i:j if j > 0 else len(text)].split("\n"):
        m = CONTRAST.match(line)
        if m:
            out[norm(m.group("label"))] = (float(m.group("val")),
                                           "SEPARATES" in line)
    return out


def report_text(stem):
    return io.open(os.path.join(REPORTS, "ci_report_%s.txt" % stem),
                   encoding="utf-8").read()


def compare_deltas(label, paper, want, what):
    """Compare one signed-difference column against a report block."""
    bad = n = 0
    for row, cells in paper.items():
        if row not in want:
            continue
        n += 1
        got = cells
        ref = want[row]
        if abs(got[0] - ref[0]) > 0.05 or got[1] != ref[1]:
            bad += 1
            print("  %s / %s / %s: table %s, report %s"
                  % (label, row, what, got, ref))
    return bad, n


def check_reuse_deltas():
    """tab:reusecost carries a Gain and a Reuse cost column. Check both."""
    txt = report_text("reuse")
    gain = contrast_block(txt, "## What visibility bought")
    cost = contrast_block(txt, "## The cost of reuse")
    paper = delta_rows(table_block(MAIN, "tab:reusecost"))
    bad = n = 0
    for col, want, what in ((0, gain, "gain"), (1, cost, "reuse cost")):
        sub_paper = dict((r, c[col]) for r, c in paper.items() if len(c) > col)
        b, k = compare_deltas("tab:reusecost", sub_paper, want, what)
        bad += b
        n += k
    print("  %-30s %3d cells  %s" % ("tab:reusecost deltas", n,
                                     "ok" if not bad else "MISMATCH"))
    return bad, n


POOL = re.compile(r"^(?P<cell>\S.*?)\s{2,}(?P<vis>\S.*?\d+\.\d)"
                  r"\s{2,}(?P<hid>\S.*?\d+\.\d)\s{2,}"
                  r"(?P<val>[+-][\d.]+)\s*\[")


def pool_block(text, head):
    """cell -> (best visible, best hidden, difference, separated)."""
    i = text.index(head)
    j = text.find(NEWSECTION, i + len(head))
    out = {}
    for line in text[i:j if j > 0 else len(text)].split("\n"):
        m = POOL.match(line)
        if m:
            out[norm(m.group("cell"))] = (
                norm(m.group("vis")), norm(m.group("hid")),
                float(m.group("val")), "SEPARATES" in line)
    return out


def check_bestofpool():
    """tab:bestofpool: both deltas and both leader columns.

    The leader columns matter as much as the numbers. When the PyramidKV rows
    were re-measured the LooGLE leader changed identity, not just its score,
    and a check on the deltas alone would have passed the wrong name.
    """
    label = "tab:bestofpool"
    txt = report_text("bestofpool")
    nine = pool_block(txt, "## Pool: all nine policies")
    evic = pool_block(txt, "## Pool: eviction policies only")
    block = table_block(MAIN, label)
    deltas = delta_rows(block)
    bad = n = 0
    for line in block.split("\n"):
        line = line.strip()
        if "&" not in line or "\\\\" not in line:
            continue
        parts = [p.strip() for p in line.split("&")]
        cell = norm(parts[0])
        if cell not in evic or cell not in nine or len(parts) < 5:
            continue
        d = deltas.get(cell, [])
        if len(d) >= 2:
            for got, ref, what in ((d[0], (nine[cell][2], nine[cell][3]), "all nine"),
                                   (d[1], (evic[cell][2], evic[cell][3]), "eviction")):
                n += 1
                if abs(got[0] - ref[0]) > 0.05 or got[1] != ref[1]:
                    bad += 1
                    print("  %s / %s / %s: table %s, report %s"
                          % (label, cell, what, got, ref))
        for got, ref, what in ((norm(parts[3]), evic[cell][1], "leads when hidden"),
                               (norm(parts[4].split("\\\\")[0]), evic[cell][0],
                                "leads when visible")):
            n += 1
            if got != ref:
                bad += 1
                print("  %s / %s / %s: table %r, report %r"
                      % (label, cell, what, got, ref))
    print("  %-30s %3d cells  %s" % (label, n, "ok" if not bad else "MISMATCH"))
    return bad, n


def check_gap_matrix(show):
    """Table 12 is generated whole, so regenerate it and compare body rows."""
    import subprocess
    root = os.path.dirname(REPORTS)
    gen = subprocess.run([sys.executable, os.path.join(root, "analysis", "make_gap_matrix.py")],
                         cwd=root, capture_output=True, text=True)
    if gen.returncode:
        print("  %-30s GENERATOR FAILED" % "tab:gapmatrix")
        return 1, 0
    paper = delta_rows(table_block(MAIN, "tab:gapmatrix"))
    made = delta_rows(gen.stdout)
    bad = n = 0
    for row, cells in paper.items():
        if row not in made:
            print("  tab:gapmatrix / %s: not in the regenerated table" % row)
            bad += 1
            continue
        for j, c in enumerate(cells):
            n += 1
            if j >= len(made[row]) or c != made[row][j]:
                bad += 1
                print("  tab:gapmatrix / %s / column %d: table %s, regenerated %s"
                      % (row, j + 1, c, made[row][j] if j < len(made[row]) else "(absent)"))
    print("  %-30s %3d cells  %s" % ("tab:gapmatrix", n, "ok" if not bad else "MISMATCH"))
    return bad, n


# Tables whose cells are plain numbers rather than intervals or signed
# differences. They are transcribed from a generated report by hand like the
# rest, and until now nothing compared them: Table 4 carried a stale P/G range
# for a draft, and Table 19 was re-transcribed wholesale after its generator was
# corrected twice, which is exactly when a digit moves unnoticed.
#
# The article rounds where the report does not, so a cell agrees if it is within
# 0.051 of the report's value, which admits one rounding step and nothing more.
POINT = re.compile(r"-?\d+\.\d+")

# label -> (report stem, row-key normaliser, how many leading numbers on a
#           report line are part of the key rather than data)
POINT_TABLES = [
    ("tab:costconstants", "cost", "model-length"),
    ("tab:failuremodes", "failuremodes", "method"),
    ("tab:kvpress", "kvpress", "method"),
]

# The report prints policy names as the harness spells them; the article uses
# the display names of every other table.
NICE = {"full": "full cache", "streamingllm": "streamingllm", "h2o": "h2o",
        "snapkv": "snapkv", "pyramidkv": "pyramidkv", "tova": "tova",
        "keydiff": "keydiff", "valueaware": "value-aware", "buzz": "buzz",
        "kivi": "kivi (ungrouped)",
        # Three presses that appear only in the kvpress table. The value
        # is the article's row label reduced by norm(), not the display name, so
        # "expected" has to map to the one-word spelling the table uses.
        "chunkkv": "chunkkv", "knorm": "knorm",
        "expected": "expectedattention"}


def _point_rows_tex(text, mode):
    """row key -> [numbers] from a LaTeX table body."""
    out = {}
    for line in text.split("\n"):
        line = line.strip()
        if "&" not in line or "\\\\" not in line or line.startswith("%"):
            continue
        cells = [c.strip() for c in line.split("\\\\")[0].split("&")]
        nums, head = [], []
        for c in cells:
            # A footnote marker on a value flags its status and does not change
            # the value. Strip it before the numeric test, or a marked cell
            # falls through to the label list and shifts every later column.
            c2 = c.replace("{,}", "")
            c2 = re.sub(r"\$?\^\{[^}]*\}\$?", "", c2)
            c2 = c2.replace("$", "")
            if POINT.fullmatch(c2) or re.fullmatch(r"-?\d+", c2):
                nums.append(float(c2))
            else:
                head.append(norm(c))
        if not nums or not head:
            continue
        if mode == "model-length":
            # Model in the first cell, length as the first number.
            key = "%s %d" % (head[0], int(nums[0]))
            out[key] = nums[1:]
        else:
            out[norm(head[0])] = nums
    return out


def _point_rows_report(text, mode):
    """row key -> [numbers] from the generated report's fixed-width table."""
    out = {}
    for line in text.split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        nums = [p for p in parts if POINT.fullmatch(p) or re.fullmatch(r"-?\d+", p)]
        words = [p for p in parts if p not in nums]
        if len(nums) < 3 or not words:
            continue
        if mode == "model-length":
            if len(nums) < 8:
                continue
            key = "%s %d" % (norm(words[0]), int(float(nums[0])))
            out[key] = [float(x) for x in nums[1:]]
        else:
            m = NICE.get(words[0].lower())
            if m is None:
                continue
            # Trailing "(n=400)" is a count, not a measurement.
            vals = [float(x) for x in nums if "=" not in x][:7]
            out[m] = vals
    return out


def check_point_tables():
    bad = n = 0
    for label, stem, mode in POINT_TABLES:
        rpath = os.path.join(REPORTS, "ci_report_%s.txt" % stem)
        if not os.path.exists(rpath):
            print("  %-30s REPORT MISSING (%s)" % (label, rpath))
            bad += 1
            continue
        rep = io.open(rpath, encoding="utf-8").read()
        n_here = 0
        # The failure-mode report holds one block per result set; the article
        # tables the first, which is the set its caption names.
        want = _point_rows_report(rep, mode)
        got = _point_rows_tex(table_block(MAIN, label), mode)
        n_bad = 0
        for row, cells in got.items():
            if row not in want:
                print("  %s / %s: not in the report" % (label, row))
                bad += 1
                n_bad += 1
                continue
            for j, c in enumerate(cells):
                n += 1
                n_here += 1
                if j >= len(want[row]) or abs(c - want[row][j]) > 0.051:
                    n_bad += 1
                    bad += 1
                    print("  %s / %s / column %d: table %s, report %s"
                          % (label, row, j + 1, c,
                             want[row][j] if j < len(want[row]) else "(absent)"))
        print("  %-30s %3d cells  %s"
              % (label, n_here, "ok" if not n_bad else "MISMATCH"))
    return bad, n


# The four RULER tables that print a bare number per cell: no interval, no
# signed difference, no report of their own. Nothing compared them until
# 2026-12-02, and on that date all four still carried the PyramidKV and BUZZ
# rows from before the attention-mask correction, because every other row in
# each of them was right and a wrong row is invisible beside eight correct
# ones. They come from one generator over one set of files, so the check is
# the gap matrix's: regenerate and compare the body cells.
#
# Cells are compared as text, not as numbers. A bold marker is a claim -- it
# says this is the best non-uncompressed score in the row -- and when BUZZ rose
# from 50 to 60 on QA-2 it became a joint best, so the marker had to move. A
# float comparison would have passed that silently. "--" compares as itself.
RULER_SETS = [
    # Table 10 and 11 are this model and condition alone. The other four files
    # are what make the generator emit the two supplementary tables as well:
    # tab:rulercond needs both query-visibility conditions, tab:rulermodel
    # needs a second model family.
    "results/ruler-llama-8b-4k-qhidden-part1/results.jsonl",
    "results/ruler-llama-8b-4k-qhidden-part2/results.jsonl",
    "results/ruler-llama-8b-4k-qvisible/results.jsonl",
    "results/ruler-llama-8b-4k-qvisible-baseline-only/results.jsonl",
    "results/ruler-qwen-3b-4k-qhidden/results.jsonl",
    "results/ruler-qwen-3b-4k-qvisible/results.jsonl",
]

# Meta-Llama-3.2-3B is deliberately absent. It was run at this length in both
# conditions, but adding it gives tab:rulermodel a third model group, and the
# point of that table is a change of architecture and tokeniser rather than a
# change of scale within one family. Its cells live in tab:rulerci-llama323b-4k.

# Table 10 carries one row that the six files above cannot produce: KIVI at the
# published group size. It is a separate run, and the generator keys its merge
# on (model, config, condition, task, method, ratio, trial) without the group
# size, so adding that file to the list would overwrite the ungrouped KIVI row
# rather than add a second one. It is regenerated in its own pass instead, and
# the uncompressed control is compared across the two passes, since a row from
# a different run only belongs in the table if the control reproduces.
RULER_GROUPED = "results/ruler-llama-8b-4k-qhidden-kivigroup32-fixed/results.jsonl"
GROUPED_ROW = "kivi (grouped, g=32)"
GROUPED_SRC = "kivi (ungrouped)"
ANCHOR_ROW = "full cache (no compression)"

# paper label -> (document, label the generator emits)
RULER_TABLES = [
    ("tab:ruler", MAIN, "tab:ruler4k"),
    ("tab:rulertask", MAIN, "tab:rulertask4k"),
    ("tab:rulermodel", SUPP, "tab:rulermodel4k"),
    ("tab:rulercond", SUPP, "tab:rulercond4k"),
]

BOLD = re.compile(r"\\textbf\{([^{}]*)\}")
NUMERIC = re.compile(r"[-+*]?\d")


def cellnorm(c):
    """A cell reduced to value plus bold flag, with citations dropped."""
    c = re.sub(r"\\cite\{[^}]*\}", "", c)
    c = BOLD.sub(r"*\1", c)
    c = c.replace("{,}", "").replace("\\%", "%").replace("$", "")
    return re.sub(r"\s+", "", c)


def plain_rows(text):
    """row label -> [cell text] for the body of a plain-number table."""
    out = {}
    for line in text.split("\n"):
        s = line.strip()
        if "&" not in s or not s.endswith("\\\\") or s.startswith("%"):
            continue
        cells = [c.strip() for c in s[:-2].split("&")]
        label = norm(cells[0])
        body = [cellnorm(c) for c in cells[1:]]
        # A header row has no label (the budget row) or no number (the row of
        # model names). Neither is a measurement.
        if not label or not any(NUMERIC.match(c) for c in body):
            continue
        out[label] = body
    return out


def _regen(root, paths):
    import subprocess
    return subprocess.run(
        [sys.executable, "-I", os.path.join(root, "analysis", "make_ruler_table.py")]
        + list(paths), cwd=root, capture_output=True, text=True)


def check_ruler_tables():
    root = os.path.dirname(REPORTS)
    need = RULER_SETS + [RULER_GROUPED]
    missing = [p for p in need if not os.path.exists(os.path.join(root, p))]
    if missing:
        for p in missing:
            print("  %-30s RESULT SET MISSING (%s)" % ("tab:ruler*", p))
        return len(missing), 0
    gen = _regen(root, RULER_SETS)
    if gen.returncode:
        print("  %-30s GENERATOR FAILED: %s"
              % ("tab:ruler*", gen.stderr.strip().split("\n")[-1:]))
        return 1, 0

    bad = total = 0

    # The grouped pass, and the control that licenses putting its row in a
    # table built from different files.
    grouped = _regen(root, [RULER_GROUPED])
    if grouped.returncode:
        print("  %-30s GROUPED GENERATOR FAILED" % "tab:ruler")
        bad += 1
        gmade = {}
    else:
        gmade = plain_rows(block_in(grouped.stdout, "tab:ruler4k"))
        main = plain_rows(block_in(gen.stdout, "tab:ruler4k"))
        if gmade.get(ANCHOR_ROW) != main.get(ANCHOR_ROW):
            bad += 1
            print("  tab:ruler / %s: the grouped run's control reads %s against "
                  "%s in the run the rest of the table comes from"
                  % (ANCHOR_ROW, gmade.get(ANCHOR_ROW), main.get(ANCHOR_ROW)))
        if GROUPED_SRC in gmade:
            gmade[GROUPED_ROW] = gmade.pop(GROUPED_SRC)
    for label, doc, genlabel in RULER_TABLES:
        try:
            made = plain_rows(block_in(gen.stdout, genlabel))
        except ValueError:
            print("  %-30s NOT EMITTED (%s)" % (label, genlabel))
            bad += 1
            continue
        if label == "tab:ruler" and GROUPED_ROW in gmade:
            made[GROUPED_ROW] = gmade[GROUPED_ROW]
        paper = plain_rows(table_block(doc, label))
        n_here = n_bad = 0
        for row, cells in paper.items():
            if row not in made:
                print("  %s / %s: not in the regenerated table" % (label, row))
                bad += 1
                n_bad += 1
                continue
            ref = made[row]
            for j, c in enumerate(cells):
                total += 1
                n_here += 1
                if j >= len(ref) or c != ref[j]:
                    n_bad += 1
                    bad += 1
                    print("  %s / %s / column %d: table %s, regenerated %s"
                          % (label, row, j + 1, c,
                             ref[j] if j < len(ref) else "(absent)"))
        print("  %-30s %3d cells  %s"
              % (label, n_here, "ok" if not n_bad else "MISMATCH"))
    return bad, total


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)

    bad = total = 0
    for label, doc, stem, cols in TABLES:
        rpath = os.path.join(REPORTS, "ci_report_%s.txt" % stem)
        if not os.path.exists(rpath):
            print("  %-30s REPORT MISSING (%s)" % (label, rpath))
            bad += 1
            continue
        want = rows_with_cells(io.open(rpath, encoding="utf-8").read())
        got = rows_with_cells(table_block(doc, label))
        miss = [r for r in got if r not in want]
        n_cell = n_bad = 0
        for row, cells in got.items():
            if row not in want:
                continue
            ref = want[row]
            if cols is not None:
                ref = [ref[k] for k in cols if k < len(ref)]
            for j, c in enumerate(cells):
                n_cell += 1
                total += 1
                if j >= len(ref) or any(abs(a - b) > 0.05 for a, b in zip(c, ref[j])):
                    n_bad += 1
                    bad += 1
                    print("  %s / %s / column %d: table %s, report %s"
                          % (label, row, j + 1, c,
                             ref[j] if j < len(ref) else "(absent)"))
        flag = "ok" if not n_bad and not miss else "MISMATCH"
        extra = (", %d row(s) not in the report: %s" % (len(miss), miss)) if miss else ""
        if miss:
            bad += len(miss)
        print("  %-30s %3d cells  %s%s" % (label, n_cell, flag, extra))

    gbad, gn = check_gap_matrix(args.show)
    bad += gbad
    total += gn
    pbad, pn = check_point_tables()
    bad += pbad
    total += pn
    rbad, rn = check_ruler_tables()
    bad += rbad
    total += rn
    for fn in (check_reuse_deltas, check_bestofpool):
        fbad, fn_n = fn()
        bad += fbad
        total += fn_n
    print("\n%d measurement cells checked, %d disagreement(s)" % (total, bad))
    if bad and not args.show:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
