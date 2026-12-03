r"""Count the corpus from the bibliography and the comparison tables, and check
every sentence in the two documents that states one of those counts.

    python check_counts.py            # report, exit 1 if a stated count is wrong
    python check_counts.py --show     # report only, always exit 0

Why this exists. The corpus figures are interlocked: the total, the number
placed in the comparison tables, the split of that number into methods,
evaluation studies and serving systems, the provenance split across retrieval
passes, and the "counts only what shrinks the cache" variant. They appear in the
abstract, the contributions list, Section 2.1 and Table 1, and a row added to
any comparison table invalidates several of them at once. Deriving them from the
tables is the only way to keep them true.

A row is identified by the first \cite key on its line, which is how every row in
these four tables names the work it describes.
"""
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.environ.get("KAIS_TEX_DIR", HERE)
MAIN = os.path.join(DOCS, "kais-survey.tex")
SUPP = os.path.join(DOCS, "supplementary.tex")
BIB = os.path.join(DOCS, "references.bib")

# The two works in the method tables that evaluate compression rather than
# propose it. Named here because nothing in the row marks them.
STUDIES = {"dai2025seper", "huang2026diffusion"}

# Rows of the serving table that compress, and so are counted as methods.
SERVING_COMPRESSES = {"hu2026ziprl", "du2026c2kv"}

# Methods that reduce what attention reads per query rather than what is stored.
NO_SHRINK = {"tang2024quest", "chen2026retroinfer", "liu2025retrievalattention",
             "makri2026numcache", "feng2026lshkv", "lee2024infinigen"}

# The ten found by the targeted check described in Section 2.1.
TARGETED = {"kim2025kvzip", "yang2024mikv", "he2024zipcache", "liu2024cachegen",
            "lee2024infinigen", "tang2025razorattention", "adnan2024keyformer",
            "qin2025cake", "liu2025chunkkv", "eyuboglu2026cartridges"}


def read(path):
    return io.open(path, encoding="utf-8").read()


def rows(src, label):
    """The cite keys of the body rows of the table carrying `label`."""
    i = src.index("\\label{%s}" % label)
    start = src.rindex("\\begin{", 0, i)
    end_token = "\\end{longtable}" if "longtable" in src[start:start + 300] else "\\end{table}"
    body = src[start:src.index(end_token, i)]
    out = []
    for line in body.split("\n"):
        line = line.strip()
        if "&" not in line or "\\\\" not in line or line.startswith("%"):
            continue
        if re.match(r"^(Method|Policy|System|Gap|Category)\s*&", line):
            continue
        m = re.search(r"\\cite\{([^},]+)", line)
        if m:
            out.append(m.group(1))
    return out


def stated(src, pattern):
    """Every integer captured by `pattern` in `src`."""
    return [int(m.group(1)) for m in re.finditer(pattern, src)]


def main(argv):
    show_only = "--show" in argv
    main_src, supp_src, bib = read(MAIN), read(SUPP), read(BIB)

    unified = rows(main_src, "tab:unified")
    unifiedkv = rows(main_src, "tab:unifiedkv")
    unifiedkv2 = rows(supp_src, "tab:unifiedkv2")
    serving = rows(supp_src, "tab:serving")

    table_rows = unified + unifiedkv + unifiedkv2
    studies = [k for k in table_rows if k in STUDIES]
    methods = [k for k in table_rows if k not in STUDIES] + sorted(SERVING_COMPRESSES)
    non_compressing = [k for k in serving if k not in SERVING_COMPRESSES]

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    # A preprint is an entry whose journal field names a preprint server rather
    # than a venue ("arXiv preprint", "Preprints"); everything else names one.
    preprints = len([1 for body in re.findall(r"@\w+\{[^,]+,(.*?)\n\}", bib, re.S)
                     if re.search(r"journal\s*=\s*[{\"][^}\"]*preprint", body, re.I)])
    venued = len(bib_keys) - preprints
    in_tables = len(methods) + len(studies) + len(non_compressing)

    derived = {
        "total references": len(bib_keys),
        "in the comparison tables": in_tables,
        "proposing a compression method": len(methods),
        "evaluating rather than proposing": len(studies),
        "serving systems that do not compress": len(non_compressing),
        "background and context": len(bib_keys) - in_tables,
        "methods that shrink the stored cache": len(methods) - len([k for k in methods if k in NO_SHRINK]),
        "from the targeted check": len([k for k in methods if k in TARGETED]),
        "peer-reviewed venue named": venued,
        "preprint, no published version": preprints,
    }
    print("Derived from the tables and the bibliography")
    for k, v in derived.items():
        print("  %-38s %d" % (k, v))
    print("  %-38s %d / %d / %d" % ("rows: unified / unifiedkv / S15",
                                    len(unified), len(unifiedkv), len(unifiedkv2)))

    dupes = [k for k in table_rows if table_rows.count(k) > 1]
    if dupes:
        print("\n  DUPLICATE ROWS: %s" % sorted(set(dupes)))
    missing = [k for k in table_rows + serving if k not in bib_keys]
    if missing:
        print("\n  ROWS CITING A KEY NOT IN THE BIB: %s" % sorted(set(missing)))

    checks = [
        ("Table 1, total", main_src, r"Total references analysed & (\d+)", derived["total references"]),
        ("Table 1, in tables", main_src, r"in the comparison tables & (\d+)", derived["in the comparison tables"]),
        ("Table 1, methods", main_src, r"proposing a compression method & (\d+)", derived["proposing a compression method"]),
        ("Table 1, studies", main_src, r"evaluating rather than proposing one & (\d+)", derived["evaluating rather than proposing"]),
        ("Table 1, serving", main_src, r"serving or agent-context systems & (\d+)", derived["serving systems that do not compress"]),
        ("Table 1, background", main_src, r"background and context & (\d+)", derived["background and context"]),
        ("abstract, methods", main_src, r"organising (\d+)[\w\s-]{0,60}?methods along", derived["proposing a compression method"]),
        ("contributions, methods", main_src, r"A comparison of (\d+) compression methods", derived["proposing a compression method"]),
        ("2.1, corpus total", main_src, r"corpus contains (\d+) references", derived["total references"]),
        ("2.1, decomposition", main_src, r"(\d+) propose a context-compression method", derived["proposing a compression method"]),
        ("Table 1, peer-reviewed", main_src, r"Peer-reviewed venue named & (\d+)", derived["peer-reviewed venue named"]),
        ("Table 1, preprints", main_src, r"Preprint with no published version & (\d+)", derived["preprint, no published version"]),
        ("2.1, quality para total", main_src, r"Of the (\d+) references", derived["total references"]),
        ("2.1, quality para venued", main_src, r"(\d+) name a peer-reviewed venue", derived["peer-reviewed venue named"]),
        ("2.1, quality para preprints", main_src, r"and (\d+) are preprints", derived["preprint, no published version"]),
        ("2.1, shrink variant", main_src, r"should read the figure as (\d+)", derived["methods that shrink the stored cache"]),
    ]
    bad = 0
    print("\nStated in the text")
    for name, src, pat, want in checks:
        got = stated(src, pat)
        if not got:
            print("  %-26s NOT FOUND  (pattern %s)" % (name, pat))
            bad += 1
        elif any(g != want for g in got):
            print("  %-26s says %s, derived %d  <-- WRONG" % (name, got, want))
            bad += 1
        else:
            print("  %-26s %d  ok" % (name, got[0]))

    if bad and not show_only:
        print("\n%d stated count(s) disagree with the tables." % bad)
        return 1
    print("\nall stated counts agree with the tables" if not bad else "")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
