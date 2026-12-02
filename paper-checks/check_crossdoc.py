r"""Check that the numbers Online Resource 1 quotes for the main article resolve,
and that they still resolve to the SAME tables and sections they did last time.

    python check_crossdoc.py            # verify
    python check_crossdoc.py --accept   # record the current mapping as correct

Why the second mode exists. The supplement names main-article tables and
sections by number, not by \ref, because the two documents are compiled
separately. Those numbers shift whenever a table or section is inserted. The
first version of this script only asked whether a number pointed at SOME table
of the right kind, which it always does after a renumber, so inserting a table
moved two of the supplement's references onto the wrong tables and this script
reported OK twice. It now stores what each number resolved to and fails when
that changes, so a renumber has to be looked at rather than discovered later.
"""
import io, json, os, re, sys

BASE = os.environ.get("KAIS_TEX_DIR",
                      os.path.dirname(os.path.abspath(__file__)))
EXPECT = os.path.join(BASE, "crossdoc-expected.json")
ACCEPT = "--accept" in sys.argv[1:]

aux = io.open(os.path.join(BASE, "kais-survey.aux"),
              encoding="utf-8", errors="ignore").read()
LABELS = {m.group(1): m.group(2)
          for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux)}
sup = re.sub(r"\s+", " ",
             io.open(os.path.join(BASE, "supplementary.tex"), encoding="utf-8").read())

found, bad = {}, 0
for m in re.finditer(r"(Tables?|Sections?)~([0-9][0-9.]*)"
                     r"((?:,| and|~| )+[0-9][0-9.]*)*[^.;]{0,60}?main article", sup):
    frag = m.group(0)
    kind = "tab:" if frag.startswith("Table") else "sec"
    for n in re.findall(r"(?<![S\w.])([0-9][0-9.]*)", frag):
        # A number alone does not say what kind of thing it names, and equation
        # labels share the section numbering, so match on the label prefix
        # rather than on "not a table".
        want = ("tab:",) if kind == "tab:" else ("sec:", "subsec:", "subsubsec:")
        hit = [k for k, v in LABELS.items() if v == n and k.startswith(want)]
        if not hit:
            print("MISSING in main article: %s %s :: %s" % (kind, n, frag[:90]))
            bad += 1
            continue
        found.setdefault("%s%s" % (kind, n), sorted(hit)[0])
        print("ok %-6s %-4s -> %s" % (kind, n, sorted(hit)[0]))

if ACCEPT:
    io.open(EXPECT, "w", encoding="utf-8", newline="\n").write(
        json.dumps(found, indent=1, sort_keys=True) + "\n")
    print("\nrecorded %d mappings in %s" % (len(found), os.path.basename(EXPECT)))
    sys.exit(0)

if os.path.exists(EXPECT):
    prev = json.loads(io.open(EXPECT, encoding="utf-8").read())
    for key, label in sorted(prev.items()):
        now = found.get(key)
        if now is None:
            print("DROPPED: %s used to point at %s and is no longer quoted" % (key, label))
        elif now != label:
            print("MOVED: %s pointed at %s and now points at %s -- the supplement's "
                  "wording almost certainly still means %s" % (key, label, now, label))
            bad += 1
    for key, label in sorted(found.items()):
        if key not in prev:
            print("NEW: %s -> %s (run --accept once it is checked)" % (key, label))
else:
    print("\nno %s yet; run with --accept to record the current mapping"
          % os.path.basename(EXPECT))

print("FAIL" if bad else "OK: every cross-document number resolves, to the same targets as before")
sys.exit(1 if bad else 0)
