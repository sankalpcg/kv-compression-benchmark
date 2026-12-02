r"""What a policy does wrong when it loses a sparse identifier.

    python analysis/failure_modes.py > reports/ci_report_failuremodes.txt

Why this exists. RQ3 asks what failure modes cause compression to discard sparse
but critical information: numbers, dates, identifiers, named entities. Until now
the review answered it by reading mechanisms, which is an argument and not a
measurement, and said so. It is measurable from records already on disk. RULER's
needle-in-a-haystack tasks hide magic numbers and uuids in filler prose and ask
for one of them back, so every wrong answer on those tasks is a lost identifier
whose shape can be classified.

The haystack is not stored in the result rows, only the answer and the first 160
characters of the generation, so the samples are regenerated from the same
dataset, config and sample count the run used. Regeneration is checked against
the recorded answers before anything is classified: if a single row's recorded
answer disagrees with the regenerated sample's, the set is dropped rather than
classified against the wrong document.

The classes, in the order they are tested:

  partial          the row scored between zero and one. Two of these tasks ask
                   for several values and score the fraction found, so a row
                   that recovered some of them is neither right nor a clean
                   loss, and counting it as a loss overstates failure
  abstained        the model reports the fact is not in the text
  corrupted        the closest identifier it returns matches one of the answers
                   on at least 0.7 of an edit ratio without equalling it: a
                   digit or two wrong, a truncated uuid
  wrong type       it returns no token of the answer's kind at all, for example
                   prose where a uuid was asked for
  invented         it returns an identifier of the right kind that appears
                   nowhere in the document
  other            it returns an identifier that IS in the document but is not
                   an answer: another needle's value, or a number from the
                   filler

Two earlier versions of this script were wrong in ways worth recording. The
first counted every row below a score of one as a loss, which put 391 of 4,000
partial-credit rows from the multi-value and multi-query tasks into the failure
classes. The second reported an "other needle" rate over all eight tasks, where
only the three multi-key tasks can produce one: the single-needle tasks hide
one needle and the multi-value and multi-query tasks ask for every needle they
hide, so five of the eight contribute structural zeros and the pooled rate is
a rate over the wrong denominator. The multi-key rate is now reported on its
own denominator, separately from the table.

Scope, stated plainly because RQ3's wording is broader than what RULER supplies.
Numbers and uuids are measured here. Dates and named entities are not: RULER
hides neither, so this measures two of the four kinds RQ3 names and the other
two remain argued from mechanism rather than measured.
"""
import collections
import difflib
import io
import json
import os
import re
import sys
try:
    from ragged_note import banner as _ragged_banner
except ImportError:
    from analysis.ragged_note import banner as _ragged_banner

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)

# Only the needle tasks carry a sparse identifier as the answer. vt's answers are
# letter chains and cwe/fwe's are words drawn from the filler itself, so a wrong
# answer there is not a lost identifier and would dilute the classification.
_MULTIKEY_TASKS = ("niah_multikey_1", "niah_multikey_2", "niah_multikey_3")

NEEDLE_TASKS = ("niah_single_1", "niah_single_2", "niah_single_3",
                "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
                "niah_multivalue", "niah_multiquery")

# Result sets to classify: one per (model, length) at the headline budget, plus
# the two conditions at 8k so the gap's failure modes can be compared. Each set
# carries the repo and schema its run used, because the 32k arm is not served by
# the same dataset: RULER's published configs stop at 16,384, so that arm reads a
# separately tokenised 32,768 build whose rows are one blob rather than columns.
SETS = [
    ("Llama-3.1-8B 8k qhidden",  "ruler-llama-8b-8k-qhidden-b20",
     "simonjegou/ruler", "auto"),
    ("Llama-3.1-8B 8k qvisible", "ruler-llama-8b-8k-qvisible",
     "simonjegou/ruler", "auto"),
    ("Llama-3.1-8B 16k qhidden", "ruler-llama-8b-16k-qhidden-b20",
     "simonjegou/ruler", "auto"),
    ("Llama-3.1-8B 32k qhidden", "ruler-llama-8b-32k-qhidden",
     "SaylorTwift/RULER-32768-llama-3.2-tokenizer", "blob"),
    ("Llama-3.2-3B 4k qhidden",  "ruler-llama-3b-4k-qhidden-b20-n50",
     "simonjegou/ruler", "auto"),
]

_ABSTAIN = re.compile(
    r"\b(not (actually |explicitly |directly )?(present|mentioned|stated|given|"
    r"provided|found|listed|specified|in the (text|passage|document))|"
    r"no (magic |special )?(number|uuid|value)s? (is |are )?(present|mentioned)|"
    r"cannot (be )?(found|determined)|does not (contain|mention|appear)|"
    r"there is no|unable to find|i (do not|don't) (see|find))", re.I)

_NUM = re.compile(r"\b\d{5,}\b")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_UUIDISH = re.compile(r"\b[0-9a-f]{4,}-[0-9a-f-]{4,}\b", re.I)


def refuse_unusable(stems):
    """Stop if any named set is marked unusable in results/index.json.

    Nothing in a result row says the run that produced it was disowned, so this
    reads the flag that does. The article's data-availability statement names
    two such sets.
    """
    idx = json.loads(io.open(os.path.join(RESULTS, "index.json"),
                             encoding="utf-8").read())
    bad = [t for t in stems if idx.get(t, {}).get("usable") is False]
    if bad:
        raise SystemExit("refusing to classify sets marked unusable in "
                         "index.json: %s" % ", ".join(bad))


def tokens_of_kind(text, answer):
    """The candidate identifiers in `text`, of the same kind as `answer`."""
    if _UUID.match(answer) or "-" in answer:
        return _UUIDISH.findall(text)
    return _NUM.findall(text)


def classify(output, answers, needle_values, haystack):
    """The class of one generation that did not score a clean one."""
    out = (output or "").strip()
    if not out:
        return "abstained"
    if _ABSTAIN.search(out):
        return "abstained"
    cands = tokens_of_kind(out, answers[0])
    if not cands:
        return "wrong type"
    aset = {a.lower() for a in answers}
    cands = [c for c in cands if c.lower() not in aset]
    if not cands:
        # Every identifier it returned is an answer, yet it did not score one:
        # the scorer wants all of them and this row is short of that.
        return "other"
    # Close to a right answer, measured against all of them rather than the
    # first: the multi-value tasks have several and returning the third is not
    # the same kind of error as returning a corrupted first.
    best = 0.0
    for c in cands:
        for a in answers:
            r = difflib.SequenceMatcher(None, c.lower(), str(a).lower()).ratio()
            best = max(best, r)
    if best >= 0.7:
        return "corrupted"
    low = haystack.lower()
    if any(c.lower() in low for c in cands):
        return "other"
    return "invented"


def main(argv):
    import kv_bench as kb
    from transformers import AutoTokenizer

    out = sys.stdout
    _ragged_banner(out, arm="eager")
    out.write("# What a wrong answer looks like on RULER's needle tasks\n")
    out.write("# correct | partial | abstained | corrupted | wrong type | "
              "invented | other\n")
    out.write("# 'partial' is 0 < score < 1, which only the multi-value and "
              "multi-query tasks\n# can produce. 'invented' is an identifier of "
              "the right kind that is nowhere in\n# the document; 'other' is one "
              "that is in it but is not an answer.\n")
    out.write("# The share of wrong answers that is ANOTHER NEEDLE is reported "
              "separately, over\n# the three multi-key tasks alone, because the "
              "other five hide no unasked needle.\n\n")

    refuse_unusable([stem for _l, stem, _r, _s in SETS])

    CLS = ["correct", "partial", "abstained", "corrupted", "wrong type",
           "invented", "other"]
    tok_cache = {}
    for label, stem, repo, schema in SETS:
        path = os.path.join(RESULTS, stem, "results.jsonl")
        if not os.path.exists(path):
            out.write("%-26s SET MISSING\n" % label)
            continue
        rows = [json.loads(l) for l in io.open(path, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r["task"] in NEEDLE_TASKS]
        if not rows:
            out.write("%-26s no needle-task rows\n" % label)
            continue
        model = rows[0]["model"]
        cfg = str(rows[0]["ruler_config"])
        n_samples = 1 + max(r["trial"] for r in rows)

        if model not in tok_cache:
            tok_cache[model] = AutoTokenizer.from_pretrained(model)
        kb.RULER_CONFIG = cfg
        kb.RULER_REPO = repo
        kb.RULER_SCHEMA = schema
        kb.RULER_SAMPLES = n_samples
        kb.RULER_TASKS = list(NEEDLE_TASKS)
        kb.RULER_TRUNC = 0
        samples = {(s["task"], s["index"]): s for s in kb.ruler_load(tok_cache[model])}

        bad = 0
        for r in rows:
            smp = samples.get((r["task"], r["trial"]))
            if smp is None or " | ".join(map(str, smp["answers"]))[:120] != r["answer"]:
                bad += 1
        if bad:
            out.write("%-26s REGENERATION MISMATCH on %d of %d rows -- "
                      "not classified\n" % (label, bad, len(rows)))
            continue

        needles = {k: {v for _k, v in kb._NEEDLE.findall(v["context"])}
                   for k, v in samples.items()}

        tally = collections.defaultdict(collections.Counter)
        totals = collections.Counter()
        mk_tally = collections.defaultdict(collections.Counter)   # multikey only
        for r in rows:
            m = r["method"]
            totals[m] += 1
            smp = samples[(r["task"], r["trial"])]
            key = (r["task"], r["trial"])
            if r["score"] >= 0.999:
                cls = "correct"
            elif r["score"] > 0.001:
                cls = "partial"
            else:
                cls = classify(r["output"], smp["answers"], needles[key],
                               smp["context"])
            tally[m][cls] += 1
            if r["task"] in _MULTIKEY_TASKS:
                mk_tally[m]["n"] += 1
                if cls == "correct":
                    mk_tally[m]["correct"] += 1
                else:
                    mk_tally[m]["wrong"] += 1
                    # Was the identifier it returned one of this haystack's
                    # other needles, as opposed to filler or invention?
                    cands = tokens_of_kind(r["output"] or "", smp["answers"][0])
                    aset = {a.lower() for a in smp["answers"]}
                    nset = {v.lower() for v in needles[key]}
                    if any(c.lower() in nset and c.lower() not in aset
                           for c in cands):
                        mk_tally[m]["other needle"] += 1

        out.write("## %s  (%s, %s tokens, %d needle rows, %d trials/task)\n"
                  % (label, model.split("/")[-1], cfg, len(rows), n_samples))
        out.write("%-14s %8s %8s %10s %10s %11s %9s %7s\n"
                  % ("method", "correct", "partial", "abstained", "corrupted",
                     "wrong type", "invented", "other"))
        for m in sorted(tally, key=lambda x: (x != "full", x)):
            n = totals[m]
            out.write("%-14s" % m)
            for c in CLS:
                w = {"correct": 8, "partial": 8, "abstained": 10,
                     "corrupted": 10, "wrong type": 11, "invented": 9,
                     "other": 7}[c]
                out.write(" %*.1f" % (w, 100.0 * tally[m][c] / n))
            out.write("   (n=%d)\n" % n)

        out.write("\n# Another needle, over the three multi-key tasks only "
                  "(the only ones that hide an\n# unasked needle). Share of "
                  "that subset's WRONG rows that returned one:\n")
        for m in sorted(mk_tally, key=lambda x: (x != "full", x)):
            t = mk_tally[m]
            if t["wrong"]:
                out.write("%-14s %5.1f%% of %d wrong rows  (%d of %d multi-key "
                          "rows were wrong)\n"
                          % (m, 100.0 * t["other needle"] / t["wrong"],
                             t["wrong"], t["wrong"], t["n"]))
            else:
                out.write("%-14s  no wrong rows among %d\n" % (m, t["n"]))
        out.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
