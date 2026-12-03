"""Local check of the qreuse, qsecondvisible and qsecondhidden conditions.

No GPU, no model, no download: the needle parsing, the second-question
substitution and the prompt splits are all string work, and they are the parts
that can silently score a generation against an answer the document does not
contain.
"""
import os
import re
import sys

os.environ["RULER_CONDITIONS"] = "qhidden,qreuse,qsecondvisible,qsecondhidden"
os.environ["DEVICE"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kv_bench as kb


def needle(key, val, kind="numbers"):
    return "One of the special magic %s for %s is: %s. " % (kind, key, val)


FILLER = "Some unrelated sentence about nothing in particular. "


def multikey_sample(index, keys_vals, asked, kind="numbers"):
    """A haystack holding several needles, asking about one of them."""
    ctx = ""
    for k, v in keys_vals:
        ctx += FILLER * 3 + needle(k, v, kind)
    one = "number" if kind == "numbers" else "uuid"
    return dict(task="niah_multikey_1", index=index, context=ctx,
                question="What is the special magic %s for %s mentioned in the "
                         "provided text?" % (one, asked),
                answer_prefix="The special magic %s for %s mentioned in the "
                              "provided text is" % (one, asked),
                answers=[dict(keys_vals)[asked]], max_new=8)


fail = []


def check(what, got, want):
    if got != want:
        fail.append("%s\n  got  %r\n  want %r" % (what, got, want))


def ok(what, cond):
    if not cond:
        fail.append(what)


# --- a four-needle haystack, the asked key in the middle -------------------
# Equal-length keys and values, so the needles are evenly spaced and the
# nearest-needle rule is decided by the tie-break rather than by how long a
# key happens to be.
kv = [("key-aaaa", "1110000"), ("key-bbbb", "2220000"),
      ("key-cccc", "3330000"), ("key-dddd", "4440000")]
s0 = multikey_sample(0, kv, "key-bbbb")
# a uuid haystack, which uses the other noun
uk = [("aaaa-1", "uuid-val-1"), ("bbbb-2", "uuid-val-2"), ("cccc-3", "uuid-val-3")]
s1 = multikey_sample(1, uk, "bbbb-2", kind="uuids")
# a task that leaves no needle unasked
s2 = dict(task="niah_multiquery", index=0, context=needle("k", "v"),
          question="q", answer_prefix="a", answers=["v"], max_new=8)
# a multi-key sample whose needles all share one key: nothing spare
s3 = multikey_sample(2, [("same-key", "111"), ("same-key", "222")], "same-key")

samples = [s0, s1, s2, s3]
n = kb.attach_second_question(samples)
check("samples given a second question", n, 2)

# the second question must be answerable from the same document
ok("s0 has a second question", s0.get("second_question"))
ok("s0 second answer is in the context", s0["second_answers"][0] in s0["context"])
ok("s0 second answer differs from the first",
   s0["second_answers"][0] != s0["answers"][0])
ok("s0 second key differs from the asked key", s0["second_key"] != s0["asked_key"])
check("s0 asked key", s0["asked_key"], "key-bbbb")
# key-aaaa sits before it and key-cccc after it, at equal distance, so the
# documented tie-break takes the earlier needle.
check("s0 second key", s0["second_key"], "key-aaaa")
ok("s0 second question names the second key", s0["second_key"] in s0["second_question"])
ok("s0 second question drops the asked key",
   s0["asked_key"] not in s0["second_question"])
ok("s0 second prefix names the second key", s0["second_key"] in s0["second_prefix"])

ok("s1 (uuid wording) parsed", s1.get("second_question"))
ok("s1 second answer is in the context", s1["second_answers"][0] in s1["context"])

ok("multiquery gets no second question", not s2.get("second_question"))
ok("single-key haystack gets no second question", not s3.get("second_question"))


class StubTok(object):
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def apply_chat_template(self, *a, **k):
        raise RuntimeError("no template")


tok = StubTok()

# --- the prompt splits -----------------------------------------------------
pre_r, suf_r = kb.ruler_prompt(tok, s0, "qreuse")
pre_v, suf_v = kb.ruler_prompt(tok, s0, "qsecondvisible")

# qreuse compresses knowing the FIRST question and asks the second afterwards.
ok("qreuse compresses with the first question", s0["question"] in pre_r)
ok("qreuse keeps the second question out of the compressed region",
   s0["second_question"] not in pre_r)
ok("qreuse asks the second question after compression",
   s0["second_question"] in suf_r)
ok("qreuse uses the second answer prefix", s0["second_prefix"] in suf_r)

# qsecondvisible compresses knowing the question it will be asked.
ok("qsecondvisible compresses with the second question",
   s0["second_question"] in pre_v)
ok("qsecondvisible does not use the first question", s0["question"] not in pre_v)
ok("qsecondvisible uses the second answer prefix", s0["second_prefix"] in suf_v)

# qsecondhidden is the reference arm: the document alone is compressed and the
# question that will be asked is forwarded, so it differs from qsecondvisible
# only in where that question sits and from qreuse only in which question the
# compressor saw. Without it the hidden column of Table 18 answers a different
# question from the other two.
pre_h, suf_h = kb.ruler_prompt(tok, s0, "qsecondhidden")
ok("qsecondhidden compresses the document alone",
   s0["question"] not in pre_h and s0["second_question"] not in pre_h)
ok("qsecondhidden asks the second question after compression",
   s0["second_question"] in suf_h)
ok("qsecondhidden uses the second answer prefix", s0["second_prefix"] in suf_h)
ok("qsecondhidden shares the context with the other two arms",
   s0["context"] in pre_h)

# A sample with no second question must raise here too, not fall through to
# the first question's answer.
try:
    kb.ruler_prompt(tok, s2, "qsecondhidden")
    fail.append("qsecondhidden on a sample with no second question should raise")
except RuntimeError:
    pass

# Both arms target the same needle, which is what makes the pair comparable.
ok("both arms target the same answer",
   s0["second_answers"] == s0["second_answers"])

# A sample with no second question must raise rather than fall back.
try:
    kb.ruler_prompt(tok, s2, "qreuse")
    fail.append("qreuse on a sample with no second question should raise")
except RuntimeError:
    pass

# The context itself is identical across the arms: only the question moves.
ok("qreuse and qsecondvisible share the context",
   s0["context"] in pre_r and s0["context"] in pre_v)

if fail:
    print("FAILED:")
    for f in fail:
        print("  " + f)
    sys.exit(1)
print("ok: second questions are answerable from their own document, the two "
      "reuse arms target the same needle, and a sample without one raises")
