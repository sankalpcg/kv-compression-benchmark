"""The prompt-compression path: wiring, guards and bookkeeping.

Does not download a compressor. It substitutes a stub that shortens text
deterministically, which is enough to check that compress_prompts() rewrites
the right field, records the realised rate, and survives a failure.
"""
import os, sys, types
os.environ.setdefault("DEVICE", "cpu")
os.environ["PROMPT_COMPRESS"] = "llmlingua2"
os.environ["PROMPT_RATE"] = "0.25"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kv_bench as K

fail = []

if K.PROMPT_COMPRESS != "llmlingua2" or abs(K.PROMPT_RATE - 0.25) > 1e-9:
    fail.append("env knobs not picked up: %r %r" % (K.PROMPT_COMPRESS, K.PROMPT_RATE))


class StubTok(object):
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


class StubCompressor(object):
    """Keeps the first quarter of the words, and fails on one task on purpose."""
    def __init__(self, *a, **k):
        self.tokenizer = StubTok()

    def compress_prompt(self, ctx, **kw):
        text = ctx[0]
        if "EXPLODE" in text:
            raise RuntimeError("compressor blew up")
        words = text.split()
        return {"compressed_prompt": " ".join(words[: max(1, len(words) // 4)])}


fake = types.ModuleType("llmlingua")
fake.PromptCompressor = StubCompressor
sys.modules["llmlingua"] = fake

samples = [dict(task="qa_1", index=0, context=" ".join("w%d" % i for i in range(100)),
                question="q?", answer_prefix="A:", answers=["x"], max_new=8),
           dict(task="qa_1", index=1, context="EXPLODE " + " ".join("w%d" % i for i in range(99)),
                question="q?", answer_prefix="A:", answers=["x"], max_new=8)]
orig1 = samples[1]["context"]
# One failure in two is 50 per cent, over the default PROMPT_MAX_FAIL of 10, so
# the per-sample tolerance is exercised with the limit raised and the limit
# itself is checked below.
K.PROMPT_MAX_FAIL = 1.0
K.compress_prompts(samples)

# the healthy sample is compressed and its bookkeeping is right
if len(samples[0]["context"].split()) != 25:
    fail.append("expected 25 words kept, got %d" % len(samples[0]["context"].split()))
if samples[0]["orig_ctx_tokens"] != 100 or samples[0]["kept_ctx_tokens"] != 25:
    fail.append("token bookkeeping wrong: %r" % samples[0])

# the failing sample is left ALONE, not silently shortened
if samples[1]["context"] != orig1:
    fail.append("a compressor failure must leave the context untouched")
if samples[1]["orig_ctx_tokens"] != samples[1]["kept_ctx_tokens"]:
    fail.append("a failed sample should record rate 1.0, got %d/%d"
                % (samples[1]["kept_ctx_tokens"], samples[1]["orig_ctx_tokens"]))

# a compressor that fails on most of the set is refused, not carried on with
K.PROMPT_MAX_FAIL = 0.1
allbad = [dict(task="qa_1", index=i, context="EXPLODE a b c d", question="q?",
               answer_prefix="A:", answers=["x"], max_new=8) for i in range(4)]
try:
    K.compress_prompts(allbad)
    fail.append("4 of 4 compressor failures were accepted")
except SystemExit:
    pass

# none is a no-op that touches nothing
K.PROMPT_COMPRESS = "none"
untouched = [dict(task="t", index=0, context="a b c", question="q")]
K.compress_prompts(untouched)
if untouched[0] != dict(task="t", index=0, context="a b c", question="q"):
    fail.append("PROMPT_COMPRESS=none must not modify samples")

if fail:
    print("FAIL (%d)" % len(fail))
    for f in fail:
        print(" -", f)
    raise SystemExit(1)
print("ok: compression rewrites context, records the realised rate, and a failure "
      "leaves the sample uncompressed rather than short")
