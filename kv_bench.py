"""KV-cache compression benchmark harness.

Compares cache-eviction policies on a common footing: one model, one benchmark,
one budget definition, one decode loop. It measures accuracy retention against
compression ratio and nothing else. Throughput and latency are hardware-bound
and are not reported.

How it works: run prefill, slice the resulting KV cache, decode manually. The
selection itself touches nothing inside the model, so it runs on any HF causal
LM and behaves the same on CPU and GPU. The eviction signals come from a chunked
prefill, reduced to column sums as each chunk is processed so the full
[B,H,Q,K] tensor is never held.

One exception, and it is load-bearing: a policy that keeps a different number of
entries per layer leaves a RAGGED cache, and transformers builds one shared
attention mask sized from layer 0. install_ragged_mask_patch() therefore wraps
every attention forward to resize that mask to the layer's own width. PyramidKV
and BUZZ both produce ragged caches. The wrapper is installed only for models
whose layers it recognises, and build_model() refuses to run a ragged policy if
it did not install on every layer -- an unpatched layer is a wrong mask, which
on some versions is a shape error and on others is silent.

Deviations from the original papers, which belong beside any number this
produces:

1. Eviction happens once, after prefill. H2O and TOVA also evict during
   generation in their papers, so they are measured here as importance signals
   rather than as the generation-time algorithms described.
2. Retained keys keep their original RoPE phase and generated tokens continue
   from the compressed length. Every method is treated the same way.
3. Scores are averaged over heads, which puts head-wise allocation (Ada-KV,
   DuoAttention) out of scope.

Results append to RESULTS_PATH as JSON lines and completed runs are skipped, so
a killed session resumes where it stopped.

    MODEL=Qwen/Qwen2.5-0.5B-Instruct DEVICE=cpu CTX=1024 python kv_bench.py
"""

import os, sys, json, math, re, time, random, itertools, gc

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# Config. Every value below can be set from the environment.
MODEL        = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DEVICE       = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
DTYPE        = torch.float16 if DEVICE == "cuda" else torch.float32
CTX          = int(os.environ.get("CTX", 1024))      # haystack length in tokens
CHUNK        = int(os.environ.get("CHUNK", 256))     # prefill chunk for attention
OBS_WINDOW   = int(os.environ.get("OBS_WINDOW", 32)) # SnapKV observation window
RECENT       = int(os.environ.get("RECENT", 32))     # always-kept recent tokens
SINK         = int(os.environ.get("SINK", 4))        # always-kept attention sinks
MAX_NEW      = int(os.environ.get("MAX_NEW", 24))
SEED         = int(os.environ.get("SEED", 0))
OUTDIR       = os.environ.get("OUTDIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
RESULTS_PATH = os.path.join(OUTDIR, "kv_bench_results.jsonl")

METHODS = os.environ.get(
    "METHODS", "full,streamingllm,h2o,snapkv,pyramidkv,keydiff").split(",")
RATIOS  = [float(x) for x in
           os.environ.get("RATIOS", "1.0,0.5,0.3,0.2,0.1").split(",")]
DEPTHS  = [float(x) for x in
           os.environ.get("DEPTHS", "0.0,0.25,0.5,0.75,1.0").split(",")]
N_TRIALS = int(os.environ.get("N_TRIALS", 3))  # distinct needles per cell

# Decoy facts sharing the needle's surface form. At 0 the needle is the only
# distinctive span in the document, which favours a distinctiveness signal.
DISTRACTORS = int(os.environ.get("DISTRACTORS", 0))

# Structure of the filler text, as opposed to how much of it there is.
#   plain  filler sampled with replacement from ten sentences, one fact form.
#   rich   filler sampled without replacement, fact surface form drawn at random.
# The decoy count is the same in both. plain reproduces the original haystack
# exactly, including the sequence of calls made on rng.
HAYSTACK = os.environ.get("HAYSTACK", "plain")
if HAYSTACK not in ("plain", "rich"):
    raise SystemExit("HAYSTACK must be 'plain' or 'rich', not %r" % HAYSTACK)

# Experimental conditions, see make_sample().
#   qlast  question after the document, so attention-window policies see it.
#   qfirst question before the document, so the same policies cannot.
#   reuse  compress while asking about needle A, then ask about needle B.
CONDITIONS = os.environ.get("CONDITIONS", "qlast").split(",")

# Bit width used by the quantisation family, derived from the memory ratio so
# that a quantised row and an eviction row at the same `ratio` cost the same.
QUANT_MIN_BITS = int(os.environ.get("QUANT_MIN_BITS", 2))
QUANT_MAX_BITS = int(os.environ.get("QUANT_MAX_BITS", 8))
# KIVI quantises in groups rather than over a whole axis, which is what keeps
# the low bit widths usable: one scale spanning the entire sequence has to
# cover every outlier in it. 0 means one group per axis, which is what this
# harness did before the size was exposed and what the first release measured.
KIVI_GROUP = int(os.environ.get("KIVI_GROUP", 0))

# Length of the contiguous run BUZZ keeps around each interval's local maximum.
# Must exceed a fact's token length or multi-token spans are fragmented.
BUZZ_SEG = int(os.environ.get("BUZZ_SEG", 16))

# PyramidKV's layer ramp, as a pair of multipliers on the uniform budget B: the
# first layer gets PYRAMID_LO * B and the last PYRAMID_HI * B, interpolated
# linearly, so the mean over layers is B exactly when the two sum to two.
#
# The authors' implementation parameterises the SAME family by a single number
# beta (Zefan-Cai/KVCache-Factory, pyramidkv/pyramidkv_utils.py, `beta = 20`):
#     min_num = (max_capacity_prompt - window) / beta      -> B / beta
#     max_num = (max_capacity_prompt - window) * 2 - min_num -> (2 - 1/beta) * B
# so their low multiplier is 1/beta and their high one is 2 - 1/beta. The ramp
# run here is therefore theirs at beta = 1/0.3 = 3.33, where they ship 20. The
# difference is large at the top of the stack: at a fifth of a 3,750-token
# context beta = 20 leaves the last layer 38 entries of which 32 are the
# protected window, against 225 here. That is a departure from the published
# method and is recorded as one; PYRAMID_BETA exists so the comparison arm can
# be run at this harness's value without the number being written twice.
PYRAMID_LO = float(os.environ.get("PYRAMID_LO", 1.7))
PYRAMID_HI = float(os.environ.get("PYRAMID_HI", 0.3))
if abs(PYRAMID_LO + PYRAMID_HI - 2.0) > 1e-9:
    raise SystemExit(
        "PYRAMID_LO + PYRAMID_HI must be 2.0 so the ramp's mean over layers is "
        "the uniform budget; got %.4f + %.4f" % (PYRAMID_LO, PYRAMID_HI))
PYRAMID_BETA = 1.0 / PYRAMID_HI

# Task set. 'synthetic' uses the generator in this file; 'ruler' and 'loogle'
# load published benchmarks.
TASKSET       = os.environ.get("TASKSET", "synthetic")
RULER_REPO    = os.environ.get("RULER_REPO", "simonjegou/ruler")
RULER_CONFIG  = os.environ.get("RULER_CONFIG", "4096")   # 4096 | 8192 | 16384
# Two RULER mirrors exist and they are not shaped the same.
#   columns  simonjegou/ruler, three separate fields, up to a 16,384 config.
#   blob     SaylorTwift/RULER-<len>-<tokenizer>, one input field, task as the
#            split, reaching 32,768 and beyond.
# The context/question boundary is the experiment, so blob rows are split back
# apart by RULER_BLOB_MARKERS below. Use the -llama-3.2-tokenizer mirrors:
# ruler_prompt() applies the chat template itself, so a -chat-template mirror
# would be wrapped twice.
RULER_SCHEMA  = os.environ.get("RULER_SCHEMA", "auto")   # auto | columns | blob

# LooGLE: real documents rather than a generated haystack. It ships context and
# question as separate fields, which is what the visibility condition needs.
# LOOGLE_CTX truncates each document to a token budget so the result is
# comparable with a RULER column; 0 leaves natural length, which is not.
LOOGLE_REPO   = os.environ.get("LOOGLE_REPO", "bigai-nlco/LooGLE")
LOOGLE_TASK   = os.environ.get("LOOGLE_TASK", "shortdep_qa")
LOOGLE_SAMPLES = int(os.environ.get("LOOGLE_SAMPLES", 50))
LOOGLE_CTX    = int(os.environ.get("LOOGLE_CTX", 16384))
LOOGLE_MAX_NEW = int(os.environ.get("LOOGLE_MAX_NEW", 64))
# One question per document. Consecutive rows repeat the same context, and the
# aggregate clusters on the document, so documents have to be what varies.
LOOGLE_ONE_PER_DOC = int(os.environ.get("LOOGLE_ONE_PER_DOC", 1))
RULER_TASKS   = [t for t in os.environ.get("RULER_TASKS", "").split(",") if t]
RULER_SAMPLES = int(os.environ.get("RULER_SAMPLES", 10))
RULER_MAX_NEW = int(os.environ.get("RULER_MAX_NEW", 128))
# Local smoke-testing only: truncate each context to N tokens so the CPU run
# does not have to hold a 4K attention matrix. Never set this on the GPU run.
RULER_TRUNC   = int(os.environ.get("RULER_TRUNC", 0))
# Share one prefill across every policy scored on the same document. Set to 0
# for the old path; test_prefill_reuse.py checks the two generate identically.
PREFILL_REUSE = int(os.environ.get("PREFILL_REUSE", 1))
# Split the sweep across workers: SHARD of NSHARDS takes every NSHARDS-th
# (condition, sample) group, each with its own OUTDIR. See run_sharded.py.
# Reduce each layer's attention to the three [S] signals inside the layer
# instead of letting the model return all of them.
ATTN_HOOKS    = int(os.environ.get("ATTN_HOOKS", 1))
NSHARDS       = max(1, int(os.environ.get("NSHARDS", 1)))
SHARD         = int(os.environ.get("SHARD", 0))
if not 0 <= SHARD < NSHARDS:
    raise SystemExit("SHARD=%d outside 0..%d" % (SHARD, NSHARDS - 1))

# Where the question sits relative to the compressed region.
#   qhidden   question forwarded onto the already compressed cache, so every
#             policy is query-agnostic. This is kvpress's default.
#   qvisible  question inside the compressed region (kvpress --query_aware).
#   qdecoy    an unrelated question of near-identical length sits where
#             qvisible puts the real one, and the real question is forwarded
#             afterwards as under qhidden. Holds the position and the size of
#             the scored prefix fixed and changes only whether the text the
#             observation window reads is the question being asked, which is
#             what separates a positional effect from a semantic one.
# Prompt-level compression, which shortens the text before the model sees it
# rather than shrinking the cache after. The two methods here are used as their
# papers define them, and that is what makes the pair a query-visibility
# contrast at the prompt level: LLMLingua-2 takes no query argument at all,
# while LongLLMLingua ranks by relevance to the question. The compressor is a
# separate model, so it runs in its own pass and is freed before the target
# model loads; they never share the accelerator.
#   none           untouched context, which is every other run in this file
#   llmlingua2     query-agnostic, microsoft/llmlingua-2-xlm-roberta-large-meetingbank
#   longllmlingua  query-aware, ranked against the question
PROMPT_COMPRESS = os.environ.get("PROMPT_COMPRESS", "none")
if PROMPT_COMPRESS not in ("none", "llmlingua2", "longllmlingua"):
    raise SystemExit("PROMPT_COMPRESS must be none, llmlingua2 or longllmlingua, "
                     "not %r" % PROMPT_COMPRESS)
# Fraction of the context KEPT, so it reads the same way as RATIOS does for the
# cache-level policies and the two are comparable at a glance.
PROMPT_RATE = float(os.environ.get("PROMPT_RATE", 0.2))
LLMLINGUA2_MODEL = os.environ.get("LLMLINGUA2_MODEL",
                                  "microsoft/llmlingua-2-xlm-roberta-large-meetingbank")
# LongLLMLingua needs a causal LM to score with. Its paper uses Llama-2-7B; a
# 7B compressor plus an 8B target will not co-reside on these cards, which is
# the other reason compression runs in its own pass.
LONGLINGUA_MODEL = os.environ.get("LONGLINGUA_MODEL", "NousResearch/Llama-2-7b-hf")
# LongLLMLingua ranks and selects whole passages before compressing within
# them. Its own NaturalQuestions evaluation feeds it twenty retrieved
# documents; a RULER haystack arrives as one blob. See _as_passages.
LONGLINGUA_CHUNKS = int(os.environ.get("LONGLINGUA_CHUNKS", 20))
# Share of samples the prompt compressor may fail on before the run is refused.
PROMPT_MAX_FAIL = float(os.environ.get("PROMPT_MAX_FAIL", 0.1))

# Reference-implementation arm. With KVPRESS=1 the selection is made by
# NVIDIA's kvpress rather than by select_indices(), and everything else -- the
# prompt split, the decode loop, the scorer, the result schema -- is unchanged,
# so a difference between the two arms is a difference between implementations
# of the same policy and not between two experiments. kvpress compresses during
# the prefill through its own attention hooks, so this arm cannot share one
# prefill across cells the way PREFILL_REUSE does.
KVPRESS      = int(os.environ.get("KVPRESS", 0))
# kvpress reads flash or memory-efficient attention, so the eager attention the
# score-reading hooks need is both unnecessary here and ruinous at 4k, where one
# eager attention matrix is about a gigabyte per layer.
ATTN_IMPL    = os.environ.get("ATTN_IMPL", "eager")
# Reproduce the pre-2026-11-29 ragged mask on purpose. The only use for this is
# measuring what that bug cost: run a cell twice, once set and once not, and the
# two differ in the mask and in nothing else -- same machine, same library, same
# weights, same documents. Never set it for a row reported as a measurement of a
# policy; build_kernel stamps LEGACY in the slug of any stage that does.
LEGACY_MASK  = os.environ.get("LEGACY_MASK", "0") == "1"

# Policies that rank positions WITHOUT reading attention. Everything else in
# select_indices() ranks on the attention signals prefill_with_scores() collects
# (h2o, snapkv, pyramidkv, tova, valueaware, buzz), and those signals exist only
# when the attention module returns its weights, which is eager attention and
# nothing else: sdpa, flash and flex return None in their place. Defined by
# exclusion on purpose, so a policy added later is guarded until someone says it
# does not read scores.
SCORE_FREE_METHODS = frozenset({"full", "streamingllm", "keydiff", "kivi"})


def score_policies(methods):
    """The members of `methods` that rank on collected attention scores."""
    return [m for m in methods if m not in SCORE_FREE_METHODS]


def check_attention_config(methods, impl, kvpress, where="ATTN_IMPL"):
    """Refuse a score-ranking policy under an attention path that yields no scores.

    Under ATTN_IMPL=sdpa with the default ATTN_HOOKS=1 the reducing hook sees
    output[1] is None and returns without folding anything in, so every signal
    stays at its zero initialisation. h2o, snapkv, pyramidkv, tova, valueaware
    and buzz then all rank an all-zero vector: topk breaks the tie by index, the
    cache keeps the sinks, the recent window and the first free positions, the
    logits are finite and the rows score plausibly. Nothing raises. This is a
    SystemExit, not a warning, and it runs before the model is downloaded.

    The kvpress arm is exempt: it never calls prefill_with_scores, the selection
    is kvpress's own, and its stages legitimately run sdpa.
    """
    if kvpress:
        return
    bad = score_policies(methods)
    if bad and str(impl).strip().lower() != "eager":
        raise SystemExit(
            "%s=%s yields no attention scores, but %s rank on them. The "
            "signals would all be zero and the run would complete with "
            "finite, plausible, meaningless rows. Use ATTN_IMPL=eager, or "
            "restrict METHODS to %s, or set KVPRESS=1 to use the reference "
            "implementation." % (where, impl, ",".join(bad),
                                 ",".join(sorted(SCORE_FREE_METHODS))))


check_attention_config(METHODS, ATTN_IMPL, KVPRESS)
# The post-prefill mass check runs whenever the harness's own selection is in use
# and any policy in METHODS reads the signals.
SCORE_CHECK = (not KVPRESS) and bool(score_policies(METHODS))

RULER_CONDITIONS = os.environ.get("RULER_CONDITIONS", "qhidden").split(",")
_RULER_COND_OK = ("qhidden", "qvisible", "qdecoy", "qreuse",
                  "qsecondvisible", "qsecondhidden")

# Conditions whose question is the SECOND one. Every site that attaches a
# second question, drops samples that have none, or picks which answer to
# score against reads this, so a new arm cannot be wired into some of them
# and not the rest.
_SECOND_Q_CONDS = ("qreuse", "qsecondvisible", "qsecondhidden")
for _c in RULER_CONDITIONS:
    if _c not in _RULER_COND_OK:
        raise SystemExit("RULER_CONDITIONS: %r is not one of %s"
                         % (_c, ", ".join(_RULER_COND_OK)))

# Cache accessors. The DynamicCache API has changed across transformers
# versions, so read and write through these and nothing else.
def cache_layers(cache):
    """Return list of (key, value) tensors, each [B, H_kv, S, D]."""
    if cache is None:
        return []
    if isinstance(cache, (list, tuple)):
        return [(k, v) for k, v in cache]
    if hasattr(cache, "layers") and cache.layers is not None:
        try:
            return [(l.keys, l.values) for l in cache.layers]
        except AttributeError:
            pass
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    raise TypeError("unrecognised cache type: %r" % type(cache))


def set_layer(cache, i, k, v):
    """Write (k, v) back into layer i, in place. Covers both cache flavours."""
    if hasattr(cache, "layers") and cache.layers is not None:
        try:
            cache.layers[i].keys = k
            cache.layers[i].values = v
            return
        except AttributeError:
            pass
    if hasattr(cache, "key_cache"):
        cache.key_cache[i] = k
        cache.value_cache[i] = v
        return
    raise TypeError("cannot write to cache type %r" % type(cache))


def rebind_cache(cache, kvs):
    """
    Restore the uncompressed key/value tensors into `cache` and make its length
    bookkeeping agree with them.

    Called before every cell when one prefill is shared across policies. The
    tensors are never written in place -- index_select, clone and cat all
    allocate -- so the uncompressed view survives the previous cell and is
    restored by rebinding. The counters below are reset because one left over
    from that cell's decode would describe a cache that no longer exists;
    cache_seq_len() reads the tensors and is already safe.
    """
    for li, (k, v) in enumerate(kvs):
        set_layer(cache, li, k, v)
    S = max(int(k.shape[2]) for k, _ in kvs)
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = S
    if getattr(cache, "layers", None) is not None:
        for layer in cache.layers:
            for attr in ("_seen_tokens", "cumulative_length"):
                if hasattr(layer, attr):
                    try:
                        setattr(layer, attr, S)
                    except AttributeError:
                        pass
    return cache


_MASK_DTYPE_SEEN = set()


def _log_mask_dtype(am, attn_mod=None):
    """Print the mask's dtype the first time a ragged layer resizes it.

    The dtype is what the patch's correctness turns on, it differs between
    attention implementations, and nothing else in the run reveals it. Printing
    it once makes the record of a run say which semantics were in force.

    Report the implementation the model actually resolved, not the ATTN_IMPL
    environment variable. The two can differ: transformers falls back to eager
    when a requested backend is unavailable, and a run that silently fell back
    is exactly the run whose log must not claim otherwise.
    """
    if am.dtype in _MASK_DTYPE_SEEN:
        return
    _MASK_DTYPE_SEEN.add(am.dtype)
    impl = None
    try:
        impl = attn_mod.config._attn_implementation
    except Exception:
        pass
    print("ragged mask: resizing a %s mask (resolved impl=%s, ATTN_IMPL=%s)"
          % (am.dtype, impl or "unknown", ATTN_IMPL), flush=True)


def _repair_causal_block(am, q):
    """Re-impose the causal triangle over the q new tokens.

    Resizing alone trusts the content of the mask it was handed. That trust is
    not always warranted. transformers sizes the one shared mask from LAYER 0's
    cache length, but some versions compute the causal offset from the physical
    cache length, which is the maximum over layers. When layer 0 is the longest
    the two agree and the mask is right. When it is not -- which never happens
    for PyramidKV, whose ramp puts the largest budget on layer 0, and happens
    routinely for BUZZ, whose segment windows make the per-layer count
    data-dependent -- every column satisfies the offset test and the triangle
    arrives already flattened, so each new token can see the ones after it.

    Measured on a 4-layer toy with layers [100, 160, 60, 120]: transformers
    5.2.0 hands back all 45 of the strictly-upper-triangular cells attendable at
    q = 10, under both eager and sdpa, while 5.20.2 hands back a correct mask.
    Repairing here rather than pinning a library version keeps the harness
    correct on both, and is a no-op whenever the triangle is already right.

    Only the last q columns are touched. The cached positions are left as given,
    so any padding structure in them survives.
    """
    if q < 2 or am.dim() != 4 or am.shape[-1] < q:
        return am
    rows = torch.arange(q, device=am.device).unsqueeze(1)
    cols = torch.arange(q, device=am.device).unsqueeze(0)
    future = cols > rows                      # strictly upper triangle
    tail = am[..., -q:]
    blocked = (~tail) if am.dtype == torch.bool else (tail < -1.0)
    if bool((future & ~blocked).any()):
        am = am.clone()
        fill = False if am.dtype == torch.bool else torch.finfo(am.dtype).min
        am[..., -q:] = torch.where(
            future, torch.full_like(tail, fill), tail)
    return am


def install_ragged_mask_patch(model):
    """
    PyramidKV and BUZZ give each layer a different cache length. Llama builds
    ONE causal mask and reuses it for every layer, sizing it from LAYER 0's
    cache length (create_causal_mask passes layer_idx=0), so a ragged cache
    throws a shape error on every layer that differs from layer 0.

    In this harness batch=1 and nothing is padded, so every cached position is
    attendable and the only structure the mask carries is the causal block over
    the q new tokens. We wrap each attention module and NARROW the mask to this
    layer's width when it does not match, by keeping its last (past + q)
    columns. This is a no-op whenever every layer has the same length.

    It must narrow rather than rebuild. An earlier version wrote zeros of the
    incoming mask's dtype, on the reasoning that an all-zero mask attends
    everywhere. That is true of the additive float mask the eager attention
    path supplies and false of the boolean mask sdpa supplies, where False
    means masked: under ATTN_IMPL=sdpa the rebuilt mask told every layer
    shorter than the longest to attend to nothing at all. It did not raise,
    because a fully masked row returns zeros rather than NaN here, so
    check_finite never saw it. The severe form fell on PyramidKV in the kvpress
    runs: those are the only sdpa stages, and PyramidKV is the only ragged
    policy any of them runs. Under eager the rebuilt mask left the cached
    positions attendable and erased the causal block over the tokens forwarded
    after compression, which hits PyramidKV AND BUZZ wherever a multi-token
    suffix follows; that cost is unquantified, so 52.7 is not a clean reference
    either. A single-token forward is unaffected in both: with q = 1 the causal
    block is empty and the two masks give bit-identical logits.

    Returns True if the patch installed.
    """
    try:
        layers = model.model.layers
    except AttributeError:
        return False
    n, total = 0, 0
    for layer in layers:
        total += 1
        attn = getattr(layer, "self_attn", None)
        if attn is not None and getattr(attn, "_ragged_patched", False):
            n += 1
            continue
        if attn is None:
            continue
        orig = attn.forward

        def make(attn_mod, _orig=orig):
            def fwd(*args, **kw):
                am = kw.get("attention_mask", None)
                pkv = kw.get("past_key_values", kw.get("past_key_value", None))
                hs = kw.get("hidden_states", args[0] if args else None)
                if am is not None and pkv is not None and hs is not None:
                    # No blanket except. The only routine failure is a cache
                    # layer that holds nothing yet (the first prefill chunk;
                    # transformers creates the layers lazily with keys=None),
                    # and that is tested for, not caught. Anything else that
                    # goes wrong here -- a layer without layer_idx, an
                    # unrecognised cache, a mask that is not a tensor, a
                    # failure inside _repair_causal_block -- used to be
                    # swallowed, and the ORIGINAL mask then went through
                    # unrepaired: a flattened causal triangle on any layer
                    # whose width already matched, with no error at all.
                    li = attn_mod.layer_idx
                    held = cache_layers(pkv)
                    if (li >= len(held) or held[li][0] is None
                            or held[li][0].dim() != 4):
                        return _orig(*args, **kw)
                    past = held[li][0].shape[2]
                    q = hs.shape[1]
                    want = past + q
                    if LEGACY_MASK:
                        # The old behaviour, kept verbatim so the A/B is
                        # honest: rebuild at this layer's width with zeros
                        # of the incoming dtype, which means "attend
                        # everywhere" to eager's additive float mask and
                        # "attend to nothing" to sdpa's boolean one.
                        if am.shape[-1] != want:
                            _log_mask_dtype(am, attn_mod)
                            kw["attention_mask"] = torch.zeros(
                                am.shape[0], 1, q, want,
                                dtype=am.dtype, device=am.device)
                        return _orig(*args, **kw)
                    if am.shape[-1] != want:
                        _log_mask_dtype(am, attn_mod)
                        if am.shape[-1] >= want:
                            am = am[..., -want:]
                        else:
                            # Reachable. The mask is sized from layer 0, not
                            # from the longest layer, so any policy whose
                            # layer 0 is not the longest arrives here. That
                            # is never PyramidKV, whose ramp makes layer 0
                            # the largest, but it is routinely BUZZ. Widen
                            # with the value that means "attend", which is
                            # dtype-dependent for the same reason as above.
                            pad = torch.full(
                                am.shape[:-1] + (want - am.shape[-1],),
                                (True if am.dtype == torch.bool else 0),
                                dtype=am.dtype, device=am.device)
                            am = torch.cat([pad, am], -1)
                    # Outside the resize branch on purpose. A layer whose
                    # width already matches can still have been handed a
                    # flattened triangle, which is exactly what happens to
                    # layer 0 itself when it is not the longest layer.
                    kw["attention_mask"] = _repair_causal_block(am, q)
                return _orig(*args, **kw)
            return fwd

        attn.forward = make(attn)
        attn._ragged_patched = True
        n += 1
    # Every layer or nothing. A layer left unpatched keeps the mask sized from
    # layer 0. On the installed transformers (5.x) that is a shape error on a
    # ragged cache; older 4.x eager_attention_forward instead sliced the mask's
    # FIRST columns down to the layer's key count, which cuts the wrong end and
    # the causal block along with it, without raising.
    return total > 0 and n == total


def cache_seq_len(cache):
    """
    Cache length read from the tensors, so it is never stale.
    Uses the MAX over layers: with PyramidKV and with BUZZ the layers are
    ragged, and the per-layer mask patch resizes the mask for each of them.
    """
    return max(int(k.shape[2]) for k, _ in cache_layers(cache))


# Needle-in-a-haystack data, generated here so a run needs no download.
FILLER = [
    "The committee reviewed the quarterly figures and noted a modest improvement.",
    "Rainfall in the northern districts remained close to the seasonal average.",
    "Operators reported no interruption to service during the maintenance window.",
    "The archive was reorganised so that older records could be retrieved faster.",
    "Attendance at the regional meetings has held steady for three consecutive years.",
    "A revised timetable was circulated to all departments before the deadline.",
    "The survey instrument was piloted with a small group before wider release.",
    "Shipping volumes recovered slowly after the disruption earlier in the year.",
    "Library usage statistics show a gradual shift toward electronic resources.",
    "The laboratory replaced two ageing instruments during the summer shutdown.",
]
CITIES = ["Mumbai", "Lisbon", "Nagoya", "Calgary", "Bergen", "Tampere", "Pune", "Utrecht"]


def _fact(city, number):
    return "The special magic number for %s is %s." % (city, number)


def _question(city):
    return ("What is the special magic number for %s? "
            "Answer with the number only." % city)


_FALLBACK_SEEN = set()


def _note_fallback(tag, why):
    """Say once, in the log, that a prompt fell back to unformatted text.

    The three chat-template fallbacks below hit every policy equally, so they do
    not skew a comparison between policies, but they do change what 'full'
    scores and what a cross-model comparison means. They used to be silent.
    """
    if tag in _FALLBACK_SEEN:
        return
    _FALLBACK_SEEN.add(tag)
    print("  NOTE: %s fell back to an unformatted prompt (%s); every cell of "
          "this run is prompted that way" % (tag, why), flush=True)


def _wrap(tokenizer, document, question, question_first):
    """Assemble the chat prompt with the question before or after the body."""
    if question_first:
        content = ("Answer the question using the document that follows.\n\n"
                   "%s\n\n<document>\n%s\n</document>" % (question, document))
    else:
        content = ("Read the following document and answer the question.\n\n"
                   "<document>\n%s\n</document>\n\n%s" % (document, question))
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True)
    except Exception as exc:
        _note_fallback("_wrap", type(exc).__name__)
        return content + "\nAnswer: "


# Rich-haystack vocabulary. Four slots, so the cross product is 230,400
# distinct sentences and a document of a few hundred needs none of them twice.
_RF_WHO = [
    "The regional office", "The audit team", "A visiting inspector",
    "The night shift", "The procurement desk", "Two of the engineers",
    "The duty supervisor", "The records clerk", "A contracted surveyor",
    "The planning group", "The safety officer", "The warehouse crew",
    "An external assessor", "The dispatch desk", "The finance team",
    "The maintenance lead", "A junior technician", "The standards board",
    "The receiving bay", "The training coordinator", "A relief operator",
    "The quality panel", "The scheduling office", "The site manager",
]
_RF_DID = [
    "revised", "archived", "circulated", "re-indexed", "signed off",
    "queried", "consolidated", "withdrew", "annotated", "reissued",
    "cross-checked", "shortened", "deferred", "duplicated", "approved",
    "rejected", "reconciled", "transcribed", "flagged", "retired",
]
_RF_WHAT = [
    "the maintenance schedule", "the shipping manifest", "the duty roster",
    "the inspection log", "the calibration sheet", "the delivery note",
    "the access register", "the incident summary", "the parts list",
    "the handover notes", "the service contract", "the floor plan",
    "the training record", "the stock reconciliation", "the visitor book",
    "the fuel return", "the equipment inventory", "the shift report",
    "the purchase requisition", "the disposal certificate",
    "the boundary survey", "the insurance schedule", "the pressure readings",
    "the drainage report",
]
_RF_WHEN = [
    "before the quarter closed", "after the summer shutdown",
    "during the annual audit", "at the start of the second week",
    "ahead of the site visit", "once the backlog cleared",
    "on the morning of the handover", "while the line was stopped",
    "in the week the contract began", "after the second reminder",
    "before the figures were published", "on the day the permit lapsed",
    "between the two inspections", "as the shift changed",
    "after the roof was repaired", "when the new system went live",
    "before the deadline was extended", "during the cold spell",
    "once the invoices were matched", "at the end of the trial period",
]

# Every form names the city and the phrase the question asks about, so no form
# is easier to spot than another by shape alone.
_FACT_FORMS = [
    "The special magic number for %s is %s.",
    "For %s, the special magic number is %s.",
    "%s has been assigned the special magic number %s.",
    "The records list the special magic number for %s as %s.",
    "In the case of %s, the special magic number recorded is %s.",
]


def _rich_filler(rng, n):
    """`n` distinct filler sentences. Distinct is the point: the plain filler
    repeats ten sentences, which leaves every fact-bearing span the only
    unusual text in the document and is the best possible case for a signal
    that scores distinctiveness."""
    seen, out = set(), []
    while len(out) < n:
        k = (rng.randrange(len(_RF_WHO)), rng.randrange(len(_RF_DID)),
             rng.randrange(len(_RF_WHAT)), rng.randrange(len(_RF_WHEN)))
        if k in seen:
            continue
        seen.add(k)
        out.append("%s %s %s %s." % (_RF_WHO[k[0]], _RF_DID[k[1]],
                                     _RF_WHAT[k[2]], _RF_WHEN[k[3]]))
    return out


def _fact_rich(rng, city, number):
    return rng.choice(_FACT_FORMS) % (city, number)


def _make_sample_rich(tokenizer, ctx_tokens, depth, rng, condition="qlast"):
    """The rich-haystack counterpart of make_sample(). Same contract, same
    conditions, same decoy count; only the filler and the surface forms
    differ."""
    cities = list(CITIES)
    rng.shuffle(cities)
    city, number = cities[0], str(rng.randint(100000, 999999))

    probe = _rich_filler(rng, 1)[0]
    per = max(1, len(tokenizer(probe + " ", add_special_tokens=False)["input_ids"]))
    n_sent = max(4, ctx_tokens // per)
    body = _rich_filler(rng, n_sent)

    for i in range(min(DISTRACTORS, len(cities) - 2)):
        d_city = cities[i + 2]
        d_num = str(rng.randint(100000, 999999))
        body.insert(rng.randrange(len(body) + 1), _fact_rich(rng, d_city, d_num))

    def place(text, frac):
        pos = min(len(body), max(0, int(round(frac * len(body)))))
        body.insert(pos, text)

    followup = None
    if condition == "reuse":
        a_city, a_num = cities[1], str(rng.randint(100000, 999999))
        place(_fact_rich(rng, a_city, a_num), 0.5)
        place(_fact_rich(rng, city, number), depth)
        question = _question(a_city)
    else:
        place(_fact_rich(rng, city, number), depth)
        question = _question(city)

    document = " ".join(body)
    prompt = _wrap(tokenizer, document, question,
                   question_first=(condition == "qfirst"))
    if condition == "reuse":
        followup = _followup_suffix(tokenizer, document, question,
                                    _question(city))
    return prompt, number, followup


def make_sample(tokenizer, ctx_tokens, depth, rng, condition="qlast"):
    """
    Return (prompt, answer, followup) where `followup` is None except in the
    reuse condition, in which case it is the text of a SECOND question to be
    asked of the already-compressed cache.

    In the reuse condition the needle the compression question targets is
    pinned at mid-document and the needle actually asked about is the one that
    moves with `depth`, so the depth axis keeps meaning the position of the
    span whose retrieval is being measured.
    """
    if HAYSTACK == "rich":
        return _make_sample_rich(tokenizer, ctx_tokens, depth, rng, condition)

    cities = list(CITIES)
    rng.shuffle(cities)
    city, number = cities[0], str(rng.randint(100000, 999999))

    sent = rng.choice(FILLER)
    per = max(1, len(tokenizer(sent + " ", add_special_tokens=False)["input_ids"]))
    n_sent = max(4, ctx_tokens // per)
    body = [rng.choice(FILLER) for _ in range(n_sent)]

    # Decoy facts: same surface form, different city and number, scattered
    # uniformly. The question names only the true city.
    for i in range(min(DISTRACTORS, len(cities) - 2)):
        d_city = cities[i + 2]
        d_num = str(rng.randint(100000, 999999))
        body.insert(rng.randrange(len(body) + 1), _fact(d_city, d_num))

    def place(text, frac):
        pos = min(len(body), max(0, int(round(frac * len(body)))))
        body.insert(pos, text)

    followup = None
    if condition == "reuse":
        # needle A drives compression, needle B is what we actually ask for
        a_city, a_num = cities[1], str(rng.randint(100000, 999999))
        place(_fact(a_city, a_num), 0.5)
        place(_fact(city, number), depth)
        question = _question(a_city)          # compression sees THIS question
    else:
        place(_fact(city, number), depth)
        question = _question(city)

    document = " ".join(body)
    prompt = _wrap(tokenizer, document, question,
                   question_first=(condition == "qfirst"))

    if condition == "reuse":
        # The follow-up has to be a new user turn. The prompt already ends with the
        # assistant-turn opener, so a bare question appended here lands inside that
        # turn and the model emits end-of-turn at once, scoring 0% for every method.
        followup = _followup_suffix(tokenizer, document, question,
                                    _question(city))
    return prompt, number, followup


def _followup_suffix(tokenizer, document, question, followup):
    """
    The exact text to append to a prompt so that `followup` becomes a second
    user turn. Computed as the delta between the one-turn and three-turn
    renderings of the same conversation, so no chat format is hardcoded.
    """
    base = ("Read the following document and answer the question.\n\n"
            "<document>\n%s\n</document>\n\n%s" % (document, question))
    try:
        one = tokenizer.apply_chat_template(
            [{"role": "user", "content": base}],
            tokenize=False, add_generation_prompt=True)
        three = tokenizer.apply_chat_template(
            [{"role": "user", "content": base},
             {"role": "assistant", "content": ""},
             {"role": "user", "content": followup}],
            tokenize=False, add_generation_prompt=True)
        if three.startswith(one):
            return three[len(one):]
        _note_fallback("_followup_suffix", "template does not extend its own prefix")
    except Exception as exc:
        _note_fallback("_followup_suffix", type(exc).__name__)
    # Fallback for a tokenizer without a usable chat template.
    return "\n\n" + followup + "\nAnswer: "


# RULER (Hsieh et al. 2024), from the pre-generated copy kvpress evaluates
# against. Fields: context, question, answer_prefix, answer, task, max_new_tokens.
RULER_ALL_TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
]

# Sentinels cut the rendered chat template at an exact point. Searching for the
# context itself is fragile: the question can repeat a phrase from it.
_SENT_C = "\u0001RULERCTX\u0001"
_SENT_Q = "\u0001RULERQST\u0001"


# Derived by derive_ruler_templates.py from config 4096. The templates do not
# vary with length, so markers derived at 4K place the same boundary at 32K.
RULER_BLOB_MARKERS = {
    'niah_single_1': ('What is the special magic number for ',
                      'The special magic number for '),
    'niah_single_2': ('What is the special magic number for ',
                      'The special magic number for '),
    'niah_single_3': ('What is the special magic uuid for ',
                      'The special magic uuid for '),
    'niah_multikey_1': ('What is the special magic number for ',
                        'The special magic number for '),
    'niah_multikey_2': ('What is the special magic number for ',
                        'The special magic number for '),
    'niah_multikey_3': ('What is the special magic uuid for ',
                        'The special magic uuid for '),
    'niah_multivalue': ('What are all the special magic numbers for ',
                        'The special magic numbers for '),
    'niah_multiquery': ('What are all the special magic numbers for ',
                        'The special magic numbers for '),
    # Stops before the 'assgined'/'assigned' word: the three-field mirror still
    # carries the upstream typo and the blob mirror does not.
    'vt': ('Question: Find all variables that are assigned the value ',
           'Answer: According to the chain(s) of variable assignment in the text '
           'above, 5 variables are '),
    'cwe': ('Question: What are the 10 most common words in the above list? ',
            'Answer: The top 10 words that appear most often in the list are:'),
    'fwe': ("Question: Do not provide any explanation. Please ignore the dots "
            "'....'. What are the three most frequently appeared words in the "
            "above coded text? ",
            'Answer: According to the coded text above, the three most frequently '
            'appeared words are:'),
    'qa_1': ('Answer the question based on the given documents. Only give me the '
             'answer and do not output any other words.\n\nQuestion: ',
             'Answer:'),
    'qa_2': ('Answer the question based on the given documents. Only give me the '
             'answer and do not output any other words.\n\nQuestion: ',
             'Answer:'),
}

# RULER's own per-task generation budget, which the blob mirrors do not carry.
# RULER_MAX_NEW caps these, it does not replace them.
RULER_BLOB_MAXNEW = {
    'niah_single_1': 128, 'niah_single_2': 128, 'niah_single_3': 128,
    'niah_multikey_1': 128, 'niah_multikey_2': 128, 'niah_multikey_3': 128,
    'niah_multivalue': 128, 'niah_multiquery': 128,
    'vt': 30, 'cwe': 120, 'fwe': 50, 'qa_1': 32, 'qa_2': 32,
}


def ruler_blob_split(task, text):
    """Recover (context, question, answer_prefix) from one concatenated `input`.

    Both boundaries are placed at the LAST occurrence of the task's marker, not
    the first, so a marker that also appears somewhere inside the haystack
    cannot pull the boundary forward. A missing marker raises rather than
    guessing: a silently misplaced boundary would move the question across the
    compression boundary and quietly measure the wrong condition, which is the
    one failure this whole path exists to avoid.
    """
    try:
        q_mark, a_mark = RULER_BLOB_MARKERS[task]
    except KeyError:
        raise ValueError("no blob markers for RULER task %r" % task)
    qi = text.rfind(q_mark)
    if qi < 0:
        raise ValueError("RULER %s: question marker %r not found in a %d-character "
                         "row; the mirror's template may differ from the one the "
                         "markers were derived from" % (task, q_mark[:50], len(text)))
    context, tail = text[:qi], text[qi:]
    ai = tail.rfind(a_mark)
    if ai <= 0:
        raise ValueError("RULER %s: answer-prefix marker %r not found after the "
                         "question" % (task, a_mark[:50]))
    return context, tail[:ai], tail[ai:]


def _ruler_rows_columns(want):
    """{task: [row, ...]} from a mirror carrying the three fields separately."""
    from datasets import load_dataset
    ds = load_dataset(RULER_REPO, RULER_CONFIG, split="test")
    by_task = {t: [] for t in want}
    for row in ds:
        t = row["task"]
        if t in by_task and len(by_task[t]) < RULER_SAMPLES:
            by_task[t].append(dict(context=row["context"],
                                   question=row["question"],
                                   answer_prefix=row["answer_prefix"],
                                   answers=list(row["answer"]),
                                   max_new_tokens=int(row["max_new_tokens"])))
        if all(len(v) >= RULER_SAMPLES for v in by_task.values()):
            break
    return by_task


def _ruler_rows_blob(want):
    """Same, from a mirror whose splits are tasks and whose rows are one blob.

    Streamed. A 32,768-token split is ~60 MB and only RULER_SAMPLES rows of it
    are wanted, so downloading all thirteen splits in full would spend minutes
    of a GPU session on bytes that are then discarded.
    """
    from datasets import load_dataset
    by_task = {t: [] for t in want}
    for t in want:
        try:
            ds = load_dataset(RULER_REPO, split=t, streaming=True)
        except Exception as e:
            print("  WARNING: RULER split %r not streamable (%s); falling back"
                  % (t, type(e).__name__), flush=True)
            ds = load_dataset(RULER_REPO, split=t)
        for row in ds:
            ctx, q, ap = ruler_blob_split(t, row["input"])
            by_task[t].append(dict(context=ctx, question=q, answer_prefix=ap,
                                   answers=list(row["outputs"]),
                                   max_new_tokens=RULER_BLOB_MAXNEW.get(t, RULER_MAX_NEW)))
            if len(by_task[t]) >= RULER_SAMPLES:
                break
    return by_task


def ruler_load(tokenizer):
    """
    Returns an ordered list of sample dicts. Samples are taken as the FIRST
    RULER_SAMPLES rows of each task, not sampled at random, so the selection is
    reproducible from the config alone and a resumed run sees the same items.
    """
    want = RULER_TASKS or RULER_ALL_TASKS
    schema = RULER_SCHEMA
    if schema == "auto":
        # Try the three-field layout first. The attempt is cheap when it fails: an
        # undefined configuration raises before anything is downloaded.
        try:
            by_task = _ruler_rows_columns(want)
            schema = "columns"
        except Exception as e:
            print("  RULER: %s has no %r column layout (%s); reading the blob "
                  "layout instead" % (RULER_REPO, RULER_CONFIG, type(e).__name__),
                  flush=True)
            by_task, schema = _ruler_rows_blob(want), "blob"
    elif schema == "columns":
        by_task = _ruler_rows_columns(want)
    elif schema == "blob":
        by_task = _ruler_rows_blob(want)
    else:
        raise ValueError("RULER_SCHEMA must be auto, columns or blob, not %r" % schema)
    print("  RULER: %s, schema %s, %d task(s)" % (RULER_REPO, schema, len(want)),
          flush=True)

    out = []
    for t in want:
        rows = by_task.get(t, [])
        if not rows:
            print("  WARNING: RULER task %r returned no rows" % t, flush=True)
        for i, row in enumerate(rows):
            ctx = row["context"]
            if RULER_TRUNC:
                ids = tokenizer(ctx, add_special_tokens=False)["input_ids"]
                ctx = tokenizer.decode(ids[:RULER_TRUNC])
            out.append(dict(task=t, index=i, context=ctx,
                            question=row["question"],
                            answer_prefix=row["answer_prefix"],
                            answers=list(row["answers"]),
                            max_new=min(int(row["max_new_tokens"]),
                                        RULER_MAX_NEW)))
    return out


def loogle_load(tokenizer):
    """LooGLE rows in the same shape ruler_load() returns.

    The question carries no answer prefix of its own, so one is supplied: the
    prompt is `context` + "Question: ..." + "Answer:", which is the same
    three-part shape RULER has and is what lets ruler_prompt() place the
    question on either side of the compression boundary without a second code
    path. The prefix is fixed, because a different prefix is a different
    measurement.
    """
    from datasets import load_dataset
    ds = load_dataset(LOOGLE_REPO, LOOGLE_TASK, split="test")
    out, seen = [], set()
    for row in ds:
        doc = str(row.get("title") or row.get("doc_id") or "")
        if LOOGLE_ONE_PER_DOC and doc in seen:
            continue
        seen.add(doc)
        ctx = row["context"]
        if LOOGLE_CTX:
            ids = tokenizer(ctx, add_special_tokens=False)["input_ids"]
            ctx = tokenizer.decode(ids[:LOOGLE_CTX])
        ans = row["answer"]
        out.append(dict(task=LOOGLE_TASK, index=len(out), context=ctx,
                        question="Question: " + str(row["question"]).strip() + "\n",
                        answer_prefix="Answer:",
                        answers=[ans] if isinstance(ans, str) else list(ans),
                        max_new=min(LOOGLE_MAX_NEW, RULER_MAX_NEW),
                        doc=doc))
        if len(out) >= LOOGLE_SAMPLES:
            break
    if len(out) < LOOGLE_SAMPLES:
        print("  WARNING: LooGLE returned %d samples, %d were asked for"
              % (len(out), LOOGLE_SAMPLES), flush=True)
    return out


_ARTICLES = ("a", "an", "the")


def _norm_answer(s):
    """SQuAD normalisation: lowercase, drop punctuation and articles, collapse
    whitespace. LooGLE's own scorer uses this before computing F1, and the
    numbers are not comparable to published ones without it."""
    import re as _re, string as _string
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(_string.punctuation))
    s = " ".join(w for w in s.split() if w not in _ARTICLES)
    return s


def loogle_score(task, prediction, answers):
    """Token-level F1 against the best reference.

    Not substring match. RULER's references are needles -- a magic number
    either appears in the generation or it does not -- while a LooGLE answer is
    a sentence a person wrote, so a model can be right in different words.
    Substring match would score a correct paraphrase zero and would make the
    naturalistic column incomparable with the published LooGLE numbers as well.
    F1 over normalised tokens is what LooGLE itself reports.
    """
    best = 0.0
    pred = _norm_answer(prediction).split()
    for a in answers:
        gold = _norm_answer(a).split()
        if not pred or not gold:
            best = max(best, float(pred == gold))
            continue
        common = {}
        for w in pred:
            common[w] = common.get(w, 0) + 1
        overlap = 0
        for w in gold:
            if common.get(w, 0) > 0:
                common[w] -= 1
                overlap += 1
        if overlap == 0:
            continue
        precision = overlap / len(pred)
        recall = overlap / len(gold)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def ruler_prompt(tokenizer, sample, condition):
    """
    Returns (prefix_text, suffix_text). `prefix_text` is prefilled and then
    compressed; `suffix_text` is forwarded onto the compressed cache. The split
    point is what the condition controls, and it is placed by rendering the
    template around sentinels rather than by searching the rendered output.
    """
    try:
        tmpl = tokenizer.apply_chat_template(
            [{"role": "user", "content": _SENT_C + "\n\n" + _SENT_Q}],
            tokenize=False, add_generation_prompt=True)
        pre, rest = tmpl.split(_SENT_C, 1)
        mid, post = rest.split(_SENT_Q, 1)
    except Exception as exc:
        _note_fallback("ruler_prompt", type(exc).__name__)
        pre, mid, post = "", "\n\n", "\n"
    tail = post
    if condition in _SECOND_Q_CONDS:
        q2 = sample.get("second_question")
        if not q2:
            raise RuntimeError(
                "%s needs sample['second_question']; attach_second_question() "
                "did not run, or task %r leaves no needle unasked"
                % (condition, sample["task"]))
        post2 = tail + sample["second_prefix"]
        if condition == "qsecondhidden":
            # Nothing but the document is compressed, and the question
            # that will be asked is forwarded onto the result. This is
            # qhidden with Q2 in place of Q1, and it is the reference arm
            # qreuse needs: same document, same target needle, same
            # budget, question unknown at compression time.
            return (pre + sample["context"], mid + q2 + post2)
        if condition == "qsecondvisible":
            # The question that will actually be asked is inside the compressed
            # region. This is the matched comparator for qreuse: same document,
            # same target needle, same budget, question known at compression.
            return (pre + sample["context"] + mid + q2, post2)
        # qreuse: the cache is compressed knowing the FIRST question and the
        # second is forwarded onto it, which is what a serving stack does when
        # it reuses a compressed context for a later question. The difference
        # from qsecondvisible is the cost of that reuse.
        return (pre + sample["context"] + mid + sample["question"],
                mid + q2 + post2)
    post = tail + sample["answer_prefix"]
    if condition == "qvisible":
        return (pre + sample["context"] + mid + sample["question"], post)
    if condition == "qdecoy":
        decoy = sample.get("decoy")
        if not decoy:
            raise RuntimeError("qdecoy needs sample['decoy']; attach_decoys() "
                               "did not run for task %r" % sample["task"])
        return (pre + sample["context"] + mid + decoy,
                mid + sample["question"] + post)
    return (pre + sample["context"], mid + sample["question"] + post)


def _as_passages(text, n):
    """Cut one context into `n` passages on sentence boundaries.

    LongLLMLingua's first stage ranks whole passages against the question and
    selects which to keep, which is the retrieved-document setting its own
    evaluation uses. Handed a single blob it has nothing to rank: with a rate
    given and no target_token the context budget resolves to 200 tokens, which
    one 4,096-token haystack cannot be selected into, and the call fails. The
    cut is therefore required to run the method on this benchmark at all.

    It is also ours rather than the method's, so it is a parameter and it is
    reported: `n` defaults to twenty, the number of retrieved documents in the
    NaturalQuestions setting the paper evaluates. Sentences are kept whole, so
    a needle is never split across two passages, which would hand the ranking
    an easier or harder problem than the document poses.
    """
    parts = [p for p in re.split(r"(?<=[.!?])\s+", text) if p]
    if len(parts) <= n:
        return parts or [text]
    per = max(1, len(parts) // n)
    out, buf = [], []
    for p in parts:
        buf.append(p)
        if len(buf) >= per and len(out) < n - 1:
            out.append(" ".join(buf))
            buf = []
    if buf:
        out.append(" ".join(buf))
    return out

@torch.no_grad()
def compress_prompts(samples):
    """Shorten each sample's context with a prompt-level compressor, in place.

    Runs before the target model is loaded and frees the compressor before
    returning, because LongLLMLingua's scorer is a 7B model and the target is
    an 8B one; on two 15 GiB cards they do not co-reside. That ordering is also
    what the methods assume in deployment, where compression happens once and
    generation happens later.

    The two methods are called as their own papers define them, which is the
    whole point of the pair. LLMLingua-2 has no question argument to pass, so
    it cannot condition on the query even in principle. LongLLMLingua takes the
    question and ranks against it. Neither is reimplemented here; the published
    compressors are loaded as released.

    Each sample gains `orig_ctx_tokens` and `kept_ctx_tokens` so the realised
    rate can be checked against the requested one afterwards, and the realised
    rate is what the write-up quotes.
    """
    if PROMPT_COMPRESS == "none":
        return samples
    from llmlingua import PromptCompressor

    if PROMPT_COMPRESS == "llmlingua2":
        # XLM-RoBERTa-large, about 560M parameters: one card holds it easily.
        comp = PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True,
                                device_map=DEVICE)
    else:
        # LongLLMLingua's scorer is a 7B model, about 13.5 GiB in fp16, against
        # a T4's 14.6 GiB. Pinning it to one card leaves nothing for the
        # activations of a scoring pass over a 4,096-token context, which is how
        # the first attempt raised OutOfMemoryError on all 130 samples and fell
        # back to the uncompressed context on every one. Shard it the way
        # build_model shards the target: "balanced" with a cap well under a
        # card's capacity, because a cap near capacity fills card 0 first and
        # leaves it no headroom. PromptCompressor splats model_config into
        # from_pretrained, so max_memory reaches it.
        cfg, dmap = {}, DEVICE
        if DEVICE == "cuda" and torch.cuda.device_count() > 1:
            n = torch.cuda.device_count()
            per_card = min(torch.cuda.get_device_properties(i).total_memory
                           for i in range(n)) / 1024 ** 3
            cap = max(1.0, per_card * 0.60)
            cfg["max_memory"] = {i: "%.1fGiB" % cap for i in range(n)}
            dmap = "balanced"
            print("  sharding the compressor over %d GPUs, %.1f GiB cap each "
                  "(card = %.1f GiB)" % (n, cap, per_card), flush=True)
        comp = PromptCompressor(model_name=LONGLINGUA_MODEL, device_map=dmap,
                                model_config=cfg)
    print("  prompt compressor: %s, keeping %.2f of the context"
          % (PROMPT_COMPRESS, PROMPT_RATE), flush=True)

    tok = comp.tokenizer
    n_fail = 0
    for i, smp in enumerate(samples):
        before = len(tok(smp["context"], add_special_tokens=False)["input_ids"])
        try:
            if PROMPT_COMPRESS == "llmlingua2":
                out = comp.compress_prompt([smp["context"]], rate=PROMPT_RATE,
                                           force_tokens=["\n", ".", "?", ","])
            else:
                passages = _as_passages(smp["context"], LONGLINGUA_CHUNKS)
                smp["prompt_chunks"] = len(passages)
                out = comp.compress_prompt(
                    passages, question=smp["question"], rate=PROMPT_RATE,
                    condition_in_question="after_condition",
                    rank_method="longllmlingua", concate_question=False,
                    dynamic_context_compression_ratio=0.3)
            smp["context"] = out["compressed_prompt"]
        except Exception as e:
            # A compressor failure must not pass silently as a short context:
            # that would look like aggressive compression and score as one.
            n_fail += 1
            print("  WARNING: %s failed on %s #%d (%s); context left uncompressed"
                  % (PROMPT_COMPRESS, smp["task"], smp["index"], type(e).__name__),
                  flush=True)
        after = len(tok(smp["context"], add_special_tokens=False)["input_ids"])
        smp["orig_ctx_tokens"] = before
        smp["kept_ctx_tokens"] = after
        if (i + 1) % 20 == 0:
            print("  compressed %d/%d" % (i + 1, len(samples)), flush=True)
    kept = sum(s["kept_ctx_tokens"] for s in samples)
    orig = sum(s["orig_ctx_tokens"] for s in samples)
    print("  realised rate %.3f over %d samples (%d failures)"
          % (kept / max(1, orig), len(samples), n_fail), flush=True)
    # Individual failures are tolerated and recorded (rate 1.0 in the row), but
    # a compressor that fails on most of the set is not a compression arm. The
    # first LongLLMLingua attempt ran out of memory on all 130 samples and the
    # sweep carried on with every context uncompressed under a compressed label.
    if samples and n_fail / len(samples) > PROMPT_MAX_FAIL:
        raise SystemExit(
            "%s failed on %d of %d samples (limit %.0f%%, PROMPT_MAX_FAIL): "
            "those contexts were left uncompressed, so the rows would be "
            "labelled %s while measuring no compression."
            % (PROMPT_COMPRESS, n_fail, len(samples),
               100 * PROMPT_MAX_FAIL, PROMPT_COMPRESS))

    del comp
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return samples


def attach_decoys(tokenizer, samples):
    """Give each sample an unrelated question to stand in for its own.

    The decoy comes from another sample of the same task, chosen by closest
    token length, so it is the same kind of text at the same position and
    almost the same size. Length matters because the budget is a fraction of
    the prefix: a decoy much shorter or longer would change how much cache the
    policy keeps, which is the thing being held fixed.

    Deterministic, with no generator of its own; ties go to the lower index. A
    task with one sample has nothing to borrow from, and ruler_prompt() turns
    that into an error rather than a silent fallback to the real question.
    """
    by_task = {}
    for smp in samples:
        by_task.setdefault(smp["task"], []).append(smp)
    for task, group in by_task.items():
        if len(group) < 2:
            print("  WARNING: task %r has one sample, no decoy available"
                  % task, flush=True)
            continue
        lens = [len(tokenizer(s["question"], add_special_tokens=False)["input_ids"])
                for s in group]
        for i, smp in enumerate(group):
            j = min((k for k in range(len(group)) if k != i),
                    key=lambda k: (abs(lens[k] - lens[i]), k))
            smp["decoy"] = group[j]["question"]
            smp["decoy_from"] = group[j]["index"]
            smp["decoy_tokens"] = lens[j]


# RULER's multi-key haystacks hide several key-value needles and ask about one.
# The others are answerable from the same document, which is what makes a
# reuse arm possible: compress the cache for the question that was asked, then
# ask a different one of the same document.
_NEEDLE = re.compile(r"One of the special magic (?:numbers|uuids) for (\S+?) is:\s*(\S+?)[.\s]")
_MULTIKEY = ("niah_multikey_1", "niah_multikey_2", "niah_multikey_3")


def attach_second_question(samples):
    """Give each multi-key sample a second question the same document answers.

    The needle template is fixed, so the key-value pairs are read off the
    context directly. The asked key is the one whose value is the sample's own
    answer; the second key is the unasked needle nearest to it in the document,
    which holds depth as nearly fixed as the haystack allows so that the reuse
    arm is not additionally penalised by its target moving elsewhere in the
    document. The choice is deterministic and ties go to the earlier needle.

    The question and answer prefix for the second key are the sample's own with
    the key substituted, not a template rebuilt here, so the second question is
    word for word what RULER would have asked had it picked that key.

    Only `niah_multikey_*` qualifies. `niah_multivalue` repeats one key and
    `niah_multiquery` asks about every key it hides, so neither leaves a
    question over. Samples that do not qualify get no second question and
    main_ruler drops them from the reuse conditions rather than scoring them
    against the wrong answer.
    """
    n_ok = 0
    for smp in samples:
        if smp["task"] not in _MULTIKEY or not smp.get("answers"):
            continue
        ctx = smp["context"]
        pairs = [(m.start(), m.group(1), m.group(2)) for m in _NEEDLE.finditer(ctx)]
        answer = str(smp["answers"][0])
        asked = [p for p in pairs if p[2] == answer]
        if not asked:
            continue
        at, akey = asked[0][0], asked[0][1]
        spare = [p for p in pairs if p[1] != akey and p[2] != answer]
        if not spare:
            continue
        pos, key, val = min(spare, key=lambda p: (abs(p[0] - at), p[0]))
        if akey not in smp["question"] or akey not in smp["answer_prefix"]:
            continue
        smp["second_question"] = smp["question"].replace(akey, key)
        smp["second_prefix"] = smp["answer_prefix"].replace(akey, key)
        smp["second_answers"] = [val]
        smp["second_key"] = key
        smp["asked_key"] = akey
        # Where each needle sits, as a fraction of the context, so the write-up
        # can report how far apart the two targets were.
        smp["asked_depth"] = round(at / max(1, len(ctx)), 4)
        smp["second_depth"] = round(pos / max(1, len(ctx)), 4)
        n_ok += 1
    return n_ok

_CTRL = dict.fromkeys(range(0x20))


def ruler_score(task, prediction, answers):
    """
    RULER's own metric, matching kvpress's calculate_metrics: case-insensitive
    substring match of each reference against the cleaned prediction. QA tasks
    score 1 if ANY reference is found; every other task scores the FRACTION of
    references found, which is what makes the multi-value and multi-query tasks
    partial-credit rather than all-or-nothing.
    """
    pred = str(prediction).translate(_CTRL).strip().lower()
    if not answers:
        return 0.0
    found = [str(a).lower() in pred for a in answers]
    if task.split("_")[0] == "qa":
        return float(any(found))
    return float(sum(found)) / len(found)


# Prefill with chunked attention accumulation.
def _attention_modules(model):
    """The per-layer attention submodules, in layer order.

    Found by walking the decoder layers rather than by class name, so the order
    is the model's own and matches the order `out.attentions` would have used.
    Returns [] when the structure is not recognised, which makes the caller
    fall back to reading attentions off the model output.
    """
    for path in ("model.layers", "model.model.layers", "transformer.h",
                 "model.decoder.layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is None:
            continue
        mods = []
        for layer in obj:
            att = next((getattr(layer, n) for n in
                        ("self_attn", "attn", "attention", "self_attention")
                        if getattr(layer, n, None) is not None), None)
            if att is None:
                return []
            mods.append(att)
        if mods:
            return mods
    return []


def _module_device(module, default):
    """Device a module's parameters live on, for placing its accumulator."""
    for p in module.parameters(recurse=True):
        return p.device
    for b in module.buffers(recurse=True):
        return b.device
    return default


def check_signal_mass(sig, S, tol=0.10):
    """Raise unless every layer's signals carry the mass softmax guarantees.

    Each query row of an attention matrix sums to 1, so over a whole prefill the
    H2O signal sums to S, the observation-window signal to min(OBS_WINDOW, S)
    and the final-query signal to 1, in every layer, whatever the model. A
    signal that is all zero, short a layer, or non-finite means the reducing
    hook never saw the weights (sdpa/flash/flex return None for them, and the
    hook then returns early) or saw garbage. Nothing downstream would notice:
    topk over a zero vector ties and keeps the first indices, over NaN it
    prefers the NaNs, and either way the logits are finite. check_finite only
    ever looks at the logits. This is the guard that does not depend on knowing
    which configuration caused it.
    """
    want = {"acc": float(S), "win": float(min(OBS_WINDOW, S)), "lastq": 1.0}
    for name, target in want.items():
        for li, v in enumerate(sig[name]):
            tot = float(v.sum())
            if not math.isfinite(tot) or abs(tot - target) > tol * target:
                raise RuntimeError(
                    "attention signal %r in layer %d sums to %s where a "
                    "softmax guarantees %.1f: the layer's attention weights "
                    "never reached the reducer (attention implementation "
                    "without weights, or a hook that returned early). Every "
                    "score-ranked policy would be ranking noise or ties."
                    % (name, li, tot, target))


@torch.no_grad()
def prefill_with_scores(model, input_ids):
    """
    Returns (cache, sig, last_logits) where sig is a dict of per-layer signals:
      sig["acc"][layer]  : [S] attention mass each key received, summed over all
                           queries and averaged over heads  (H2O signal)
      sig["win"][layer]  : [S] attention mass from the last OBS_WINDOW queries
                           (SnapKV / PyramidKV signal)
      sig["lastq"][layer]: [S] attention from the FINAL query only (TOVA signal)
      last_logits        : [B, 1, V] logits at the final prompt position, reused
                           so we never forward the last token twice
    """
    S = input_ids.shape[1]
    cache = None
    state = {"acc": None, "win": None, "lastq": None}
    last_logits = None
    attn_mods = _attention_modules(model) if ATTN_HOOKS else []

    def reduce_layer(li, a, start, end):
        """Fold one layer's [B, H, q, k] attention into the three [S] signals.

        Runs on a's own device and is the only thing that ever reads the
        attention matrix, so the matrix never has to outlive the layer that
        produced it. Accumulators are allocated by the caller before the first
        call, because only the caller knows which devices to put them on.
        """
        a = a[0].float()                                 # [H, q, k]
        k = a.shape[-1]
        state["acc"][li][:k] += a.sum(dim=1).mean(dim=0)
        if end >= S - OBS_WINDOW:                        # final chunk(s)
            qs = max(0, (S - OBS_WINDOW) - start)
            if a.shape[1] > qs:
                state["win"][li][:k] += a[:, qs:, :].sum(dim=1).mean(dim=0)
        if end == S:                                     # the very last query row
            state["lastq"][li][:k] = a[:, -1, :].mean(dim=0)

    def alloc(devices):
        # One accumulator per layer, on that layer's device. Under a device_map,
        # layer i's attention and its keys live on whichever card holds layer i.
        for key in ("acc", "win", "lastq"):
            state[key] = [torch.zeros(S, dtype=torch.float32, device=d)
                          for d in devices]

    for start in range(0, S, CHUNK):
        end = min(S, start + CHUNK)
        handles, span = [], (start, end)
        if attn_mods:
            # Reduce each layer's attention inside the layer and hand back None in its
            # place. Otherwise accelerate gathers all 32 tensors onto the input device,
            # which is 8 GiB at 16,384 tokens.
            if state["acc"] is None:
                alloc([_module_device(m, input_ids.device) for m in attn_mods])

            def mk(li):
                def hook(module, args, output):
                    if not (isinstance(output, tuple) and len(output) > 1):
                        return output
                    a = output[1]
                    if a is None:
                        return output
                    reduce_layer(li, a, span[0], span[1])
                    return (output[0], None) + tuple(output[2:])
                return hook

            handles = [m.register_forward_hook(mk(i))
                       for i, m in enumerate(attn_mods)]
        try:
            # output_attentions stays off while the hooks do the work. The attention module
            # returns its weights as output[1] either way, so the hook still sees them and
            # transformers collects nothing.
            out = model(input_ids=input_ids[:, start:end],
                        past_key_values=cache,
                        use_cache=True,
                        output_attentions=not attn_mods,
                        attention_mask=torch.ones(1, end, dtype=torch.long,
                                                  device=input_ids.device),
                        cache_position=torch.arange(start, end,
                                                    device=input_ids.device))
        finally:
            for h in handles:
                h.remove()
        cache = out.past_key_values
        last_logits = out.logits[:, -1:].clone()

        if not attn_mods:
            attns = out.attentions                  # per layer [B, H, q, k]
            if state["acc"] is None:
                alloc([a.device for a in attns])
            for li, a in enumerate(attns):
                reduce_layer(li, a, start, end)
            del attns
        del out
        gc.collect()
    sig = {"acc": state["acc"], "win": state["win"], "lastq": state["lastq"]}
    # Only when a score-ranked policy will read them: a run of score-free
    # policies has no use for the signals and must not be refused for them.
    if SCORE_CHECK:
        check_signal_mass(sig, S)
    return (cache, sig, last_logits)


# Selection policies. Each returns the indices to keep, sorted ascending.
def _protect(S):
    """Indices that every policy keeps: attention sinks + recent window."""
    keep = set(range(min(SINK, S)))
    keep |= set(range(max(0, S - RECENT), S))
    return keep


def _topk_with_protected(score, budget, S):
    """Keep the protected indices plus the highest-scoring of the rest."""
    score = score[:S].clone().float()
    prot = torch.zeros(S, dtype=torch.bool, device=score.device)
    prot[:min(SINK, S)] = True
    prot[max(0, S - RECENT):] = True
    n_prot = int(prot.sum())
    budget = max(n_prot, min(int(budget), S))
    free = budget - n_prot
    keep = prot.clone()
    if free > 0:
        score = score.masked_fill(prot, float("-inf"))
        idx = torch.topk(score, k=min(free, S - n_prot)).indices
        keep[idx] = True
    return torch.nonzero(keep, as_tuple=True)[0]


def select_indices(method, layer, n_layers, S, budget, sig, keys, vals):
    dev = keys[layer].device
    acc, win, lastq = sig["acc"], sig["win"], sig["lastq"]

    if method == "full":
        return torch.arange(S, device=dev)

    if method == "streamingllm":
        # attention sinks plus one contiguous recent window filling the budget
        b = max(SINK + 1, min(int(budget), S))
        n_sink = min(SINK, S)
        keep = torch.zeros(S, dtype=torch.bool, device=dev)
        keep[:n_sink] = True
        keep[max(0, S - (b - n_sink)):] = True
        return torch.nonzero(keep, as_tuple=True)[0]

    if method == "h2o":
        return _topk_with_protected(acc[layer], budget, S)

    if method == "snapkv":
        s = win[layer].clone()
        s = F.avg_pool1d(s[None, None, :], kernel_size=7, stride=1, padding=3)[0, 0]
        return _topk_with_protected(s, budget, S)

    if method == "pyramidkv":
        # more budget to lower layers, less to higher; same total as uniform.
        # See PYRAMID_LO/PYRAMID_HI: this is the published family at beta=10/3.
        lo, hi = PYRAMID_LO, PYRAMID_HI
        frac = lo + (hi - lo) * (layer / max(1, n_layers - 1))
        b = int(round(budget * frac))
        s = win[layer].clone()
        s = F.avg_pool1d(s[None, None, :], kernel_size=7, stride=1, padding=3)[0, 0]
        return _topk_with_protected(s, b, S)

    if method == "keydiff":
        # geometrically distinctive keys: lowest cosine similarity to mean key.
        # Uses no attention at all, which is KeyDiff's stated advantage.
        k = keys[layer][0].float()                   # [H_kv, S, D]
        k = k.mean(dim=0)                            # [S, D]
        kn = F.normalize(k, dim=-1)
        mu = F.normalize(kn.mean(dim=0, keepdim=True), dim=-1)
        sim = (kn @ mu.T).squeeze(-1)                # [S]
        return _topk_with_protected(-sim, budget, S)

    if method == "tova":
        # Oren et al.: drop the state receiving least attention from the most recent
        # query. One query row rather than a window, which separates it from SnapKV.
        return _topk_with_protected(lastq[layer], budget, S)

    if method == "valueaware":
        # Guo et al.: weight attention by value norm, since attention alone misranks
        # entries with small attention and a large value vector.
        v = vals[layer][0].float()                   # [H_kv, S, D]
        vnorm = v.norm(dim=-1).mean(dim=0)           # [S]
        # acc and vals can sit on different cards under device_map. This is the only
        # method multiplying a score by a cache-derived quantity, so the only one
        # that can hit the mismatch.
        return _topk_with_protected(
            acc[layer][:S].to(dev) * vnorm[:S].to(dev), budget, S)

    if method == "buzz":
        # Zhao et al.: take the local attention maximum within each interval rather
        # than a global top-k, so the whole history is represented.
        # Retention has to be segmented. A fact spans several tokens, and keeping
        # only the highest-scoring one fragments it so it cannot be read back.
        prot = torch.zeros(S, dtype=torch.bool, device=dev)
        prot[:min(SINK, S)] = True
        prot[max(0, S - RECENT):] = True
        n_prot = int(prot.sum())
        budget = max(n_prot, min(int(budget), S))
        free = budget - n_prot
        lo, hi = min(SINK, S), max(0, S - RECENT)
        keep = prot.clone()
        if free > 0 and hi > lo:
            score = acc[layer][:S].clone().float()
            seg = max(1, int(BUZZ_SEG))
            n_seg = max(1, free // seg)
            edges = torch.linspace(lo, hi, steps=n_seg + 1).long().tolist()
            half = seg // 2
            for a, b in zip(edges[:-1], edges[1:]):
                if b <= a:
                    continue
                c = a + int(torch.argmax(score[a:b]))
                keep[max(lo, c - half):min(hi, c - half + seg)] = True
        return torch.nonzero(keep, as_tuple=True)[0]

    raise ValueError("unknown method: %s" % method)


# Numerical compression: nothing is discarded, entries are stored in fewer bits.
# Fake quantisation (quantise then dequantise in place) reproduces the accuracy
# effect without a custom kernel. An entry at b bits costs b/16 of an fp16 one,
# so a quantised row and an eviction row at the same ratio match on memory.
def _fake_quant(x, bits, dim, group=0):
    """Uniform min/max affine quantisation along `dim`, returned dequantised.

    `group` is KIVI's group size: the min and max are taken over runs of that
    many elements along `dim` rather than over the whole axis. It matters most
    at the low bit widths, where one scale spanning thousands of tokens has to
    cover every outlier in them and the step size that follows is far coarser
    than the data needs. group=0 keeps the whole axis in one group, which is
    what this harness did before the group size was exposed.

    An explicit `group` that does not divide the axis is refused rather than
    quietly collapsed to one group. That fallback used to be silent, and
    because the keys are quantised along the sequence it fired on all but one
    prompt length in `group`: the run then wrote rows labelled grouped whose
    keys carried a single scale per channel across the whole sequence. The
    caller hands in a whole number of groups instead, which is what KIVI does
    by leaving the leftover tokens in the full-precision residual.
    """
    qmax = float(2 ** bits - 1)
    n = x.shape[dim]
    g = int(group) if group and group > 0 else n
    if group and group > 0 and g < n and n % g:
        raise ValueError(
            "group=%d does not divide axis %d of length %d; quantising that as "
            "one group would silently measure the ungrouped format instead"
            % (g, dim, n))
    if g >= n or n % g:
        # One group, either because that is what was asked for or because the
        # axis is shorter than a single group.
        mn = x.amin(dim=dim, keepdim=True)
        mx = x.amax(dim=dim, keepdim=True)
        scale = (mx - mn).clamp(min=1e-8) / qmax
        q = torch.round((x - mn) / scale).clamp_(0, qmax)
        return q * scale + mn
    d = dim % x.dim()
    shp = list(x.shape)
    xg = x.reshape(*shp[:d], n // g, g, *shp[d + 1:])
    mn = xg.amin(dim=d + 1, keepdim=True)
    mx = xg.amax(dim=d + 1, keepdim=True)
    scale = (mx - mn).clamp(min=1e-8) / qmax
    q = torch.round((xg - mn) / scale).clamp_(0, qmax)
    return (q * scale + mn).reshape(*shp)


def bits_for_ratio(ratio):
    """fp16 baseline, so `ratio` of the memory is 16*ratio bits per entry."""
    return max(QUANT_MIN_BITS, min(QUANT_MAX_BITS, int(round(16.0 * ratio))))


@torch.no_grad()
def quantise_cache(cache, ratio):
    """
    KIVI: keys quantised PER CHANNEL, values PER TOKEN, on the asymmetry that
    the key cache has structured outliers along particular channels while the
    value cache does not. The most recent RECENT tokens are left in full
    precision, which is KIVI's residual window.
    """
    bits = bits_for_ratio(ratio)
    for li, (k, v) in enumerate(cache_layers(cache)):
        S = k.shape[2]
        split = max(0, S - RECENT)
        # Only whole groups are quantised. KIVI splits the cache the same way:
        # the grouped part holds complete groups and the leftover tokens that
        # cannot fill one stay in the full-precision residual beside the recent
        # window. Flooring here is what makes that true of the keys, which are
        # grouped along the sequence; the values group along head_dim, which
        # 32 divides, so they need nothing.
        #
        # This is load-bearing, not tidying. _fake_quant used to drop silently
        # to ONE group when the axis did not divide, and split = S - RECENT is
        # a multiple of KIVI_GROUP for only one prompt length in KIVI_GROUP, so
        # under KIVI_GROUP=32 nearly every key cache was quantised UNGROUPED
        # while the row said grouped. Finite logits, plausible scores, no error.
        #
        # The cost is that the residual grows from RECENT to at most
        # RECENT + KIVI_GROUP - 1 tokens, so a grouped run holds a few more
        # tokens in fp16 than its ungrouped counterpart. KIVI's own ablation
        # sweeps the residual length over 32, 64, 96 and 128 and finds no
        # consistent trend, which is the range this drift stays inside.
        if KIVI_GROUP > 0:
            split = (split // KIVI_GROUP) * KIVI_GROUP
        if split == 0:
            continue
        kq, vq = k.clone(), v.clone()
        # keys: group along the sequence for each channel  -> dim=2
        kq[:, :, :split, :] = _fake_quant(k[:, :, :split, :].float(), bits,
                                          dim=2, group=KIVI_GROUP).to(k.dtype)
        # values: group along the channel for each token   -> dim=-1
        vq[:, :, :split, :] = _fake_quant(v[:, :, :split, :].float(), bits,
                                          dim=-1, group=KIVI_GROUP).to(v.dtype)
        set_layer(cache, li, kq, vq)
    return cache, bits


# kvpress, used as a reference implementation rather than as a framework.
#
# Five of the nine policies compared here have an implementation released by
# NVIDIA in kvpress, so the obvious check on this harness is to run the same
# prompts through theirs and compare. Only the selection is theirs: the prompt
# split, the question placement, the decode loop and the scorer stay ours, so a
# gap between the arms is attributable to the policy code and not to prompting.
#
# Two conventions differ and both have bitten before:
#   * kvpress `compression_ratio` is the fraction REMOVED. Twenty per cent kept
#     is compression_ratio=0.8.
#   * kvpress SnapKV takes the observation window as `window_size`; the harness
#     calls the same quantity OBS_WINDOW, and Section 7.6.6's sweep is over it,
#     so the two must be set from the same number or the arms are not matched.
#
# ObservedAttentionPress (the kvpress stand-in for H2O) is deliberately absent:
# it needs output_attentions, which forces eager attention, which this arm
# cannot afford at 4k. H2O is therefore validated only indirectly.
# name -> (class, kwargs, inner press class or None)
#
# Three of these are wrappers rather than policies: ChunkKV and AdaKV take a
# ScorerPress and change how its scores are turned into a selection, so they are
# built around SnapKV here, which is the scorer their papers use. KVzip and
# DuoAttention are standalone and take their own parameter names: DuoAttention
# splits heads rather than evicting positions, so its budget knob is
# `head_compression_ratio` and not `compression_ratio`.
KVPRESS_SPEC = {
    "streamingllm": ("StreamingLLMPress", {}, None),
    "snapkv":       ("SnapKVPress", {}, None),
    "pyramidkv":    ("PyramidKVPress", {}, None),
    "tova":         ("TOVAPress", {}, None),
    "keydiff":      ("KeyDiffPress", {}, None),
    "knorm":        ("KnormPress", {}, None),
    "expected":     ("ExpectedAttentionPress", {}, None),
    "chunkkv":      ("ChunkKVPress", {}, "SnapKVPress"),
    # Diagnostic arms. Not policies: the same two presses with one of this
    # harness's conventions imposed at a time, so that a disagreement between
    # the two implementations can be attributed to a named knob instead of
    # reported as unexplained. `_match` is read by make_press, not by kvpress.
    #
    #   snapkvmatched     kvpress's SnapKV, ranked the way select_indices()
    #                     ranks: one score per position after averaging over
    #                     heads, and the leading SINK positions protected.
    #   pyramidkvbeta     kvpress's PyramidKV at this harness's layer ramp
    #                     (beta = 1/PYRAMID_HI) rather than the published 20.
    #   pyramidkvmatched  both of the above at once, which leaves the policy's
    #                     own score as the only remaining difference.
    "snapkvmatched":    ("SnapKVPress", {"_match": True}, None),
    "pyramidkvbeta":    ("PyramidKVPress", {"beta": PYRAMID_BETA}, None),
    "pyramidkvmatched": ("PyramidKVPress",
                         {"beta": PYRAMID_BETA, "_match": True}, None),
}

# Presses this harness cannot measure, and why. Each was tried and each kept the
# whole cache, which would have been recorded as a policy that compresses to a
# fifth and scores badly rather than as a policy that never ran.
#
# Ada-KV and DuoAttention do not shrink the cache at all. Ada-KV computes
# head-wise scores and then returns the keys and values unchanged, storing
# `module.masked_key_indices` for kvpress's patched attention to honour when it
# reads. DuoAttention splits heads into retrieval and streaming kinds. Both are
# per-head allocations, and this harness stores one length per layer and evicts
# the same positions in every head of it, which is the same reason Section 7.5
# gives for their having no row in the comparison. Measuring them needs a
# different harness, not a different flag.
#
# KVzip compresses in a post-pass that wants the tokeniser and the context ids
# it captured by wrapping `model.model.forward`; driving it means handing the
# generation to kvpress's own pipeline, which formats prompts its own way. That
# would make any difference from this review's numbers a difference of prompting
# as much as of policy, which is the one thing this comparison exists to avoid.
KVPRESS_CANNOT = {
    "adakv": "allocates per head and returns the cache unshrunk, masking at "
             "read time through kvpress's patched attention",
    "duoattention": "splits heads into retrieval and streaming kinds, so the "
                    "budget is per head and the cache is not shortened",
    "kvzip": "compresses in a post-pass that needs the tokeniser and kvpress's "
             "own pipeline, which would replace this harness's prompting",
}

# Both implementations smooth the attention scores before ranking them, and both
# do it the same way: F.avg_pool1d over a sliding kernel, stride 1, padded. They
# differ in ONE number. kvpress uses kernel_size=5, which is also the authors'
# own default (FasterDecoding/SnapKV, snapkv/monkeypatch/snapkv_utils.py:
# `kernel_size = 5, pooling = 'avgpool'`); this harness uses 7, the "pooled with
# a 7-wide kernel" recorded in the article's policy-parameter table. Seven is
# therefore a departure from the published method, not a convention kvpress
# happens not to share.
#
# Two earlier comments here were wrong and are recorded because the second was
# written while correcting the first. The original said this harness did no
# pooling at all; it pools. The correction then said kvpress max-pools; it does
# not, it averages, exactly as this harness does (see kvpress/presses/
# snapkv_press.py, which calls F.avg_pool1d).
#
# That matters for what KVPRESS_KERNEL=1 can show. Setting the kernel to one
# removes kvpress's smoothing entirely, moving it from 5 to 1 and so FURTHER from
# this harness's 7, not onto it. It is a third point on the width axis and does
# not isolate anything. KVPRESS_KERNEL=7 makes the smoothing identical, leaving
# nothing in this step to differ, which is what the kvpressfixC stage runs it at.
# -1 leaves kvpress's own default alone.
KVPRESS_KERNEL = int(os.environ.get("KVPRESS_KERNEL", -1))


def _matched_press(base):
    """`base` with this harness's two selection conventions imposed on it.

    Beyond the score itself, two things separate every kvpress ScorerPress from
    select_indices() here, and neither belongs to the policy being compared:

      * kvpress ranks and selects per key-value head, so each head keeps its own
        positions. This harness averages the score over heads and evicts the
        same positions in every head of a layer, which is the property
        Section 7.5 gives for leaving Ada-KV and DuoAttention out of the
        comparison. Averaging the score across heads and broadcasting it back
        makes every head's top-k the same set, which is that convention.
      * this harness protects SINK leading positions as well as the recent
        window; kvpress protects only the window. Four positions in 750 cannot
        move a score much, but leaving them unmatched leaves an explanation.

    The pad value is taken above the press's own window pad so the sinks and the
    window are both inside any budget at least SINK + window wide.
    """
    class Matched(base):
        _checked = False

        def score(self, module, hidden_states, keys, values, attentions, kw):
            s = super().score(module, hidden_states, keys, values, attentions,
                              kw)
            s = s.mean(dim=1, keepdim=True).expand_as(s).contiguous()
            n_sink = min(SINK, s.shape[-1])
            if n_sink > 0:
                s[..., :n_sink] = s.max().item() + 1.0
            if not Matched._checked:
                Matched._checked = True
                if s.ndim == 3 and s.shape[1] > 1 and not bool(
                        (s == s[:, :1]).all()):
                    raise SystemExit(
                        "the matched press did not make its score head-uniform; "
                        "its selection would still be per head and the arm "
                        "would measure nothing it claims to")
                print("matched press: score is head-uniform over %d heads, "
                      "%d sinks pinned" % (s.shape[1], n_sink), flush=True)
            return s

    Matched.__name__ = "HarnessMatched" + base.__name__
    Matched.__qualname__ = Matched.__name__
    return Matched


def _shim_pipes():
    """Stand in for the `pipes` module that Python 3.13 removed.

    kvpress pins fire<0.7, and fire 0.6 opens with `import pipes` for a single
    call to pipes.quote, which is shlex.quote renamed. Kaggle runs Python 3.13,
    where the module is gone, so `import kvpress` dies on an import three
    libraries deep from anything this harness uses. Supplying the one function
    fire wants is steadier than pinning around it: a newer fire satisfies the
    import but leaves kvpress's own pin unmet, and pip is free to resolve the
    pin again on any later push.
    """
    if "pipes" in sys.modules:
        return
    try:
        import pipes  # noqa: F401
    except ImportError:
        import shlex
        import types
        mod = types.ModuleType("pipes")
        mod.quote = shlex.quote
        sys.modules["pipes"] = mod


def make_press(method, ratio):
    """A kvpress press for `method` keeping `ratio` of the cache, or None."""
    if method == "full" or ratio >= 1.0:
        return None
    if method in KVPRESS_CANNOT:
        raise SystemExit(
            "'%s' has a kvpress implementation but this harness cannot measure "
            "it: %s. Measured anyway it would report a full cache as a "
            "one-fifth one." % (method, KVPRESS_CANNOT[method]))
    if method not in KVPRESS_SPEC:
        raise SystemExit(
            "KVPRESS=1 but '%s' has no reference implementation in kvpress; "
            "METHODS must be a subset of full,%s"
            % (method, ",".join(sorted(KVPRESS_SPEC))))
    _shim_pipes()
    import inspect
    import kvpress

    cls_name, extra, inner_name = KVPRESS_SPEC[method]
    extra = dict(extra)
    ratio_arg = extra.pop("_ratio_arg", "compression_ratio")
    match = bool(extra.pop("_match", False))

    def build(name, is_inner):
        cls = getattr(kvpress, name)
        if match and not is_inner:
            cls = _matched_press(cls)
        try:
            params = inspect.signature(cls).parameters
        except (TypeError, ValueError):
            params = {}
        kw = {}
        # The budget goes on whichever object actually holds it: for a wrapper
        # that is the inner scorer, for everything else the press itself.
        if ratio_arg in params:
            kw[ratio_arg] = 1.0 - ratio
        if "window_size" in params:
            kw["window_size"] = OBS_WINDOW
        if "kernel_size" in params and KVPRESS_KERNEL > 0:
            kw["kernel_size"] = KVPRESS_KERNEL
        kw.update({k: v for k, v in extra.items() if k in params} if not is_inner else {})
        return cls(**kw)

    if inner_name:
        inner = build(inner_name, True)
        cls = getattr(kvpress, cls_name)
        press = cls(press=inner)
    else:
        press = build(cls_name, False)
        # A keyword this harness believes it is setting and is not would run the
        # arm at kvpress's default and report it under this arm's name, which is
        # the one failure that looks like a result. Check it landed.
        want = dict(extra)
        if KVPRESS_KERNEL > 0:
            want.setdefault("kernel_size", KVPRESS_KERNEL)
        want.setdefault("window_size", OBS_WINDOW)
        want.setdefault("compression_ratio", 1.0 - ratio)
        for k, v in want.items():
            if not hasattr(press, k):
                continue
            got = getattr(press, k)
            if abs(float(got) - float(v)) > 1e-9:
                raise SystemExit(
                    "press %r was built with %s=%r but reports %r; the arm "
                    "would run at kvpress's default under this harness's name"
                    % (method, k, v, got))
        if match and not type(press).__name__.startswith("HarnessMatched"):
            raise SystemExit(
                "press %r asked for the matched selection conventions and is a "
                "plain %s" % (method, type(press).__name__))
    _log_press(method, press)
    return press


_PRESS_LOGGED = set()


def _log_press(method, press):
    """Print each press's constructed fields once.

    A press takes its parameters from dataclass defaults, so a keyword this
    harness believes it is setting and in fact is not -- a renamed field, a
    wrapper that holds the budget somewhere else -- changes nothing and reports
    nothing. The arms below differ from each other ONLY in these fields, so
    they are written into the log where a later reader can check them against
    what the run claims to have measured.
    """
    if method in _PRESS_LOGGED:
        return
    _PRESS_LOGGED.add(method)
    fields = {}
    for obj, prefix in ((press, ""), (getattr(press, "press", None), "inner.")):
        if obj is None:
            continue
        for k in ("compression_ratio", "window_size", "kernel_size", "beta"):
            if hasattr(obj, k):
                fields[prefix + k] = getattr(obj, k)
    print("press %-18s %-28s %s"
          % (method, type(press).__name__,
             " ".join("%s=%s" % kv for kv in sorted(fields.items()))),
          flush=True)


def kvpress_prefill(model, ids, press):
    """Prefill under `press` and return (cache, logits, kept, lengths).

    `kept` is the MEAN entries per layer, which is what compress() returns for
    the harness's own policies. Reading the max instead, as the first version of
    this did, is right for every head-uniform press and wrong for the one press
    that is not: PyramidKV gives lower layers a larger budget than upper ones, so
    its max was recorded as 39 per cent of the context where the mean, and the
    budget actually requested, was a fifth. Every ratio it reported was wrong by
    that factor.
    """
    with torch.no_grad():
        if press is None:
            out = model(ids, use_cache=True)
        else:
            with press(model):
                out = model(ids, use_cache=True)
    cache = out.past_key_values
    lens = [int(k.shape[2]) for k, _ in cache_layers(cache)]
    kept = float(sum(lens)) / len(lens)
    return cache, out.logits[:, -1:].clone(), kept, (min(lens), max(lens))


QUANT_METHODS = {"kivi"}


@torch.no_grad()
def compress(cache, method, S, ratio, sig):
    """
    Returns (cache, effective_entries). For eviction policies that is the mean
    number of entries retained. For the quantisation family nothing is
    discarded, so the comparable quantity is the memory-equivalent entry count:
    S entries at b bits cost the same as S*b/16 entries at fp16.
    """
    if method == "full" or ratio >= 1.0:
        return cache, S
    if method in QUANT_METHODS:
        cache, bits = quantise_cache(cache, ratio)
        return cache, S * bits / 16.0
    kvs = cache_layers(cache)
    n_layers = len(kvs)
    budget = max(SINK + RECENT + 1, int(round(ratio * S)))
    keys = [k for k, _ in kvs]
    vals = [v for _, v in kvs]
    total = 0
    for li, (k, v) in enumerate(kvs):
        idx = select_indices(method, li, n_layers, S, budget, sig, keys, vals)
        idx = idx.to(k.device, dtype=torch.long)
        set_layer(cache, li, k.index_select(2, idx), v.index_select(2, idx))
        total += int(idx.numel())
    return cache, total / n_layers


# Decode: a manual greedy loop, which keeps generate()'s cache bookkeeping out.
_NONFINITE_SEEN = [0]


def check_finite(logits, where):
    """Fail loudly on non-finite logits instead of silently decoding token 0.

    argmax over a vector containing NaN or inf returns index 0 on CUDA, and
    index 0 is a printable character in every vocabulary this harness uses
    ("!" in Qwen's). The run therefore does not crash: it produces fluent-
    looking text with characters injected at random positions, scores badly,
    and reports completion. That is exactly what happened to the Qwen2.5-7B
    sweep of 2026-11-13, which burned 7.7 hours of quota and corrupted 59 per
    cent of its rows -- including 48 per cent of the UNCOMPRESSED rows -- before
    anyone looked at the strings. The cause is running a bfloat16-trained model
    in float16 on a T4, which has no hardware bfloat16; the cost was entirely in
    not noticing.

    Raising here turns a silent eight-hour waste into a first-minute failure.
    It is deliberately an exception and not a warning: a results file that
    reaches analysis with corrupted rows in it is worse than no file, because
    the corruption looks like a finding about model scale.
    """
    if torch.isfinite(logits).all():
        return
    _NONFINITE_SEEN[0] += 1
    raise RuntimeError(
        "non-finite logits at %s: the model is numerically unstable in %s. "
        "argmax would return token id 0 and the run would complete with "
        "corrupted text. If this model was trained in bfloat16 it cannot be "
        "run in float16 on this hardware; pick a float16-safe model or a "
        "device with bfloat16 support." % (where, DTYPE))


@torch.no_grad()
def decode(model, tokenizer, cache, first_logits, orig_len, max_new=MAX_NEW):
    """
    Greedy decode from a (possibly compressed) cache.

    Two different position quantities have to be kept apart, and conflating
    them is what makes a compressed cache produce garbage:

      cache_position -- where the new entry is written, and how wide the causal
                        mask is. Must follow the PHYSICAL (compressed) length.
      position_ids   -- the RoPE phase of the new token. Must continue from the
                        ORIGINAL sequence length, because eviction does not
                        re-index the retained keys: they keep the phase they
                        were given at prefill. Using the compressed length here
                        puts the query ~450 positions away from keys it should
                        be adjacent to, and retrieval collapses to zero.
    """
    toks = []
    check_finite(first_logits[:, -1], "prefill")
    nxt = first_logits[:, -1].argmax(-1, keepdim=True)
    dev = nxt.device
    eos = tokenizer.eos_token_id
    for step in range(max_new):
        tid = int(nxt[0, 0])
        if eos is not None and tid == eos:
            break
        toks.append(tid)
        phys = cache_seq_len(cache)
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True,
                    attention_mask=torch.ones(1, phys + 1, dtype=torch.long,
                                              device=dev),
                    cache_position=torch.tensor([phys], device=dev),
                    position_ids=torch.tensor([[orig_len + step]], device=dev))
        cache = out.past_key_values
        check_finite(out.logits[:, -1], "decode step %d" % step)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    # Pinned rather than left to the tokenizer default, which is not the same across
    # the models compared here: Qwen2.5 ships False, Llama-3.1 ships True.
    return tokenizer.decode(toks, skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)


@torch.no_grad()
def extend_with_text(model, tokenizer, cache, text, orig_len):
    """
    Forward `text` onto an already-compressed cache and return
    (cache, logits, new_orig_len).

    This is what makes the reuse condition a real test rather than a re-run:
    the cache was compressed while a DIFFERENT question was visible, and is now
    asked to serve this one without being rebuilt. Positions follow the same
    rule as decode() -- cache_position tracks the physical compressed length,
    position_ids continue from the original uncompressed length, because
    eviction never re-indexed the retained keys.
    """
    ids = tokenizer(text, add_special_tokens=False,
                    return_tensors="pt").input_ids.to(next(model.parameters()).device)
    L = ids.shape[1]
    phys = cache_seq_len(cache)
    dev = ids.device
    out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                attention_mask=torch.ones(1, phys + L, dtype=torch.long, device=dev),
                cache_position=torch.arange(phys, phys + L, device=dev),
                position_ids=torch.arange(orig_len, orig_len + L,
                                          device=dev).unsqueeze(0))
    return out.past_key_values, out.logits[:, -1:].clone(), orig_len + L


# Runner.
def load_done(path):
    """
    Resume key. `task` is carried so a RULER run and a synthetic run can share
    one results file without either skipping the other's cells; it is the empty
    string for synthetic rows, which is what they were written with before
    RULER existed, so old files still resume correctly.
    """
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r.get("task", ""), r["method"], r["ratio"],
                              r["depth"], r["trial"],
                              r.get("condition", "qlast")))
                except Exception:
                    pass
    return done


def _transformers_version():
    """Version string of the installed transformers, or why it is unknown."""
    try:
        import transformers
        return transformers.__version__
    except Exception as exc:                     # pragma: no cover
        return "unknown (%s)" % exc


def report_hardware():
    """
    Printed at startup so every log records what it actually ran on. Kaggle's
    script kernels do not let the API ask for a specific accelerator, so the
    only reliable way to know whether a model will fit is to have the run say
    what it was given.
    """
    print("env: python %s" % sys.version.split()[0], flush=True)
    print("env: torch %s  cuda %s  transformers %s"
          % (torch.__version__, torch.version.cuda, _transformers_version()),
          flush=True)
    if not torch.cuda.is_available():
        print("hardware: cpu", flush=True)
        return 0
    n = torch.cuda.device_count()
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print("hardware: cuda:%d %s %.1f GiB"
              % (i, p.name, p.total_memory / 1024 ** 3), flush=True)
    return n


def hf_auth():
    """Make an HF token available to `from_pretrained`, without ever logging it.

    Order of preference: a Kaggle Secret named HF_TOKEN, then the HF_TOKEN or
    HUGGING_FACE_HUB_TOKEN environment variable, then anonymous access.

    Two deliberate choices here. First, the token is exported into the
    environment rather than passed to `from_pretrained(token=...)`: transformers
    and huggingface_hub both read HF_TOKEN on their own, so nothing downstream
    has to carry the value around, and it cannot end up in a traceback frame or
    a repr. Second, only the SOURCE is printed, never the value and never a
    prefix of it -- a kernel log is a public artefact the moment the notebook
    is shared, and a leaked prefix is still a leak.

    Returns True if a token was found. Anonymous is not an error: every model
    used in this study (Qwen2.5, Phi-3.5) is ungated, so a missing token must
    degrade quietly rather than abort a multi-hour run.
    """
    tok = None
    src = "anonymous (no token found; fine for ungated models)"
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            src = "kaggle secret HF_TOKEN"
    except Exception:
        tok = None                      # not on Kaggle, or secret not attached
    if not tok:
        tok = (os.environ.get("HF_TOKEN")
               or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        if tok:
            src = "environment"
    if tok:
        tok = tok.strip()
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    print("hf auth: %s" % src, flush=True)
    return bool(tok)


def resolved_attn_impl(model):
    """The attention implementation the model actually uses, lower-cased."""
    return str(getattr(model.config, "_attn_implementation", None)
               or getattr(model.config, "attn_implementation", None)
               or "unknown").strip().lower()


def build_model():
    torch.manual_seed(SEED)
    n_gpu = report_hardware()
    have_token = hf_auth()
    # The tokenizer is the first network call, so a gated repo fails here rather
    # than hours in. The stock error says the repo was not found.
    try:
        tok = AutoTokenizer.from_pretrained(MODEL)
    except Exception as exc:
        msg = str(exc).lower()
        gated = any(w in msg for w in ("gated", "401", "403", "awaiting a review",
                                       "not authorized", "restricted", "access to model"))
        if gated:
            raise SystemExit(
                "\ncannot access %s -- it is gated and no usable token was found "
                "(hf_auth reported: token present = %s).\n"
                "  1. accept the licence at https://huggingface.co/%s\n"
                "  2. on the Kaggle notebook: Add-ons -> Secrets -> add HF_TOKEN, "
                "then ATTACH it to this notebook\n"
                "  3. re-push.\n"
                "Note: a kernel created by `kernels/push` starts with NO secrets "
                "attached, so the first run of a gated model always needs this "
                "second pass. Ungated models (Qwen2.5, Phi-3.5) are unaffected.\n"
                % (MODEL, have_token, MODEL))
        raise
    # Spread across cards only when asked and only when there is more than one.
    # An automatic device map on one card adds accelerate hooks for no benefit
    # and will offload to CPU rather than fail.
    multi = os.environ.get("MULTI_GPU", "") == "1" and n_gpu > 1
    kw = dict(attn_implementation=ATTN_IMPL)
    if multi:
        # The cap has to force an even split, not merely fit the weights. The device
        # map fills cards in order, so a cap near a card's capacity puts most of the
        # model on card 0 and leaves it no room for activations. 60% keeps it even.
        per_card = min(torch.cuda.get_device_properties(i).total_memory
                       for i in range(n_gpu)) / 1024 ** 3
        cap = max(1.0, per_card * 0.60)
        # 'balanced' splits evenly by design. 'auto' is an alias for it in current
        # transformers but meant greedy fill in older versions.
        kw.update(device_map="balanced",
                  max_memory={i: "%.1fGiB" % cap for i in range(n_gpu)})
        print("sharding model over %d GPUs, %.1f GiB cap each (card = %.1f GiB)"
              % (n_gpu, cap, per_card), flush=True)
    try:                      # transformers >= 5 renamed torch_dtype -> dtype
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=DTYPE, **kw)
    model = (model if multi else model.to(DEVICE)).eval()
    # The implementation the model RESOLVED, not the one requested. The startup
    # check above can only see the environment variable; transformers can fall
    # back to a different backend and still load without complaint.
    resolved = resolved_attn_impl(model)
    print("attention implementation: requested=%s resolved=%s hooks=%d"
          % (ATTN_IMPL, resolved, ATTN_HOOKS), flush=True)
    check_attention_config(METHODS, resolved, KVPRESS,
                           where="the resolved attention implementation")
    if resolved != str(ATTN_IMPL).strip().lower():
        print("  WARNING: requested ATTN_IMPL=%s but the model resolved %s; "
              "the log and the result rows report the resolved one"
              % (ATTN_IMPL, resolved), flush=True)
    if multi:
        # Refuse a silent offload. A tighter cap makes accelerate more willing to use
        # cpu or disk, which does not fail, it just runs about 50x slower.
        dmap = getattr(model, "hf_device_map", None) or {}
        off = sorted({str(v) for v in dmap.values()
                      if str(v) in ("cpu", "disk")})
        if off:
            raise SystemExit(
                "model was offloaded to %s under max_memory=%.1fGiB per card. "
                "Raise the cap or use a smaller model; a run with offloaded "
                "layers would finish, slowly, and its timings would be "
                "meaningless." % (", ".join(off), cap))
        # Settle the placement question in the log rather than inferring it
        # from an OOM later.
        for i in range(n_gpu):
            print("placed: cuda:%d holds %.2f GiB of weights"
                  % (i, torch.cuda.memory_allocated(i) / 1024 ** 3), flush=True)
        n_layers = len({str(v) for v in dmap.values()}) if dmap else 0
        print("device map spans %d distinct devices" % n_layers, flush=True)
    ok = install_ragged_mask_patch(model)
    print("ragged-mask patch installed: %s" % ok, flush=True)
    if LEGACY_MASK:
        print("  LEGACY_MASK=1: reproducing the pre-fix ragged mask ON PURPOSE. "
              "Rows from this run measure the bug, not the policy.", flush=True)
    # Every policy whose per-layer kept count can differ. startswith covers the
    # diagnostic arms pyramidkvbeta and pyramidkvmatched, which leave exactly the
    # same ragged cache. BUZZ belongs here too and was missed until 2026-11-29:
    # its segment windows overlap and are clipped at the sink and recent edges,
    # so the count comes out data-dependent per layer. Everything built on
    # _topk_with_protected keeps a fixed budget and is uniform by construction.
    ragged = [m for m in METHODS
              if m.startswith("pyramidkv") or m.startswith("buzz")]
    if not ok and ragged:
        # Refuse rather than warn. On transformers 5.x an unpatched ragged
        # layer raises a shape error, but 4.x eager sliced a too-wide mask from
        # the wrong end without raising, and a warning let that run to
        # completion with plausible rows.
        raise SystemExit(
            "the ragged-mask patch did not install on every layer of this "
            "model, and %s leave a ragged cache. Their masks would be wrong "
            "or raise mid-run. Drop those methods or extend "
            "install_ragged_mask_patch to this architecture."
            % ", ".join(ragged))
    return tok, model


def main_ruler():
    # One driver, two tasksets. RULER and LooGLE differ only in where the samples
    # come from and how a generation is scored, which keeps them comparable.
    loader = loogle_load if TASKSET == "loogle" else ruler_load
    scorer = loogle_score if TASKSET == "loogle" else ruler_score
    label = "loogle" if TASKSET == "loogle" else "ruler"
    # The length label the result rows carry, which is what the table
    # generators' mixed-length guard reads.
    cfg_label = (str(LOOGLE_CTX) if TASKSET == "loogle" else RULER_CONFIG)
    print("model=%s device=%s TASKSET=%s config=%s"
          % (MODEL, DEVICE, label, cfg_label), flush=True)
    if PROMPT_COMPRESS == "none":
        tok, model = build_model()
        samples = loader(tok)
    else:
        # Order matters here. The compressor is a separate model, and for
        # LongLLMLingua a 7B one, so it is loaded, used and freed before the
        # target model exists. Loading the tokenizer on its own is cheap and is
        # all the loader needs.
        from transformers import AutoTokenizer
        samples = compress_prompts(loader(AutoTokenizer.from_pretrained(MODEL)))
        tok, model = build_model()
    if "qdecoy" in RULER_CONDITIONS:
        attach_decoys(tok, samples)
        n_dec = sum(1 for s in samples if s.get("decoy"))
        print("  decoys attached to %d of %d samples" % (n_dec, len(samples)),
              flush=True)
    if any(c in RULER_CONDITIONS for c in _SECOND_Q_CONDS):
        n_two = attach_second_question(samples)
        print("  second questions built for %d of %d samples (only %s qualify)"
              % (n_two, len(samples), ", ".join(_MULTIKEY)), flush=True)
        if not n_two:
            raise SystemExit(
                "no sample yields a second question, so the reuse conditions "
                "would measure nothing: RULER_TASKS must include one of %s"
                % ", ".join(_MULTIKEY))
    tasks = []
    for s in samples:
        if s["task"] not in tasks:
            tasks.append(s["task"])
    print("%s: %d samples over %d task(s) (%s)"
          % (label.upper(), len(samples), len(tasks), ",".join(tasks)), flush=True)
    if label == "loogle":
        print("  %d distinct document(s), truncated to %s tokens"
              % (len({s.get("doc", "") for s in samples}),
                 LOOGLE_CTX or "their natural length"), flush=True)

    done = load_done(RESULTS_PATH)
    print("resuming: %d runs already recorded" % len(done), flush=True)

    # One cell is one (method, ratio) pair: 'full' only at ratio 1.0, every other
    # method only below it.
    cells = [(m, r) for m in METHODS for r in RATIOS
             if (m == "full") == (r == 1.0)]
    # Pass-through cells last, for memory rather than correctness: see note 4.
    cells.sort(key=lambda mr: (mr[0] == "full" or mr[1] >= 1.0))
    # A sample with no spare needle cannot be asked a second question, so it
    # is dropped from the reuse arms rather than scored against an answer its
    # document does not contain.
    groups = [(c, smp) for c in RULER_CONDITIONS for smp in samples
              if c not in _SECOND_Q_CONDS
              or smp.get("second_question")]
    if NSHARDS > 1:
        allg = len(groups)
        groups = [g for i, g in enumerate(groups) if i % NSHARDS == SHARD]
        print("shard %d/%d: %d of %d groups"
              % (SHARD, NSHARDS, len(groups), allg), flush=True)
    n_total = len(groups) * len(cells)
    print("grid: %d cells over %d (condition, sample) groups; prefill reuse %s"
          % (n_total, len(groups), "ON" if PREFILL_REUSE else "OFF"), flush=True)

    fh = open(RESULTS_PATH, "a", encoding="utf-8")
    n = 0

    def run_cell(cond, smp, method, ratio, cache, sig, S, suffix_text,
                 pre_secs, shared_by, kept=None, span=None):
        """Compress, answer, score, record. `cache` must hold the master view.

        `kept` is passed only by the kvpress arm, where the cache arrives
        already compressed by the reference implementation and calling
        compress() again would evict twice."""
        t0 = time.time()
        if kept is None:
            cache, kept = compress(cache, method, S, ratio, sig)
            # Record the per-layer spread for this harness's own policies too, not
            # only the kvpress arm. Without it PyramidKV's raggedness is inferred
            # from the budget line rather than observed, and the two
            # implementations cannot be compared layer for layer.
            _lens = [int(k.shape[2]) for k, _ in cache_layers(cache)]
            span = (min(_lens), max(_lens))
        # Question and answer prefix are forwarded onto the already compressed cache.
        # Under qhidden no policy saw the question while choosing what to keep.
        cache, first_logits, S_eff = extend_with_text(
            model, tok, cache, suffix_text, S)
        text = decode(model, tok, cache, first_logits, orig_len=S_eff,
                      max_new=smp["max_new"])
        # The reuse arms are scored against the SECOND question's answer,
        # because that is the question the model was asked.
        answers = (smp["second_answers"]
                   if cond in _SECOND_Q_CONDS else smp["answers"])
        score = scorer(smp["task"], text, answers)
        rec = dict(taskset=label, task=smp["task"], method=method,
                   ratio=ratio, depth=-1.0, trial=smp["index"],
                   condition=cond, ruler_config=cfg_label,
                   decoy_from=smp.get("decoy_from", -1),
                   second_key=smp.get("second_key", ""),
                   asked_depth=smp.get("asked_depth", -1.0),
                   second_depth=smp.get("second_depth", -1.0),
                   kept_min=(span[0] if span else -1),
                   kept_max=(span[1] if span else -1),
                   attn_impl=resolved_attn_impl(model), attn_hooks=ATTN_HOOKS,
                   legacy_mask=int(LEGACY_MASK), kvpress=KVPRESS, kivi_group=KIVI_GROUP,
                   prompt_compress=PROMPT_COMPRESS,
                   prompt_rate=(round(smp["kept_ctx_tokens"] / smp["orig_ctx_tokens"], 4)
                                if smp.get("orig_ctx_tokens") else 1.0),
                   model=MODEL, ctx=S, seq_len=S, kept=round(kept, 2),
                   actual_ratio=round(kept / S, 4),
                   answer=" | ".join(map(str, answers))[:120],
                   output=text.strip()[:160],
                   score=round(score, 4), hit=int(score >= 0.999),
                   secs=round(time.time() - t0, 2),
                   # Prefill is shared across prefill_shared_by cells, so this row's wall-clock is
                   # secs + prefill_secs / prefill_shared_by.
                   prefill_secs=round(pre_secs, 2),
                   prefill_shared_by=shared_by)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        print("[%5d/%5d] %-8s %-12s r=%.2f %-16s #%d -> %.2f (%.1fs)"
              % (n, n_total, cond, method, ratio, smp["task"],
                 smp["index"], score, rec["secs"]), flush=True)
        del cache, first_logits

    for cond, smp in groups:
        todo = [(m, r) for (m, r) in cells
                if (smp["task"], m, r, -1.0, smp["index"], cond) not in done]
        if not todo:
            n += len(cells)
            continue
        prefix_text, suffix_text = ruler_prompt(tok, smp, cond)
        ids = tok(prefix_text, add_special_tokens=False,
                  return_tensors="pt").input_ids.to(DEVICE)
        S = ids.shape[1]

        if KVPRESS:
            # One prefill per cell: the press compresses inside it, so there is
            # no uncompressed master view to rebind to.
            for method, ratio in todo:
                n += 1
                t_pre = time.time()
                cache, _logits, kept, span = kvpress_prefill(
                    model, ids, make_press(method, ratio))
                pre_secs = time.time() - t_pre
                run_cell(cond, smp, method, ratio, cache, None, S, suffix_text,
                         pre_secs, 1, kept=kept, span=span)
                del cache, _logits
        elif PREFILL_REUSE:
            t_pre = time.time()
            cache, sig, _ = prefill_with_scores(model, ids)
            pre_secs = time.time() - t_pre
            master_kv = [(k, v) for k, v in cache_layers(cache)]
            for method, ratio in todo:
                n += 1
                # Unconditional and first: see note 2.
                rebind_cache(cache, master_kv)
                run_cell(cond, smp, method, ratio, cache, sig, S, suffix_text,
                         pre_secs, len(todo))
            del cache, sig, master_kv
        else:
            for method, ratio in todo:
                n += 1
                t_pre = time.time()
                cache, sig, _ = prefill_with_scores(model, ids)
                pre_secs = time.time() - t_pre
                run_cell(cond, smp, method, ratio, cache, sig, S, suffix_text,
                         pre_secs, 1)
                del cache, sig
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    fh.close()
    print("\nDone. Results at %s" % RESULTS_PATH)


def main():
    if TASKSET in ("ruler", "loogle"):
        return main_ruler()
    print("model=%s device=%s ctx=%d" % (MODEL, DEVICE, CTX), flush=True)
    tok, model = build_model()

    done = load_done(RESULTS_PATH)
    print("resuming: %d runs already recorded" % len(done), flush=True)

    grid = list(itertools.product(CONDITIONS, METHODS, RATIOS, DEPTHS,
                                  range(N_TRIALS)))
    # 'full' only needs ratio 1.0; other methods do not need ratio 1.0
    grid = [g for g in grid
            if (g[1] == "full") == (g[2] == 1.0)]

    fh = open(RESULTS_PATH, "a", encoding="utf-8")
    for n, (cond, method, ratio, depth, trial) in enumerate(grid, 1):
        if ("", method, ratio, depth, trial, cond) in done:
            continue
        rng = random.Random(SEED * 100003 + trial * 1009 + int(depth * 1000))
        prompt, answer, followup = make_sample(tok, CTX, depth, rng,
                                               condition=cond)
        ids = tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
        S = ids.shape[1]

        t0 = time.time()
        cache, sig, first_logits = prefill_with_scores(model, ids)
        S_eff = S

        cache, kept = compress(cache, method, S_eff, ratio, sig)
        if followup is not None:
            # the cache was compressed with a DIFFERENT question visible;
            # serve this one from it without rebuilding
            cache, first_logits, S_eff = extend_with_text(
                model, tok, cache, followup, S_eff)
        text = decode(model, tok, cache, first_logits, orig_len=S_eff)
        hit = int(answer in text)

        rec = dict(taskset="synthetic", task="", method=method, ratio=ratio,
                   depth=depth, trial=trial,
                   condition=cond, distractors=DISTRACTORS,
                   haystack=HAYSTACK,
                   attn_impl=resolved_attn_impl(model), attn_hooks=ATTN_HOOKS,
                   legacy_mask=int(LEGACY_MASK), kvpress=KVPRESS, kivi_group=KIVI_GROUP,
                   model=MODEL, ctx=CTX, seq_len=S, kept=round(kept, 2),
                   actual_ratio=round(kept / S, 4),
                   answer=answer, output=text.strip()[:120], hit=hit,
                   score=float(hit),
                   secs=round(time.time() - t0, 2))
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        print("[%4d/%4d] %-8s %-12s r=%.2f d=%.2f t%d -> %s (%.1fs)"
              % (n, len(grid), cond, method, ratio, depth, trial,
                 "HIT " if hit else "miss", rec["secs"]), flush=True)
        del cache, sig, first_logits
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    fh.close()
    print("\nDone. Results at %s" % RESULTS_PATH)


if __name__ == "__main__":
    main()
