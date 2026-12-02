r"""Prove that the ragged-cache mask patch means the same thing to every
attention implementation.

    python test_ragged_mask.py

Builds a tiny Llama twice from the same weights, once with
attn_implementation="eager" and once with "sdpa", gives each the same ragged
cache -- a different kept length per layer, which is what PyramidKV and BUZZ
produce -- forwards a multi-token suffix onto it and decodes
greedily. The two must produce identical logits and identical tokens. A uniform
cache is run alongside, which never triggers the patch at all and so must agree
trivially.

Agreement between the two implementations is necessary but NOT sufficient, and
on its own it is a weak test: a patch that keeps the wrong end of the mask
(am[..., :want]) or drops the causal block entirely is wrong in both
implementations identically, so both agree and the test would pass. So the mask
each layer actually receives is also checked against the analytic truth -- every
cached position attendable, then a lower-triangular block over the q new tokens
-- and the run must be shown to have exercised both dtypes, or a silent fallback
to eager on both builds would make the comparison vacuous.

Three cache layouts are used. One descending, as PyramidKV produces. One where
layer 0 is not the longest, which is what BUZZ produces and which is the case
that reaches the widening branch, because transformers sizes the shared mask
from layer 0 rather than from the longest layer.

Why this test exists. install_ragged_mask_patch() has to replace a mask built
for the longest layer with one of this layer's width. It used to do that by
writing zeros of the incoming mask's dtype, on the reasoning that an all-zero
mask attends everywhere. That is true of the additive float mask eager
supplies. It is false of the boolean mask sdpa supplies, where False means
masked, so the patch told every layer shorter than the longest to attend to
nothing. The failure was silent in three separate ways: a fully masked row
returns zeros rather than NaN, so check_finite never fired; the run completed
and wrote plausible-looking rows; and the severe form fell only on PyramidKV
under sdpa, the one ragged policy the sdpa stages run, so every other arm of
every run agreed. PyramidKV is not the only ragged policy: BUZZ is ragged too,
and under eager both of them lost the causal block over the question. It cost a published comparison -- PyramidKV read 7.7 on the sdpa runs,
and the gap was nearly attributed to the library being compared against. The
eager figure is not a clean reference either: there the same rebuild erased the
causal block over the question, which touches PyramidKV and BUZZ alike and has
not been quantified.

The property under test is dtype semantics, not kernels, so a small model on
CPU exercises the same logic and costs no GPU quota.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import kv_bench as kb

S, QN, NEW = 200, 10, 5
RAGGED = [160, 120, 80, 40]      # descending, as PyramidKV's ramp gives
NONMONO = [100, 160, 60, 120]    # layer 0 not longest, as BUZZ gives
UNIFORM = [100, 100, 100, 100]
SINK, RECENT = 4, 32


def keep_idx(b):
    """A fixed keep-set of size b: sinks, recent window, then a spread fill."""
    keep = set(range(SINK)) | set(range(S - RECENT, S))
    rest = [i for i in range(S) if i not in keep]
    need = b - len(keep)
    if need > 0:
        step = max(1, len(rest) // need)
        keep |= set(rest[::step][:need])
    return torch.tensor(sorted(keep)[:b], dtype=torch.long)


MASK_ERRORS = []
MASKS_CHECKED = {}   # impl -> how many layer masks were really compared


def install_truth_check(model, impl):
    """Record the mask each layer really gets, and check it against the truth.

    Wraps every attention forward BEFORE the patch is installed, so the patch
    ends up outside this wrapper and what is seen here is the mask as resized,
    which is the thing under test. The expected mask is exact: with batch 1 and
    nothing padded, query row j of the q new tokens may attend to key column c
    if and only if c <= past + j.
    """
    for layer in model.model.layers:
        attn = layer.self_attn
        orig = attn.forward

        def make(attn_mod, _orig=orig):
            def fwd(*args, **kw):
                am = kw.get("attention_mask", None)
                pkv = kw.get("past_key_values", kw.get("past_key_value", None))
                hs = kw.get("hidden_states", args[0] if args else None)
                # A None mask means "plain causal over this layer's own keys",
                # which sdpa uses for single-token steps. Correct, nothing to check.
                if am is not None and pkv is not None and hs is not None:
                    try:
                        li = attn_mod.layer_idx
                        past = kb.cache_layers(pkv)[li][0].shape[2]
                        q = hs.shape[1]
                    except Exception:
                        past = q = None
                    if past is not None and am.dim() == 4:
                        MASKS_CHECKED[impl] = MASKS_CHECKED.get(impl, 0) + 1
                        want = past + q
                        if am.shape[-1] != want:
                            MASK_ERRORS.append(
                                "%s L%d: width %d, expected %d"
                                % (impl, li, am.shape[-1], want))
                        else:
                            m = am[0, 0]
                            cols = torch.arange(want).unsqueeze(0)
                            rows = torch.arange(q).unsqueeze(1)
                            should = cols <= (past + rows)
                            if am.dtype == torch.bool:
                                got = m
                            else:
                                got = m > -1.0   # additive: 0 attends, -inf masks
                            if not bool((got == should).all()):
                                bad = int((got != should).sum())
                                MASK_ERRORS.append(
                                    "%s L%d: %d of %d mask cells wrong (past=%d q=%d)"
                                    % (impl, li, bad, want * q, past, q))
                return _orig(*args, **kw)
            return fwd

        attn.forward = make(attn)


def build(impl, state):
    cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=len(RAGGED), num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048,
                      attn_implementation=impl)
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval().to(torch.float32)
    model.load_state_dict(state)
    try:
        model.set_attn_implementation(impl)
    except Exception:
        pass
    got = getattr(model.config, "_attn_implementation", None)
    if got != impl:
        # A silent fallback would make the cross-implementation comparison
        # vacuous: both arms would be eager and would agree for the wrong reason.
        raise SystemExit("asked for %s, model resolved %s" % (impl, got))
    install_truth_check(model, impl)
    if not kb.install_ragged_mask_patch(model):
        raise SystemExit("the ragged mask patch did not install")
    return model


def run(model, ids, suffix, budgets):
    """Compress to `budgets`, forward the suffix, decode greedily."""
    idxs = [keep_idx(b) for b in budgets]
    with torch.no_grad():
        out = model(ids, use_cache=True)
    cache = out.past_key_values
    for li, (k, v) in enumerate(kb.cache_layers(cache)):
        kb.set_layer(cache, li, k.index_select(2, idxs[li]).contiguous(),
                     v.index_select(2, idxs[li]).contiguous())
    phys = kb.cache_seq_len(cache)
    with torch.no_grad():
        out = model(input_ids=suffix, past_key_values=cache, use_cache=True,
                    attention_mask=torch.ones(1, phys + QN, dtype=torch.long),
                    cache_position=torch.arange(phys, phys + QN),
                    position_ids=torch.arange(S, S + QN).unsqueeze(0))
    logits = out.logits[:, -1:].clone()
    if not bool(torch.isfinite(logits).all()):
        raise SystemExit("non-finite logits after the suffix forward")
    cache = out.past_key_values
    toks, nxt = [], logits[:, -1].argmax(-1, keepdim=True)
    for step in range(NEW):
        toks.append(int(nxt[0, 0]))
        phys = kb.cache_seq_len(cache)
        with torch.no_grad():
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True,
                        attention_mask=torch.ones(1, phys + 1, dtype=torch.long),
                        cache_position=torch.tensor([phys]),
                        position_ids=torch.tensor([[S + QN + step]]))
        cache = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    return logits, toks


def main():
    cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=len(RAGGED), num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048)
    torch.manual_seed(0)
    state = LlamaForCausalLM(cfg).eval().to(torch.float32).state_dict()

    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 256, (1, S), generator=g)
    suffix = torch.randint(0, 256, (1, QN), generator=g)

    layouts = (("uniform", UNIFORM), ("ragged", RAGGED), ("nonmono", NONMONO))

    got = {}
    for impl in ("eager", "sdpa"):
        model = build(impl, state)
        for kind, budgets in layouts:
            got[(impl, kind)] = run(model, ids, suffix, budgets)

    failures = []
    for kind, _ in layouts:
        (la, ta), (lb, tb) = got[("eager", kind)], got[("sdpa", kind)]
        close = torch.allclose(la, lb, atol=1e-5, rtol=1e-4)
        print("%-8s cache: eager vs sdpa  logits %s  tokens %s"
              % (kind, "agree" if close else "DIFFER",
                 "agree" if ta == tb else "DIFFER"))
        if not close or ta != tb:
            failures.append(
                "%s cache: eager %s / %s, sdpa %s / %s"
                % (kind, round(float(la.sum()), 5), ta,
                   round(float(lb.sum()), 5), tb))

    # The two implementations agreeing proves nothing unless the mask each one
    # received was itself right. This is what catches a patch that keeps the
    # wrong end of the mask, or drops the causal block: wrong in both arms
    # identically, so the arms still agree.
    if MASK_ERRORS:
        failures.extend(MASK_ERRORS[:12])
        if len(MASK_ERRORS) > 12:
            failures.append("... and %d more mask errors" % (len(MASK_ERRORS) - 12))
    else:
        print("mask ground truth: every resized mask matched c <= past + j")

    # A truth check that silently skipped every layer would pass vacuously: its
    # own pre-read sits in a try/except. Require that masks were compared.
    for impl in ("eager", "sdpa"):
        if MASKS_CHECKED.get(impl, 0) == 0:
            failures.append("no %s mask was ever compared against the truth" % impl)
    print("masks compared: %s" % MASKS_CHECKED)

    # Both dtypes must have been seen. Requiring the set to be non-empty is not
    # enough: if sdpa silently fell back to eager, only float would appear and
    # the dtype trap this test exists for would go unexercised.
    want_dtypes = {torch.bool, torch.float32}
    if not want_dtypes <= kb._MASK_DTYPE_SEEN:
        failures.append(
            "only %s reached the patch; both bool and float must, or the "
            "eager/sdpa dtype difference was never exercised"
            % (sorted(str(d) for d in kb._MASK_DTYPE_SEEN) or "nothing"))
    else:
        print("mask dtypes resized: %s"
              % ", ".join(sorted(str(d) for d in kb._MASK_DTYPE_SEEN)))

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nPASS: both attention implementations read the narrowed mask alike")
    return 0


if __name__ == "__main__":
    sys.exit(main())
