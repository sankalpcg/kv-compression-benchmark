"""Guards against a score-ranked policy running on attention that yields no scores.

    python tests/test_attention_guard.py

The failure being guarded: ATTN_IMPL=sdpa with the default ATTN_HOOKS=1 makes the
reducing hook see output[1] is None and return early, so h2o, snapkv, pyramidkv,
tova, valueaware and buzz all rank an all-zero vector. Nothing raises, the logits
are finite, and the rows look like a policy that keeps the sinks and the tail.

Four layers are checked, because each catches something the others cannot:
  1. the pure predicate check_attention_config;
  2. the module-level refusal at import time, in a subprocess, before any model;
  3. check_signal_mass inside prefill_with_scores, which does not depend on
     knowing which configuration caused the zeros;
  4. the ragged-mask patch no longer swallows a failure and passes the original
     mask through.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("DEVICE", "cpu")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import kv_bench as kb

failures = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        failures.append(msg)


# 1. predicate -------------------------------------------------------------
def refuses(methods, impl, kvpress=0):
    try:
        kb.check_attention_config(methods, impl, kvpress)
    except SystemExit:
        return True
    return False


check(refuses(["full", "h2o"], "sdpa"), "sdpa + h2o refused")
check(refuses(["snapkv"], "flash_attention_2"), "flash_attention_2 + snapkv refused")
check(refuses(["valueaware"], "sdpa"), "sdpa + valueaware refused (reads acc)")
check(refuses(["buzz"], "SDPA"), "sdpa matched case-insensitively")
check(not refuses(["h2o", "snapkv", "pyramidkv", "tova", "buzz"], "eager"),
      "eager + every score policy accepted")
check(not refuses(["full", "streamingllm", "keydiff", "kivi"], "sdpa"),
      "sdpa + score-free policies accepted")
check(not refuses(["snapkv", "pyramidkv", "tova"], "sdpa", kvpress=1),
      "sdpa + kvpress=1 exempt (kvpress stages run sdpa)")
check(refuses(["some_new_policy"], "sdpa"),
      "an unknown policy is guarded by default")

# 2. import-time refusal ---------------------------------------------------
def import_with(**env):
    e = dict(os.environ)
    e.update(DEVICE="cpu", **env)
    return subprocess.run([sys.executable, "-c", "import kv_bench"], cwd=ROOT,
                          env=e, capture_output=True, text=True)


p = import_with(ATTN_IMPL="sdpa", METHODS="full,h2o")
check(p.returncode != 0 and "yields no attention scores" in (p.stderr + p.stdout),
      "ATTN_IMPL=sdpa METHODS=full,h2o exits at import (rc=%d)" % p.returncode)
p = import_with(ATTN_IMPL="sdpa", ATTN_HOOKS="0", METHODS="snapkv")
check(p.returncode != 0, "sdpa with ATTN_HOOKS=0 is refused too")
p = import_with(ATTN_IMPL="sdpa", KVPRESS="1", METHODS="snapkv")
check(p.returncode == 0, "ATTN_IMPL=sdpa KVPRESS=1 METHODS=snapkv imports (rc=%d)"
      % p.returncode)
p = import_with(ATTN_IMPL="sdpa", METHODS="full,streamingllm,keydiff")
check(p.returncode == 0, "sdpa with score-free METHODS imports (rc=%d)" % p.returncode)
p = import_with(ATTN_IMPL="eager")
check(p.returncode == 0, "default eager imports (rc=%d)" % p.returncode)

# 3. signal mass inside prefill_with_scores ---------------------------------
S = 300
cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                  num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=2048)
torch.manual_seed(0)
state = LlamaForCausalLM(cfg).eval().to(torch.float32).state_dict()
ids = torch.randint(0, 256, (1, S), generator=torch.Generator().manual_seed(3))


def model_for(impl):
    cfg.attn_implementation = impl
    m = LlamaForCausalLM(cfg).eval().to(torch.float32)
    m.load_state_dict(state)
    try:
        m.set_attn_implementation(impl)
    except Exception:
        pass
    return m


m = model_for("eager")
check(kb.resolved_attn_impl(m) == "eager", "toy model resolved eager")
check(kb.SCORE_CHECK, "default METHODS enable the post-prefill signal check")
saved = kb.CHUNK
try:
    for chunk in (256, 64):          # single chunk and several
        kb.CHUNK = chunk
        _, sig, _ = kb.prefill_with_scores(m, ids)
        tot = float(sig["acc"][0].sum())
        check(abs(tot - S) < 1.0, "eager, chunk=%d: acc sums to %.2f (S=%d)"
              % (chunk, tot, S))
finally:
    kb.CHUNK = saved

m = model_for("sdpa")
check(kb.resolved_attn_impl(m) == "sdpa", "toy model resolved sdpa")
try:
    kb.prefill_with_scores(m, ids)
    check(False, "sdpa + hooks: prefill_with_scores returned all-zero signals "
                 "without raising")
except RuntimeError as e:
    check("never reached the reducer" in str(e),
          "sdpa + hooks: prefill_with_scores raises (%s...)" % str(e)[:60])

# check_signal_mass on hand-built signals
good = {"acc": [torch.full((S,), 1.0)], "win": [torch.full((S,), kb.OBS_WINDOW / S)],
        "lastq": [torch.full((S,), 1.0 / S)]}
kb.check_signal_mass(good, S)
bad = {k: [v[0].clone()] for k, v in good.items()}
bad["acc"][0][5] = float("nan")
try:
    kb.check_signal_mass(bad, S)
    check(False, "a NaN in the signal was accepted")
except RuntimeError:
    check(True, "a NaN in the signal is refused")

# 4. the ragged patch does not swallow a failure -------------------------------
m = model_for("eager")
kb.install_ragged_mask_patch(m)
with torch.no_grad():
    out = m(ids[:, :100], use_cache=True)
cache = out.past_key_values
for li, (k, v) in enumerate(kb.cache_layers(cache)):
    n = (100, 60, 80)[li]
    kb.set_layer(cache, li, k[:, :, :n].contiguous(), v[:, :, :n].contiguous())
orig_repair = kb._repair_causal_block


def boom(am, q):
    raise ValueError("injected failure in the mask repair")


kb._repair_causal_block = boom
try:
    phys = kb.cache_seq_len(cache)
    q = 6
    try:
        with torch.no_grad():
            m(input_ids=ids[:, :q], past_key_values=cache, use_cache=True,
              attention_mask=torch.ones(1, phys + q, dtype=torch.long),
              cache_position=torch.arange(phys, phys + q),
              position_ids=torch.arange(100, 100 + q).unsqueeze(0))
        check(False, "a failing mask repair was swallowed and the forward went on")
    except ValueError as e:
        check("injected" in str(e), "a failing mask repair propagates")
finally:
    kb._repair_causal_block = orig_repair

check(kb.install_ragged_mask_patch(model_for("eager")),
      "patch reports success only when every layer is patched")

if failures:
    print("\nFAIL (%d)" % len(failures))
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("\nPASS: score policies are refused on attention without scores, and the "
      "signals are checked after prefill")
