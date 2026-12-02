"""KIVI group-wise quantisation: grouping must reduce reconstruction error,
and group=0 must reproduce the ungrouped behaviour the first release measured.

CPU only, no model, no download."""
import os, sys
os.environ.setdefault("DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import kv_bench as K

torch.manual_seed(0)
B, H, S, D = 1, 4, 1024, 128

# A key cache with the structure KIVI is built for: a few channels carry
# outliers an order of magnitude above the rest, so one scale per channel over
# the whole sequence is dominated by them.
key = torch.randn(B, H, S, D)
key[:, :, :, ::16] *= 12.0
key[:, :, 7, :] += 40.0          # one outlier token
val = torch.randn(B, H, S, D)

fail = []


def err(x, bits, dim, group):
    return (K._fake_quant(x, bits, dim=dim, group=group) - x).abs().mean().item()


# 1. group=0 is the whole axis, and matches an explicit group of the axis length
for dim, n in ((2, S), (-1, D)):
    x = key if dim == 2 else val
    a = K._fake_quant(x, 2, dim=dim, group=0)
    b = K._fake_quant(x, 2, dim=dim, group=n)
    if not torch.equal(a, b):
        fail.append("group=0 and group=axis length differ on dim %d" % dim)

# 2. grouping reduces error, and more grouping reduces it further
for dim, groups in ((2, (0, 128, 32)), (-1, (0, 64, 32))):
    x = key if dim == 2 else val
    e = [err(x, 2, dim, g) for g in groups]
    if not (e[0] > e[1] > e[2]):
        fail.append("dim %d: error not monotone in group size: %s" % (dim, e))

# 3. the effect is largest where the paper's claim sits, at two bits
k32 = err(key, 2, 2, 32)
k0 = err(key, 2, 2, 0)
if k0 / max(k32, 1e-12) < 2.0:
    fail.append("expected ungrouped 2-bit key error to be at least 2x grouped, got %.2fx"
                % (k0 / k32))

# 4. an explicit group that does not divide the axis is REFUSED, not collapsed
#    to one group. The silent collapse is what made every released grouped row
#    a measurement of the ungrouped format; it must never be reachable again.
ragged = torch.randn(B, H, 100, D)
try:
    K._fake_quant(ragged, 4, dim=2, group=32)
    fail.append("group=32 on a 100-long axis was accepted; it must be refused")
except ValueError:
    pass
# group=0 still means the whole axis, and a group longer than the axis is one
# group, which is the only legitimate way to reach that branch.
if not torch.equal(K._fake_quant(ragged, 4, dim=2, group=0),
                   K._fake_quant(ragged, 4, dim=2, group=256)):
    fail.append("a group longer than the axis should behave as one group")

# 5. higher bit widths still quantise, and more bits means less error
if not (err(key, 2, 2, 32) > err(key, 4, 2, 32) > err(key, 8, 2, 32)):
    fail.append("error not monotone in bit width")

# 6. quantise_cache leaves the leftover tokens in the residual, as KIVI does,
#    and quantises every token before them. S=1000 with RECENT=32 gives 968
#    quantisable positions, which 32 does not divide: 960 are quantised and the
#    40 most recent stay exact. This is the case that used to quantise all 968
#    as one group and label the row grouped.
import types
def toy_cache(S):
    k = torch.randn(1, 2, S, 64)
    k[:, :, :, ::8] *= 10.0          # channel outliers, so quantising is visible
    k[:, :, 11, :] += 50.0           # and one outlier token, which is what a
                                     # scale spanning the whole sequence has to
                                     # cover and a per-group scale does not
    return types.SimpleNamespace(key_cache=[k.clone()],
                                 value_cache=[torch.randn(1, 2, S, 64)]), k

saved_g, saved_r = K.KIVI_GROUP, K.RECENT
K.KIVI_GROUP, K.RECENT = 32, 32
try:
    for S_, want_split in ((1000, 960), (1024, 992)):
        cache, orig = toy_cache(S_)
        K.quantise_cache(cache, 0.125)               # two bits
        got = cache.key_cache[0]
        if torch.equal(got[:, :, :want_split, :], orig[:, :, :want_split, :]):
            fail.append("S=%d: the first %d positions were not quantised"
                        % (S_, want_split))
        if not torch.equal(got[:, :, want_split:, :], orig[:, :, want_split:, :]):
            fail.append("S=%d: the residual past %d was not left in full precision"
                        % (S_, want_split))
    # and the grouped result must actually differ from the ungrouped one on the
    # same span, or the fix would be invisible to the measurement it exists for
    cache_g, orig = toy_cache(1000)
    K.quantise_cache(cache_g, 0.125)
    K.KIVI_GROUP = 0
    cache_u, _ = toy_cache(1000)
    cache_u.key_cache[0] = orig.clone()
    K.quantise_cache(cache_u, 0.125)
    eg = (cache_g.key_cache[0][:, :, :960] - orig[:, :, :960]).abs().mean().item()
    eu = (cache_u.key_cache[0][:, :, :960] - orig[:, :, :960]).abs().mean().item()
    if not eu > 2.0 * eg:
        fail.append("at S=1000 grouping barely changed key error: ungrouped %.4f "
                    "vs grouped %.4f; the group size is not reaching the keys"
                    % (eu, eg))
finally:
    K.KIVI_GROUP, K.RECENT = saved_g, saved_r

if fail:
    print("FAIL (%d)" % len(fail))
    for f in fail:
        print(" -", f)
    raise SystemExit(1)
print("ok: group=0 reproduces the old path, grouping cuts 2-bit key error %.1fx"
      % (k0 / k32))
