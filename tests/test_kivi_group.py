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

# 4. a ragged axis falls back to one group rather than dropping a tail
ragged = torch.randn(B, H, 100, D)
out = K._fake_quant(ragged, 4, dim=2, group=32)
if out.shape != ragged.shape:
    fail.append("ragged axis changed shape")
if not torch.equal(out, K._fake_quant(ragged, 4, dim=2, group=0)):
    fail.append("ragged axis should fall back to a single group")

# 5. higher bit widths still quantise, and more bits means less error
if not (err(key, 2, 2, 32) > err(key, 4, 2, 32) > err(key, 8, 2, 32)):
    fail.append("error not monotone in bit width")

if fail:
    print("FAIL (%d)" % len(fail))
    for f in fail:
        print(" -", f)
    raise SystemExit(1)
print("ok: group=0 reproduces the old path, grouping cuts 2-bit key error %.1fx"
      % (k0 / k32))
