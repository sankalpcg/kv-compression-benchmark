r"""How stable is "no policy leads everywhere"?

Table 9 of the article reports, per RULER task, which eviction policy scores
highest at the 20 per cent budget. With ten samples a task, the maximum of
eight noisy estimates is biased upward, so the count of outright winners could
be an artefact of that rather than a property of the policies. This resamples
the ten trials, paired across policies exactly as bootstrap_ci.py does, and
reports how often the same policy is reselected.

    python analysis/winner_stability.py
"""
import collections
import io
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B = 2000
SEED = 20261111
RATIO = 0.2
# The claim is about eviction policies, so quantisation is out: KIVI retains
# every entry and wins most tasks outright, which answers a different question.
EVICTION = {"streamingllm", "h2o", "snapkv", "pyramidkv",
            "tova", "keydiff", "valueaware", "buzz"}
CELLS = {
    "Llama-3.1-8B 4K": ["ruler-llama-8b-4k-qhidden-part1",
                        "ruler-llama-8b-4k-qhidden-part2"],
    "Qwen2.5-3B 4K": ["ruler-qwen-3b-4k-qhidden"],
}


def load(dirs):
    per = collections.defaultdict(lambda: collections.defaultdict(dict))
    for d in dirs:
        path = os.path.join(ROOT, "results", d, "results.jsonl")
        if not os.path.exists(path):
            raise SystemExit("missing %s" % path)
        for line in io.open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["condition"] != "qhidden" or r["method"] not in EVICTION:
                continue
            if abs(r["ratio"] - RATIO) > 1e-9:
                continue
            per[r["task"]][r["method"]][r["trial"]] = r["score"]
    return per


def best(scores):
    top = max(scores.values())
    return [m for m, v in scores.items() if v >= top - 1e-9]


def main():
    rng = np.random.default_rng(SEED)
    for label, dirs in CELLS.items():
        per = load(dirs)
        single, winner = [], {}
        for task, methods in per.items():
            point = {m: np.mean(list(v.values())) for m, v in methods.items()}
            top = best(point)
            winner[task] = top
            if len(top) == 1:
                single.append(task)
        print("\n%s: %d tasks, %d with a single best eviction policy, %d distinct winners"
              % (label, len(per), len(single),
                 len({winner[t][0] for t in single})))
        rates = []
        for task in sorted(single):
            methods = per[task]
            trials = sorted(next(iter(methods.values())))
            hits = 0
            for _ in range(B):
                draw = rng.choice(trials, size=len(trials), replace=True)
                pt = {m: np.mean([v[i] for i in draw]) for m, v in methods.items()}
                top = best(pt)
                hits += len(top) == 1 and top[0] == winner[task][0]
            rates.append(hits / float(B))
            print("  %-18s %-13s reselected in %3.0f%% of %d resamples"
                  % (task, winner[task][0], 100 * rates[-1], B))
        maj = sum(1 for r in rates if r >= 0.5)
        print("  majority reselection on %d of %d; median %.0f%%, lowest %.0f%%"
              % (maj, len(single), 100 * np.median(rates), 100 * min(rates)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
