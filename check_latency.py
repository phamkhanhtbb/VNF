"""Check paired latency estimates from saved trials, without importing PyTorch."""
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 456, 789, 999)
LOADS = range(30000, 30100)


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def compare(name, rl, c2, results, skip):
    if rl.shape != (5, 100) or c2.shape != (100,):
        raise ValueError(f"{name}: unexpected shape")
    delta = rl - c2
    if not np.isfinite(delta).all():
        raise ValueError(f"{name}: missing or non-finite observations")
    by_seed = delta.mean(axis=1)
    n = np.count_nonzero(by_seed)
    k = min(np.count_nonzero(by_seed > 0), np.count_nonzero(by_seed < 0))
    sign_p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    # Match RandomState and metric order in paired_bootstrap_and_holm.
    # Each draw resamples five seeds and 100 workloads independently.
    rng = np.random.RandomState(42)
    for _ in range(skip * 10000):
        rng.randint(5, size=5)
        rng.randint(100, size=100)
    boot = np.empty(10000)
    for i in range(len(boot)):
        rows = rng.randint(5, size=5)
        cols = rng.randint(100, size=100)
        boot[i] = delta[rows][:, cols].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    values = [round(float(v), 3) for v in (delta.mean(), lo, hi)]
    target = [results[name][key] for key in ("diff", "ci_low", "ci_high")]
    if values != target:
        raise ValueError(f"{name}: computed {values}, expected {target}")
    print(name, "RL - C2 (ms), 95% CI:", values, "by seed:", by_seed, "sign p:", sign_p)


def main():
    published = read("confirmatory_proactive_and_loss_30k.json")
    stats = {x["endpoint"]: x for group in published["holm_bootstrap_bv2_vs_config2"].values() for x in group}
    with (ROOT / "primary_p99.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    pairs = {(int(x["seed"]), int(x["load"])): x for x in records}
    if len(records) != 500 or set(pairs) != {(s, w) for s in SEEDS for w in LOADS}:
        raise ValueError("Missing or duplicated (seed, load)")
    rl = np.array([[float(pairs[s, w]["rl_ms"]) for w in LOADS] for s in SEEDS])
    c2 = np.array([[float(pairs[s, w]["c2_ms"]) for w in LOADS] for s in SEEDS])
    if not (c2 == c2[0]).all():
        raise ValueError("C2 differs between seeds")
    compare("SFC-3 P99 (Primary)", rl, c2[0], stats, 2)
    d = read("sign_p95.json")
    compare("Overall P95", np.array([d["rl"][str(s)] for s in SEEDS]), np.array(d["c2"]), stats, 3)


if __name__ == "__main__":
    main()
