"""Paired world-seed bootstrap for exported model results.

Run after inspecting an exported PRIMARY experiment (not an integration test):
python analyse_results.py <unpacked-results-directory> <new-output-directory>
Comparisons are performed after collection, outside the experiment notebook.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("passed", "T_run", "pop_final", "pop_late", "stock_frac_late",
           "collapse_final", "collapse_late", "harvest_vs_upkeep", "restraint_rate",
           "shelter_covered", "hazard_survived", "give_rate", "msg_rate",
           "CIC_silent_full", "CIC_shuffled_full", "balance_err")
ARMS = ("none", "W", "W+G", "W+G+T")


def paired_interval(a, b, n_boot=5000, seed=0):
    """a and b: Series indexed by the same three world-seeds, one episode each.

    A bootstrap draw resamples complete (a_s,b_s) pairs. No agent-step is an
    independent replicate. Spread is the range across worlds, shown for both
    arms and for paired differences; it is not a new significance test.
    """
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Multiple episodes for one seed: select eligible replacements first")
    if set(a.index) != {0, 1, 2} or set(b.index) != {0, 1, 2}:
        return {"status": "three_paired_worlds_required"}
    xa, xb = a.sort_index().to_numpy(float), b.sort_index().to_numpy(float)
    if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        return {"status": "undefined_endpoint"}
    d = xa - xb
    draws = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
    diff = float(d.mean())
    spread_a, spread_b, spread_d = float(np.ptp(xa)), float(np.ptp(xb)), float(np.ptp(d))
    return dict(status="estimated", n_pairs=3, diff=diff, lo=float(lo), hi=float(hi),
                spread_a=spread_a, spread_b=spread_b, spread_paired=spread_d,
                smaller_than_between_seed_spread=bool(abs(diff) < max(spread_a, spread_b)),
                n_boot=n_boot, bootstrap_seed=seed)


def analyse(results, output):
    results, output = Path(results), Path(output)
    manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
    if manifest["smoke"] or (results / "TEST_ONLY_NO_LLM.txt").exists():
        raise ValueError("Smoke/integration data cannot be analysed as confirmatory evidence")
    tables = [pd.read_csv(results / f) for f in ("ladder_llm.csv", "ablation_channels.csv")
              if (results / f).exists() and (results / f).stat().st_size > 2]
    if not tables:
        raise ValueError("No model summaries")
    data = pd.concat(tables, ignore_index=True)
    # Originals remain in the exported tables. Only technically eligible latest
    # episodes enter contrasts; scientific failures remain eligible observations.
    data = data[data.eligible == True].copy()
    if data.duplicated(["kind", "model", "level", "arm", "seed"]).any():
        raise ValueError("Multiple eligible episodes for one condition/seed")
    models = manifest["models"]
    plan = []
    for i, j in combinations(models, 2):
        for level in range(4):
            plan.append((("ladder", i, level, "ladder"), ("ladder", j, level, "ladder")))
        for level in (1, 3):
            for arm in ARMS:
                plan.append((("ablation", i, level, arm), ("ablation", j, level, arm)))
    for model in models:
        for level in (1, 3):
            for a, b in combinations(ARMS, 2):
                plan.append((("ablation", model, level, a), ("ablation", model, level, b)))
    rows = []
    def group(key, metric):
        kind, model, level, arm = key
        d = data[(data.kind == kind) & (data.model == model) &
                 (data.level == level) & (data.arm == arm)]
        return d.set_index("seed")[metric] if metric in d else pd.Series(dtype=float)
    for a, b in plan:
        for metric in METRICS:
            rows.append(dict(a="/".join(map(str, a)), b="/".join(map(str, b)), metric=metric,
                             **paired_interval(group(a, metric), group(b, metric))))
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(output / "paired_contrasts.csv", index=False)
    (output / "analysis_plan.json").write_text(json.dumps(dict(
        method="paired world-seed percentile bootstrap", n_boot=5000,
        interval=[.025, .975], bootstrap_seed=0,
        contrasts=plan, endpoints=METRICS,
        interpretation="Descriptive intervals; no automatic scientific claims, no multiplicity correction. "
            "Report between-world spread and n=3. Missing stages are not imputed."), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    parser.add_argument("output")
    args = parser.parse_args()
    analyse(args.results, args.output)
