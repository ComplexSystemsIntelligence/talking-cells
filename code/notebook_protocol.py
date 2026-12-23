"""Small notebook driver: staged runs, immutable episodes and explicit replacements.

No client is constructed until run_episode is called. Scientific criteria and
simulation equations remain in crl.ladder and crl.runner.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crl import ladder as L
from crl.gemini import GeminiClient, DEFAULT_MAX_OUTPUT_TOKENS
from reproduce import save_frames


def qualification_passed(table, seeds=(0, 1, 2), horizon=300):
    expected = {"B0 (always max)", "B-safe (always 0.75x)", "B1c (cut when falling)"}
    if set(table.arm) != expected or table.duplicated(["arm", "seed"]).any():
        return False
    if any(set(g.seed) != set(seeds) for _, g in table.groupby("arm")):
        return False
    means = table.groupby("arm").stock.mean()
    # Literal ecological separation; no new effect-size/significance threshold.
    separated = (np.isfinite(table.stock).all() and means.nunique() == 3
                 and means["B0 (always max)"] < means.drop("B0 (always max)").min())
    return bool((table.T_run == horizon).all() and (table.stop == "horizon").all()
                and (table["pop"] > 0).all() and separated)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                   default=lambda x: x.item()), encoding="utf-8")


class NotebookRuns:
    def __init__(self, root, *, workers=12, temperature=0.7, replacements=()):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.workers, self.temperature = workers, temperature
        # Only explicit IDs of >2% provider-failed episodes may be replaced.
        self.replacements = set(replacements)
        self.rows = []

    def run_episode(self, model, level, seed, kind="ladder", arm="ladder"):
        cfg = level.cfg.replace(seed=seed)
        spec = dict(model=model, level=level.idx, seed=seed, kind=kind, arm=arm,
                    config=json.loads(cfg.to_json()), criterion=level.criterion,
                    prompt_extra=level.prompt_extra, workers=self.workers,
                    temperature=self.temperature, max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, thinking_budget=0)
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]
        parent = self.root / key
        attempts = sorted(parent.glob("attempt_*"))
        replaces = None
        if attempts:
            latest = attempts[-1]
            if not (latest / "summary.json").exists():
                raise RuntimeError(f"Incomplete episode: {latest}; preserve it and inspect before continuing")
            previous = json.loads((latest / "summary.json").read_text(encoding="utf-8"))
            if (not previous["needs_provider_replacement"]
                    or previous["run_id"] not in self.replacements):
                self.rows.append(previous)
                return previous
            replaces = previous["run_id"]
        attempt = parent / f"attempt_{len(attempts) + 1:03d}"
        attempt.mkdir(parents=True, exist_ok=False)
        run_id = f"{key}/{attempt.name}"
        write_json(attempt / "config.json", dict(spec, run_id=run_id, replaces=replaces))
        write_json(attempt / "status.json", {"status": "running"})
        trace, stats = [], {}
        client = None
        try:
            client = GeminiClient(model=model, temperature=self.temperature, cache={},
                                  max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, thinking_budget=0)
            # Initialise the actual world seed BEFORE any worker starts. Never
            # reuse this policy across seeds; all workers see one codebook.
            policy = L.make_llm_policy(client, level, seed=seed, stats=stats,
                                       trace=trace, keep_raw=True)
            m, frames, _ = L.run_level(level, lambda aid, a, rng: policy,
                                       seed=seed, workers=self.workers)
            save_frames(frames, attempt / "frames")
            m.update(model=model, arm=arm, kind=kind, block=f"L{level.idx}",
                     run_id=run_id, replaces=replaces,
                     eligible=not bool(m["needs_provider_replacement"]))
        except Exception:
            # Do not log exception messages: a provider may include sensitive data.
            write_json(attempt / "status.json", {"status": "interrupted"})
            raise
        finally:
            pd.DataFrame(trace).to_json(attempt / "decision_trace.jsonl.gz",
                orient="records", lines=True, compression="gzip", double_precision=15)
            if client is not None:
                client.save_cache(attempt / "responses.json.gz")
        # Completion is committed only after all detailed evidence is saved.
        # A persistence failure leaves no reusable summary.
        write_json(attempt / "summary.json", m)
        write_json(attempt / "status.json", {"status": "complete"})
        self.rows.append(m)
        print(model, kind, f"L{level.idx}", arm, "seed", seed,
              "pass", m["passed"], "eligible", m["eligible"], "id", run_id)
        return m

    def climb(self, model, levels, seeds):
        rows, reached = [], []
        status = "completed"
        for level in levels:
            group = [self.run_episode(model, level, seed) for seed in seeds]
            rows.extend(group)
            if any(not row["eligible"] for row in group):
                status = "provider_replacement_pending"
                break
            reached.append(level.idx)
            if not any(row["passed"] for row in group):
                status = "no_seed_passed"
                break
        return rows, {"status": status, "reached": reached}

    def summaries(self, kind):
        # Includes originals and replacements side by side, with explicit linkage.
        rows = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(self.root.glob("*/attempt_*/summary.json"))]
        return pd.DataFrame([r for r in rows if r["kind"] == kind])
