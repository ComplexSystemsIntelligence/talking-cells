"""Offline driver tests. Synthetic rows are control-flow fixtures, not results."""
import gzip
import json
import socket
import shutil
import threading
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from crl import gemini, ladder as L
import notebook_protocol as N


class OfflineClient(gemini.GeminiClient):
    def __init__(self, model="offline", temperature=.7, cache=None, **kw):
        self.model, self.temperature = model, temperature
        self.max_output_tokens = kw.get("max_output_tokens", gemini.DEFAULT_MAX_OUTPUT_TOKENS)
        self.thinking_budget = kw.get("thinking_budget", 0)
        self.cache = {} if cache is None else cache
        self.calls = self.attempts = self.cached = self.tokens = self.failures = 0
        self._lock = threading.Lock()

    def generate(self, prompt, sample_idx=0, schema=None):
        with self._lock:
            key = self._key(prompt, sample_idx, schema)
            if key in self.cache:
                self.cached += 1
                return self.cache[key]
            props = schema["properties"]
            result = dict(harvest=min(1.5, props["harvest"]["maximum"]),
                          spawn="none", rationale="OFFLINE TEST ONLY")
            for field in ("give", "shelter", "teach"):
                if field in props:
                    result[field] = {}
            for field in ("memory", "child_note"):
                if field in props:
                    result[field] = ""
            if "message" in props:
                result["message"] = ("test" if props["message"]["type"] == "string"
                    else [props["message"]["items"]["enum"][0]])
            self.calls += 1
            self.attempts += 1
            self.cache[key] = json.dumps(result)
            return self.cache[key]


def fixture(table_pass=True, provider_rate=0):
    def run(level, factory, seed, workers):
        policy = factory(0, None, None)
        assert policy.seed == seed and policy.cfg.seed == seed
        return (dict(level=level.idx, seed=seed, passed=table_pass,
                     needs_provider_replacement=provider_rate > .02,
                     provider_failure_rate=provider_rate, parse_failure_rate=0,
                     T_run=level.cfg.T_ep, client_calls=1, client_cached=0),
                {"stop_reason": "horizon", "series": pd.DataFrame({"t": [0]}),
                 "decisions": pd.DataFrame({"status": ["ok"]})}, None)
    return run


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / (".protocol_test_" + uuid.uuid4().hex)
        self.root.mkdir()
        def cleanup():
            assert self.root.resolve().parent == Path.cwd().resolve()
            shutil.rmtree(self.root)
        self.addCleanup(cleanup)
        self.client = patch.object(N, "GeminiClient", OfflineClient)
        self.client.start()
        self.addCleanup(self.client.stop)
        deny = patch.object(socket.socket, "connect", side_effect=AssertionError("NETWORK DENIED"))
        deny.start()
        self.addCleanup(deny.stop)
        self.levels = L.build_levels()

    def test_output_ceiling_matches_client_and_saved_episode_identity(self):
        captured = []
        def client_factory(**kwargs):
            captured.append(kwargs)
            return OfflineClient(**kwargs)
        with patch.object(N, "GeminiClient", side_effect=client_factory), \
             patch.object(L, "run_level", side_effect=fixture()):
            row = N.NotebookRuns(self.root).run_episode("offline", self.levels[1], 0)
        saved = json.loads((self.root / row["run_id"] / "config.json").read_text())
        self.assertEqual(captured[0]["max_output_tokens"], 2048)
        self.assertEqual(saved["max_output_tokens"], 2048)
        self.assertEqual(saved["config"]["B_W"], 256)
        self.assertEqual(saved["config"]["B_G"], 64)
        self.assertEqual(saved["config"]["B_T"], 64)

    def test_gate_rejects_partial_horizon_and_checks_ecology(self):
        table = pd.DataFrame([dict(arm=a, seed=s, T_run=300, stop="horizon", pop=20, stock=v)
            for a, v in [("B0 (always max)", .5), ("B-safe (always 0.75x)", .8),
                         ("B1c (cut when falling)", .9)] for s in (0, 1, 2)])
        self.assertTrue(N.qualification_passed(table))
        bad = table.copy(); bad.loc[0, "T_run"] = 298
        self.assertFalse(N.qualification_passed(bad))
        bad = table.copy(); bad.loc[0, "stop"] = "extinct"
        self.assertFalse(N.qualification_passed(bad))
        bad = table.copy(); bad["stock"] = .8
        self.assertFalse(N.qualification_passed(bad))
        self.assertFalse(N.qualification_passed(table.iloc[1:]))

    def test_no_passing_seed_stops_the_model(self):
        runs = N.NotebookRuns(self.root)
        with patch.object(L, "run_level", side_effect=fixture(False)) as run:
            rows, state = runs.climb("offline", self.levels, (0, 1, 2))
        self.assertEqual(run.call_count, 3)
        self.assertEqual(state, {"status": "no_seed_passed", "reached": [0]})
        self.assertEqual(len(rows), 3)

    def test_one_passing_seed_allows_next_rung(self):
        def run(level, factory, seed, workers):
            return fixture(level.idx == 0 and seed == 1)(level, factory, seed, workers)
        with patch.object(L, "run_level", side_effect=run) as mock:
            _, state = N.NotebookRuns(self.root).climb("offline", self.levels, (0, 1, 2))
        self.assertEqual(mock.call_count, 6)
        self.assertEqual(state["reached"], [0, 1])

    def test_provider_failure_suspends_without_automatic_repeat(self):
        runs = N.NotebookRuns(self.root)
        with patch.object(L, "run_level", side_effect=fixture(True, .03)) as run:
            _, state = runs.climb("offline", self.levels, (0, 1, 2))
            runs.climb("offline", self.levels, (0, 1, 2))
        self.assertEqual(run.call_count, 3)
        self.assertEqual(state, {"status": "provider_replacement_pending", "reached": []})

    def test_exact_two_percent_does_not_trigger_replacement(self):
        with patch.object(L, "run_level", side_effect=fixture(True, .02)):
            row = N.NotebookRuns(self.root).run_episode("offline", self.levels[0], 0)
        self.assertTrue(row["eligible"])

    def test_replacement_preserves_original_and_reuses_valid_episode(self):
        runs = N.NotebookRuns(self.root)
        with patch.object(L, "run_level", side_effect=fixture(False, .03)):
            original = runs.run_episode("offline", self.levels[0], 1)
        original_path = self.root / original["run_id"] / "summary.json"
        before = original_path.read_bytes()
        replacement = N.NotebookRuns(self.root, replacements={original["run_id"]})
        with patch.object(L, "run_level", side_effect=fixture(True)) as run:
            new = replacement.run_episode("offline", self.levels[0], 1)
            replacement.run_episode("offline", self.levels[0], 1)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(new["replaces"], original["run_id"])
        self.assertEqual(original_path.read_bytes(), before)
        self.assertEqual(len(replacement.summaries("ladder")), 2)

    def test_scientific_failure_is_never_repeated(self):
        runs = N.NotebookRuns(self.root)
        with patch.object(L, "run_level", side_effect=fixture(False)) as run:
            row = runs.run_episode("offline", self.levels[1], 2)
            runs.replacements.add(row["run_id"])
            runs.run_episode("offline", self.levels[1], 2)
        self.assertEqual(run.call_count, 1)

    def test_incomplete_attempt_is_not_silently_restarted(self):
        runs = N.NotebookRuns(self.root)
        with patch.object(L, "run_level", side_effect=RuntimeError("test interruption")):
            with self.assertRaises(RuntimeError):
                runs.run_episode("offline", self.levels[0], 0)
        with patch.object(L, "run_level") as run:
            with self.assertRaisesRegex(RuntimeError, "Incomplete episode"):
                runs.run_episode("offline", self.levels[0], 0)
        run.assert_not_called()
        self.assertEqual(json.loads(next(self.root.rglob("status.json")).read_text())["status"], "interrupted")

    def test_ablation_keeps_seed_configuration_and_frames(self):
        lv = self.levels[3]
        changed = L.Level(lv.idx, lv.name, lv.isolates,
            lv.cfg.replace(learning=True, vertical=True, teaching=True), lv.success, lv.criterion, lv.prompt_extra)
        with patch.object(L, "run_level", side_effect=fixture()):
            row = N.NotebookRuns(self.root).run_episode("offline", changed, 2, "ablation", "W+G+T")
        folder = self.root / row["run_id"]
        cfg = json.loads((folder / "config.json").read_text())["config"]
        self.assertEqual(cfg["seed"], 2)
        self.assertTrue(cfg["learning"] and cfg["vertical"] and cfg["teaching"])
        for f in ("frames/series.jsonl.gz", "frames/decisions.jsonl.gz", "decision_trace.jsonl.gz", "responses.json.gz"):
            self.assertTrue((folder / f).exists(), f)

    def test_nonzero_seed_codebook_is_initialised_before_twelve_workers(self):
        real_names = gemini.glyph_names
        main_thread = threading.current_thread()
        def names(cfg, seed):
            self.assertIs(threading.current_thread(), main_thread,
                          "Codebook must not mutate inside a worker")
            return real_names(cfg, seed)
        base = self.levels[2]
        lv = L.Level(base.idx, base.name, base.isolates,
            base.cfg.replace(T_ep=3, M=4, N=4, initial_agents=8, cic_prob=1),
            base.success, base.criterion, base.prompt_extra)
        with patch.object(gemini, "glyph_names", side_effect=names):
            for seed in (1, 2):
                row = N.NotebookRuns(self.root).run_episode("offline", lv, seed)
                folder = self.root / row["run_id"]
                decisions = pd.read_json(folder / "decision_trace.jsonl.gz", lines=True)
                self.assertGreater(len(decisions), 1)
                self.assertTrue((decisions.provider_status == "ok").all())
                self.assertTrue((decisions.parse_status == "ok").all())
                self.assertTrue((folder / "frames/probe_decisions.jsonl.gz").exists())

    def test_failed_cache_save_does_not_mark_episode_complete(self):
        runs = N.NotebookRuns(self.root)
        with patch.object(L, "run_level", side_effect=fixture()), \
             patch.object(OfflineClient, "save_cache", side_effect=OSError("test disk failure")):
            with self.assertRaises(OSError):
                runs.run_episode("offline", self.levels[0], 0)
        self.assertFalse(list(self.root.rglob("summary.json")))
        with patch.object(L, "run_level") as run:
            with self.assertRaisesRegex(RuntimeError, "Incomplete episode"):
                runs.run_episode("offline", self.levels[0], 0)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
