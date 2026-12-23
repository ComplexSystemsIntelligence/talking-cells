"""Experiment definitions and the batch runner used by the notebook."""
import os, json, time, zipfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd

from .config import Config
from .runner import Simulation
from .policies import (GreedyPolicy, StewardPolicy, ScriptedSignaller,
                       RandomPolicy, ConwayHeuristicPolicy)
from . import metrics, viz


def factory(kind):
    """Map a condition name to a policy factory (non-LLM conditions)."""
    table = {
        "greedy": lambda a, b, c: GreedyPolicy(),
        "steward": lambda a, b, c: StewardPolicy(),
        "conway": lambda a, b, c: ConwayHeuristicPolicy(),
        "random": lambda a, b, c: RandomPolicy(),
        "scripted": lambda a, b, c: ScriptedSignaller(listen=True),
        "scripted_mute": lambda a, b, c: ScriptedSignaller(listen=False),
        "scripted_deceiver": lambda a, b, c: ScriptedSignaller(listen=True, honest=False),
        "scripted_relay": lambda a, b, c: ScriptedSignaller(listen=True, relay=True),
    }
    return table[kind]


def gemini_factory(client, cfg, seed, stats):
    from .gemini import GeminiPolicy
    shared = GeminiPolicy(client, cfg, seed=seed, stats=stats)
    return lambda aid, a, rng: shared


def run_condition(name, cfg, fac, seeds, workers=1, keep_frames=False,
                  progress=None):
    rows, frames = [], {}
    for s in seeds:
        c = cfg.replace(seed=int(s))
        sim = Simulation(c, fac, label=f"{name}-s{s}", workers=workers)
        f = sim.run()
        m = metrics.summarize(f, c, rng=np.random.default_rng(int(s)))
        m.update(condition=name, seed=int(s), channel=c.channel,
                 hazard_on=c.hazard_on, v=c.v, r_mean=c.r_mean,
                 topology=c.topology, framing=c.framing,
                 learning=c.learning, vertical=c.vertical, teaching=c.teaching,
                 B_G=c.B_G)
        b = f["balance"]
        m["balance_err"] = float(np.abs(b["predicted"] - b["observed"]).max()) \
            if len(b) else 0.0
        rows.append(m)
        if keep_frames and s == seeds[0]:
            frames[name] = f
        if progress:
            progress(name, int(s), m)
    return pd.DataFrame(rows), frames


# ------------------------------------------------------------------ suites
def suite_baseline(seeds=(0, 1, 2, 3, 4), T_ep=300, workers=1):
    """E1-E3 with non-LLM policies: the reference points for the LLM runs."""
    out, keep = [], {}
    grid = [
        ("greedy",        dict(channel="none",     hazard_on=False)),
        ("steward",       dict(channel="none",     hazard_on=False)),
        ("conway",        dict(channel="none",     hazard_on=False)),
        ("random",        dict(channel="abstract", hazard_on=False)),
        ("scripted",      dict(channel="abstract", hazard_on=True)),
        ("scripted_mute", dict(channel="abstract", hazard_on=True)),
        ("scripted",      dict(channel="shuffled", hazard_on=True)),
        ("scripted",      dict(channel="none",     hazard_on=True)),
    ]
    for kind, over in grid:
        cfg = Config(T_ep=T_ep, cic_prob=0.08, **over)
        lab = f"{kind}/{over['channel']}" + ("/hz" if over["hazard_on"] else "")
        df, fr = run_condition(lab, cfg, factory(kind), seeds, workers,
                               keep_frames=True)
        out.append(df); keep.update(fr)
    return pd.concat(out, ignore_index=True), keep


def suite_hazard_speed(seeds=(0, 1, 2, 3, 4), T_ep=300, workers=1):
    """E3 / H3: front speed x channel, including the relay (flooding) arm."""
    out, keep = [], {}
    for v in (0.25, 0.5, 1.0):
        for ch in ("abstract", "none"):
            cfg = Config(T_ep=T_ep, v=v, channel=ch, hazard_on=True,
                         T_Z=45, cic_prob=0.05)
            lab = f"v={v}/{ch}"
            df, fr = run_condition(lab, cfg, factory("scripted"), seeds, workers,
                                   keep_frames=True)
            df["v_level"] = v
            df["arm"] = "addressing" if ch == "abstract" else "silent"
            out.append(df); keep.update(fr)
        cfg = Config(T_ep=T_ep, v=v, channel="abstract", hazard_on=True,
                     T_Z=45, cic_prob=0.05)
        df, fr = run_condition(f"v={v}/relay", cfg, factory("scripted_relay"),
                               seeds, workers, keep_frames=True)
        df["v_level"] = v
        df["arm"] = "flooding"
        out.append(df); keep.update(fr)
    return pd.concat(out, ignore_index=True), keep


def suite_scarcity(seeds=(0, 1, 2, 3, 4), T_ep=300, workers=1):
    """E2 / H2: stewardship as a function of scarcity."""
    out = []
    for r in (0.3, 0.5, 0.8):
        for kind in ("greedy", "steward", "scripted"):
            cfg = Config(T_ep=T_ep, r_mean=r, channel="abstract",
                         hazard_on=False, cic_prob=0.0)
            df, _ = run_condition(f"r={r}/{kind}", cfg, factory(kind), seeds, workers)
            df["r_level"] = r
            df["kind"] = kind
            out.append(df)
    return pd.concat(out, ignore_index=True), {}


def suite_topology(seeds=(0, 1, 2, 3, 4), T_ep=300, workers=1):
    """E6 / H6: lattice vs. von Neumann vs. well-mixed."""
    out = []
    for topo in ("moore", "vonneumann", "wellmixed"):
        cfg = Config(T_ep=T_ep, topology=topo, channel="abstract",
                     hazard_on=True, cic_prob=0.05)
        df, _ = run_condition(f"{topo}", cfg, factory("scripted"), seeds, workers)
        df["topo"] = topo
        out.append(df)
    return pd.concat(out, ignore_index=True), {}


# ------------------------------------------------------------------ export
def export(results: dict, figures: list, outdir="crl_results", zip_path=None):
    p = Path(outdir)
    p.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(p / f"{name}.csv", index=False)
    figs = p / "figures"
    figs.mkdir(exist_ok=True)
    for f in figures:
        if f and Path(f).exists() and Path(f).parent != figs:
            shutil.copy(f, figs / Path(f).name)
    zip_path = zip_path or f"{outdir}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(p):
            for fn in files:
                full = Path(root) / fn
                z.write(full, full.relative_to(p.parent))
    return zip_path


def significance(df, value, group, a, b, n_boot=5000, seed=0):
    """Seed-level bootstrap CI for the difference in means between two groups."""
    rng = np.random.default_rng(seed)
    xa = df[df[group] == a][value].dropna().values
    xb = df[df[group] == b][value].dropna().values
    if len(xa) == 0 or len(xb) == 0:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), n=0,
                    excludes_zero=False)
    d = float(np.mean(xa) - np.mean(xb))
    boots = [float(np.mean(rng.choice(xa, len(xa), True))
                   - np.mean(rng.choice(xb, len(xb), True))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=d, lo=float(lo), hi=float(hi), n=len(xa) + len(xb),
                excludes_zero=bool(lo > 0 or hi < 0))
