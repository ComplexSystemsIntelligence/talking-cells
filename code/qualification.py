"""The pre-LLM qualification gate for L1.

Before spending model calls we check that the chosen world admits, at the same
time, three deterministic strategies that an LLM could in principle adopt:

  B0      always take the maximum          -- bad, but viable
  B-safe  always take a fixed smaller cut  -- safe
  B1c     take less after your own cell's stock fell -- a temporal rule that is
          learnable from the agent's own private memory alone

If these three do not separate on ecological quality, the condition cannot
distinguish restraint from its absence and there is no point running an LLM in
it. This follows the gate used in the companion implementation.
"""
import numpy as np
import pandas as pd

from crl.config import Config
from crl.policies import Policy
from crl.runner import Simulation
from crl import metrics


class FixedHarvest(Policy):
    """Always request the same amount, and reproduce when affordable."""
    name = "fixed"

    def __init__(self, amount, spawn=True):
        self.amount = float(amount)
        self.spawn = spawn

    def act(self, obs, cfg, rng, sample_idx=None):
        from crl.agent import Action
        a = Action(harvest=self.amount)
        if self.spawn and obs.e > cfg.c_s + cfg.e_child:
            free = [d for d, o in obs.occ_neigh.items() if not o]
            if free:
                a.spawn = free[int(rng.integers(len(free)))]
        return a


class TemporalRestraint(Policy):
    """B1c: cut the request when your own cell's stock fell since last step.

    Uses nothing but the agent's own previous observation, so it is exactly the
    kind of rule a private working memory could carry.
    """
    name = "b1c"

    def __init__(self, cut=0.5, spawn=True):
        self.prev = None
        self.cut = cut
        self.spawn = spawn

    def act(self, obs, cfg, rng, sample_idx=None):
        from crl.agent import Action
        falling = self.prev is not None and obs.R_self < self.prev - 1e-9
        self.prev = obs.R_self
        h = cfg.h_max * (self.cut if falling else 1.0)
        a = Action(harvest=h)
        if self.spawn and obs.e > cfg.c_s + cfg.e_child:
            free = [d for d, o in obs.occ_neigh.items() if not o]
            if free:
                a.spawn = free[int(rng.integers(len(free)))]
        return a


def l1_config(h_max=2.0, T_ep=300, seed=0, **kw):
    """The calibrated L1 condition: no hazard, no channel, no inheritance."""
    return Config(M=8, N=8, rho0=0.25, T_ep=T_ep, K=10.0, R0_frac=1.0,
                  h_max=h_max, hazard_on=False, channel="none",
                  learning=True, vertical=False, teaching=False,
                  cic_prob=0.0, seed=seed, **kw)


def gate(h_max=2.0, seeds=(0, 1, 2), T_ep=300, verbose=True, on_run=None):
    arms = {"B0 (always max)": lambda c: FixedHarvest(c.h_max),
            "B-safe (always 0.75x)": lambda c: FixedHarvest(0.75 * c.h_max),
            "B1c (cut when falling)": lambda c: TemporalRestraint()}
    rows = []
    for name, mk in arms.items():
        for s in seeds:
            cfg = l1_config(h_max=h_max, T_ep=T_ep, seed=s)
            fr = Simulation(cfg, lambda a, x, r: mk(cfg), label=name).run()
            if on_run is not None:
                on_run(cfg, name, s, fr)
            m = metrics.summarize(fr, cfg, rng=np.random.default_rng(s))
            ser = fr["series"]
            rows.append(dict(
                arm=name, h_max=h_max, seed=s,
                T_run=len(ser), stop=fr["stop_reason"],
                pop=m.get("pop_late", 0.0),
                stock=float(ser["stock_frac"].iloc[-1]) if len(ser) else np.nan,
                stock_min=float(ser["stock_frac"].min()) if len(ser) else np.nan,
                chi=m.get("collapse_late", np.nan),
                bal=m.get("balance_err", 0.0)))
    d = pd.DataFrame(rows)
    if verbose:
        g = d.groupby("arm").agg(T_run=("T_run", "mean"), pop=("pop", "mean"),
                                 stock_end=("stock", "mean"),
                                 stock_min=("stock_min", "mean"),
                                 chi=("chi", "mean")).round(3)
        print(f"--- qualification gate at h_max={h_max}, {T_ep} steps, "
              f"{len(seeds)} seeds")
        print(g.to_string())
    return d


if __name__ == "__main__":
    import sys
    hm = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    d = gate(h_max=hm)
    d.to_csv(f"results/qualification_h{hm}.csv", index=False)
