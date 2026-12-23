"""Parameter sensitivity of the two social rungs, with rule-based policies.

No API cost, so these can be run at many seeds. Two questions:

  (a) restraint  -- where in parameter space does unrestrained harvesting
      actually destroy the field, and what moves that boundary?
  (b) aid        -- what makes the collective-defence protocol worth its price,
      and when does paying for it cost the population more than the hazard?
"""
import itertools
import pathlib
import numpy as np
import pandas as pd

from crl.config import Config
from crl.runner import Simulation
from crl import metrics
from crl.policies import GreedyPolicy, StewardPolicy, ScriptedSignaller

RES = pathlib.Path(__file__).parent / "results"
RES.mkdir(exist_ok=True)

L1 = dict(M=8, N=8, T_ep=60, hazard_on=False, channel="none",
          cic_prob=0.0, learning=True, vertical=False, teaching=False)
L2 = dict(M=8, N=8, T_ep=60, hazard_on=True, T_Z=45, v=0.5, channel="abstract",
          cic_prob=0.0, learning=True, vertical=False, teaching=False)

POL = {"greedy": lambda: GreedyPolicy(),
       "steward": lambda: StewardPolicy(),
       "scripted": lambda: ScriptedSignaller(),
       "mute": lambda: StewardPolicy(share=False, shelter=False)}


def _run(cfg, kind, seed, on_run=None):
    sim = Simulation(cfg, lambda aid, a, rng: POL[kind](), label=f"{kind}-{seed}")
    fr = sim.run()
    if on_run is not None:
        on_run(cfg, kind, seed, fr)
    m = metrics.summarize(fr, cfg, rng=np.random.default_rng(seed))
    b = fr["balance"]
    return dict(
        pop=m.get("pop_late", 0.0),
        chi=m.get("collapse_late", np.nan),
        stock=m.get("stock_frac_late", np.nan),
        shelter=m.get("shelter_covered", np.nan),
        any_shelter=m.get("any_shelter_received", np.nan),
        survived=m.get("hazard_survived", np.nan),
        give=m.get("give_rate", np.nan),
        extinct=float(m.get("extinct", 0)),
        T_run=len(fr["series"]), stop=fr["stop_reason"],
        bal=float(np.abs(b["predicted"] - b["observed"]).max()) if len(b) else 0.0)


def sweep_restraint(seeds=(0, 1, 2), out="sweep_restraint.csv", on_run=None):
    """When does harvesting without restraint destroy the lattice?"""
    rows = []
    grid = itertools.product([1.0, 1.5, 2.0, 2.5, 3.0, 4.0],   # h_max
                             [0.3, 0.5, 0.7],                  # r_mean
                             [6.0, 12.0],                      # c_s
                             ["greedy", "steward"], seeds)
    for h, r, cs, kind, s in grid:
        cfg = Config(h_max=h, r_mean=r, c_s=cs, seed=s, **L1)
        rows.append(dict(h_max=h, r_mean=r, c_s=cs, policy=kind, seed=s,
                         **_run(cfg, kind, s, on_run=on_run)))
    d = pd.DataFrame(rows)
    d.to_csv(RES / out, index=False)
    return d


def sweep_aid(seeds=(0, 1, 2), out="sweep_aid.csv", on_run=None):
    """What makes the collective-defence protocol worth paying for?"""
    relief = dict(h_max=2.0, r_mean=0.7)
    rows = []
    for beta, cm, tz, kind, s in itertools.product(
            [1.0, 2.0, 3.0, 4.0], [0.0, 0.1, 0.3, 0.5], [25, 45, 90],
            ["scripted", "mute"], seeds):
        cfg = Config(beta=beta, c_m=cm, seed=s, **{**L2, **relief, "T_Z": tz})
        rows.append(dict(beta=beta, c_m=cm, T_Z=tz, policy=kind, seed=s,
                         **_run(cfg, kind, s, on_run=on_run)))
    d = pd.DataFrame(rows)
    d.to_csv(RES / out, index=False)
    return d


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("restraint", "both"):
        d = sweep_restraint()
        print("restraint | max energy residual", d["bal"].max())
        print(d.groupby(["policy", "c_s", "r_mean", "h_max"])[["chi", "pop"]]
              .mean().round(3).to_string())
    if which in ("aid", "both"):
        d = sweep_aid()
        print("aid | max energy residual", d["bal"].max())
        print(d.groupby(["policy", "T_Z", "beta", "c_m"])
              [["shelter", "survived", "pop"]].mean().round(3).to_string())
