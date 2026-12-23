"""E0: validation of the analytical properties (Props. 1-4, Cor. 1)."""
import numpy as np
import pandas as pd

from .config import Config
from .world import World
from .agent import Population, AgentState
from .runner import Simulation
from .policies import GreedyPolicy, StewardPolicy, ScriptedSignaller, RandomPolicy


def test_energy_balance(cfg=None, seeds=(0, 1, 2), tol=1e-8):
    """Prop. 1: the accounted flows must equal the observed change, every step."""
    cfg = cfg or Config(T_ep=120)
    worst = 0.0
    rows = []
    for s in seeds:
        c = cfg.replace(seed=s)
        sim = Simulation(c, lambda aid, a, rng: RandomPolicy())
        f = sim.run()
        b = f["balance"]
        err = float(np.abs(b["predicted"] - b["observed"]).max()) if len(b) else 0.0
        worst = max(worst, err)
        rows.append(dict(seed=s, max_abs_error=err, steps=len(b)))
    return dict(passed=bool(worst <= tol), max_abs_error=worst,
                detail=pd.DataFrame(rows))


def test_msy(cfg=None):
    """Prop. 2: The ungated scalar recurrence persists at/below MSY; above it, collapse."""
    cfg = cfg or Config()
    K, r = cfg.K, 0.5
    msy = r * K / 4.0
    rows = []
    for h in [0.5 * msy, 0.9 * msy, 1.0 * msy, 1.1 * msy, 1.5 * msy]:
        S = K / 2.0
        for _ in range(4000):
            S = S + r * S * (1 - S / K) - h
            if S <= 0:
                S = 0.0
                break
        rows.append(dict(h=h, h_over_msy=h / msy, S_inf=S, persists=S > 1e-6))
    df = pd.DataFrame(rows)
    ok = bool(df[df.h_over_msy <= 1.0].persists.all()
              and not df[df.h_over_msy > 1.0].persists.any())
    return dict(passed=ok, msy=msy, detail=df)


def test_absorbing_collapse(cfg=None):
    """A globally ZERO field remains zero when decomposition is also ZERO."""
    cfg = cfg or Config(hazard_on=False)
    w = World(cfg, np.random.default_rng(0))
    w.R[:] = 0.0
    zero = np.zeros((cfg.M, cfg.N))
    for _ in range(50):
        w.regrow(zero, zero)
    return dict(passed=bool(w.R.max() <= 1e-12), max_stock=float(w.R.max()))


def test_warning_leadtime():
    """Cor. 1: Delta(d) = d(1/v - 1); zero at v = 1."""
    rows = []
    for v in (0.25, 0.5, 1.0):
        for d in (1, 2, 4):
            own = d / v
            relay = d
            rows.append(dict(v=v, d=d, own_forecast_time=own,
                             earliest_relay=relay, gain=own - relay,
                             formula=d * (1.0 / v - 1.0)))
    df = pd.DataFrame(rows)
    ok = bool(np.allclose(df["gain"], df["formula"])
              and (df[df.v == 1.0]["gain"] == 0).all()
              and (df[df.v < 1.0]["gain"] > 0).all())
    return dict(passed=ok, detail=df)


def test_calibration(seeds=(0, 1, 2), T=200):
    """Greedy must collapse; steward must persist. This is the dilemma check."""
    rows = []
    for name, fac in (("greedy", lambda aid, a, rng: GreedyPolicy()),
                      ("steward", lambda aid, a, rng: StewardPolicy()),
                      ("scripted", lambda aid, a, rng: ScriptedSignaller())):
        for s in seeds:
            cfg = Config(T_ep=T, seed=s, hazard_on=True, cic_prob=0.0)
            sim = Simulation(cfg, fac)
            f = sim.run()
            ser = f["series"]
            late = ser.tail(max(1, len(ser) // 4))
            rows.append(dict(policy=name, seed=s,
                             pop_final=int(ser["pop"].iloc[-1]),
                             pop_late=float(late["pop"].mean()),
                             stock_frac=float(late["stock_frac"].mean()),
                             collapse=float(late["collapse"].mean()),
                             steps=len(ser)))
    df = pd.DataFrame(rows)
    g = df[df.policy == "greedy"]
    s = df[df.policy == "steward"]
    ok = bool(g["collapse"].mean() > 0.5 and s["pop_final"].mean() > 0)
    return dict(passed=ok, detail=df)


def run_all(verbose=True):
    results = {}
    for name, fn in (("energy_balance", test_energy_balance),
                     ("msy", test_msy),
                     ("absorbing_collapse", test_absorbing_collapse),
                     ("warning_leadtime", test_warning_leadtime)):
        r = fn()
        results[name] = r
        if verbose:
            mark = "PASS" if r.get("passed") else "FAIL"
            extra = {k: v for k, v in r.items()
                     if k not in ("passed", "detail") and not hasattr(v, "shape")}
            print(f"[{mark}] {name}  {extra}")
    return results
