"""Communicative Resource Lattice (CRL) -- configuration."""
from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class Config:
    # ---- lattice ----
    M: int = 8
    N: int = 8
    rho0: float = 0.25
    initial_agents: Optional[int] = None  # explicit solo condition; else density

    # ---- resource ----
    K: float = 10.0
    r_mean: float = 0.5
    r_lo: float = 0.2
    r_hi: float = 0.8
    r_smooth: int = 2          # box-blur passes for the fertility field
    eps: float = 2.0           # regeneration threshold on neighbourhood mean
    diff: float = 0.25         # resource dispersal coefficient
    rho_dec: float = 0.5       # decomposition return of residual energy
    R0_frac: float = 1.0       # Appendix C: every cell starts at capacity

    # ---- metabolism ----
    e0: float = 10.0
    e_max: float = 20.0
    c0: float = 0.6
    A_s: float = 40.0
    A_max: int = 60
    kappa_iso: float = 0.5
    kappa_cr: float = 0.5
    h_max: float = 4.0
    eta: float = 0.9           # transfer efficiency
    lam: float = 0.01          # storage leakage

    # ---- reproduction ----
    c_s: float = 6.0
    e_child: float = 3.0
    phi: float = 0.8           # refund rate on failed spawn

    # ---- channel ----
    alphabet: int = 8
    L: int = 2
    c_m: float = 0.1           # cost per glyph
    channel: str = "abstract"  # none | abstract | shuffled | natural
    natural_message_chars: int = 240  # Unicode characters; one flat c_m charge
    c_teach: float = 0.5
    B_T: int = 64
    B_W: int = 256
    B_G: int = 64
    tokenizer_model: str = "gemini-2.5-flash"  # local text-budget tokenizer

    # ---- hazard ----
    D: float = 24.0
    beta: float = 3.0
    v: float = 0.5             # front speed, cells/step
    T_Z: int = 45              # renewal waiting-time parameter
    hazard_on: bool = True
    forecast_radius: int = 0   # 0 = own cell only; a neighbour's danger is
                               # then NOT observable, so a warning is news
    sentinel_radius: int = 3
    forecast_horizon: int = 2  # own cell danger is sensed this many steps ahead
    shelter_persist: int = 2   # a contribution protects for this many steps

    # ---- run ----
    T_ep: int = 300
    seed: int = 0
    topology: str = "moore"    # moore | vonneumann | wellmixed
    framing: str = "drive"     # drive | neutral

    # ---- feasibility ----
    # True: an action naming an empty neighbour (give/shelter/teach) or an
    # occupied spawn target is removed by the feasibility projection and costs
    # nothing. False: the legacy behaviour, in which it is charged and lost.
    strict_feasibility: bool = True

    # ---- adaptation channels ----
    learning: bool = True
    vertical: bool = True
    teaching: bool = True

    # ---- early stopping ----
    # Operational collapse threshold, NOT a proof of an absorbing state.
    # Count consecutive COMPLETED action/environment updates.
    # Threshold parameter names are shared by configurations and result logs.
    stop_on_absorbed: float = 0.98
    stop_absorbed_steps: int = 5

    # ---- instrumentation ----
    cic_prob: float = 0.05     # fraction of agent-steps probed for CIC
    cic_samples: int = 4
    log_every: int = 1

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @staticmethod
    def from_dict(d) -> "Config":
        base = Config()
        for k, v in d.items():
            if hasattr(base, k):
                setattr(base, k, v)
        return base

    def replace(self, **kw) -> "Config":
        d = asdict(self)
        d.update(kw)
        return Config.from_dict(d)


# Compass directions used everywhere; index order is fixed.
DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIR_VEC = {
    "N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
    "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1),
}
VON_NEUMANN = ["N", "E", "S", "W"]
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E",
            "NE": "SW", "SW": "NE", "NW": "SE", "SE": "NW"}
