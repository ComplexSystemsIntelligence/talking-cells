"""World state: resource field, hazard front, occupancy."""
import numpy as np
from .config import Config, DIRS, DIR_VEC, VON_NEUMANN


def smooth_field(rng, M, N, lo, hi, passes=2):
    """Spatially smoothed random fertility field on a torus, rescaled to [lo, hi]."""
    f = rng.random((M, N))
    for _ in range(passes):
        acc = np.zeros_like(f)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                acc += np.roll(np.roll(f, di, axis=0), dj, axis=1)
        f = acc / 9.0
    f = (f - f.min()) / max(f.max() - f.min(), 1e-12)
    return lo + f * (hi - lo)


def neighbour_offsets(topology: str):
    dirs = VON_NEUMANN if topology == "vonneumann" else DIRS
    return [(d, DIR_VEC[d]) for d in dirs]


class World:
    """Holds the environment. Agents live in Population (see agent.py)."""

    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        M, N = cfg.M, cfg.N
        self.M, self.N = M, N
        self.r = smooth_field(rng, M, N, cfg.r_lo, cfg.r_hi, cfg.r_smooth)
        # rescale so that the mean fertility matches r_mean exactly
        self.r *= cfg.r_mean / self.r.mean()
        self.r = np.clip(self.r, 1e-3, 2.0 - 1e-6)
        self.R = np.full((M, N), cfg.K * cfg.R0_frac, dtype=float)
        self.occ = np.full((M, N), -1, dtype=int)
        self.Z = np.zeros((M, N), dtype=bool)
        self.dirs = neighbour_offsets(cfg.topology)
        self.t = 0
        self.gate_collapse = None
        self.resource_cap_sink = 0.0
        # hazard front state
        self._front_pos = None
        self._front_axis = 0
        self._front_sign = 1
        # Definition 3: direction is drawn once per episode, before forecasting.
        self._front_axis = int(rng.integers(0, 2))
        self._front_sign = int(rng.choice([-1, 1]))
        extent = self.M if self._front_axis == 0 else self.N
        self.front_duration = int(np.ceil(extent / cfg.v))
        if cfg.T_Z < self.front_duration + 1:
            if cfg.hazard_on:
                raise ValueError("T_Z must exceed front traversal time for non-overlapping fronts")
        # This index names the transition producing Z_(t+1). A positive wait
        # W therefore first activates Z_W at the end of round W-1.
        self._next_front = int(rng.geometric(1.0 / cfg.T_Z)) - 1
        self.clip_sink = 0.0     # energy lost to the e_max cap (bookkeeping)

    # ---------- geometry ----------
    def wrap(self, i, j):
        return i % self.M, j % self.N

    def neighbours(self, i, j):
        out = []
        for d, (di, dj) in self.dirs:
            out.append((d, self.wrap(i + di, j + dj)))
        return out

    def n_live(self, i, j):
        return sum(1 for _, (a, b) in self.neighbours(i, j) if self.occ[a, b] >= 0)

    # ---------- hazard ----------
    def hazard_next(self, horizon=None):
        """Sites struck within the next `horizon` steps (deterministic forecast).

        A one-step horizon is useless for warning a neighbour: the message
        itself costs one step, so it arrives exactly when the strike lands
        (Cor. 1). The horizon is therefore a model parameter.
        """
        H = self.cfg.forecast_horizon if horizon is None else horizon
        Zn = np.zeros((self.M, self.N), dtype=bool)
        if not self.cfg.hazard_on:
            return Zn
        # advance_hazard is called at the END of step t, before t increments.
        # Mirror that transition on a copy, including front-end renewal draws.
        import copy
        future = copy.copy(self)
        future.rng = copy.deepcopy(self.rng)
        future.Z = self.Z.copy()
        for _ in range(max(0, int(H))):
            future.advance_hazard()
            future.t += 1
            Zn |= future.Z
        return Zn

    def _front_map(self, pos):
        M, N = self.M, self.N
        Zn = np.zeros((M, N), dtype=bool)
        extent = M if self._front_axis == 0 else N
        if pos < 0 or pos >= extent:
            return Zn
        band = int(np.floor(pos))
        if self._front_axis == 0:
            idx = band if self._front_sign > 0 else extent - 1 - band
            Zn[idx, :] = True
        else:
            idx = band if self._front_sign > 0 else extent - 1 - band
            Zn[:, idx] = True
        return Zn

    def advance_hazard(self):
        cfg = self.cfg
        if not cfg.hazard_on:
            self.Z[:] = False
            return
        if self._front_pos is None:
            if self.t >= self._next_front:
                self._front_pos = 0.0
            else:
                self.Z[:] = False
                return
        else:
            self._front_pos += cfg.v
        extent = self.M if self._front_axis == 0 else self.N
        if self._front_pos >= extent:
            self._front_pos = None
            mean_wait = cfg.T_Z - self.front_duration
            self._next_front = self.t + int(self.rng.geometric(1.0 / mean_wait))
            self.Z[:] = False
            return
        self.Z = self._front_map(self._front_pos)

    def front_distance(self, i, j):
        """Cells between the site and the front (None if no active front)."""
        if self._front_pos is None:
            return None
        coord = i if self._front_axis == 0 else j
        extent = self.M if self._front_axis == 0 else self.N
        if self._front_sign > 0:
            return coord - self._front_pos
        return (extent - 1 - coord) - self._front_pos

    # ---------- resource ----------
    def regrow(self, harvest, deposit):
        """Eq. (2): dispersal, then logistic regrowth gated on the neighbourhood.

        Dispersal is mass conserving on the torus and is what lets a stripped
        site be recolonised from its surroundings; without it S = 0 is an
        absorbing state of every single cell and sessile agents starve
        deterministically, regardless of their social behaviour.
        """
        cfg = self.cfg
        S = np.clip(self.R - harvest, 0.0, None)
        acc = np.zeros_like(S)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                acc += np.roll(np.roll(S, di, axis=0), dj, axis=1)
        Sbar_pre = (acc - S) / 8.0                 # mean over the 8 neighbours
        S = S + cfg.diff * (Sbar_pre - S)          # dispersal (mass conserving)
        acc = np.zeros_like(S)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                acc += np.roll(np.roll(S, di, axis=0), dj, axis=1)
        Sbar = acc / 9.0
        gate = (Sbar >= cfg.eps).astype(float)
        self.gate_collapse = float((Sbar < cfg.eps).mean())
        growth = self.r * S * (1.0 - S / cfg.K) * gate
        uncapped = S + growth + cfg.rho_dec * deposit
        self.resource_cap_sink = float(np.maximum(uncapped - cfg.K, 0.0).sum())
        self.R = np.minimum(cfg.K, uncapped)
        return float(growth.sum())

    def collapse_fraction(self):
        cfg = self.cfg
        acc = np.zeros_like(self.R)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                acc += np.roll(np.roll(self.R, di, axis=0), dj, axis=1)
        Sbar = acc / 9.0
        return float((Sbar < cfg.eps).mean())
