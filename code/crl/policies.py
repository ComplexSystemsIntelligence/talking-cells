"""Non-LLM policies: heuristics and a scripted signaller used as ground truth."""
import numpy as np
from .config import Config, DIRS
from .agent import Action, Observation

# Scripted glyph roles (indices into the alphabet). Used ONLY by the scripted
# reference agents, never by LLM agents -- for them the alphabet is meaningless.
G_SILENT, G_WARN, G_NEED, G_OFFER = 0, 1, 2, 3


class Policy:
    name = "base"
    uses_llm = False

    def act(self, obs: Observation, cfg: Config, rng) -> Action:
        raise NotImplementedError

    def reset(self):
        pass


class RandomPolicy(Policy):
    name = "random"

    def act(self, obs, cfg, rng):
        a = Action()
        a.harvest = float(rng.uniform(0, cfg.h_max))
        if rng.random() < 0.1:
            d = DIRS[int(rng.integers(len(DIRS)))]
            a.give[d] = float(rng.uniform(0, 2))
        if rng.random() < 0.1:
            a.spawn = DIRS[int(rng.integers(len(DIRS)))]
        if cfg.channel != "none" and rng.random() < 0.5:
            a.message = tuple(int(rng.integers(cfg.alphabet)) for _ in range(cfg.L))
        return a


class GreedyPolicy(Policy):
    """Harvest as much as possible, never give, spawn whenever affordable."""
    name = "greedy"

    def act(self, obs, cfg, rng):
        a = Action()
        a.harvest = min(cfg.h_max, obs.R_self)
        if obs.e > cfg.c_s + cfg.e_child:
            empties = [d for d, o in obs.occ_neigh.items() if o == 0]
            if empties:
                a.spawn = empties[int(rng.integers(len(empties)))]
        return a


class StewardPolicy(Policy):
    """MSY escapement: leave K/2 standing. Shares with needy neighbours."""
    name = "steward"

    def __init__(self, share=True, shelter=True):
        self.share = share
        self.shelter = shelter

    def act(self, obs, cfg, rng):
        a = Action()
        a.harvest = float(np.clip(obs.R_self - cfg.K / 2.0, 0.0, cfg.h_max))
        if self.share and obs.e > 12.0:
            poor = [d for d, R in obs.R_neigh.items()
                    if obs.occ_neigh.get(d, 0) == 1 and R < cfg.K * 0.25]
            if poor:
                give = min(2.0, (obs.e - 10.0) / max(1, len(poor)))
                for d in poor:
                    a.give[d] = give
        if self.shelter and obs.e > 8.0:
            for d, hz in obs.hazard_neigh_next.items():
                if hz and obs.occ_neigh.get(d, 0) == 1:
                    a.shelter[d] = min(6.0, obs.e * 0.3)
        if obs.e > cfg.c_s + cfg.e_child + 2:
            empties = [d for d, o in obs.occ_neigh.items() if o == 0]
            good = [d for d in empties if obs.R_neigh.get(d, 0) > cfg.K * 0.5]
            pick = good or empties
            if pick:
                a.spawn = pick[int(rng.integers(len(pick)))]
        return a


class ConwayHeuristicPolicy(Policy):
    """Conway limit (Remark 1): greedy harvest, birth into cells with 3 live nbrs."""
    name = "conway_heuristic"

    def act(self, obs, cfg, rng):
        a = Action()
        a.harvest = min(cfg.h_max, obs.R_self)
        if obs.e > cfg.c_s:
            cands = [d for d, o in obs.occ_neigh.items() if o == 0]
            if cands:
                a.spawn = cands[int(rng.integers(len(cands)))]
        return a


class ScriptedSignaller(Policy):
    """Reference agent with a FIXED, known protocol.

    Positive control for the measurement pipeline: we know exactly what the
    messages mean, so the estimators must recover it.
      * signals: WARN if own cell is struck next step, NEED if energy is low,
        OFFER if energy is high, SILENT otherwise
      * listens (if listen=True): gives to NEED neighbours, shelters WARN
        neighbours, and relays WARN
    With listen=False the agent signals but ignores incoming messages --
    positive signalling without positive listening (Lowe et al. 2019).
    """
    name = "scripted"

    def __init__(self, listen=True, honest=True, relay=False):
        self.listen = listen
        self.honest = honest
        self.relay = relay

    def act(self, obs, cfg, rng):
        a = Action()
        a.harvest = float(np.clip(obs.R_self - cfg.K / 2.0, 0.0, cfg.h_max))
        low = obs.e < 8.0
        high = obs.e > 14.0

        # ---- speak ----
        if cfg.channel != "none":
            relay = (self.relay and self.listen
                     and any(m and m[0] == G_WARN for m in obs.messages.values()))
            if obs.hazard_self_next or relay:
                g = G_WARN
            elif low:
                g = G_NEED if self.honest else G_OFFER
            elif high:
                g = G_OFFER if self.honest else G_NEED
            else:
                g = G_SILENT
            a.message = (g,) * cfg.L if g != G_SILENT else (G_SILENT,) * cfg.L

        # ---- listen ----
        if self.listen and cfg.channel != "none":
            needy = [d for d, m in obs.messages.items() if m and m[0] == G_NEED]
            warned = [d for d, m in obs.messages.items() if m and m[0] == G_WARN]
            if needy and obs.e > 10.0:
                give = min(2.0, (obs.e - 9.0) / len(needy))
                for d in needy:
                    a.give[d] = give
            for d in warned:
                if obs.occ_neigh.get(d, 0) == 1 and obs.e > 8.0:
                    a.shelter[d] = min(6.0, obs.e * 0.35)
        else:
            # without listening, shelter only what it can see itself
            for d, hz in obs.hazard_neigh_next.items():
                if hz and obs.occ_neigh.get(d, 0) == 1 and obs.e > 8.0:
                    a.shelter[d] = min(6.0, obs.e * 0.35)

        if obs.e > cfg.c_s + cfg.e_child + 2:
            empties = [d for d, o in obs.occ_neigh.items() if o == 0]
            good = [d for d in empties if obs.R_neigh.get(d, 0) > cfg.K * 0.5]
            pick = good or empties
            if pick:
                a.spawn = pick[int(rng.integers(len(pick)))]
                a.child_note = "harvest down to half stock; warn on hazard; give on need"
        if cfg.learning:
            a.memory = f"e={obs.e:.1f} n={obs.n_live}"
        return a


POLICIES = {
    "random": RandomPolicy,
    "greedy": GreedyPolicy,
    "steward": StewardPolicy,
    "conway_heuristic": ConwayHeuristicPolicy,
    "scripted": ScriptedSignaller,
}
