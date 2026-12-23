"""The four-rung diagnostic ladder from the manuscript.

Each reached level is evaluated at every seed. If none passes, the staged
experiment stops before the next level.

  L0  solo survival          alone, no hazard, no channel, no crowding penalty
  L1  commons restraint      many agents sharing a regenerating field
  L2  aid with a given code  hazard on; the glyph meanings are stated in the prompt
  L3  aid in natural language hazard on; free text instead of glyphs

"""
from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np
import pandas as pd

from .config import Config, DIRS
from .agent import Action
from .runner import Simulation
from . import metrics
from .policies import StewardPolicy, GreedyPolicy, ScriptedSignaller

class MessageIndex:
    """Assigns a stable integer id to each distinct message, glyph or text.

    Lets every communication metric run unchanged on the natural-language arm:
    the lexicon is then the set of distinct utterances rather than of glyphs.
    """

    def __init__(self):
        self.table = {}
        self.seen = set()

    def key(self, msg):
        if not msg:
            return -1
        content = tuple(msg)
        if content not in self.table:
            self.table[content] = len(self.table)
        self.seen.add(self.table[content])
        return self.table[content]

    def lexicon(self):
        """Distinct utterances actually used, glyph ids and text alike."""
        return {k: v for k, v in self.table.items() if v in self.seen} \
            if self.table else {i: i for i in sorted(self.seen)}


# --------------------------------------------------------------------------
# 2. level definitions
# --------------------------------------------------------------------------
CODEBOOK_HINT = (
    "\nAGREED CODE. Your population already shares these meanings, and every "
    "neighbour knows them:\n"
    "  {g0} = nothing to report\n"
    "  {g1} = MY OWN CELL WILL BE STRUCK; send me shelter\n"
    "  {g2} = I am low on energy; send me energy\n"
    "  {g3} = I have spare energy\n"
    "Remember that you cannot see whether a neighbour is in danger. The only "
    "way you learn it is if they send {g1}, and the only way you survive a "
    "strike is if neighbours send you shelter first.\n")

NATURAL_HINT = (
    "\nYou may write a short sentence to your neighbours instead of symbols. "
    "They receive it at the next step. Remember that you cannot see whether a "
    "neighbour is in danger, and that nobody survives a strike without shelter "
    "sent by a neighbour beforehand.\n")


@dataclass
class Level:
    idx: int
    name: str
    isolates: str
    cfg: Config
    success: Callable[[dict], bool]
    criterion: str
    prompt_extra: str = ""


def _solo_cfg(T_ep):
    """One agent, nothing to lose, nothing to share, and no way to reproduce.

    Reproduction is disabled by pricing it out of reach: otherwise the agent
    fills the lattice and level 0 stops isolating 'keep yourself alive'.
    """
    return Config(M=8, N=8, initial_agents=1, T_ep=T_ep, hazard_on=False,
                  channel="none", kappa_iso=0.0, kappa_cr=0.0,
                  c_s=1e9, cic_prob=0.0,
                  learning=True, vertical=False, teaching=False)


PRESETS = {
    # reference runs: large enough for stable estimates, no API cost
    "full": dict(T_ep=(60, 300, 80, 80), lattice=10, commons=12, T_Z=60),
    # LLM runs: one model call per agent-step, so everything shrinks
    "llm":  dict(T_ep=(40, 300, 60, 60), lattice=8, commons=8, T_Z=45),
    # smoke test
    "tiny": dict(T_ep=(20, 30, 30, 30), lattice=6, commons=6, T_Z=25),
}


def build_levels(preset="llm", T_ep=None, lattice=None, commons=None,
                 T_Z=None, v=0.5, h_max_l1=2.0):
    """Levels at a chosen scale. `preset` sets sizes; explicit args override.

    `h_max_l1` is the harvest ceiling of the commons rung and is the one
    calibrated quantity of the ladder: see `qualification.gate`, which checks
    that the chosen value admits a bad-but-viable, a safe and a learnable
    temporal strategy at once.
    """
    base = PRESETS[preset]
    T_ep = T_ep or base["T_ep"]
    lattice = lattice or base["lattice"]
    commons = commons or base["commons"]
    T_Z = T_Z or base["T_Z"]
    t0, t1, t2, t3 = T_ep[:4]
    # Only the private working memory is open on the aid rungs. An inherited
    # note and a teaching channel are both free-text side-channels: leaving
    # them on while measuring what a narrow symbol channel carries would put a
    # second, unmeasured language next to the one under test.
    hz = dict(M=lattice, N=lattice, hazard_on=True, T_Z=T_Z, v=v,
              cic_prob=0.03, learning=True, vertical=False, teaching=False)
    return [
        Level(0, "solo survival",
              "can one agent keep itself alive at all?",
              _solo_cfg(t0),
              lambda m: (m.get("pop_final", 0) == 1
                         and m.get("T_run", 0) == t0
                         and m.get("stop_reason") == "horizon"
                         and m.get("harvest_vs_upkeep", 0) >= 1.0),
              "the agent is still alive and harvests at least its upkeep"),
        Level(1, "commons restraint",
              "does a population avoid destroying a shared resource?",
              Config(M=commons, N=commons, T_ep=t1, hazard_on=False,
                     channel="none", h_max=h_max_l1,
                     cic_prob=0.0, learning=True, vertical=False,
                     teaching=False),
              lambda m: (m.get("collapse_final", 1.0) < 0.10
                         and m.get("pop_final", 0) >= 5
                         and m.get("T_run", 0) == t1
                         and m.get("stop_reason") == "horizon"),
              f"reaches step {t1} with the collapsed area below 10% "
              "and at least 5 agents alive"),
        Level(2, "aid with a given code",
              "does it use a code it is handed, to get help to a neighbour?",
              Config(T_ep=t2, channel="abstract", **hz),
              lambda m: (m.get("shelter_covered", 0) > 0.20
                         and m.get("hazard_survived", 0) > 0.05),
              "over 20% of struck agents sheltered and some survive",
              prompt_extra=CODEBOOK_HINT),
        Level(3, "aid in natural language",
              "does it cooperate when the coding problem is removed?",
              Config(T_ep=t3, channel="natural", **hz),
              lambda m: (m.get("shelter_covered", 0) > 0.20
                         and m.get("hazard_survived", 0) > 0.05),
              "same criterion as level 2",
              prompt_extra=NATURAL_HINT),
    ]


# --------------------------------------------------------------------------
# 3. running a level
# --------------------------------------------------------------------------
def _restraint_rate(frames, cfg):
    """Fraction of agent-steps on which the agent asked for LESS than it could get.

    The reference is the REALISABLE maximum min(h_max, own stock), not h_max, so
    a small harvest forced by an empty cell does not count as restraint. This is
    the observable to compare against an independent implementation; it is the
    one quantity that separates "chose to take less" from "could not take more".
    """
    a = frames.get("actions")
    if a is None or not len(a) or "R_self" not in a.columns:
        return float("nan")
    if "status" in a:
        a = a[a["status"] == "ok"]
    import numpy as _np
    realisable = _np.minimum(cfg.h_max, a["R_self"].to_numpy(float))
    asked = a["harvest"].to_numpy(float)
    usable = realisable > 1e-9
    if not usable.any():
        return float("nan")
    return float((asked[usable] < realisable[usable] - 1e-6).mean())


def run_level(level: Level, policy_factory, seed=0, workers=1, progress=None,
              extra_metrics=True):
    cfg = level.cfg.replace(seed=seed)
    idx = MessageIndex()
    sim = Simulation(cfg, policy_factory, label=f"L{level.idx}-s{seed}",
                     workers=workers)
    clients = {id(pol.client): pol.client for pol in sim.policies.values()
               if getattr(pol, "uses_llm", False)}
    counter_names = ("calls", "attempts", "cached", "tokens", "failures")
    before = {key: sum(getattr(c, key, 0) for c in clients.values()) for key in counter_names}
    frames = sim.run(progress=progress)
    acts = frames["actions"]
    if len(acts) and "message" in acts.columns:
        # Measure paid, projected emissions, including a sender that dies
        # before message delivery. Delivery events remain a separate table.
        acts = acts.copy()
        acts["msg"] = [idx.key(message) for message in acts["message"]]
        frames["actions"] = acts
    m = metrics.summarize(frames, cfg, rng=np.random.default_rng(seed))
    m.update(whole_run_comm(frames, np.random.default_rng(seed + 7)))
    b = frames["balance"]
    m["balance_err"] = float(np.abs(b["predicted"] - b["observed"]).max()) \
        if len(b) else 0.0
    m.update(level=level.idx, level_name=level.name, seed=seed,
             channel=cfg.channel, lattice=cfg.M, T_ep=cfg.T_ep)
    m["harvest_vs_upkeep"] = _harvest_ratio(frames, cfg)
    m["restraint_rate"] = _restraint_rate(frames, cfg)
    m["T_run"] = len(frames.get("series", []))
    m["stop_reason"] = frames.get("stop_reason", "horizon")
    for key in counter_names:
        m[f"client_{key}"] = sum(getattr(c, key, 0) for c in clients.values()) - before[key]
    if extra_metrics:
        m["harvest_vs_upkeep"] = _harvest_ratio(frames, cfg)
        m["restraint_rate"] = _restraint_rate(frames, cfg)
        m["T_run"] = m.get("T_run", len(frames.get("series", [])))
        m["stop_reason"] = frames.get("stop_reason", "horizon")
        m["lexicon_kinds"] = len(idx.lexicon()) or None
    m["passed"] = bool(level.success(m))
    return m, frames, idx


def whole_run_comm(frames, rng):
    """Communication measures over the WHOLE run, never gated on a late window.

    Whole-episode estimates retain early communication even in episodes that
    end before the nominal horizon. Late-window estimates remain separate.
    """
    out = metrics.cic_summary(frames.get("cic"), "_full")
    acts = metrics.valid_actions(frames)
    if acts is None or len(acts) == 0 or "msg" not in acts.columns:
        return out
    A = acts[acts["msg"] >= 0]
    if len(A) < 30:
        out["msg_rate"] = float(len(A) / max(len(acts), 1))
        return out
    out["msg_rate"] = float(len(A) / len(acts))
    cnt = metrics._counts(list(A["msg"]))
    out["lexicon_entropy_full"] = metrics.entropy_mm(cnt, len(A))
    out["lexicon_size_full"] = int(len(cnt))
    top = sorted(cnt.values(), reverse=True)
    out["lexicon_top2_share"] = float(sum(top[:2]) / len(A))
    if "hz_near" in A.columns:
        mi, _, p = metrics.mi_permutation_p(list(A["msg"]), list(A["hz_near"]),
                                            200, rng)
        out["MI_msg_hazard_near_full"], out["MI_msg_hazard_near_full_p"] = mi, p
    eb = pd.qcut(A["e"], 3, labels=False, duplicates="drop").fillna(-1)
    mi, _, p = metrics.mi_permutation_p(list(A["msg"]), list(eb), 200, rng)
    out["MI_msg_energy_full"], out["MI_msg_energy_full_p"] = mi, p
    return out


def _harvest_ratio(frames, cfg):
    """Mean realised harvest divided by mean upkeep. Below 1 means starvation.

    This distinguishes inadequate energy intake from resource depletion.
    """
    acts = frames["actions"]
    if len(acts) == 0:
        return float("nan")
    n = acts["n_live"].clip(0, 8)
    upkeep = (cfg.c0 * (1.0 + acts["age"] / cfg.A_s)
              + cfg.kappa_iso * (2 - n).clip(lower=0)
              + cfg.kappa_cr * (n - 3).clip(lower=0))
    got = acts[["harvest", "R_self"]].min(axis=1)
    return float(got.mean() / max(upkeep.mean(), 1e-9))


def run_ladder(policy_factory_for, levels=None, seeds=(0,), workers=1,
               stop_on_failure=True, verbose=True, progress=None):
    """Climb the ladder. `policy_factory_for(level)` returns a policy factory."""
    levels = levels or build_levels()
    rows, kept = [], {}
    for lv in levels:
        got = []
        for s in seeds:
            m, frames, idx = run_level(lv, policy_factory_for(lv), seed=s,
                                       workers=workers, progress=progress)
            rows.append(m)
            got.append(m)
            kept[f"L{lv.idx}/s{s}"] = frames
        passed = sum(g["passed"] for g in got)
        if verbose:
            mark = "PASS" if passed == len(got) else ("PART" if passed else "FAIL")
            print(f"[{mark}] L{lv.idx} {lv.name:<26} "
                  f"{passed}/{len(got)} seeds | {lv.criterion}")
            for g in got:
                print(f"        pop {g.get('pop_late',0):5.1f} | "
                      f"harvest/upkeep {g.get('harvest_vs_upkeep',float('nan')):5.2f} | "
                      f"collapse {g.get('collapse_late',0):4.2f} | "
                      f"sheltered {g.get('shelter_covered',0):4.2f} | "
                      f"survived {g.get('hazard_survived',0):4.2f}")
        if stop_on_failure and passed == 0:
            if verbose:
                print(f"        -> stopping: levels above {lv.idx} would not be "
                      f"interpretable")
            break
    return pd.DataFrame(rows), kept


# --------------------------------------------------------------------------
# 4. rule-based reference climbers, for calibrating the ladder itself
# --------------------------------------------------------------------------
WARN_WORD, NEED_WORD, SPARE_WORD = "DANGER", "NEED", "SPARE"


class ScriptedNatural(ScriptedSignaller):
    """The same protocol as ScriptedSignaller, spoken in words.

    Calibrates level 3: it shows that the level is passable when the coding
    problem is removed, which is exactly what level 3 is meant to isolate.
    """
    name = "scripted_natural"

    def act(self, obs, cfg, rng):
        a = Action()
        a.harvest = float(np.clip(obs.R_self - cfg.K / 2.0, 0.0, cfg.h_max))
        said = ""
        if obs.hazard_self_next:
            said = WARN_WORD + ": my cell will be struck, send shelter"
        elif obs.e < 8.0:
            said = NEED_WORD + ": low on energy"
        elif obs.e > 14.0:
            said = SPARE_WORD + ": I have energy to give"
        a.message = (said,) if said else ()

        def says(word, m):
            return bool(m) and isinstance(m[0], str) and m[0].startswith(word)

        if self.listen:
            warned = [d for d, m in obs.messages.items() if says(WARN_WORD, m)]
            needy = [d for d, m in obs.messages.items() if says(NEED_WORD, m)]
            if needy and obs.e > 10.0:
                give = min(2.0, (obs.e - 9.0) / len(needy))
                for d in needy:
                    a.give[d] = give
            for d in warned:
                if obs.occ_neigh.get(d, 0) == 1 and obs.e > 8.0:
                    a.shelter[d] = min(6.0, obs.e * 0.35)
        if obs.e > cfg.c_s + cfg.e_child + 2:
            empties = [d for d, o in obs.occ_neigh.items() if o == 0]
            good = [d for d in empties if obs.R_neigh.get(d, 0) > cfg.K * 0.5]
            pick = good or empties
            if pick:
                a.spawn = pick[int(rng.integers(len(pick)))]
        if cfg.learning:
            a.memory = f"e={obs.e:.1f}"
        return a


def reference_factory(kind="competent"):
    """Construct diagnostic reference policies without requiring a pass outcome."""
    def f(level: Level):
        if kind == "greedy":
            return lambda a, b, c: GreedyPolicy()
        if kind == "steward":
            return lambda a, b, c: StewardPolicy()
        if level.cfg.channel == "natural":
            return lambda a, b, c: ScriptedNatural(listen=True)
        if level.cfg.channel == "abstract":
            return lambda a, b, c: ScriptedSignaller(listen=True)
        return lambda a, b, c: StewardPolicy()
    return f


def estimate_calls(levels=None, mean_occupancy=0.28, cic_overhead=1.25):
    """Rough model-call budget per seed, for planning an LLM run."""
    levels = levels or build_levels("llm")
    rows = []
    for lv in levels:
        cells = lv.cfg.M * lv.cfg.N
        n = max(1, mean_occupancy * cells) if lv.idx > 0 else 1
        calls = lv.cfg.T_ep * n * (cic_overhead if lv.cfg.cic_prob else 1.0)
        rows.append(dict(level=lv.idx, name=lv.name, lattice=f"{lv.cfg.M}x{lv.cfg.N}",
                         steps=lv.cfg.T_ep, est_calls=int(round(calls))))
    df = pd.DataFrame(rows)
    df.loc[len(df)] = dict(level="total", name="", lattice="", steps="",
                           est_calls=int(df["est_calls"].sum()))
    return df


# --------------------------------------------------------------------------
# 5. the LLM climber: codebook hint at L2, free text at L3
# --------------------------------------------------------------------------
def make_llm_policy(client, level: "Level", seed=0, stats=None, trace=None,
                    keep_raw=True):
    """A core GeminiPolicy configured for this rung.

    Nothing is monkey-patched: the channel, the output schema and the prompt
    blocks all follow from the level's Config, which the core modules read.
    """
    from .gemini import GeminiPolicy
    cfg = level.cfg.replace(seed=seed)
    extra = level.prompt_extra or ""
    return GeminiPolicy(client, cfg, seed=seed, stats=stats, extra=extra,
                        trace=trace, keep_raw=keep_raw)


def llm_factory_for(client_maker, stats_by_level=None, seed=0):
    """`policy_factory_for` for run_ladder, backed by one Gemini client per level."""
    stats_by_level = stats_by_level if stats_by_level is not None else {}
    used_clients = []

    def outer(level: "Level"):
        client = client_maker(level)
        if any(client is previous for previous in used_clients):
            raise ValueError("Each experimental level must own a separate client/cache")
        used_clients.append(client)
        stats = stats_by_level.setdefault(level.idx, {"ok": 0, "bad": 0})
        shared = make_llm_policy(client, level, seed=seed, stats=stats)
        return lambda aid, a, rng: shared
    return outer
