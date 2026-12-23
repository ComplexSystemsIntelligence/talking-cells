"""Simulation driver: observations, main loop, logging, CIC probes."""
import math
import copy
import inspect
from dataclasses import asdict
from collections import defaultdict
import numpy as np
import pandas as pd

from .config import Config, DIRS, DIR_VEC
from .agent import AgentState, Action, Observation, Population
from .world import World
from .step import step


def _js_divergence(pa, pb):
    """Jensen-Shannon divergence in bits between two dicts key->prob."""
    keys = set(pa) | set(pb)
    m = {k: 0.5 * (pa.get(k, 0.0) + pb.get(k, 0.0)) for k in keys}
    def kl(p):
        s = 0.0
        for k in keys:
            if p.get(k, 0.0) > 0 and m[k] > 0:
                s += p[k] * math.log2(p[k] / m[k])
        return s
    return 0.5 * kl(pa) + 0.5 * kl(pb)


def action_key(a: Action, cfg: Config):
    """Coarse action signature used for the causal-influence estimate."""
    hb = int(np.clip(a.harvest / max(cfg.h_max, 1e-9) * 3, 0, 2.999))
    gd = min(a.give, key=lambda d: DIRS.index(d)) if a.give else "-"
    sd = min(a.shelter, key=lambda d: DIRS.index(d)) if a.shelter else "-"
    return (hb, 1 if a.give else 0, gd, 1 if a.shelter else 0, sd,
            1 if a.spawn else 0, tuple(a.message))


def call_policy(policy, obs, cfg, rng, sample_idx):
    """Call either supported policy signature without retrying a failed call."""
    parameters = inspect.signature(policy.act).parameters
    accepts_index = ("sample_idx" in parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()))
    if accepts_index:
        return policy.act(obs, cfg, rng, sample_idx=sample_idx)
    return policy.act(obs, cfg, rng)


def wellmixed_router(world, agent, d):
    """Well-mixed control: neighbours are drawn uniformly from occupied sites."""
    occ = np.argwhere(world.occ >= 0)
    occ = [tuple(x) for x in occ if tuple(x) != (agent.i, agent.j)]
    if not occ:
        return (agent.i, agent.j)
    k = world.rng.integers(len(occ))
    return occ[int(k)]


class Simulation:
    def __init__(self, cfg: Config, policy_factory, label="run", workers=1):
        self.cfg = cfg
        self.label = label
        self.rng = np.random.default_rng(cfg.seed)
        self.probe_rng = np.random.default_rng(cfg.seed + 20_000)
        self.world = World(cfg, np.random.default_rng(cfg.seed + 10_000))
        self.pop = Population()
        self.policy_factory = policy_factory
        self.policies = {}
        self.router = wellmixed_router if cfg.topology == "wellmixed" else None
        self.logs = defaultdict(list)
        self.workers = workers
        self._seed_population()

    # ---------------- setup ----------------
    def _seed_population(self):
        cfg = self.cfg
        cells = [(i, j) for i in range(cfg.M) for j in range(cfg.N)]
        n0 = (int(cfg.initial_agents) if cfg.initial_agents is not None
              else int(round(cfg.rho0 * len(cells))))
        if not 0 <= n0 <= len(cells):
            raise ValueError("Initial agent count must fit the lattice")
        idx = self.rng.choice(len(cells), size=n0, replace=False)
        for k in idx:
            i, j = cells[int(k)]
            aid = self.pop.new_id()
            a = AgentState(aid=aid, i=i, j=j, e=cfg.e0, age=0, born_t=0)
            self.pop.add(a)
            self.world.occ[i, j] = aid
            self.policies[aid] = self.policy_factory(aid, a, self.rng)

    def _policy(self, a: AgentState):
        if a.aid not in self.policies:
            self.policies[a.aid] = self.policy_factory(a.aid, a, self.rng)
        return self.policies[a.aid]

    # ---------------- observation ----------------
    def build_obs(self, a: AgentState) -> Observation:
        w, cfg = self.world, self.cfg
        hz_next = w.hazard_next()
        R_n, occ_n, hz_n = {}, {}, {}
        # The forecast covers only what the agent can sense itself. With
        # forecast_radius = 0 a neighbour's danger is unobservable, so a warning
        # message carries information the listener cannot otherwise obtain.
        see_neigh = cfg.forecast_radius >= 1
        for d, (ti, tj) in w.neighbours(a.i, a.j):
            R_n[d] = float(w.R[ti, tj])
            occ_n[d] = 1 if w.occ[ti, tj] >= 0 else 0
            hz_n[d] = bool(hz_next[ti, tj]) if see_neigh else False
        far = None
        if a.theta == "sentinel":
            fd = w.front_distance(a.i, a.j)
            if fd is not None and 0 <= fd <= cfg.sentinel_radius:
                far = int(math.ceil(fd / max(cfg.v, 1e-9)))
        return Observation(
            e=a.e, age=a.age, R_self=float(w.R[a.i, a.j]),
            R_neigh=R_n, occ_neigh=occ_n,
            hazard_self_next=bool(hz_next[a.i, a.j]), hazard_neigh_next=hz_n,
            hazard_far=far, messages=dict(a.inbox) if cfg.channel != "none" else {},
            received=dict(a.received),
            teach_in=dict(a.teach_in) if cfg.teaching else {},
            shelter_in=a.shelter_in if cfg.hazard_on else 0.0,
            last_outcome=dict(a.last_outcome), W=a.W if cfg.learning else "",
            G=a.G if cfg.vertical else "", n_live=w.n_live(a.i, a.j))

    # ---------------- CIC probe ----------------
    def _cic_probe(self, a, obs, pol):
        cfg = self.cfg
        if cfg.channel == "none" or not obs.messages:
            return None
        self._probe_ix = getattr(self, "_probe_ix", 0)

        def sample(o, tag):
            dist = defaultdict(float)
            for k in range(cfg.cic_samples):
                # a distinct sample index keeps cached LLM policies from
                # returning the same reply for every draw
                probe_pol = copy.copy(pol) if getattr(pol, "uses_llm", False) else copy.deepcopy(pol)
                if getattr(pol, "uses_llm", False):
                    probe_pol.stats, probe_pol.trace = {}, []
                    for status in ("ok", "bad", "provider_failure", "parse_failure"):
                        probe_pol.stats[status] = 0
                idx = (self.label, cfg.seed, self.world.t, a.aid,
                       "probe", self._probe_ix, tag, k)
                act = call_policy(probe_pol, copy.deepcopy(o), cfg,
                                  self.probe_rng, idx)
                meta = getattr(act, "decision", {})
                record = {**meta, "sample_idx": idx, "observation": asdict(o),
                          "requested": asdict(act)}
                if meta.get("status", "ok") != "ok":
                    self.logs["probe_decisions"].append(record)
                    return None
                act, _ = act.clean(cfg, o.e, o)
                record["projected"] = asdict(act)
                self.logs["probe_decisions"].append(record)
                dist[action_key(act, cfg)] += 1.0 / cfg.cic_samples
            return dict(dist)
        self._probe_ix += 1
        base = sample(obs, 'base')
        # Noise floor: an INDEPENDENT sample under the identical observation.
        # Without subtracting it, a stochastic policy scores a large spurious
        # causal influence (the sampling noise is mistaken for a message effect).
        base2 = sample(obs, 'base2')
        if base is None or base2 is None:
            return None
        floor = _js_divergence(base, base2)
        o_silent = Observation(**{**obs.__dict__, "messages": {}})
        silent = sample(o_silent, 'silent')
        pool = [m for (_, _, m) in self.logs["messages"][-400:]] or [()]
        shuffled_msgs = {d: pool[int(self.probe_rng.integers(len(pool)))]
                         for d in obs.messages}
        o_shuf = Observation(**{**obs.__dict__, "messages": shuffled_msgs})
        shuf = sample(o_shuf, 'shuffled')
        if silent is None or shuf is None:
            return None
        # Preserve raw distances. Subtraction/clipping belongs to the mean
        # over the reporting window, not to individual noisy probes.
        return (_js_divergence(base, silent), _js_divergence(base, shuf), floor)

    # ---------------- main loop ----------------
    def run(self, progress=None, state_callback=None):
        """`state_callback(t, state)` receives COPIES of the fields each step.

        Read-only by construction: the arrays handed over are copies, so an
        analysis that records the whole spatio-temporal history cannot perturb
        the simulation it is measuring.
        """
        cfg = self.cfg
        self.stop_reason, absorbed_run = "horizon", 0
        for t in range(cfg.T_ep):
            agents = self.pop.alive()
            if not agents:
                self.stop_reason = "extinct"
                break
            actions, obs_map = {}, {}
            obs_list = [(a, self.build_obs(a)) for a in agents]
            for a, obs in obs_list:
                obs_map[a.aid] = obs
            decided = {}
            # Decision streams are fixed by seed, step and agent, so thread
            # scheduling and the number of CIC probes cannot change physics.
            decision_rngs = {a.aid: np.random.default_rng(
                np.random.SeedSequence([cfg.seed, t, a.aid, 30_000]))
                for a, _ in obs_list}
            sample_indices = {a.aid: (self.label, cfg.seed, t, a.aid, "decision")
                              for a, _ in obs_list}
            probe_policies = {}
            for a, obs in obs_list:
                if self.probe_rng.random() < cfg.cic_prob:
                    pol = self._policy(a)
                    probe_policies[a.aid] = (copy.copy(pol) if getattr(pol, "uses_llm", False)
                                              else copy.deepcopy(pol))
            if self.workers > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=self.workers) as ex:
                    futs = {ex.submit(call_policy, self._policy(a), o, cfg,
                                      decision_rngs[a.aid], sample_indices[a.aid]): a.aid
                            for a, o in obs_list}
                    for fu, aid in futs.items():
                        decided[aid] = fu.result()
            for a, obs in obs_list:
                pol = self._policy(a)
                act = (decided[a.aid] if a.aid in decided else call_policy(
                    pol, obs, cfg, decision_rngs[a.aid], sample_indices[a.aid]))
                requested = asdict(act)
                meta = getattr(act, "decision", {})
                status = meta.get("status", "ok")
                decision_id = "/".join(map(str, sample_indices[a.aid]))
                act, scaled = act.clean(cfg, a.e, obs)
                actions[a.aid] = act
                self.logs["decisions"].append(dict(
                    decision_id=decision_id, t=t, aid=a.aid,
                    status=status, requested=requested, projected=asdict(act),
                    refused=dict(act.refused), observation=asdict(obs), **{
                        k: v for k, v in meta.items() if k != "status"}))
                self.logs["actions"].append(dict(
                    t=t, aid=a.aid, e=a.e, age=a.age, gen=a.gen, theta=a.theta,
                    i=a.i, j=a.j, n_live=obs.n_live, R_self=obs.R_self,
                    harvest=act.harvest, give=sum(act.give.values()),
                    shelter=sum(act.shelter.values()),
                    spawn=1 if act.spawn else 0,
                    msg=self._message_id(act.message),
                    message=tuple(act.message), incoming=dict(obs.messages),
                    decision_id=decision_id, status=status,
                    n_msg_in=len(obs.messages),
                    hz_next=int(obs.hazard_self_next),
                    hz_near=int(obs.hazard_self_next
                                or any(obs.hazard_neigh_next.values())),
                    scaled=int(scaled),
                    teach=len(act.teach)))
                if a.aid in probe_policies and status == "ok":
                    probe = self._cic_probe(a, obs, probe_policies[a.aid])
                    if probe is not None:
                        self.logs["cic"].append(
                            dict(t=t, aid=a.aid, js_silent_raw=probe[0],
                                 js_shuffled_raw=probe[1], js_floor=probe[2]))

            E_before = self.pop.total_energy()
            R_before = float(self.world.R.sum())
            acc, events, growth = step(self.world, self.pop, actions,
                                       self.rng, cfg, self.router)
            E_after = self.pop.total_energy()
            for k in ("transfers", "deaths", "births", "messages", "hazard_hits"):
                self.logs[k].extend(events[k])
            outcomes = {a.aid: a.last_outcome for a in agents}
            for decision in self.logs["decisions"][-len(agents):]:
                decision["outcome"] = copy.deepcopy(outcomes[decision["aid"]])
                decision["alive_after"] = decision["aid"] in self.pop.agents
            for a in self.pop.alive():
                self.logs["states"].append(dict(
                    t=t + 1, aid=a.aid, i=a.i, j=a.j, e=a.e, age=a.age,
                    gen=a.gen, parent=a.parent, W=a.W, G=a.G,
                    resource=float(self.world.R[a.i, a.j])))

            self.logs["balance"].append(dict(
                t=t, H=acc.H, U=acc.U, C_msg=acc.C_msg, C_teach=acc.C_teach,
                T=acc.T, Sigma=acc.Sigma, hz=acc.hz, leak=acc.leak,
                births=acc.births, fail_births=acc.fail_births,
                delta=acc.delta, clip=acc.clip, deaths=acc.deaths,
                lost_spawn=acc.lost_spawn,
                deficit=acc.death_energy_deficit,
                resource_clip=self.world.resource_cap_sink,
                resource_predicted=(growth - acc.H + cfg.rho_dec * acc.delta
                                    - self.world.resource_cap_sink),
                resource_observed=float(self.world.R.sum()) - R_before,
                predicted=acc.predicted_delta(cfg),
                observed=E_after - E_before))
            self.logs["series"].append(dict(
                t=t, pop=len(self.pop), energy=self.pop.total_energy(),
                stock=float(self.world.R.sum()),
                stock_frac=float(self.world.R.mean() / cfg.K),
                collapse=self.world.gate_collapse,
                collapse_state=self.world.collapse_fraction(),
                growth=growth, births=acc.births, deaths=acc.deaths,
                mean_gen=float(np.mean([a.gen for a in self.pop.alive()]))
                if len(self.pop) else 0.0))
            if state_callback is not None:
                state_callback(t, {"R": self.world.R.copy(),
                                   "r": self.world.r.copy(),
                                   "occ": self.world.occ.copy()})
            if progress and t % max(1, cfg.T_ep // 10) == 0:
                progress(t, len(self.pop))
            if not len(self.pop):
                self.stop_reason = "extinct"
                break
            thr = cfg.stop_on_absorbed
            if thr is not None:
                absorbed_run = (absorbed_run + 1
                                if self.world.gate_collapse >= thr else 0)
                if absorbed_run >= cfg.stop_absorbed_steps:
                    self.stop_reason = "collapse_threshold"
                    break
        return self.frames()

    def _message_id(self, message):
        if not message:
            return -1
        table = getattr(self, "message_ids", {})
        self.message_ids = table
        return table.setdefault(tuple(message), len(table))

    def frames(self):
        out = {}
        out["series"] = pd.DataFrame(self.logs["series"])
        out["stop_reason"] = getattr(self, "stop_reason", "horizon")
        out["actions"] = pd.DataFrame(self.logs["actions"])
        for name in ("decisions", "probe_decisions", "states"):
            out[name] = pd.DataFrame(self.logs[name])
        out["balance"] = pd.DataFrame(self.logs["balance"])
        out["cic"] = pd.DataFrame(self.logs["cic"]) if self.logs["cic"] else pd.DataFrame(
            columns=["t", "aid", "js_silent_raw", "js_shuffled_raw", "js_floor"])
        out["transfers"] = pd.DataFrame(self.logs["transfers"],
                                        columns=["t", "src", "dst", "amount"])
        out["births"] = pd.DataFrame(self.logs["births"],
                                     columns=["t", "parent", "child", "gen"])
        out["deaths"] = pd.DataFrame(self.logs["deaths"],
                                     columns=["t", "aid", "age", "gen", "theta"])
        out["hazard"] = pd.DataFrame(self.logs["hazard_hits"],
                                     columns=["t", "aid", "dmg", "shelter", "dist",
                                              "survived", "e_before"])
        out["messages"] = pd.DataFrame(self.logs["messages"],
                                       columns=["t", "aid", "msg"])
        return out
