"""The synchronous update operator Phi = Phi_env o Phi_act."""
from collections import defaultdict
import numpy as np
from .config import Config, DIRS, DIR_VEC
from .agent import AgentState, Action
from .world import World
from .text_budget import limit_text


class StepAccounting:
    """Every energy flow of one step, for the balance identity (Prop. 1)."""

    def __init__(self):
        self.H = 0.0           # harvest into agents
        self.U = 0.0           # upkeep
        self.C_msg = 0.0
        self.C_teach = 0.0
        self.T = 0.0           # gross transfers
        self.Sigma = 0.0       # shelter contributed (all of it is a sink)
        self.hz = 0.0          # hazard damage actually removed
        self.leak = 0.0
        self.births = 0
        self.fail_births = 0
        self.delta = 0.0       # residual energy of the dead
        self.clip = 0.0        # energy lost to the e_max cap
        self.deaths = 0
        self.death_energy_deficit = 0.0   # negative energies clipped at 0
        self.lost_spawn = 0.0  # spawn deposits of agents that died the same step

    def predicted_delta(self, cfg: Config):
        return (self.H - self.U - self.C_msg - self.C_teach
                - (1.0 - cfg.eta) * self.T - self.Sigma - self.hz - self.leak
                - (cfg.c_s - cfg.e_child) * self.births
                - (1.0 - cfg.phi) * cfg.c_s * self.fail_births
                - self.delta - self.clip - self.lost_spawn
                + self.death_energy_deficit)


def _dir_between(world: World, src, dst):
    """Direction from src to dst on the torus, or None."""
    for d, (a, b) in world.neighbours(*src):
        if (a, b) == dst:
            return d
    return None


def step(world: World, pop, actions, rng, cfg: Config, router=None):
    """Apply Phi_act then Phi_env. `actions` maps aid -> Action. Returns event dict."""
    acc = StepAccounting()
    agents = {a.aid: a for a in pop.alive()}
    harvest_map = np.zeros((world.M, world.N))
    deposit = np.zeros((world.M, world.N))
    events = {"transfers": [], "shelter": [], "deaths": [], "births": [],
              "messages": [], "hazard_hits": []}

    # ---------- (a) payments ----------
    for aid, a in agents.items():
        act = actions[aid]
        a.spent = defaultdict(float)
        cm = cfg.c_m * len(act.message)
        ct = cfg.c_teach * len(act.teach)
        a.e -= cm + ct
        acc.C_msg += cm
        acc.C_teach += ct
        a.spent["signal"] += cm
        a.spent["teach"] += ct
        if act.spawn:
            a.e -= cfg.c_s
            a.spent["reproduce"] += cfg.c_s
        for d, v in act.give.items():
            a.e -= v
            acc.T += v
            a.spent["give"] += v
        for d, v in act.shelter.items():
            a.e -= v
            acc.Sigma += v
            a.spent["shelter"] += v

    # ---------- (b) harvest ----------
    for aid, a in agents.items():
        act = actions[aid]
        got = min(act.harvest, float(world.R[a.i, a.j]))
        got = max(0.0, got)
        a.e += got
        harvest_map[a.i, a.j] += got
        acc.H += got
        a.spent["harvest"] += got
        a.last_outcome = {"harvest": got, "requested": act.harvest,
                          "stock_limited": bool(act.harvest > got + 1e-9),
                          "refused": dict(getattr(act, "refused", {}) or {}),
                          "give_sent": 0.0, "give_delivered": 0.0, "give_lost": 0.0,
                          "shelter_sent": 0.0, "shelter_lost": 0.0,
                          "spawn": "none", "hazard_damage": 0.0}

    # ---------- (c) metabolism ----------
    for aid, a in agents.items():
        n = world.n_live(a.i, a.j)
        u = (cfg.c0 * (1.0 + a.age / cfg.A_s)
             + cfg.kappa_iso * max(0.0, 2 - n)
             + cfg.kappa_cr * max(0.0, n - 3))
        a.e -= u
        acc.U += u
        a.last_outcome["upkeep"] = u
        a.last_outcome["n_live"] = n

    # ---------- (d) transfers ----------
    for a in agents.values():
        a.received = {}
        a.shelter_pending = 0.0
    for aid, a in agents.items():
        act = actions[aid]
        for d, v in act.give.items():
            a.last_outcome["give_sent"] += v
            tgt = router(world, a, d) if router else world.wrap(a.i + DIR_VEC[d][0],
                                                               a.j + DIR_VEC[d][1])
            rid = world.occ[tgt] if not isinstance(tgt, tuple) else world.occ[tgt[0], tgt[1]]
            if rid >= 0 and rid in agents:
                rec = agents[rid]
                rec.e += cfg.eta * v
                back = _dir_between(world, (rec.i, rec.j), (a.i, a.j)) or "?"
                rec.received[back] = rec.received.get(back, 0.0) + cfg.eta * v
                events["transfers"].append((world.t, aid, rid, v))
                a.last_outcome["give_delivered"] += cfg.eta * v
                a.last_outcome["give_lost"] += (1.0 - cfg.eta) * v
            else:
                acc.T -= v          # nothing received: the whole amount is a sink
                acc.Sigma += v      # book it as a pure loss
                a.last_outcome["give_lost"] += v
        for d, v in act.shelter.items():
            tgt = router(world, a, d) if router else world.wrap(a.i + DIR_VEC[d][0],
                                                               a.j + DIR_VEC[d][1])
            rid = world.occ[tgt[0], tgt[1]]
            if rid >= 0 and rid in agents:
                agents[rid].shelter_pending += v
                events["shelter"].append((world.t, aid, rid, v))
                a.last_outcome["shelter_sent"] += v
            else:
                a.last_outcome["shelter_lost"] += v

    # ---------- (e) hazard ----------
    doomed = set()
    for aid, a in agents.items():
        if world.Z[a.i, a.j]:
            # A hit cannot be survived by temporary storage above e_max.
            if a.e > cfg.e_max:
                acc.clip += a.e - cfg.e_max
                a.e = cfg.e_max
            dmg = max(0.0, cfg.D - cfg.beta * a.shelter_in)
            removed = min(dmg, max(a.e, 0.0)) if a.e > 0 else 0.0
            a.e -= removed
            acc.hz += removed
            a.last_outcome["hazard_damage"] = dmg
            if dmg > removed:
                # damage beyond the available energy still kills the agent, but
                # no further energy leaves the system (Prop. 1 stays exact)
                doomed.add(aid)
            events["hazard_hits"].append(
                (world.t, aid, dmg, a.shelter_in, world.front_distance(a.i, a.j),
                 int(a.e > 0 and aid not in doomed), a.e + removed))

    # ---------- (f) leakage and cap ----------
    for aid, a in agents.items():
        if a.e > 0:
            lk = cfg.lam * a.e
            a.e -= lk
            acc.leak += lk
            if a.e > cfg.e_max:
                acc.clip += a.e - cfg.e_max
                a.e = cfg.e_max

    # ---------- (g) death ----------
    dead = []
    for aid, a in agents.items():
        if a.e <= 0 or a.age >= cfg.A_max or aid in doomed:
            dead.append(aid)
    for aid in dead:
        a = agents[aid]
        if actions[aid].spawn:
            # the deposit was paid in (a) but reproduction never resolves for it
            acc.lost_spawn += cfg.c_s
        residual = max(0.0, a.e)
        if a.e < 0:
            acc.death_energy_deficit += -a.e   # energy that never existed
        acc.delta += residual
        deposit[a.i, a.j] += residual
        acc.deaths += 1
        events["deaths"].append((world.t, aid, a.age, a.gen, a.theta))
        world.occ[a.i, a.j] = -1
        pop.remove(aid)
        agents.pop(aid)

    # ---------- (h) reproduction ----------
    requests = defaultdict(list)
    for aid, a in list(agents.items()):
        act = actions[aid]
        if not act.spawn:
            continue
        di, dj = DIR_VEC[act.spawn]
        tgt = world.wrap(a.i + di, a.j + dj)
        if world.occ[tgt[0], tgt[1]] < 0:
            requests[tgt].append(aid)
        else:
            a.e += cfg.phi * cfg.c_s
            acc.fail_births += 1
            a.last_outcome["spawn"] = "failed: that cell was occupied"
            a.spent["reproduce"] -= cfg.phi * cfg.c_s
    for tgt, bidders in requests.items():
        if world.occ[tgt[0], tgt[1]] >= 0:
            winner = None
        elif len(bidders) == 1:
            winner = bidders[0]
        else:
            winner = int(rng.choice(bidders))
        for aid in bidders:
            if aid != winner:
                agents[aid].e += cfg.phi * cfg.c_s
                acc.fail_births += 1
                agents[aid].last_outcome["spawn"] = (
                    "failed: another agent took that cell")
                agents[aid].spent["reproduce"] -= cfg.phi * cfg.c_s
        if winner is None:
            continue
        p = agents[winner]
        cid = pop.new_id()
        note = actions[winner].child_note if cfg.vertical else ""
        child = AgentState(aid=cid, i=tgt[0], j=tgt[1], e=cfg.e_child, age=0,
                           W="", G=limit_text(note, cfg.B_G, cfg.tokenizer_model), theta=p.theta,
                           parent=winner, gen=p.gen + 1, born_t=world.t + 1)
        pop.add(child)
        world.occ[tgt[0], tgt[1]] = cid
        acc.births += 1
        p.last_outcome["spawn"] = "succeeded"
        events["births"].append((world.t, winner, cid, p.gen + 1))

    # ---------- (i) teaching and messages ----------
    live = {a.aid: a for a in pop.alive()}
    for a in live.values():
        a.inbox = {}
        a.teach_in = {}
    outgoing = []
    for aid, act in actions.items():
        if aid not in agents:
            continue
        a = agents[aid]
        if act.message and cfg.channel != "none":
            # defence in depth: clean() already drops messages on a dead
            # channel, but delivery is gated here too so that no path can leak
            # a message into a no-communication condition
            outgoing.append((aid, a, act.message))
        for d, txt in act.teach.items():
            tgt = router(world, a, d) if router else world.wrap(a.i + DIR_VEC[d][0],
                                                               a.j + DIR_VEC[d][1])
            rid = world.occ[tgt[0], tgt[1]]
            if rid in live and cfg.teaching:
                back = _dir_between(world, (live[rid].i, live[rid].j), (a.i, a.j)) or "?"
                live[rid].teach_in[back] = txt

    if cfg.channel == "shuffled" and outgoing:
        perm = rng.permutation(len(outgoing))
        msgs = [outgoing[k][2] for k in perm]
        outgoing = [(outgoing[k][0], outgoing[k][1], msgs[k])
                    for k in range(len(outgoing))]
    for aid, a, msg in outgoing:
        events["messages"].append((world.t, aid, msg))
        for d, (ti, tj) in (world.neighbours(a.i, a.j) if router is None
                            else [(d, router(world, a, d)) for d, _ in world.dirs]):
            rid = world.occ[ti, tj]
            if rid in live:
                back = _dir_between(world, (live[rid].i, live[rid].j), (a.i, a.j))
                key = back if back else d
                live[rid].inbox[key] = msg

    # ---------- learning: rewrite working memory ----------
    for aid, act in actions.items():
        if aid in live and cfg.learning and act.memory is not None:
            live[aid].W = limit_text(act.memory, cfg.B_W, cfg.tokenizer_model)

    # Birth-collision refunds occur after the original cap. Restore the stated
    # state-space bound before the next observation and account for the sink.
    for a in pop.alive():
        if a.e > cfg.e_max:
            acc.clip += a.e - cfg.e_max
            a.e = cfg.e_max

    # a contribution protects for cfg.shelter_persist subsequent steps
    for a in pop.alive():
        hist = getattr(a, "shelter_hist", [])
        hist.append(getattr(a, "shelter_pending", 0.0))
        a.shelter_hist = hist[-max(1, cfg.shelter_persist):]
        a.shelter_in = float(sum(a.shelter_hist))

    # ---------- Phi_env ----------
    growth = world.regrow(harvest_map, deposit)
    world.advance_hazard()
    for a in pop.alive():
        if a.born_t <= world.t:
            a.age += 1
    world.t += 1
    acc_growth = growth
    return acc, events, acc_growth
