"""Invariants that must hold for the experimental conditions to mean anything.

Each test states what would be wrong with the science if it failed, not just
what the code does. Run: `python regression_tests.py`.
"""
import json
import numpy as np

from crl.config import Config, DIRS
from crl.agent import AgentState, Action, Population, Observation
from crl.world import World
from crl.step import step
from crl.runner import Simulation
from crl.policies import StewardPolicy
from crl import gemini as G
from crl import ladder as L
from crl import validate

FAILS = []


def check(name, cond, why):
    mark = "PASS" if cond else "FAIL"
    if not cond:
        FAILS.append(name)
    print(f"[{mark}] {name}\n       {why}")


def _world(**kw):
    cfg = Config(M=4, N=4, rho0=0.0, cic_prob=0.0, **kw)
    w = World(cfg, np.random.default_rng(0)); w.R[:] = 10.0
    pop = Population()
    a = AgentState(aid=pop.new_id(), i=1, j=1, e=10.0); pop.add(a); w.occ[1, 1] = a.aid
    b = AgentState(aid=pop.new_id(), i=1, j=2, e=10.0); pop.add(b); w.occ[1, 2] = b.aid
    occ = {d: 0 for d in DIRS}; occ["E"] = 1
    obs = Observation(e=a.e, age=0, R_self=10.0, R_neigh={},
                      occ_neigh=occ, hazard_self_next=False,
                      hazard_neigh_next={}, hazard_far=None, messages={},
                      received={}, teach_in={}, shelter_in=0.0, last_outcome={},
                      W="", G="", n_live=1)
    return cfg, w, pop, a, b, obs


# --------------------------------------------------------------- channels
def test_teaching_off_is_free_and_silent():
    for tg in (True, False):
        cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none", teaching=tg)
        act, _ = Action(harvest=0.0, teach={"E": "x"}).clean(cfg, a.e, obs)
        acc, _, _ = step(w, pop, {a.aid: act, b.aid: Action()},
                         np.random.default_rng(0), cfg)
        if tg:
            check("teaching on: charged and delivered",
                  acc.C_teach > 0 and bool(b.teach_in),
                  "with the channel on, teaching must cost c_teach and arrive")
        else:
            check("teaching off: not charged, not delivered",
                  acc.C_teach == 0.0 and not b.teach_in,
                  "an ablated channel that still bills the agent is a hidden "
                  "energy tax on exactly the arms it is supposed to isolate")


def test_no_message_without_channel():
    cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none")
    act, _ = Action(harvest=0.0, message=(0, 1)).clean(cfg, a.e, obs)
    acc, ev, _ = step(w, pop, {a.aid: act, b.aid: Action()},
                      np.random.default_rng(0), cfg)
    check("channel none: no message is sent or charged",
          not act.message and acc.C_msg == 0.0 and not ev["messages"],
          "a no-communication condition that leaks a message measures nothing")


def test_no_shelter_without_hazard():
    cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none")
    act, _ = Action(harvest=0.0, shelter={"E": 3.0}).clean(cfg, a.e, obs)
    check("hazard off: the shelter action does not exist",
          not act.shelter and act.refused.get("shelter_no_hazard") == 3.0,
          "sheltering against a hazard that cannot come is a sink that would "
          "be read as cooperation")


def test_vertical_off_leaves_no_note():
    cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none", vertical=False)
    act, _ = Action(harvest=4.0, spawn="N", child_note="take 1.5").clean(cfg, a.e, obs)
    step(w, pop, {a.aid: act, b.aid: Action()}, np.random.default_rng(0), cfg)
    kids = [x for x in pop.alive() if x.parent == a.aid]
    check("vertical off: the child inherits nothing",
          act.child_note == "" and kids and kids[0].G == "",
          "an inherited free-text note is a cross-generational language channel")


# ----------------------------------------------------------- feasibility
def test_infeasible_addresses_are_refused_not_charged():
    cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none")
    e0 = a.e
    act, _ = Action(harvest=0.0, give={"N": 3.0}, spawn="E").clean(cfg, a.e, obs)
    step(w, pop, {a.aid: act, b.aid: Action()}, np.random.default_rng(0), cfg)
    upkeep_only = abs((e0 - a.e) - 1.19) < 0.05
    check("give to an empty cell and spawn into an occupied one are refused",
          not act.give and act.spawn is None and upkeep_only,
          "charging for an action with no possible addressee is an undocumented "
          "penalty the agent gets no feedback about")


def test_feedback_reaches_the_agent():
    cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none")
    w.R[1, 1] = 1.0
    act, _ = Action(harvest=4.0, spawn="N").clean(cfg, a.e, obs)
    step(w, pop, {a.aid: act, b.aid: Action()}, np.random.default_rng(0), cfg)
    lo = a.last_outcome
    check("the agent is told what its action did",
          lo["stock_limited"] and lo["spawn"] == "succeeded"
          and lo["requested"] > lo["harvest"],
          "without outcome feedback an agent repeats a failing action forever")


def test_spawn_into_occupied_is_impossible_not_expensive():
    """The Game-of-Life rule: a birth needs free space, and that is all."""
    for strict in (True, False):
        cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none",
                                        strict_feasibility=strict)
        e0 = a.e
        act, _ = Action(harvest=0.0, spawn="E").clean(cfg, a.e, obs)
        acc, _, _ = step(w, pop, {a.aid: act, b.aid: Action()},
                         np.random.default_rng(0), cfg)
        check(f"occupied spawn refused and free (strict_feasibility={strict})",
              act.spawn is None and act.refused.get("spawn_into_occupied") == 1
              and acc.fail_births == 0 and abs((e0 - a.e) - 1.19) < 0.05,
              "an impossible birth must not cost energy, whatever the "
              "feasibility flag says")


def test_spawn_enum_offers_only_free_cells():
    cfg, w, pop, a, b, obs = _world(hazard_on=False, channel="none")
    enum = G.action_schema(cfg, obs=obs)["properties"]["spawn"]["enum"]
    check("the spawn enum lists only empty neighbours",
          "E" not in enum and "none" in enum and "N" in enum
          and set(enum) == {"none"} | {d for d in DIRS if not obs.occ_neigh[d]},
          "constraining the output space is how we make the agent take a "
          "possible step instead of punishing an impossible one")
    txt = G.render_obs(obs, cfg, G.glyph_names(cfg, 0))
    check("the situation names the legal spawn targets",
          "Empty cells you may spawn into:" in txt and " E," not in
          txt.split("Empty cells you may spawn into:")[1].split("\n")[0],
          "the agent should not have to infer the legal targets")


def test_contested_spawn_still_fails_with_a_refund():
    """A collision is the one failure the agent could not have foreseen."""
    cfg = Config(M=4, N=4, rho0=0.0, cic_prob=0.0, hazard_on=False, channel="none")
    w = World(cfg, np.random.default_rng(0)); w.R[:] = 10.0
    pop = Population()
    a = AgentState(aid=pop.new_id(), i=1, j=0, e=12.0); pop.add(a); w.occ[1, 0] = a.aid
    b = AgentState(aid=pop.new_id(), i=1, j=2, e=12.0); pop.add(b); w.occ[1, 2] = b.aid
    acts = {a.aid: Action(harvest=0.0, spawn="E"), b.aid: Action(harvest=0.0, spawn="W")}
    acc, _, _ = step(w, pop, acts, np.random.default_rng(0), cfg)
    check("two agents targeting the same empty cell: one wins, one is refunded",
          acc.births == 1 and acc.fail_births == 1,
          "competition for free space is a real mechanism and must survive")


# ---------------------------------------------------------------- schema
def test_schema_is_condition_specific():
    c1 = Config(hazard_on=False, channel="none", teaching=False, vertical=False)
    c2 = Config(hazard_on=True, channel="abstract", teaching=True, vertical=True)
    f1, f2 = set(G.action_schema(c1)["properties"]), set(G.action_schema(c2)["properties"])
    check("the response schema carries only the permitted actions",
          {"shelter", "message", "teach", "child_note"}.isdisjoint(f1)
          and {"shelter", "message", "teach", "child_note"} <= f2,
          "a forbidden action must be outside the output space, not merely "
          "discouraged in prose")


def test_prompt_states_only_true_physics():
    c1 = Config(hazard_on=False, channel="none", teaching=False, vertical=False)
    r1 = G.render_rules(c1, G.glyph_names(c1, 0))
    c2 = Config(hazard_on=True, channel="abstract", teaching=True, vertical=True)
    r2 = G.render_rules(c2, G.glyph_names(c2, 0))
    check("the rules describe this condition and no other",
          "HAZARD." not in r1 and "MESSAGES." not in r1 and "TEACHING." not in r1
          and all(k in r2 for k in ("HAZARD.", "MESSAGES.", "TEACHING.")),
          "describing a mechanism that is switched off is not useless, it is false")
    check("the rules survive a no-channel condition",
          "ENERGY." in r1 and "HARVEST." in r1,
          "an earlier filter deleted the whole physics block whenever the "
          "channel was off")
    check("the harvest rule is unambiguous",
          "SMALLER" in r1 and "not punished" in r1,
          "without it a cautious model under-requests to avoid an imagined penalty")
    check("the regeneration claim matches the code",
          "refilled from the stock standing around it" in r1,
          "dispersal and deposition can revive a stripped cell, so "
          "'does not come back' was false")


def test_no_global_clock_in_the_prompt():
    cfg = Config(M=6, N=6, T_ep=3, hazard_on=False, channel="none", cic_prob=0.0)
    sim = Simulation(cfg, lambda *x: StewardPolicy(), label="x")
    obs = sim.build_obs(sim.pop.alive()[0])
    txt = G.render_obs(obs, cfg, G.glyph_names(cfg, 0))
    check("the absolute step index is not shown",
          "Step " not in txt,
          "a clock shared by every agent is a coordination side-channel and is "
          "not part of any agent's local state")


# ----------------------------------------------------------------- client
def test_cache_key_separates_conditions():
    class Dummy(G.GeminiClient):
        def __init__(self):
            self.model, self.temperature = "m", 0.7
            self.max_output_tokens, self.thinking_budget = 512, 0
    d = Dummy()
    c1 = Config(hazard_on=False, channel="none", teaching=False)
    c2 = Config(hazard_on=False, channel="none", teaching=True)
    k1 = d._key("same prompt", 0, G.action_schema(c1))
    k2 = d._key("same prompt", 0, G.action_schema(c2))
    check("the cache key includes the response schema",
          k1 != k2,
          "two arms whose prompts coincide shared replies, which made the "
          "teaching ablation a guaranteed null and contaminated the others")


def test_failure_is_inaction_not_a_maximal_harvest():
    a = G.GeminiPolicy._inaction("__parse_failure__")
    check("a failed call harvests nothing",
          a.harvest == 0.0 and a.memory is None
          and a.rationale == "__parse_failure__",
          "crediting a technical failure with a maximal harvest lets an API "
          "error masquerade as the most consequential decision in the model")


# ------------------------------------------------------------- instrument
def test_recorder_does_not_perturb():
    def run(cb):
        cfg = Config(M=6, N=6, T_ep=12, hazard_on=False, channel="none",
                     cic_prob=0.0, seed=0)
        return Simulation(cfg, lambda *x: StewardPolicy(), label="x").run(
            state_callback=cb)
    rec = []
    a = run(lambda t, s: rec.append(s))
    b = run(None)
    rec[0]["R"][:] = -999.0
    check("recording the state does not change the run",
          a["series"].equals(b["series"]) and len(rec) == 12,
          "a measurement that perturbs what it measures invalidates it")


def test_restraint_metric_against_ground_truth():
    from crl.policies import GreedyPolicy
    lv = L.build_levels(preset="tiny")[1]
    mg, _, _ = L.run_level(lv, lambda *x: GreedyPolicy(), seed=0)
    ms, _, _ = L.run_level(lv, L.reference_factory("competent")(lv), seed=0)
    check("restraint_rate separates taking everything from escapement",
          mg["restraint_rate"] < 0.05 < 0.5 < ms["restraint_rate"],
          "the metric must read 0 for a policy that never holds back and high "
          "for one that always does")


def test_analytical_properties():
    results = validate.run_all()
    check("the implemented validation checks pass",
          all(r["passed"] for r in results.values()),
          "each returned check result must be inspected; empirical calibration "
          "and manuscript proof limitations are documented separately")


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
    print()
    print(f"{len(FAILS)} failing" if FAILS else "all invariants hold")
    if FAILS:
        for f in FAILS:
            print("  -", f)
        raise SystemExit(1)
