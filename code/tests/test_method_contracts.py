"""Offline checks of bounded information, measurement and transition timing."""
import copy
import json
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from crl import gemini, ladder, metrics
from crl.agent import Action, AgentState, Population
from crl.config import Config, DIRS
from crl.policies import Policy
from crl.runner import Simulation
from crl.step import step
from crl.text_budget import token_count
from crl.world import World


class ConstantPolicy(Policy):
    def act(self, obs, cfg, rng, sample_idx=None):
        return Action(harvest=1)


class MethodContracts(unittest.TestCase):
    def setUp(self):
        blocker = patch.object(socket.socket, "connect", side_effect=AssertionError("Offline tests"))
        blocker.start()
        self.addCleanup(blocker.stop)

    def test_discarded_memory_is_not_returned_in_next_prompt(self):
        cfg = Config(M=5,N=5,initial_agents=1,T_ep=2,hazard_on=False,channel="none",
                     vertical=False,teaching=False,cic_prob=0,c_s=1e9,kappa_iso=0)
        marker = "DISCARDED_TAIL_314159"
        memory = "remember " * 300 + marker
        reply = json.dumps(dict(harvest=1,spawn="none",memory=memory,rationale="test"))
        class LocalClient:
            def __init__(self): self.prompts=[]
            def generate(self, prompt, sample_idx=0, schema=None):
                self.prompts.append(prompt)
                return reply
        client=LocalClient(); policy=gemini.GeminiPolicy(client,cfg)
        frames=Simulation(cfg,lambda *args:policy).run()
        second=frames["decisions"].iloc[1]
        self.assertLessEqual(token_count(second.observation["W"],cfg.tokenizer_model),cfg.B_W)
        self.assertNotIn(marker,client.prompts[1])
        self.assertNotIn(marker,str(second.observation))
        self.assertIn(marker,frames["decisions"].iloc[0].requested["memory"])
        self.assertIn(marker,frames["decisions"].iloc[0].raw_response)

    def test_other_discarded_text_is_absent_from_deletion_feedback(self):
        cfg=Config(B_W=8,B_G=8,B_T=8)
        sim=Simulation(cfg,lambda *args:ConstantPolicy());obs=sim.build_obs(sim.pop.alive()[0])
        obs.occ_neigh={d:int(d=="E") for d in DIRS}
        marker="DISCARDED_TEXT_END"
        text="content "*80+marker
        act,_=Action(memory=text,child_note=text,teach={"E":text}).clean(cfg,20,obs)
        self.assertNotIn(marker,str(act.refused))
        self.assertNotIn(marker,act.memory+act.child_note+act.teach["E"])
        self.assertTrue({"projection_memory","projection_child_note","projection_teach"}.issubset(act.refused))

    def test_cic_clips_after_window_averaging(self):
        cic=pd.DataFrame(dict(t=[0,1],js_silent_raw=[.1,.9],js_shuffled_raw=[.2,.8],js_floor=[.4,.4]))
        result=metrics.cic_summary(cic)
        self.assertAlmostEqual(result["CIC_silent"],.1)
        self.assertAlmostEqual(result["CIC_shuffled"],.1)
        self.assertEqual(result["CIC_n"],2)
        self.assertEqual(metrics.cic_summary(cic.iloc[:1])["CIC_silent"],0)

    def test_cic_requires_raw_not_legacy_clipped_distances(self):
        with self.assertRaisesRegex(ValueError,"raw probe distances"):
            metrics.cic_summary(pd.DataFrame(dict(js_silent=[0,.5],js_shuffled=[0,.5],js_floor=[.4,.4])))

    def test_raw_cic_and_counterfactual_inputs_are_recorded(self):
        cfg=Config(M=5,N=5,hazard_on=False,cic_samples=1,cic_prob=0)
        sim=Simulation(cfg,lambda *args:ConstantPolicy());agent=sim.pop.alive()[0]
        obs=sim.build_obs(agent);obs.messages={"E":(1,)}
        with patch("crl.runner._js_divergence",side_effect=[.4,.1,.2]):
            values=sim._cic_probe(agent,obs,ConstantPolicy())
        self.assertEqual(values,(.1,.2,.4))
        records=sim.logs["probe_decisions"]
        silent=[r for r in records if r["sample_idx"][-2]=="silent"]
        self.assertEqual(silent[0]["observation"]["messages"],{})
        self.assertTrue(all("requested" in r and "projected" in r for r in records))

    def test_cic_is_not_gated_on_thirty_nonempty_emissions(self):
        cfg=Config(channel="abstract")
        acts=pd.DataFrame([dict(t=0,aid=0,e=10,R_self=5,harvest=1,give=0,shelter=0,
            spawn=0,incoming={},msg=-1,hz_next=0,status="ok")])
        cic=pd.DataFrame(dict(t=[0,0],js_silent_raw=[.1,.9],js_shuffled_raw=[.2,.8],js_floor=[.4,.4]))
        frames=dict(actions=acts,cic=cic)
        self.assertAlmostEqual(metrics.communication(frames,cfg)["CIC_silent_full"],.1)
        self.assertAlmostEqual(ladder.whole_run_comm(frames,np.random.default_rng(0))["CIC_silent_full"],.1)

    def test_transfer_feedback_accounts_for_efficiency_loss(self):
        cfg=Config(M=5,N=5,hazard_on=False,c0=0,kappa_iso=0,kappa_cr=0,lam=0)
        world=World(cfg,np.random.default_rng(0));pop=Population()
        for aid,j in ((0,1),(1,2)):
            a=AgentState(aid=aid,i=2,j=j,e=10);pop.add(a);world.occ[2,j]=aid
        pop._next=2;before=pop.total_energy()
        accounting,_,_=step(world,pop,{0:Action(give={"E":2}),1:Action()},np.random.default_rng(0),cfg)
        outcome=pop.agents[0].last_outcome
        self.assertEqual(outcome["give_sent"],2)
        self.assertAlmostEqual(outcome["give_delivered"],1.8)
        self.assertAlmostEqual(outcome["give_lost"],.2)
        self.assertAlmostEqual(outcome["give_sent"],outcome["give_delivered"]+outcome["give_lost"])
        self.assertAlmostEqual(pop.total_energy()-before,accounting.predicted_delta(cfg))

    def test_prompt_preserves_numeric_observation_resolution(self):
        cfg=Config(hazard_on=False,channel="none",vertical=False,teaching=False)
        sim=Simulation(cfg,lambda *args:ConstantPolicy());obs=sim.build_obs(sim.pop.alive()[0])
        other=copy.deepcopy(obs);obs.R_self=5.01;other.R_self=5.04
        policy=gemini.GeminiPolicy(object(),cfg)
        self.assertNotEqual(policy.prompt(obs,cfg),policy.prompt(other,cfg))
        self.assertIn("Your cell stock 5.01",policy.prompt(obs,cfg))
        obs.e=float(np.nextafter(10.,11.))
        self.assertIn(repr(obs.e),policy.prompt(obs,cfg))

    def test_natural_channel_limit_and_flat_price_are_explicit(self):
        cfg=Config(channel="natural",natural_message_chars=5,vertical=False,teaching=False,learning=False)
        schema=gemini.action_schema(cfg)
        self.assertEqual(schema["properties"]["message"]["maxLength"],5)
        valid=dict(harvest=1,spawn="none",rationale="test",message="á🙂abc")
        gemini.parse_action(json.dumps(valid),cfg,{})
        with self.assertRaises(gemini.ParseError):
            gemini.parse_action(json.dumps(dict(valid,message="á🙂abcd")),cfg,{})
        act,_=Action(message=("á🙂abcd",)).clean(cfg,20)
        self.assertEqual(act.message,("á🙂abc",))
        self.assertEqual(cfg.c_m*len(act.message),cfg.c_m)
        self.assertIn("5 Unicode characters",gemini.render_rules(cfg,[]))

    def test_geometric_wait_one_first_activates_Z_one(self):
        base=np.random.default_rng(0)
        rng=SimpleNamespace(random=base.random,integers=base.integers,
                            choice=base.choice,geometric=lambda *args:1)
        world=World(Config(),rng)
        self.assertFalse(world.Z.any())
        self.assertTrue(world.hazard_next(1).any())
        world.advance_hazard();world.t+=1
        self.assertEqual(world.t,1)
        self.assertTrue(world.Z.any())

    def test_dead_sender_remains_in_emission_measures(self):
        for channel in ("abstract", "natural"):
            with self.subTest(channel=channel):
                cfg=Config(M=5,N=5,initial_agents=2,T_ep=1,hazard_on=False,
                    channel=channel,c0=11,kappa_iso=0,kappa_cr=0,lam=0,
                    learning=False,vertical=False,teaching=False,cic_prob=0)
                class Speaker(Policy):
                    def __init__(self, aid): self.aid=aid
                    def act(self, obs, cfg, rng):
                        message=(("dying" if self.aid==0 else "living"),) if channel=="natural" else (self.aid+1,)*2
                        return Action(harvest=0 if self.aid==0 else 4,message=message)
                level=ladder.build_levels()[2]
                level.cfg=cfg
                result,frames,index=ladder.run_level(level,lambda aid,*args:Speaker(aid))
                self.assertEqual(len(frames["messages"]),1)
                self.assertEqual(len(frames["deaths"]),1)
                self.assertTrue((frames["actions"].msg>=0).all())
                self.assertEqual(result["msg_rate"],1)
                self.assertEqual(len(index.lexicon()),2)
                self.assertGreater(frames["balance"].C_msg.sum(),0)

    def test_budget_dropped_message_is_not_an_emission(self):
        cfg=Config(M=5,N=5,initial_agents=1,T_ep=1,hazard_on=False,
            c_m=20,learning=False,vertical=False,teaching=False,cic_prob=0)
        class UnaffordableSpeaker(Policy):
            def act(self,obs,cfg,rng):return Action(harvest=1,message=(1,1))
        level=ladder.build_levels()[2]
        level.cfg=cfg
        result,frames,index=ladder.run_level(level,lambda *args:UnaffordableSpeaker())
        self.assertEqual(result["msg_rate"],0)
        self.assertTrue((frames["actions"].msg==-1).all())
        self.assertEqual(len(index.lexicon()),0)
        self.assertEqual(frames["balance"].C_msg.sum(),0)


if __name__=="__main__":
    unittest.main(verbosity=2)
