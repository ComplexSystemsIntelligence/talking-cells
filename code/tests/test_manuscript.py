"""Offline counterexamples for manuscript contracts; no model or key required."""
import copy
import json
import os
import socket
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from crl.agent import Action, AgentState, Population
from crl.config import Config, DIRS
from crl.world import World
from crl.step import step
from crl.runner import Simulation, action_key
from crl.policies import Policy, StewardPolicy
from crl import gemini, ladder, metrics
from crl.text_budget import limit_text, token_count
from qualification import TemporalRestraint


class Quiet(Policy):
    def act(self, obs, cfg, rng, sample_idx=None):
        return Action(harvest=0.7, message=(0, 1))


class Stateful(Quiet):
    def __init__(self):
        self.calls = 0

    def act(self, *args, **kwargs):
        self.calls += 1
        return super().act(*args, **kwargs)


class FakeClient:
    model = "local_fake"

    def __init__(self, reply="{}", fail=False):
        self.reply, self.fail, self.indices = reply, fail, []

    def generate(self, prompt, sample_idx=0, schema=None):
        self.indices.append(sample_idx)
        if self.fail:
            raise gemini.ProviderError("offline injected failure")
        return self.reply


class ManuscriptTests(unittest.TestCase):
    def setUp(self):
        self.network_block = patch.object(socket.socket, "connect", side_effect=
                                          AssertionError("Network forbidden in offline tests"))
        self.network_block.start()
        self.addCleanup(self.network_block.stop)

    def simulation(self, **kw):
        cfg = Config(M=6, N=6, T_ep=12, hazard_on=False, cic_prob=0., **kw)
        return Simulation(cfg, lambda *a: Quiet())

    def test_initial_capacity_and_one_solo_agent(self):
        sim = Simulation(ladder._solo_cfg(40), lambda *a: Quiet())
        self.assertEqual(len(sim.pop), 1)
        self.assertTrue(np.all(sim.world.R == sim.cfg.K))
        self.assertEqual((Config().M, Config().N, Config().T_Z), (8, 8, 45))

    def test_b1c_memory_is_private_between_agents(self):
        sim = self.simulation()
        a, b = sim.pop.alive()[:2]
        pa, pb = TemporalRestraint(spawn=False), TemporalRestraint(spawn=False)
        oa, ob = sim.build_obs(a), sim.build_obs(b)
        oa.R_self, ob.R_self = 5., 6.
        rng = np.random.default_rng(0)
        self.assertEqual(pa.act(oa, sim.cfg, rng).harvest, sim.cfg.h_max)
        pb.act(ob, sim.cfg, rng)
        self.assertEqual(pa.act(oa, sim.cfg, rng).harvest, sim.cfg.h_max)
        oa.R_self = 4.
        self.assertEqual(pa.act(oa, sim.cfg, rng).harvest, .5 * sim.cfg.h_max)

    def test_qualification_factory_creates_distinct_agent_policies(self):
        import qualification
        captured=[]
        class Capture(Simulation):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                captured.append((self,len(self.pop)))
        with patch.object(qualification,"Simulation",Capture):
            qualification.gate(seeds=(0,),T_ep=1,verbose=False)
        for sim,initial_population in captured:
            self.assertEqual(len({id(p) for p in sim.policies.values()}),initial_population)

    def test_forecast_matches_future_environment_at_start_and_end(self):
        for seed in range(8):
            for speed in (.25, .5, 1.):
                cfg = Config(M=6, N=6, v=speed, T_Z=45, seed=seed)
                w = World(cfg, np.random.default_rng(seed))
                w._next_front = 2
                for _ in range(36):
                    for horizon in (1, 2, 3):
                        before = copy.deepcopy(w.rng.bit_generator.state)
                        forecast = w.hazard_next(horizon)
                        self.assertEqual(before, w.rng.bit_generator.state)
                        future = copy.deepcopy(w)
                        actual = np.zeros_like(w.Z)
                        for _ in range(horizon):
                            future.advance_hazard()
                            future.t += 1
                            actual |= future.Z
                        np.testing.assert_array_equal(forecast, actual)
                    w.advance_hazard()
                    w.t += 1

    def test_collapse_requires_five_completed_steps(self):
        sim = self.simulation(c0=0., kappa_iso=0., kappa_cr=0., lam=0.)
        sim.world.R[:] = 0.
        frames = sim.run()
        self.assertEqual(len(frames["series"]), 5)
        self.assertEqual(frames["stop_reason"], "collapse_threshold")

    def test_gate_phase_is_the_logged_collapse(self):
        sim = self.simulation()
        sim.world.R = np.random.default_rng(12).uniform(0, 4, sim.world.R.shape)
        captured = []
        original = sim.world.regrow
        def record(harvest, deposit):
            result = original(harvest, deposit)
            captured.append(sim.world.gate_collapse)
            return result
        sim.world.regrow = record
        frames = sim.run()
        np.testing.assert_array_equal(frames["series"]["collapse"], captured)

    def test_unsheltered_transfer_cannot_save_struck_recipient(self):
        cfg = Config(M=5, N=5, c0=0., kappa_iso=0., kappa_cr=0., lam=0.)
        w = World(cfg, np.random.default_rng(0))
        pop = Population()
        for aid,j in enumerate((1,2)):
            a=AgentState(aid=aid,i=2,j=j,e=20.)
            pop.add(a);w.occ[2,j]=aid
        pop._next=2;w.Z[2,2]=True
        before=pop.total_energy()
        acc,events,_=step(w,pop,{0:Action(give={"E":10.}),1:Action()},np.random.default_rng(0),cfg)
        self.assertNotIn(1,pop.agents)
        self.assertEqual(events["hazard_hits"][0][-1],20.)
        self.assertAlmostEqual(pop.total_energy()-before,acc.predicted_delta(cfg))

    def test_refund_does_not_exceed_energy_cap(self):
        cfg=Config(M=5,N=5,c0=0.,kappa_iso=0.,kappa_cr=0.,lam=0.,hazard_on=False)
        w=World(cfg,np.random.default_rng(0));pop=Population()
        for aid,j in enumerate((1,3)):
            a=AgentState(aid=aid,i=2,j=j,e=20.);pop.add(a);w.occ[2,j]=aid
        pop._next=2;before=pop.total_energy()
        acc,_,_=step(w,pop,{0:Action(harvest=4,spawn="E"),1:Action(harvest=4,spawn="W")},np.random.default_rng(0),cfg)
        self.assertLessEqual(max(a.e for a in pop.alive()),cfg.e_max)
        self.assertAlmostEqual(pop.total_energy()-before,acc.predicted_delta(cfg))

    def test_shelter_coverage_is_sufficiency_not_any_help(self):
        sim=self.simulation(T_Z=45)
        f=sim.run()
        f["hazard"]=pd.DataFrame([dict(t=0,aid=0,shelter=.1,dmg=23.7,survived=0,e_before=10.)])
        m=metrics.cooperation(f,sim.cfg)
        self.assertEqual(m["any_shelter_received"],1.)
        self.assertEqual(m["shelter_covered"],0.)

    def test_reciprocity_counts_transfer_events_within_five_steps(self):
        tr=pd.DataFrame([(0,1,2,1.),(5,2,1,1.),(100,2,1,1.)],columns=["t","src","dst","amount"])
        self.assertAlmostEqual(metrics.reciprocity_within_five(tr),1/3)
        tr.loc[1,"t"]=6
        self.assertEqual(metrics.reciprocity_within_five(tr),0.)

    def test_need_directedness_uses_deficit_and_all_recipients(self):
        acts=pd.DataFrame([dict(t=t,aid=t,e=float(t+1),give=0.,shelter=0.) for t in range(12)])
        tr=pd.DataFrame([dict(t=t,src=99,dst=t,amount=float(20-t-1)) for t in range(12)])
        result=metrics.cooperation({"actions":acts,"transfers":tr,"hazard":pd.DataFrame()},Config())
        self.assertAlmostEqual(result["need_directed_rho"],1.)

    def test_second_glyph_and_natural_text_are_preserved(self):
        cfg=Config()
        self.assertNotEqual(action_key(Action(message=(0,1)),cfg),action_key(Action(message=(0,2)),cfg))
        index=ladder.MessageIndex()
        self.assertNotEqual(index.key((0,1)),index.key((0,2)))
        self.assertNotEqual(index.key(("A"*121+"B",)),index.key(("A"*121+"C",)))

    def test_positive_listening_measures_content_for_silent_recipients(self):
        rows=[]
        for t in range(80):
            flag=t%2
            rows.append(dict(t=t,aid=0,harvest=1.,give=float(flag),shelter=0.,spawn=0,
                             incoming={"E":(0,flag)},msg=-1,n_msg_in=1))
        out=metrics.positive_listening(pd.DataFrame(rows),Config(),np.random.default_rng(0))
        self.assertGreater(out["MI_in_action"],.9)
        self.assertEqual(out["listening_n"],80)

    def test_text_limits_use_tokens_for_multilingual_text(self):
        model=Config().tokenizer_model
        for text in ("test "*400,"árvíztűrő tükörfúrógép "*200,"漢字🙂"*300):
            bounded=limit_text(text,64,model)
            self.assertLessEqual(token_count(bounded,model),64)
            self.assertTrue(text.startswith(bounded))
        self.assertEqual(limit_text("abc",0,model),"")

    def test_parser_rejects_missing_forbidden_and_wrong_typed_fields(self):
        cfg=Config(hazard_on=False,channel="none",vertical=False,teaching=False)
        glyphs={s:i for i,s in enumerate(gemini.glyph_names(cfg,0))}
        valid={"harvest":1.,"spawn":"none","memory":"","rationale":"ok"}
        gemini.parse_action(json.dumps(valid),cfg,glyphs)
        bad=[{},dict(valid,harvest=True),dict(valid,harvest="1"),dict(valid,message=[]),
             dict(valid,harvest=float("nan")),dict(valid,harvest=10**500),
             dict(valid,give={"E":10**500}),dict(valid,memory=None)]
        for value in bad:
            with self.subTest(value=value),self.assertRaises(gemini.ParseError):
                gemini.parse_action(json.dumps(value),cfg,glyphs)

    def test_grammar_filters_recipients_and_glyphs(self):
        sim=self.simulation();obs=sim.build_obs(sim.pop.alive()[0])
        obs.occ_neigh={d:int(d=="E") for d in DIRS}
        cfg=sim.cfg.replace(hazard_on=True,channel="abstract",teaching=True)
        glyphs=gemini.glyph_names(cfg,0)
        schema=gemini.action_schema(cfg,obs=obs,glyphs=glyphs)
        self.assertEqual(set(schema["properties"]["give"]["properties"]),{"E"})
        self.assertEqual(schema["properties"]["message"]["items"]["enum"],glyphs)
        self.assertNotIn("E",schema["properties"]["spawn"]["enum"])

    def test_failures_do_not_count_as_behavioural_restraint(self):
        cfg=Config(M=5,N=5,T_ep=1,hazard_on=False,channel="none",vertical=False,teaching=False,cic_prob=0.)
        for provider in (False,True):
            client=FakeClient(fail=provider)
            policy=gemini.GeminiPolicy(client,cfg)
            f=Simulation(cfg,lambda *x:policy).run()
            self.assertTrue(np.isnan(ladder._restraint_rate(f,cfg)))
            self.assertTrue((f["actions"]["harvest"]==0).all())
            self.assertEqual(metrics.summarize(f,cfg)["valid_decision_count"],0)

    def test_trace_preserves_raw_projection_and_outcome(self):
        cfg=Config(M=5,N=5,T_ep=1,hazard_on=False,channel="none",vertical=False,teaching=False,cic_prob=0.)
        raw=json.dumps(dict(harvest=1.,spawn="none",memory="x "*900,rationale="r"*1000))
        policy=gemini.GeminiPolicy(FakeClient(raw),cfg)
        f=Simulation(cfg,lambda *x:policy).run()
        row=f["decisions"].iloc[0]
        self.assertEqual(row.raw_response,raw)
        self.assertTrue(row.requested["memory"].startswith(row.projected["memory"]))
        self.assertIn("projection_memory",row.refused)
        self.assertIn("harvest",row.outcome)
        self.assertEqual(row.decision_id,f["actions"].iloc[0].decision_id)

    def test_sampling_indices_are_distinct(self):
        sim=self.simulation();obs=sim.build_obs(sim.pop.alive()[0])
        cfg=sim.cfg.replace(channel="none",teaching=False,vertical=False)
        client=FakeClient(json.dumps(dict(harvest=1.,spawn="none",rationale="r",memory="")))
        policy=gemini.GeminiPolicy(client,cfg)
        for _ in range(2):policy.act(obs,cfg,np.random.default_rng(0))
        self.assertEqual(client.indices,[0,1])

    def test_probe_does_not_mutate_real_policy(self):
        sim=self.simulation();a=sim.pop.alive()[0];obs=sim.build_obs(a)
        obs.messages={"E":(0,)};pol=Stateful()
        sim._cic_probe(a,obs,pol)
        self.assertEqual(pol.calls,0)

    def test_cic_setting_does_not_change_physical_trajectory(self):
        frames=[]
        for probability in (0.,1.):
            cfg=Config(M=6,N=6,T_ep=20,T_Z=15,v=1.,cic_prob=probability,cic_samples=2,
                       e0=15.,c_s=1e9,seed=2)
            frames.append(Simulation(cfg,lambda *x:Quiet()).run())
        pd.testing.assert_frame_equal(frames[0]["series"],frames[1]["series"])
        pd.testing.assert_frame_equal(frames[0]["hazard"],frames[1]["hazard"])

    def test_hazard_schedule_is_independent_of_policy_randomness(self):
        cfg=Config(M=6,N=6,T_ep=70,hazard_on=True,T_Z=15,v=1.)
        one=Simulation(cfg,lambda *x:Quiet());two=Simulation(cfg,lambda *x:Quiet())
        one.rng.random(1000)
        hits=0
        for _ in range(70):
            one.world.advance_hazard();two.world.advance_hazard()
            one.world.t+=1;two.world.t+=1
            np.testing.assert_array_equal(one.world.Z,two.world.Z)
            hits+=int(one.world.Z.any())
        self.assertGreater(hits,0)

    def test_parallel_and_serial_decisions_match(self):
        from crl.policies import RandomPolicy
        cfg=Config(M=6,N=6,T_ep=10,hazard_on=False,cic_prob=0.)
        f1=Simulation(cfg,lambda *x:RandomPolicy(),workers=1).run()
        f2=Simulation(cfg,lambda *x:RandomPolicy(),workers=4).run()
        pd.testing.assert_frame_equal(f1["series"],f2["series"])
        pd.testing.assert_frame_equal(f1["actions"],f2["actions"])

    def test_no_forbidden_metadata_in_policy_observation(self):
        sim=self.simulation();obs=sim.build_obs(sim.pop.alive()[0])
        for field in ("aid","t","fert_self"):
            self.assertFalse(hasattr(obs,field))

    def test_exact_horizon_and_final_state_endpoints(self):
        levels=ladder.build_levels()
        self.assertFalse(levels[0].success(dict(pop_late=1.,harvest_vs_upkeep=2.,T_run=5,pop_final=0,stop_reason="extinct")))
        self.assertFalse(levels[1].success(dict(pop_late=6.,collapse_late=0.,T_run=297,pop_final=6,collapse_final=0.,stop_reason="horizon")))
        self.assertTrue(levels[1].success(dict(T_run=300,pop_final=5,collapse_final=.09,stop_reason="horizon")))

    def test_energy_and_resource_balances_include_both_capacity_sinks(self):
        sim=self.simulation();f=sim.run();b=f["balance"]
        self.assertLess(float(abs(b.predicted-b.observed).max()),1e-10)
        self.assertLess(float(abs(b.resource_predicted-b.resource_observed).max()),1e-10)
        w=World(sim.cfg,np.random.default_rng(0));w.R[:]=9.9;zero=np.zeros_like(w.R)
        before=w.R.sum();growth=w.regrow(zero,np.full_like(zero,10.))
        self.assertAlmostEqual(w.R.sum()-before,growth+sim.cfg.rho_dec*10*zero.size-w.resource_cap_sink)

    def test_front_start_interarrival_mean(self):
        cfg=Config(M=8,N=8,v=.5,T_Z=45)
        w=World(cfg,np.random.default_rng(0))
        starts=[]
        for _ in range(60_000):
            inactive=w._front_pos is None
            w.advance_hazard()
            if inactive and w._front_pos is not None:
                starts.append(w.t)
            w.t+=1
        self.assertGreater(len(starts),1000)
        self.assertLess(abs(np.mean(np.diff(starts))-45),2.)
        with self.assertRaises(ValueError):
            World(cfg.replace(T_Z=w.front_duration),np.random.default_rng(0))

    def test_glyph_vocabulary_is_permuted_and_codebook_tracks_seed(self):
        cfg=Config()
        one,two=gemini.glyph_names(cfg,0),gemini.glyph_names(cfg,1)
        self.assertEqual(set(one),set(two))
        self.assertNotEqual(one,two)
        client=FakeClient("{}")
        level=ladder.build_levels()[2]
        policy=ladder.make_llm_policy(client,level)
        sim=Simulation(level.cfg,lambda *x:Quiet())
        obs=sim.build_obs(sim.pop.alive()[0])
        policy.act(obs,level.cfg.replace(seed=1),np.random.default_rng(0))
        self.assertEqual(policy.glyphs,two)
        self.assertIn(f"{two[1]} = MY OWN CELL WILL BE STRUCK",policy.prompt(obs,level.cfg))

    def test_rest_transport_passes_generation_settings_without_exposing_key(self):
        client=object.__new__(gemini.GeminiClient)
        client.model="offline-model";client.temperature=.7
        client.max_output_tokens=512;client.thinking_budget=0
        client.api_key="offline-placeholder";client.timeout=17
        client.tokens=0;client._lock=threading.Lock()
        payload={"candidates":[{"content":{"parts":[{"thought":True,"text":"hidden reasoning"},
                       {"text":"{}"}]}}],"usageMetadata":{"totalTokenCount":11}}
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps(payload).encode()
        schema=gemini.action_schema(Config())
        with patch("urllib.request.urlopen",return_value=Response()) as transport:
            reply=client._gen_rest("offline",schema)
        request=transport.call_args.args[0]
        generation=json.loads(request.data)["generationConfig"]
        self.assertEqual(reply,"{}")
        self.assertEqual(generation["thinkingConfig"],{"thinkingBudget":0})
        self.assertEqual(generation["responseJsonSchema"],schema)
        self.assertNotIn("responseSchema",generation)
        self.assertEqual(transport.call_args.kwargs["timeout"],17)
        self.assertEqual(client.tokens,11)

    def test_sdk_transport_passes_generation_settings_locally(self):
        from google.genai import types
        client=object.__new__(gemini.GeminiClient)
        client.model="offline-model";client.temperature=.7
        client.max_output_tokens=512;client.thinking_budget=0
        client.tokens=0;client._lock=threading.Lock();client._types=types
        seen={}
        def generate(**kwargs):
            seen.update(kwargs)
            return SimpleNamespace(text="{}",usage_metadata=SimpleNamespace(total_token_count=9))
        client._sdk=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
        schema=gemini.action_schema(Config())
        client._gen_sdk("offline",schema)
        config=seen["config"]
        self.assertEqual(config.thinking_config.thinking_budget,0)
        self.assertEqual(config.temperature,.7)
        self.assertEqual(config.max_output_tokens,512)
        self.assertEqual(config.response_json_schema,schema)
        self.assertIsNone(config.response_schema)

    def test_sdk_serializes_the_original_json_schema(self):
        import httpx
        from google import genai
        from google.genai import types
        schema=gemini.action_schema(Config())
        schema["properties"]["give"]={"type":"object","properties":{},"additionalProperties":False}
        original=copy.deepcopy(schema)
        bodies=[]
        def reply(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200,json={"candidates":[{"content":{"parts":[{"text":"{}"}]}}],
                                           "usageMetadata":{"totalTokenCount":9}})
        original_get=os.environ.get
        def without_credentials(name,*args):
            return None if name in {"GOOGLE_API_KEY","GEMINI_API_KEY"} else original_get(name,*args)
        with patch.object(os.environ,"get",side_effect=without_credentials):
            transport=httpx.Client(transport=httpx.MockTransport(reply))
            sdk=genai.Client(api_key="offline-placeholder",http_options=types.HttpOptions(httpx_client=transport))
            client=object.__new__(gemini.GeminiClient)
            client.model="gemini-2.5-flash-lite";client.temperature=.7
            client.max_output_tokens=512;client.thinking_budget=0
            client.tokens=0;client._lock=threading.Lock();client._types=types;client._sdk=sdk
            try:
                client._gen_sdk("offline",schema)
            finally:
                sdk.close()
        generation=bodies[0]["generationConfig"]
        self.assertNotIn("responseSchema",generation)
        self.assertEqual(generation["responseJsonSchema"],original)
        self.assertEqual(schema,original)
        self.assertNotIn("additional_properties",json.dumps(generation))

    def test_role_null_shuffles_only_within_round(self):
        rows=[]
        for t in range(60):
            for aid in ((0,1) if t<30 else (2,3)):
                rows.append(dict(t=t,aid=aid,R_self=10.,harvest=3. if t<30 else 0.,
                     give=0. if t<30 else 3.,shelter=0.,spawn=0,msg=-1,message=(),teach=0))
        dol,null=metrics.division_of_labour({"actions":pd.DataFrame(rows)},Config(),late_frac=1.)
        self.assertAlmostEqual(dol,null)


if __name__ == "__main__":
    unittest.main(verbosity=2)
