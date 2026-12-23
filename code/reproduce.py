"""Reproduce the manuscript's rule-based experiments; never calls an LLM.

Usage: python reproduce.py --suite all --output results/run_01
The destination must be new, so a completed or failed run is never overwritten.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np

from crl import ladder
from crl.runner import Simulation
from crl import metrics
from qualification import gate, l1_config
import sweeps


def code_identity():
    """SHA-256 of all released Python sources, relative to this directory."""
    root=Path(__file__).resolve().parent
    return {str(p.relative_to(root)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts}


def save_frames(frames, destination):
    """Persist each event table losslessly as compressed JSON lines."""
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    for name,table in frames.items():
        if hasattr(table,"to_json"):
            table.to_json(destination/f"{name}.jsonl.gz",orient="records",lines=True,
                          compression="gzip",double_precision=15,force_ascii=False)
    (destination/"stop_reason.txt").write_text(frames["stop_reason"],encoding="utf-8")


def reproduce(suite, output, seeds=(0,1,2), keep_frames=True):
    """Run a fixed suite and save configuration, source identity and outcomes."""
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest={"started_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
              "suite":suite,"seeds":list(seeds),"python":platform.python_version(),
              "packages":{name:metadata.version(name) for name in
                          ("numpy","pandas","scipy","matplotlib","google-genai","sentencepiece","protobuf")},
              "source_sha256":code_identity(),"llm_calls":0,"runs":[]}
    def checkpoint():
        (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    checkpoint()
    counter=0
    def record(cfg,name,seed,frames):
        nonlocal counter
        counter+=1
        run_id=f"run_{counter:04d}"
        result=metrics.ecology(frames,cfg)
        result.update(balance_err=metrics.energy_balance_error(frames))
        b=frames["balance"]
        result["resource_balance_err"]=float(abs(b.resource_predicted-b.resource_observed).max()) if len(b) else 0.
        result.update(harvest_vs_upkeep=ladder._harvest_ratio(frames,cfg),
                      restraint_rate=ladder._restraint_rate(frames,cfg))
        manifest["runs"].append(dict(run_id=run_id,name=name,seed=seed,
                                     config=asdict(cfg),summary=result))
        if keep_frames:save_frames(frames,output/"frames"/run_id)
        checkpoint()
        print(f"{run_id}: {name}, seed={seed}, steps={len(frames['series'])}, {frames['stop_reason']}",flush=True)
    try:
        if suite in ("qualification","all"):
            for ceiling in (2.,4.):
                gate(h_max=ceiling,seeds=seeds,verbose=False,on_run=record).to_csv(
                    output/f"qualification_h{ceiling}.csv",index=False)
            bands=[]
            from crl.policies import GreedyPolicy,StewardPolicy
            for name,policy in (("maximising",GreedyPolicy),("escapement",StewardPolicy)):
                for seed in seeds:
                    cfg=l1_config(seed=seed)
                    f=Simulation(cfg,lambda *args:policy(),label=name).run()
                    record(cfg,name,seed,f)
                    bands.append(dict(policy=name,seed=seed,
                                      restraint_rate=ladder._restraint_rate(f,cfg),
                                      harvest_vs_upkeep=ladder._harvest_ratio(f,cfg)))
            import pandas as pd
            pd.DataFrame(bands).to_csv(output/"restraint_bands.csv",index=False)
        if suite in ("ladder","all"):
            rows=[]
            for level in ladder.build_levels("llm"):
                for seed in seeds:
                    result,frames,_=ladder.run_level(level,ladder.reference_factory("competent")(level),seed=seed)
                    record(level.cfg.replace(seed=seed),f"L{level.idx}",seed,frames)
                    rows.append(result)
            import pandas as pd
            pd.DataFrame(rows).to_csv(output/"ladder_reference.csv",index=False)
        if suite in ("sweeps","all"):
            sweeps.sweep_restraint(seeds=seeds,out=str(output/"sweep_restraint.csv"),on_run=record)
            sweeps.sweep_aid(seeds=seeds,out=str(output/"sweep_aid.csv"),on_run=record)
        manifest.update(status="complete",ended_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        manifest.update(status="failed",error_class=type(error).__name__)
        raise
    finally:
        checkpoint()
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=("qualification","ladder","sweeps","all"),default="all")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--summary-only",action="store_true")
    args=parser.parse_args()
    reproduce(args.suite,args.output,keep_frames=not args.summary_only)
