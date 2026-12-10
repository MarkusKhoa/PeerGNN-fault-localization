"""Paired event-level scoring, cohort checks and batch-one timing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.measurement_noise import add_measurement_noise, gaussian_noise
from data.paths import require_data_root
from data.splits import SplitSpec
from eval.inference_study import benchmark_latency
from eval.rescore import load_test_dataset
from metrics.localization import softmax, weighted_f1
from reports.peer_architecture_review.make_figures import CASES
from scripts.run_paper_noise import SPLITS, METRICS, noise_rms
from scripts.run_peer_path_fit import CONFIG, PAPER, make_arm, parent_model, run_directory
from scripts.run_peer_study import SOURCE
from training.dataset import ScenarioGraphDataset


def save(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp,index=False)
    tmp.replace(path)


def model_for(out, protocol, seed, arm, device):
    if arm=="parent":
        model,_=parent_model(protocol,seed)
    else:
        trained = "gate" if arm=="permuted" else arm
        ckpt=torch.load(out/"checkpoints"/f"{protocol}_{trained}_{seed}.pt",map_location="cpu",weights_only=True)
        model=make_arm(protocol,seed,trained,ckpt["calibration"])
        model.load_state_dict(ckpt["state"])
        model.permute = arm == "permuted"
    return model.to(device).eval()


def case_dataset(case):
    name,train,fault,feeder,row,count=case
    if row:
        dataset,_=load_test_dataset(ROOT,SPLITS[row])
    else:
        cfg=yaml.safe_load((ROOT/"configs/protocol.yaml").read_text(encoding="utf8"))
        root=require_data_root(ROOT,cfg["data"]["extracted_candidates"])
        dataset=ScenarioGraphDataset(root,SplitSpec(name,SOURCE,(feeder,),(fault,)),role="test")
    indices=dataset.grouped_local_indices()[feeder,fault]
    if len(indices)!=count:
        raise ValueError(f"Unexpected cohort for {name}")
    return dataset.feeder_cache(feeder,fault),indices


@torch.inference_mode()
def predict(model,cache,indices,device,noise_seed=None,rms=None):
    batch=cache.batch
    edges=cache.edge_index.to(device)
    parts=[]
    width=min(96,max(1,85000//batch.n_nodes))
    for offset in range(0,len(indices),width):
        idx=indices[offset:offset+width]
        x=torch.as_tensor(batch.features[idx],device=device,dtype=torch.float32)
        targets=np.asarray(batch.targets[idx],dtype=int)
        if noise_seed is not None:
            noise=np.concatenate([gaussian_noise((1,batch.n_nodes,8),seed=noise_seed,
                        feeder_index=int(batch.feeder_index[i]),start=int(i)) for i in idx])
            x=add_measurement_noise(x,torch.from_numpy(noise).to(device),rms*10**(-1.5))
        if hasattr(model,"components"):
            logits,local,aux,weight=model.components(x,edges)
        else:
            logits=model.encode(x,edges)
            local=aux=weight=None
        scores=logits.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite logits")
        probs=softmax(scores)
        pred=scores.argmax(1)
        ranks=np.argsort(-probs,axis=1)
        # argmax is the benchmark's first guess; Top-k uses its NumPy ranking.
        rank=np.argmax(ranks==targets[:,None],axis=1)+1
        hops=cache.graph.hops[targets]
        j=np.arange(len(idx))
        part=pd.DataFrame(dict(scenario=idx,target=targets,predicted=pred,rank=rank,
            top1=(pred==targets).astype(int),top3=(rank<=3).astype(int),top5=(rank<=5).astype(int),
            bbe_norm=hops[j,pred]/cache.graph.diameter,
            wbe_norm=(hops*probs).sum(1)/cache.graph.diameter))
        for key,t in (("local",local),("aux",aux),("gate",weight)):
            if t is not None:
                values=t.cpu().numpy()
                part[key+"_true"]=values[j,targets]
                part[key+"_pred"]=values[j,pred]
        parts.append(part)
    return pd.concat(parts,ignore_index=True)


def summarize_events(events):
    result={m:float(events[m].mean()) for m in METRICS if m!="f1_weighted"}
    result["f1_weighted"]=weighted_f1(events.target,events.predicted)
    return result


def score_case(out,case,settings,*,parents_only=False,available=False):
    name,train,fault,feeder,row,_=case
    protocol=("row2" if row in (4,6) else name) if row else train+"_to_LL"
    arms=["parent"] if parents_only else ["parent",*settings["arms"],"permuted"]
    if all((out/"scoring"/f"{name}_{arm}_{seed}.csv").is_file()
           for arm in arms for seed in settings["seeds"]):
        return
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache,indices=case_dataset(case)
    cohort=json.loads((PAPER/"results"/f"cohort_row{row}.json").read_text()) if row else None
    if cohort:
        selected=np.array(cohort["indices"])
        assert set(selected)<=set(indices) and cohort["feeder"]==feeder and cohort["fault"]==fault
        rms=noise_rms(cache,selected,device)
    for seed in settings["seeds"]:
        for arm in arms:
            path=out/"scoring"/f"{name}_{arm}_{seed}.csv"
            if path.is_file():
                continue
            if available and arm!="parent":
                ckpt=out/"checkpoints"/f"{protocol}_{'gate' if arm=='permuted' else arm}_{seed}.pt"
                if not ckpt.exists():
                    continue
            model=model_for(out,protocol,seed,arm,device)
            clean=predict(model,cache,indices,device).assign(condition="clean",draw=0)
            frames=[clean]
            if cohort:
                for draw in cohort["noise_seeds"]:
                    noisy=predict(model,cache,selected,device,draw,rms)
                    frames.append(noisy.assign(condition="30",draw=draw))
            events=pd.concat(frames,ignore_index=True)
            events["case"],events["arm"],events["seed"]=name,arm,seed
            save(events,path)
            print("Scored",path.name,flush=True)


@torch.inference_mode()
def latency(out,settings):
    torch.set_num_threads(1)
    for name in ("row2","row4"):
        case=next(c for c in CASES if c[0]==name)
        cache,_=case_dataset(case)
        for seed in settings["seeds"]:
            path=out/"scoring"/f"timing_{name}_{seed}.csv"
            if path.exists():
                continue
            models=[(arm,SimpleNamespace(scorer=model_for(out,"row2",seed,arm,"cpu"),seed=seed))
                    for arm in ["parent",*settings["arms"]]]
            times,_=benchmark_latency(models,cache,smoke=False)
            save(pd.DataFrame(times),path)
    torch.set_num_threads(4)


def evaluate(out,settings):
    (out/"scoring").mkdir(exist_ok=True)
    for case in sorted(CASES,key=lambda c:c[0] not in ("row7","row8")):
        score_case(out,case,settings)
    latency(out,settings)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",required=True)
    parser.add_argument("--cases",nargs="+",choices=[c[0] for c in CASES],required=True)
    parser.add_argument("--parents-only",action="store_true")
    args=parser.parse_args()
    out=run_directory(args.resume)
    if not (out/"manifest.json").is_file(): parser.error("Run does not exist")
    (out/"scoring").mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for case in CASES:
        if case[0] in args.cases:
            score_case(out,case,json.loads(CONFIG.read_text()),parents_only=args.parents_only,available=True)
